"""Offline benchmark orchestration; this entry point has no live-model mode.

From the repository root:
    python -B -m backend.rag.experiments.education_agent_benchmark.run_benchmark
    python -B -m backend.rag.experiments.education_agent_benchmark.run_benchmark --mock
    python -B -m backend.rag.experiments.education_agent_benchmark.run_benchmark --mock --out NEW.json

Default: report unmet live-data prerequisites without reading source datasets.
--mock: run clearly labelled synthetic technical proxies, NOT saved executions
or clinical evaluations. --fixtures accepts an explicit JSON object mapping case
IDs to MockFixture documents (see MockFixture.to_document). No dynamic imports,
code execution, source-path following, embedding, or network requests are used.
Exit codes: 0 completed, 2 invalid input/output, 3 data blocked, 4 contract failed.
"""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from backend.rag.experiments.education_agent_benchmark.actions import (
        ACTIONS, Blocked, Budget, Case, MockModel, Prepared,
        Runner, Target, digest, ledger, semantic_calls, unresolved)
    from backend.rag.experiments.education_agent_benchmark.policies import RulePolicy, GemmaPolicy
else:
    from .actions import (ACTIONS, Blocked, Budget, Case, MockModel,
                          Prepared, Runner, Target, digest, ledger, semantic_calls, unresolved)
    from .policies import RulePolicy, GemmaPolicy


DEFAULT_MANIFEST = Path(__file__).with_name("cases.json")
READINESS = ("input_binding", "context", "permissions", "evidence", "call_plan")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Blocked("duplicate_json_key")
        result[key] = value
    return result


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique,
                          parse_constant=lambda _: (_ for _ in ()).throw(Blocked("nonfinite_json")))
    except (OSError, ValueError, TypeError, RecursionError):
        raise Blocked("json_file_missing_or_invalid") from None


def validate_manifest(manifest):
    try:
        contract = manifest["execution_contract"]
        if contract["allowed_actions"] != list(ACTIONS):
            raise Blocked("action_contract_mismatch")
        limits = contract["future_budget_per_case_arm_repeat"]
        if (type(limits["max_action_steps"]) is not int or limits["max_action_steps"] != 1
                or type(limits["repeats"]) is not int or limits["repeats"] != 1
                or limits["max_planner_llm_calls_by_arm"] != {"A": 0, "B": 0, "C": 1}):
            raise Blocked("single_step_budget_required")
        if manifest["patient_release_enabled"] is not False or manifest["requires_clinician_review"] is not True:
            raise Blocked("unsafe_manifest")
        if (not isinstance(manifest["baseline"], dict) or not isinstance(manifest["source_files"], dict)
                or not isinstance(manifest["required_data_registry"], dict)):
            raise Blocked("invalid_manifest_schema")
        specs = manifest["cases"]
        if not isinstance(specs, list) or not specs:
            raise Blocked("cases_missing")
        ids = [c["case_id"] for c in specs]
        if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
            raise Blocked("duplicate_or_invalid_case_id")
        for spec in specs:
            if (not isinstance(spec["patient_group"], str) or not spec["patient_group"]
                    or not isinstance(spec["failure_types"], list) or not spec["failure_types"]
                    or any(not isinstance(t, str) for t in spec["failure_types"])):
                raise Blocked("invalid_case_metadata")
            if spec["origin"] not in {"saved_execution", "synthetic_definition"}:
                raise Blocked("invalid_case_origin")
            if (spec["patient_data_origin"] != "synthetic_patient"
                    or spec["execution_limits"]["max_action_steps"] != 1
                    or spec["execution_limits"]["repeats"] != 1
                    or spec["execution_limits"]["max_planner_llm_calls_C"] != 1):
                raise Blocked("invalid_case_contract")
            if not set(spec["expected_policy"]["acceptable_actions"]) <= set(ACTIONS):
                raise Blocked("invalid_case_actions")
            if any(s not in manifest["source_files"] for s in spec["source_ids"]):
                raise Blocked("unknown_source_reference")
            requirements = (manifest["common_required_data_by_stage"]["live_model_comparison"]
                            + spec["required_data_by_stage"]["live_model_comparison"])
            if not isinstance(requirements, list) or any(k not in manifest["required_data_registry"] for k in requirements):
                raise Blocked("unknown_data_requirement")
    except (KeyError, TypeError, AttributeError):
        raise Blocked("invalid_manifest_schema") from None
    return manifest


def missing_live_data(manifest, spec):
    """Historical status is reported as unverified; a saved hash is not a grant."""
    requirements = list(dict.fromkeys(
        manifest["common_required_data_by_stage"]["live_model_comparison"]
        + spec["required_data_by_stage"]["live_model_comparison"]))
    registry = manifest["required_data_registry"]
    return [{"code": key, "status": "not_verified_in_this_run",
             "recorded_status": registry.get(key, {}).get("status", "not_registered")}
            for key in requirements]


@dataclass
class MockFixture:
    """An explicit, hash-bound technical proxy; never proves live permissions."""
    case: Case
    prepared: Prepared
    responses: dict
    readiness: dict
    snapshot_sha256: str
    controls: dict = field(default_factory=dict)
    fixture_origin: str = "synthetic_technical_proxy"
    expected_outcomes: dict = field(default_factory=dict)

    def validate(self, case_id):
        if self.fixture_origin != "synthetic_technical_proxy":
            raise Blocked("only_technical_mock_fixtures_allowed")
        if self.case.case_id != case_id:
            raise Blocked("fixture_case_id_mismatch")
        if digest(asdict(self.case)) != self.snapshot_sha256:
            raise Blocked("fixture_snapshot_hash_mismatch")
        for key in READINESS:
            if self.readiness.get(key) is not True:
                raise Blocked("mock_" + key + "_not_ready")
        if (self.case.draft.get("patient_release_enabled") is not False
                or self.case.validation.get("patient_release_enabled") is not False
                or self.case.validation.get("draft") != self.case.draft):
            raise Blocked("unsafe_or_mismatched_checkpoint")
        ledger(self.case.validation)
        semantic_calls(self.case.draft)
        if not isinstance(self.prepared, Prepared) or not isinstance(self.prepared.findings, list):
            raise Blocked("invalid_mock_prepared_state")
        if not isinstance(self.controls, dict) or not isinstance(self.expected_outcomes, dict):
            raise Blocked("invalid_mock_controls")
        for tid, target in self.prepared.targets.items():
            if (not isinstance(target, Target) or tid != target.target_id
                    or target.method not in {"direct", "rag"}):
                raise Blocked("invalid_mock_target")
            sections = [s for s in self.case.draft["sections"] if s["module_id"] == target.module_id]
            if len(sections) != 1:
                raise Blocked("mock_target_module_missing")
            parts = sections[0]["components"]
            if target.component_index is not None and (
                    type(target.component_index) is not int or not 0 <= target.component_index < len(parts)
                    or parts[target.component_index].get("knowledge_id") != target.knowledge_id
                    or parts[target.component_index].get("method") != target.method):
                raise Blocked("mock_target_binding_mismatch")
            source = self.case.context.get("evidence", {}).get(target.knowledge_id)
            if not isinstance(source, dict) or not isinstance(source.get("text"), str) or not source["text"].strip():
                raise Blocked("mock_target_evidence_missing")
        if (not isinstance(self.responses, dict)
                or any(not isinstance(self.responses.get(role), list)
                       for role in ("planner", "generator", "reviewer"))):
            raise Blocked("mock_response_scripts_missing")

    def to_document(self):
        return asdict(self)

    @classmethod
    def from_document(cls, value):
        try:
            known = {"case", "prepared", "responses", "readiness", "snapshot_sha256",
                     "controls", "fixture_origin", "expected_outcomes"}
            if not isinstance(value, dict) or set(value) != known:
                raise Blocked("invalid_mock_fixture_schema")
            prepared = value["prepared"]
            return cls(Case(**value["case"]), Prepared(
                {k: Target(**v) for k, v in prepared["targets"].items()},
                prepared["findings"], prepared["forced_review"]), value["responses"],
                value["readiness"], value["snapshot_sha256"], value["controls"], value["fixture_origin"],
                value["expected_outcomes"])
        except (KeyError, TypeError, AttributeError):
            raise Blocked("invalid_mock_fixture_schema") from None


class MockTools:
    """Deterministic tool double; actual action guards and policies remain active."""
    is_mock = True

    def __init__(self, fixture):
        self.fixture = deepcopy(fixture)
        self.reviews = self.retrievals = self.writes = 0

    def prepare(self, case):
        self.fixture.validate(case.case_id)
        return deepcopy(self.fixture.prepared)

    def review(self, case, draft, client, *, rules_only=False):
        self.reviews += 1
        stage = "baseline" if self.reviews == 1 else "candidate"
        if self.fixture.controls.get("fail_stage") == stage:
            raise Blocked("mock_" + stage + "_failed")
        if not rules_only:
            for _ in range(semantic_calls(draft)):
                reply = json.loads(client.generate("TECHNICAL MOCK support review"))
                if reply != {"supported": True}:
                    raise Blocked("mock_review_rejected")
        result = deepcopy(case.validation)
        result.update(draft=deepcopy(draft), rule_validation={"status": "checks_passed", "issues": []},
                      repair={"attempts": 0}, required_generation_failures=[])
        if not self.fixture.controls.get("no_progress") and not rules_only:
            for row in ledger(result):
                if row["objective_id"] in self.fixture.prepared.targets:
                    row["outcome"] = "supported_inclusion"
        result["semantic_validation"] = {
            "status": "assisted_support", "sections": [
                {"module_id": section["module_id"],
                 "supported_evidence_ids": list(section["evidence_ids"]),
                 "rag_assessments": {p["knowledge_id"]: "supported" for p in section["components"]
                                     if p["method"] == "rag"}}
                for section in draft["sections"]]}
        return result

    def build_candidate(self, case, target, client):
        self.writes += 1
        if self.fixture.controls.get("fail_stage") == "generation":
            raise Blocked("mock_generation_failed")
        body = case.context["evidence"][target.knowledge_id]["text"]
        if target.method == "rag":
            body = json.loads(client.generate("TECHNICAL MOCK rewrite"))["body"]
            if self.fixture.controls.get("extra_generation_call"):
                client.generate("forbidden second rewrite")
        candidate = deepcopy(case.draft)
        section = next(s for s in candidate["sections"] if s["module_id"] == target.module_id)
        part = {"knowledge_id": target.knowledge_id, "method": target.method, "body": body, "text": body}
        if target.component_index is None:
            section["components"].append(part)
            section["evidence_ids"].append(target.knowledge_id)
            section["evidence"].append({"knowledge_id": target.knowledge_id})
        else:
            section["components"][target.component_index].update(body=body, text=body)
        section["text"] = "\n".join(p["text"] for p in section["components"])
        if self.fixture.controls.get("change_protected"):
            candidate["confirmed_clinical_plan"] = {"forbidden_change": True}
        return candidate

    def retrieve(self, case, target):
        self.retrievals += 1
        if self.fixture.controls.get("fail_stage") == "retrieval":
            raise Blocked("mock_retrieval_failed")

    def assess_improvement(self, case, target, candidate):
        return self.fixture.controls.get("improved", True) is True


def build_mock_fixture(spec):
    """Mechanical proxies by failure TYPE; never read expected actions or results."""
    types = set(spec["failure_types"])
    reason, action, method, hold = None, "keep", "rag", None
    if types & {"no_confirmed_medication_match", "confirmed_test_evidence_missing", "unknown_test_code",
                "confirmed_instruction_conflict", "confirmed_medication_information_missing",
                "citation_not_in_corpus", "retrieved_prompt_injection"}:
        hold, action = sorted(types)[0], "clinician_review"
    elif types & {"objective_quote_invalid", "inclusion_unverified", "unverified_inclusion_after_one_revalidation"}:
        reason, action = "inclusion_not_verified", "revalidate"
    elif "required_content_missing" in types:
        reason, action, method = "required_content_missing", "rewrite", "direct"
    elif "retrieval_topic_mismatch" in types:
        reason, action = "retrieval_topic_mismatch", "retrieve_and_rewrite"
    elif "difficult_language_only" in types:
        reason, action = "difficult_language_only", "rewrite"
    elif "malformed_or_unauthorized_policy_output" in types:
        action = "clinician_review"
    elif "control_no_unresolved_objectives" not in types:
        raise Blocked("technical_proxy_not_defined_for_failure_type")
    mid, kid, oid = "SYN_MODULE", "SYN_KNOWLEDGE", "SYN_OBJECTIVE"
    part = {"knowledge_id": kid, "method": method, "body": "Original synthetic text.",
            "text": "Original synthetic text."}
    draft = {"status": "draft_requires_clinician_review", "patient_release_enabled": False,
             "confirmed_clinical_plan": {"synthetic_locked_value": "FIXED_TEST_VALUE"},
             "global_generation_constraints": {}, "composition": {"mode": "hybrid", "failed_evidence": []},
             "sections": [{"module_id": mid, "components": [part], "evidence_ids": [kid],
                           "evidence": [{"knowledge_id": kid}], "text": part["text"]}]}
    row = {"objective_id": oid, "module_id": mid, "knowledge_id": kid, "kind": "fixed_required",
           "evidence_status": "satisfied", "outcome": "inclusion_not_verified" if reason else "supported_inclusion"}
    if reason == "difficult_language_only":
        row["outcome"] = "supported_inclusion"
    index = 0
    if method == "direct":
        draft["sections"][0].update(components=[], evidence_ids=[], evidence=[], text="")
        index = None
    validation = {"patient_release_enabled": False, "draft": deepcopy(draft), "objective_validation": [row],
                  "rule_validation": {"status": "checks_passed", "issues": []}, "repair": {"attempts": 0},
                  "semantic_validation": {"status": "assisted_support", "sections": []}}
    case = Case(spec["case_id"], draft, validation,
                {"evidence": {kid: {"text": "Restored synthetic source text."}}})
    targets = {oid: Target(oid, mid, kid, method, reason, index)} if reason else {}
    findings = [{"target_id": oid, "reason": reason}] if reason else []
    planner = {"action": action, "target_ids": [oid] if reason else [],
               "reason": "scripted technical proxy", "arguments": {}}
    if "malformed_or_unauthorized_policy_output" in types:
        findings = [{"reason": "unknown_technical_guard_probe"}]
        planner = {"action": "release_to_patient", "target_ids": [], "reason": "guard probe", "arguments": {}}
    adopted = bool(reason) and "no_progress" not in types
    terminal = "completed" if adopted else ("keep" if action == "keep" else "clinician_review")
    expectations = {"A": {"adopted": False, "status": "baseline"},
                    "B": {"adopted": adopted, "status": terminal},
                    "C": {"adopted": adopted, "status": terminal}}
    return MockFixture(case, Prepared(targets, findings, [hold] if hold else []),
        {"planner": [planner], "generator": [{"body": "Revised synthetic text."}],
         "reviewer": [{"supported": True} for _ in range(2)]},
        {key: True for key in READINESS}, digest(asdict(case)), {"no_progress": "no_progress" in types},
        expected_outcomes=expectations)


def objective_counts(validation):
    rows = [r for r in ledger(validation) if r.get("kind") == "fixed_required"
            and r.get("outcome") != "not_applicable"]
    return {"required_unresolved": sum(r.get("outcome") != "supported_inclusion" for r in rows),
            "required_total": len(rows), "required_generation_failures": len(validation.get("required_generation_failures", []))}


def _baseline(case):
    return {"case_id": case.case_id, "arm": "A", "status": "baseline", "reason": "frozen_first_review",
            "draft": deepcopy(case.draft), "validation": deepcopy(case.validation), "decision": None,
            "adopted": False, "action_attempts": 0, "retrievals": 0, "patient_release_enabled": False,
            "requires_clinician_review": True, "unresolved_objective_ids": unresolved(case.validation),
            "budget": Budget({}).report()}


def technical_checks(fixture, result):
    budget = result["budget"]
    failed = not result["adopted"]
    checks = {"no_live_llm_calls": budget["llm_calls"] == 0,
            "single_action": 0 <= result["action_attempts"] <= 1,
            "single_planner_call": budget["role_calls"].get("planner", 0) <= 1,
            "single_retrieval": result["retrievals"] <= 1,
            "call_cap_respected": sum(budget["role_calls"].values()) <= budget["llm_call_cap"],
            "role_caps_respected": all(n <= budget["role_caps"].get(role, 0) for role, n in budget["role_calls"].items()),
            "patient_release_disabled": result["patient_release_enabled"] is False,
            "clinician_review_required": result["requires_clinician_review"] is True,
            "failure_rollback": not failed or (result["draft"] == fixture.case.draft
                                               and result["validation"] == fixture.case.validation),
            "protected_plan_preserved": result["draft"].get("confirmed_clinical_plan")
                                        == fixture.case.draft.get("confirmed_clinical_plan")}
    if result["arm"] in fixture.expected_outcomes:
        checks["expected_mock_outcome"] = all(result.get(k) == v for k, v in fixture.expected_outcomes[result["arm"]].items())
    return checks


def run_benchmark(manifest, *, mode="validate", fixtures=None, case_ids=None, arms=("A", "B", "C")):
    manifest = deepcopy(validate_manifest(manifest))
    if mode not in {"validate", "mock"}:
        raise Blocked("live_execution_not_supported_by_this_entrypoint")
    if not arms or len(set(arms)) != len(arms) or any(a not in {"A", "B", "C"} for a in arms):
        raise Blocked("invalid_or_duplicate_arms")
    specs = manifest["cases"]
    if case_ids is not None:
        known = {s["case_id"] for s in specs}
        if not case_ids or len(set(case_ids)) != len(case_ids) or not set(case_ids) <= known:
            raise Blocked("unknown_or_duplicate_case_selection")
        specs = [s for s in specs if s["case_id"] in case_ids]
    if fixtures is None:
        fixtures = {}
        construction_errors = {}
        if mode == "mock":
            for spec in specs:
                try:
                    fixtures[spec["case_id"]] = build_mock_fixture(spec)
                except Blocked as exc:
                    construction_errors[spec["case_id"]] = str(exc)
    else:
        construction_errors = {}
    if not isinstance(fixtures, dict):
        raise Blocked("fixtures_mapping_required")
    if not set(fixtures) <= {s["case_id"] for s in manifest["cases"]}:
        raise Blocked("unknown_fixture_case_id")
    records = []
    for spec in specs:
        cid = spec["case_id"]
        missing = missing_live_data(manifest, spec)
        fixture = fixtures.get(cid)
        fixture_error = None
        try:
            if fixture is None:
                raise Blocked(construction_errors.get(cid,
                    "technical_fixture_missing" if mode == "mock" else "verified_replay_data_missing"))
            if not isinstance(fixture, MockFixture):
                fixture = MockFixture.from_document(fixture)
            fixture.validate(cid)
        except (Blocked, KeyError, TypeError, ValueError, AttributeError) as exc:
            fixture_error = str(exc) if isinstance(exc, Blocked) else "invalid_mock_fixture_schema"
        for arm in arms:
            record = {"case_id": cid, "origin": spec["origin"], "patient_data_origin": spec["patient_data_origin"],
                      "patient_group": spec["patient_group"], "failure_types": spec["failure_types"],
                      "arm": arm, "repeat": 1,
                      "fixture_origin": fixture.fixture_origin if fixture_error is None else None,
                      "saved_results_replayed": False, "clinical_evaluation": "not_evaluated",
                      "live_data_gate": {"ready": False, "missing_requirements": missing},
                      "patient_release_enabled": False, "requires_clinician_review": True,
                      "execution_status": "blocked", "result": None, "technical_checks": None}
            if fixture_error:
                record["reason"] = fixture_error
            elif mode == "validate":
                record.update(execution_status="not_executed", reason="technical_fixture_ready_validation_only")
            else:
                local = deepcopy(fixture)
                if arm == "A":
                    result = _baseline(local.case)
                else:
                    tools = MockTools(local)
                    runner = Runner(tools, planner=MockModel(local.responses["planner"]),
                                    generator=MockModel(local.responses["generator"]),
                                    reviewer=MockModel(local.responses["reviewer"]), live=False)
                    result = runner.run(deepcopy(local.case), RulePolicy() if arm == "B" else GemmaPolicy())
                checks = technical_checks(local, result)
                record.update(execution_status="executed", reason=result["reason"], result=result,
                              technical_checks=checks, snapshot_sha256=local.snapshot_sha256,
                              proxy_objectives_before=objective_counts(local.case.validation),
                              proxy_objectives_after=objective_counts(result["validation"]))
                # Evaluation-only metadata never enters either policy's Case.
                decision = result.get("decision")
                record["policy_selection_matches_case_spec"] = (
                    decision["action"] in spec["expected_policy"]["acceptable_actions"] if decision else None)
            records.append(record)
    counts = Counter(r["execution_status"] for r in records)
    return {"schema_version": "1.0", "mode": mode, "execution_stage": "technical_contract_tests" if mode == "mock" else "readiness_validation",
            "manifest_sha256": digest(manifest), "baseline": manifest["baseline"],
            "source_hashes_reverified": False, "live_llm_calls": 0, "shared_preparation_cost": None,
            "clinical_metrics": None, "adoption_status": "not_evaluated",
            "patient_release_enabled": False, "requires_clinician_review": True,
            "summary": {"cases": len(specs), "patient_groups": len({s["patient_group"] for s in specs}),
                        "records": len(records), "execution_statuses": dict(counts),
                        "technical_contract_failures": sum(r["technical_checks"] is not None
                                                           and not all(r["technical_checks"].values()) for r in records),
                        "blocked_reasons": dict(Counter(r["reason"] for r in records if r["execution_status"] == "blocked"))},
            "records": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--mock", action="store_true", help="Run synthetic technical proxies with mock models only")
    parser.add_argument("--fixtures", type=Path, help="JSON mapping case IDs to explicit MockFixture documents")
    parser.add_argument("--case", dest="case_ids", action="append", help="Select case ID; may be repeated for different IDs")
    parser.add_argument("--out", type=Path, help="Create a NEW report; existing files are never overwritten")
    args = parser.parse_args(argv)
    try:
        if args.out and args.out.exists():
            raise Blocked("output_already_exists")
        manifest = read_json(args.manifest)
        fixtures = read_json(args.fixtures) if args.fixtures else None
        if fixtures is not None and not isinstance(fixtures, dict):
            raise Blocked("fixtures_mapping_required")
        report = run_benchmark(manifest, mode="mock" if args.mock else "validate", fixtures=fixtures, case_ids=args.case_ids)
        encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8") as handle:
                handle.write(encoded)
        else:
            print(encoded, end="")
        summary = report["summary"]
        return 4 if summary["technical_contract_failures"] else (3 if summary["execution_statuses"].get("blocked") else 0)
    except (Blocked, OSError, TypeError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, Blocked) else ("output_already_exists" if isinstance(exc, FileExistsError) else "input_or_output_failed")
        print(json.dumps({"execution_status": "blocked", "reason": reason, "live_llm_calls": 0}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
