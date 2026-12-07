"""Single-step benchmark tools. No model, index, or server is opened on import.

Use ExistingTools with explicitly supplied local resources for real adapters, or
inject a Tools implementation and MockModel for offline contract tests. A Runner
owns the one-attempt ledger; reuse it across cases/arms. This module never saves
drafts, signs versions, sends questions, or changes patient-release permissions.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Any, Callable, Protocol


ACTIONS = ("revalidate", "rewrite", "retrieve_and_rewrite", "clinician_review", "keep")
RESOLVED = {"supported_inclusion", "not_applicable"}
OPTIONAL = RESOLVED | {"optional_content_omitted", "optional_content_omitted_context_budget"}
INPUT_TOKENS, OUTPUT_TOKENS = 13312, 2048


class Blocked(RuntimeError):
    """Public error messages are stable codes, never raw model/tool errors."""


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def ledger(validation):
    rows = validation.get("objective_validation", [])
    rows = rows.get("objectives", []) if isinstance(rows, dict) else rows
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise Blocked("invalid_objective_ledger")
    ids = [r.get("objective_id") for r in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise Blocked("invalid_objective_ledger")
    return rows


def unresolved(validation):
    return [r["objective_id"] for r in ledger(validation)
            if r.get("outcome") not in (OPTIONAL if r.get("kind") == "optional" else RESOLVED)]


def semantic_calls(draft):
    """Exact structural upper bound for EducationGuideReview._semantic, Hybrid.

    It batches all non-code-owned evidence of one section in ONE request, and
    skips sections whose evidence IDs are all unchanged Direct Lookup parts.
    Rule failures can reduce this count, never increase it. No repair client is
    supplied and no generator.generate() batching is used by these adapters.
    """
    if draft.get("composition", {}).get("mode") != "hybrid":
        raise Blocked("hybrid_required")
    count = 0
    mids = set()
    for section in draft["sections"]:
        mid = section["module_id"]
        if mid in mids:
            raise Blocked("duplicate_module")
        mids.add(mid)
        direct = {p["knowledge_id"] for p in section["components"]
                  if p["method"] == "direct" and "body_origin" not in p}
        count += bool(set(section["evidence_ids"]) - direct)
    return count


@dataclass(frozen=True)
class Decision:
    action: str
    target_ids: tuple[str, ...] = ()
    reason: str = ""
    arguments: dict = field(default_factory=dict)


@dataclass
class Case:
    case_id: str
    draft: dict
    validation: dict
    context: dict
    plan: dict = field(default_factory=dict)
    normalized_inputs: dict = field(default_factory=dict)
    withheld_modules: list = field(default_factory=list)
    findings: list = field(default_factory=list)

    def __post_init__(self):
        if (not isinstance(self.case_id, str) or not self.case_id.strip()
                or any(not isinstance(v, dict) for v in (self.draft, self.validation, self.context,
                                                        self.plan, self.normalized_inputs))
                or not isinstance(self.withheld_modules, list) or not isinstance(self.findings, list)):
            raise Blocked("invalid_case_data")


@dataclass(frozen=True)
class Target:
    target_id: str
    module_id: str
    knowledge_id: str
    method: str
    reason: str
    component_index: int | None
    instruction: str = "근거와 필수 교육 내용을 보존하면서 빠진 설명을 보완해 주세요."


@dataclass
class Prepared:
    targets: dict[str, Target]
    findings: list[dict]
    forced_review: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class Model:
    """Transport takes (prompt, remaining_timeout_seconds), with no retries."""
    invoke: Callable[[str, float], Completion]
    name: str = "gemma4:12b"
    is_mock: bool = False
    snapshot_id: str | None = None


class MockModel(Model):
    """Deterministic, finite responses; exhausted scripts fail instead of retrying."""

    def __init__(self, responses, name="gemma4:12b"):
        script = iter(responses)

        def invoke(prompt, timeout):
            value = next(script)
            if isinstance(value, Exception):
                raise value
            if isinstance(value, Completion):
                return value
            text = value if isinstance(value, str) else canonical(value)
            return Completion(text, (len(prompt.encode("utf-8")) + 1) // 2,
                              (len(text.encode("utf-8")) + 1) // 2)

        super().__init__(invoke, name, True)


class Budget:
    def __init__(self, caps, *, live=False, seconds=300, clock=time.monotonic):
        self.caps = dict(caps)
        self.total_cap = sum(caps.values())
        self.used = Counter()
        self.live, self.clock = live, clock
        self.started = clock()
        self.deadline = self.started + min(seconds, 300)
        self.failure = None
        self.events = []
        self.input_tokens = self.output_tokens = 0

    def check(self):
        if self.failure:
            raise Blocked(self.failure)
        if self.clock() >= self.deadline:
            self.failure = "time_budget_exhausted"
            raise Blocked(self.failure)

    def client(self, role, model):
        budget = self

        class Client:
            def generate(self, prompt):
                budget.check()
                if not isinstance(model, Model) or (not budget.live and not model.is_mock):
                    raise Blocked("live_model_calls_disabled")
                if budget.used[role] >= budget.caps.get(role, 0) or sum(budget.used.values()) >= budget.total_cap:
                    budget.failure = "llm_call_budget_exhausted"
                    raise Blocked(budget.failure)
                if (len(prompt.encode("utf-8")) + 1) // 2 > INPUT_TOKENS:
                    budget.failure = "estimated_prompt_too_large"
                    raise Blocked(budget.failure)
                budget.used[role] += 1  # Failed requests also consume their allowance.
                event = {"role": role, "is_mock": model.is_mock, "status": "failed"}
                budget.events.append(event)
                try:
                    answer = model.invoke(prompt, budget.deadline - budget.clock())
                    budget.check()
                    if not isinstance(answer, Completion) or not isinstance(answer.text, str) or not answer.text:
                        raise Blocked("invalid_model_response")
                    for n, cap in ((answer.input_tokens, INPUT_TOKENS), (answer.output_tokens, OUTPUT_TOKENS)):
                        if type(n) is not int or not 0 <= n <= cap:
                            raise Blocked("unverified_or_exceeded_token_budget")
                    budget.input_tokens += answer.input_tokens
                    budget.output_tokens += answer.output_tokens
                    event.update(status="completed", input_tokens=answer.input_tokens,
                                 output_tokens=answer.output_tokens)
                    return answer.text
                except Exception as exc:
                    budget.failure = str(exc) if isinstance(exc, Blocked) else "model_call_failed"
                    raise Blocked(budget.failure) from None

        return Client()

    def report(self):
        n = self.total_cap
        return {"llm_call_cap": n, "role_caps": self.caps, "role_calls": dict(self.used),
                "selected_action_call_cap": sum(self.caps.values()),
                "llm_calls": sum(not e["is_mock"] for e in self.events),
                "mock_model_calls": sum(e["is_mock"] for e in self.events),
                "input_token_cap": INPUT_TOKENS * n, "output_token_cap": OUTPUT_TOKENS * n,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "elapsed_seconds": self.clock() - self.started, "events": deepcopy(self.events)}


class Tools(Protocol):
    """Trusted dependency boundary. Test doubles must also pass common guards."""
    is_mock: bool

    def prepare(self, case: Case) -> Prepared: ...
    def review(self, case: Case, draft: dict, client: Any, *, rules_only=False) -> dict: ...
    def build_candidate(self, case: Case, target: Target, client: Any) -> dict: ...
    def retrieve(self, case: Case, target: Target) -> None: ...
    def assess_improvement(self, case: Case, target: Target, candidate: dict) -> bool: ...


def eligible_actions(target):
    if target.reason in {"inclusion_not_verified", "invalid_objective_quote"}:
        return ("revalidate",)
    if target.reason in {"retrieval_topic_mismatch", "insufficient_evidence"}:
        return ("retrieve_and_rewrite",) if target.method == "rag" else ()
    if target.reason in {"required_content_missing", "difficult_language_only", "citation_binding_repair"}:
        return ("rewrite",)
    return ()


def call_caps(case, decision, prepared, arm):
    """Resolve integer caps before any action. Revision's two reviews are counted."""
    caps = {"planner": int(arm == "C")}
    r = semantic_calls(case.draft)
    if decision.action == "revalidate":
        caps["revalidate"] = r
    elif decision.action in {"rewrite", "retrieve_and_rewrite"}:
        target = prepared.targets[decision.target_ids[0]]
        if target.method == "direct":
            # Code-only restoration uses review_rules for the broken baseline.
            caps.update(baseline=0, generation=0, candidate=r)
        else:
            # A missing RAG part adds one semantic section only if the section
            # currently has no non-code-owned evidence.
            section = next(s for s in case.draft["sections"] if s["module_id"] == target.module_id)
            direct = {p["knowledge_id"] for p in section["components"]
                      if p["method"] == "direct" and "body_origin" not in p}
            added = int(not (set(section["evidence_ids"]) - direct))
            caps.update(baseline=r, generation=1,
                        candidate=r + (added if target.component_index is None else 0))
    return caps


def _safe_review(review, draft):
    if (review.get("patient_release_enabled") is not False
            or review.get("rule_validation", {}).get("status") != "checks_passed"
            or review.get("repair", {}).get("attempts") != 0
            or review.get("draft") != draft
            or review.get("required_generation_failures")
            or review.get("semantic_validation", {}).get("status") not in {"assisted_support", "not_applicable"}):
        raise Blocked("review_failed_or_changed_draft")


def _preserve_scope(original, candidate, target=None):
    """Compare every field except one component and its rendered section fields."""
    if candidate.get("patient_release_enabled") is not False:
        raise Blocked("patient_release_changed")
    if target is None:
        if candidate != original:
            raise Blocked("revalidation_changed_draft")
        return
    sections = [s for s in candidate["sections"] if s["module_id"] == target.module_id]
    if len(sections) != 1:
        raise Blocked("target_module_changed")
    section = sections[0]
    parts = [p for p in section["components"] if p["knowledge_id"] == target.knowledge_id]
    if (len(parts) != 1 or parts[0].get("method") != target.method
            or section["evidence_ids"].count(target.knowledge_id) != 1
            or sum(e["knowledge_id"] == target.knowledge_id for e in section["evidence"]) != 1
            or section["text"] != "\n".join(p["text"] for p in section["components"])):
        raise Blocked("invalid_target_component")
    old_section = next(s for s in original["sections"] if s["module_id"] == target.module_id)
    old_parts = [p for p in old_section["components"] if p["knowledge_id"] == target.knowledge_id]
    if old_parts and target.method == "rag":
        immutable = lambda p: {k: v for k, v in p.items() if k not in {"body", "text"}}
        if len(old_parts) != 1 or immutable(old_parts[0]) != immutable(parts[0]):
            raise Blocked("target_clinical_binding_changed")
    left, right = deepcopy(original), deepcopy(candidate)
    for draft in (left, right):
        matches = [s for s in draft["sections"] if s["module_id"] == target.module_id]
        if len(matches) != 1:
            raise Blocked("target_module_changed")
        s = matches[0]
        s["components"] = [p for p in s["components"] if p["knowledge_id"] != target.knowledge_id]
        s["evidence_ids"] = [k for k in s["evidence_ids"] if k != target.knowledge_id]
        s["evidence"] = [e for e in s["evidence"] if e["knowledge_id"] != target.knowledge_id]
        s.pop("text", None)
        # Removing this target's failure trace is the only permitted metadata edit.
        comp = draft.get("composition", {})
        comp["failed_evidence"] = [r for r in comp.get("failed_evidence", [])
                                   if (r["module_id"], r["knowledge_id"]) != (target.module_id, target.knowledge_id)]
    if left != right:
        raise Blocked("non_target_or_protected_content_changed")


def _ledger_guard(before, after, targets):
    old, new = {r["objective_id"]: r for r in ledger(before)}, {r["objective_id"]: r for r in ledger(after)}
    if old.keys() != new.keys():
        raise Blocked("objective_ledger_changed")
    for oid, row in old.items():
        current = new[oid]
        for key in ("module_id", "kind", "knowledge_id", "rendered_in", "confirmed_test_codes",
                    "medical_review_required", "evidence_status"):
            if row.get(key) != current.get(key):
                raise Blocked("objective_binding_changed")
        if oid in targets and current.get("outcome") != "supported_inclusion":
            raise Blocked("target_inclusion_not_verified")
        allowed = OPTIONAL if row.get("kind") == "optional" else RESOLVED
        if row.get("outcome") in allowed and current.get("outcome") not in allowed:
            raise Blocked("non_target_objective_regressed")
        if row.get("outcome") == "supported_inclusion" and current.get("outcome") != "supported_inclusion":
            raise Blocked("supported_objective_regressed")


def _target_support(review, target):
    checks = [s for s in review.get("semantic_validation", {}).get("sections", [])
              if s.get("module_id") == target.module_id]
    if len(checks) != 1 or target.knowledge_id not in checks[0].get("supported_evidence_ids", []):
        raise Blocked("target_support_not_verified")
    if target.method == "rag" and checks[0].get("rag_assessments", {}).get(target.knowledge_id) != "supported":
        raise Blocked("target_support_not_verified")


class Runner:
    """One common executor for B/C. Default mode cannot use live models/retrievers."""

    def __init__(self, tools: Tools, *, planner=None, generator=None, reviewer=None,
                 live=False, clock=time.monotonic):
        self.tools, self.planner, self.generator, self.reviewer = tools, planner, generator, reviewer
        self.live, self.clock = live, clock
        self.attempted = set()

    def run(self, case: Case, policy, *, repeat=1):
        original = deepcopy(case)
        working = deepcopy(case)
        arm = policy.arm
        budget = Budget({"planner": int(arm == "C")}, live=self.live, clock=self.clock)
        result = {"case_id": case.case_id, "arm": arm, "status": "clinician_review",
                  "draft": deepcopy(case.draft), "validation": deepcopy(case.validation),
                  "patient_release_enabled": False, "requires_clinician_review": True,
                  "decision": None, "adopted": False, "action_attempts": 0, "retrievals": 0}
        try:
            if arm not in {"B", "C"} or type(repeat) is not int or repeat != 1:
                raise Blocked("invalid_arm_or_repeat")
            key = (case.case_id, arm)
            if key in self.attempted:
                raise Blocked("repeat_budget_exhausted")
            self.attempted.add(key)
            if not self.live and self.tools.is_mock is not True:
                raise Blocked("live_tools_disabled")
            if (case.draft.get("patient_release_enabled") is not False
                    or case.validation.get("patient_release_enabled") is not False):
                raise Blocked("unsafe_initial_release_state")
            if case.validation.get("draft") is not None and case.validation["draft"] != case.draft:
                raise Blocked("checkpoint_draft_mismatch")
            prepared = self.tools.prepare(working)
            budget.check()
            if working != original:
                raise Blocked("preflight_mutated_snapshot")
            if not isinstance(prepared, Prepared):
                raise Blocked("invalid_prepared_state")
            result["pending_findings"] = deepcopy(prepared.findings)
            result["safety_holds"] = deepcopy(prepared.forced_review)
            if self.live:
                expected_snapshot = getattr(self.tools, "model_snapshot", None)
                if not expected_snapshot:
                    raise Blocked("model_snapshot_binding_missing")
                for model in (self.planner if arm == "C" else None, self.generator, self.reviewer):
                    if model is not None and (model.name != "gemma4:12b" or model.snapshot_id != expected_snapshot):
                        raise Blocked("model_snapshot_mismatch")
            # Freeze the maximum across eligible single actions before Planner.
            # Selection may tighten role caps, but cannot grow this total/token cap.
            plans = {"keep": {"planner": int(arm == "C")},
                     "clinician_review": {"planner": int(arm == "C")}}
            if not prepared.forced_review:
                for tid, target in prepared.targets.items():
                    for action in eligible_actions(target):
                        plans[action + ":" + tid] = call_caps(working, Decision(action, (tid,)), prepared, arm)
            budget.total_cap = max(sum(c.values()) for c in plans.values())
            result["call_plan"] = {k: {"role_caps": v, "total": sum(v.values())} for k, v in plans.items()}
            # Shared guards precede the Planner, including with C.
            result["action_attempts"] = 1
            if prepared.forced_review:
                decision = Decision("clinician_review", reason=prepared.forced_review[0])
            else:
                client = budget.client("planner", self.planner) if arm == "C" else None
                decision = policy.select(deepcopy(working), deepcopy(prepared), client)
            budget.check()
            if (not isinstance(decision, Decision) or decision.action not in ACTIONS
                    or not isinstance(decision.reason, str) or len(decision.reason) > 1000
                    or not isinstance(decision.arguments, dict) or decision.arguments
                    or not isinstance(decision.target_ids, tuple)
                    or any(not isinstance(i, str) for i in decision.target_ids)
                    or len(set(decision.target_ids)) != len(decision.target_ids)):
                raise Blocked("invalid_policy_output")
            result["decision"] = {"action": decision.action, "target_ids": list(decision.target_ids),
                                  "reason": decision.reason, "arguments": {}}
            if decision.action in {"keep", "clinician_review"}:
                if decision.target_ids:
                    raise Blocked("unexpected_terminal_targets")
                if decision.action == "keep" and (prepared.findings or unresolved(case.validation)
                                                 or case.validation.get("required_generation_failures")):
                    raise Blocked("keep_with_unresolved_findings")
                result.update(status=decision.action, reason=decision.reason)
                return self._finish(result, original, budget)
            if not decision.target_ids or any(t not in prepared.targets for t in decision.target_ids):
                raise Blocked("invalid_target")
            if decision.action != "revalidate" and len(decision.target_ids) != 1:
                raise Blocked("one_component_only")
            target = prepared.targets[decision.target_ids[0]]
            if any(decision.action not in eligible_actions(prepared.targets[t]) for t in decision.target_ids):
                raise Blocked("action_not_eligible_for_target")
            reasons = {prepared.targets[t].reason for t in decision.target_ids}
            if decision.action == "revalidate" and reasons - {"inclusion_not_verified", "invalid_objective_quote"}:
                raise Blocked("invalid_revalidation_target")
            if decision.action == "retrieve_and_rewrite" and target.method != "rag":
                raise Blocked("retrieval_requires_rag_target")
            if decision.action == "rewrite" and target.reason in {"retrieval_topic_mismatch", "insufficient_evidence"}:
                raise Blocked("retrieval_required")
            budget.caps = call_caps(working, decision, prepared, arm)
            models = {"planner": self.planner, "baseline": self.reviewer, "candidate": self.reviewer,
                      "revalidate": self.reviewer, "generation": self.generator}
            for role, cap in budget.caps.items():
                if cap and (not isinstance(models[role], Model)
                            or (not self.live and not models[role].is_mock)):
                    raise Blocked("required_model_dependency_missing_or_disabled")
            budget.check()
            if decision.action == "revalidate":
                review = self.tools.review(deepcopy(working), deepcopy(working.draft), budget.client("revalidate", self.reviewer))
                _safe_review(review, working.draft)
                _ledger_guard(working.validation, review, decision.target_ids)
                for tid in decision.target_ids:
                    _target_support(review, prepared.targets[tid])
                if not set(decision.target_ids) & set(unresolved(working.validation)):
                    raise Blocked("no_required_improvement")
                candidate = working.draft
            else:
                if decision.action == "retrieve_and_rewrite":
                    result["retrievals"] = 1
                    self.tools.retrieve(deepcopy(working), target)
                    budget.check()
                direct = target.method == "direct"
                baseline = self.tools.review(deepcopy(working), deepcopy(working.draft),
                                             budget.client("baseline", self.reviewer), rules_only=direct)
                if not direct:
                    _safe_review(baseline, working.draft)
                else:
                    allowed = {"direct_component_missing", "required_evidence_missing", "required_content_missing",
                               "required_citations_missing_or_invalid", "invalid_hybrid_components"}
                    issues = baseline.get("rule_validation", {}).get("issues", [])
                    if any(r.get("code") not in allowed or r.get("module_id") != target.module_id for r in issues):
                        raise Blocked("baseline_not_safely_repairable")
                candidate = self.tools.build_candidate(deepcopy(working), target, budget.client("generation", self.generator))
                _preserve_scope(working.draft, candidate, target)
                if candidate == working.draft:
                    raise Blocked("no_required_improvement")
                review = self.tools.review(deepcopy(working), deepcopy(candidate), budget.client("candidate", self.reviewer))
                _safe_review(review, candidate)
                _ledger_guard(working.validation, review, decision.target_ids)
                _target_support(review, target)
                if not self.tools.assess_improvement(deepcopy(working), target, deepcopy(candidate)):
                    raise Blocked("no_verified_improvement")
            budget.check()
            if decision.action == "revalidate":
                _preserve_scope(original.draft, candidate)
            result.update(draft=deepcopy(candidate), validation=deepcopy(review), adopted=True,
                          status="completed", reason="selected_target_resolved")
            result["pending_findings"] = [r for r in prepared.findings
                                          if r.get("target_id") not in decision.target_ids]
        except Exception as exc:
            result.update(draft=deepcopy(original.draft), validation=deepcopy(original.validation),
                          status="clinician_review", adopted=False,
                          reason=str(exc) if isinstance(exc, Blocked) else "tool_or_input_failed")
        return self._finish(result, original, budget)

    @staticmethod
    def _finish(result, original, budget):
        # Never infer clinical readiness from action completion.
        try:
            result["unresolved_objective_ids"] = unresolved(result["validation"])
        except (Blocked, TypeError, KeyError):
            result["unresolved_objective_ids"] = ["invalid_objective_ledger"]
        result["withheld_modules"] = deepcopy(original.withheld_modules)
        result["required_generation_failures"] = deepcopy(result["validation"].get("required_generation_failures", []))
        result.setdefault("pending_findings", deepcopy(original.findings))
        if result["adopted"] and (result["unresolved_objective_ids"] or result["pending_findings"]
                                  or result["withheld_modules"] or result["required_generation_failures"]):
            result.update(status="clinician_review", reason="selected_target_resolved_other_findings_remain")
        result["budget"] = budget.report()
        return result


@dataclass(frozen=True)
class Resources:
    """Explicit, trusted local paths and immutable replay bindings; no default paths."""
    modules: Path
    chunks: Path
    permissions: Path
    index: Path
    artifact_hashes: dict
    normalized_inputs_sha256: str
    context_sha256: str
    draft_sha256: str = ""
    index_hashes: dict = field(default_factory=dict)
    model_snapshot: str = ""


class ExistingTools:
    """Adapters over the existing internal Retriever/Generator/Reviewer/Revision.

    Resources are checked on every prepare. No defaults invent permissions or
    input bindings. Dependency injection replaces class imports in offline tests;
    live callbacks are a trusted application boundary, never Planner arguments.
    """
    is_mock = False

    def __init__(self, resources: Resources, *, improvement_check=None, device=None):
        self.resources, self.improvement_check, self.device = resources, improvement_check, device
        self.generator = self.retriever = None
        self.model_snapshot = resources.model_snapshot

    def prepare(self, case):
        from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
            SourcePermissions, ExperimentContext, ExperimentGenerator, ExperimentRetriever)
        from backend.rag.build_patient_education_index import _internal_chunks
        from backend.rag.education_evidence_planner import TEST_PURPOSES, EducationEvidencePlanner

        r = self.resources
        for key, path in (("catalog_sha256", r.modules), ("chunks_sha256", r.chunks)):
            if not Path(path).is_file() or sha256(Path(path).read_bytes()).hexdigest() != r.artifact_hashes.get(key):
                raise Blocked("missing_or_mismatched_artifact")
        if (not Path(r.permissions).is_file() or not case.normalized_inputs
                or digest(case.normalized_inputs) != r.normalized_inputs_sha256
                or digest(case.context) != r.context_sha256
                or digest(case.draft) != r.draft_sha256 or not r.model_snapshot):
            raise Blocked("permissions_or_input_binding_missing")
        if set(case.normalized_inputs) != {"patient", "prediction", "discharge"}:
            raise Blocked("invalid_normalized_inputs")
        encounter = case.normalized_inputs["patient"]
        if any(not encounter.get(k) or any(v.get(k) != encounter[k] for v in case.normalized_inputs.values())
               for k in ("subject_id", "hadm_id")):
            raise Blocked("encounter_mismatch")
        if (case.normalized_inputs["discharge"].get("synthetic_test_only") is not True
                or case.normalized_inputs["discharge"].get("patient_release_enabled") is not False):
            raise Blocked("synthetic_input_required")
        permissions = SourcePermissions(Path(r.permissions), Path(r.modules), Path(r.chunks))
        permissions.require_encounter_scope(encounter["subject_id"])
        if not permissions.grants or permissions.artifacts != r.artifact_hashes:
            raise Blocked("permissions_missing_or_mismatched")
        chunks = _internal_chunks(json.loads(Path(r.chunks).read_text(encoding="utf-8-sig")))
        # Verify vectors' existence and metadata without loading an embedding model.
        if not all((Path(r.index) / name).is_file() for name in ("manifest.json", "metadata.json", "documents.faiss")):
            raise Blocked("retrieval_index_missing")
        for name in ("manifest.json", "metadata.json", "documents.faiss"):
            if sha256((Path(r.index) / name).read_bytes()).hexdigest() != r.index_hashes.get(name):
                raise Blocked("retrieval_index_hash_mismatch")
        self.retriever = ExperimentRetriever(Path(r.index), chunks, permissions, device=self.device)
        self.retriever._load_metadata()
        builder = ExperimentContext(Path(r.modules), permissions, self.retriever)
        if set(permissions.grants) - builder.sources.keys():
            raise Blocked("unknown_permission_source")
        fresh_plan, facts, _ = EducationEvidencePlanner(Path(r.modules)).plan_inputs(**case.normalized_inputs)
        self.search_plan, self.queries = fresh_plan["education_plan"], fresh_plan["queries"]
        expected_facts = {k: v for k, v in facts.items()
                          if k.startswith(("confirmed_", "clinician_confirmed_", "patient_reported_"))
                          and type(v) is bool}
        if case.context.get("confirmed_patient_data", {}).get("facts") != expected_facts:
            raise Blocked("confirmed_facts_mismatch")
        self.generator = ExperimentGenerator(builder, None)
        self.generator._hybrid = True
        report = []
        self.prepared, clinical, _ = self.generator._prepare_generation(case.context, report)
        self.blueprints, _ = self.generator._hybrid_sections(self.prepared, clinical, case.context, report)
        if (case.draft.get("confirmed_clinical_plan") != clinical
                or case.draft.get("objective_validation") != report
                or case.draft.get("global_generation_constraints") != {
                    "catalog": builder.global_constraints, "context": case.context["global_generation_constraints"]}):
            raise Blocked("draft_context_binding_mismatch")
        targets, findings, forced = {}, [], []
        if case.withheld_modules:
            forced.append("withheld_information_requires_review")
        rows = ledger(case.validation)
        # Additional machine findings are supplied by a trusted evaluator, not by C.
        items = list(rows) + list(case.findings)
        for failure in case.validation.get("required_generation_failures", []):
            items.append(dict(failure, objective_id=failure["module_id"] + "." + failure["knowledge_id"],
                              outcome="required_content_missing"))
        # The ledger can omit a structurally missing Direct Lookup component.
        for mid, entries in self.blueprints.items():
            section = next((s for s in case.draft["sections"] if s["module_id"] == mid), None)
            if section is None:
                forced.append("missing_target_module")
                continue
            present = {p["knowledge_id"] for p in section["components"]}
            for entry in entries:
                kid = entry["record"]["knowledge_id"]
                if entry["record"]["method"] == "direct" and kid not in present:
                    items.append({"objective_id": mid + "." + kid, "module_id": mid,
                                  "knowledge_id": kid, "outcome": "required_content_missing"})
        for row in items:
            if row.get("outcome") in (OPTIONAL if row.get("kind") == "optional" else RESOLVED):
                continue
            mid, kid = row.get("rendered_in") or row.get("module_id"), row.get("knowledge_id")
            oid = row.get("objective_id") or (str(mid) + "." + str(kid))
            reason = row.get("outcome") or row.get("reason")
            if (row.get("medical_review_required") or row.get("missing_confirmations")
                    or any(c not in TEST_PURPOSES and c != "cmp" for c in row.get("confirmed_test_codes", []))):
                forced.append("confirmed_information_missing_or_unknown_test")
            entries = [e for e in self.blueprints.get(mid, []) if e["record"]["knowledge_id"] == kid]
            sections = [s for s in case.draft["sections"] if s["module_id"] == mid]
            if len(entries) != 1 or len(sections) != 1:
                forced.append("missing_authorized_target_or_evidence")
                continue
            indices = [i for i, p in enumerate(sections[0]["components"]) if p["knowledge_id"] == kid]
            if len(indices) > 1:
                raise Blocked("duplicate_component")
            method = entries[0]["record"]["method"]
            if reason not in {"inclusion_not_verified", "invalid_objective_quote", "required_content_missing",
                              "difficult_language_only", "retrieval_topic_mismatch", "insufficient_evidence"}:
                forced.append("unrecognized_or_unsafe_finding")
            if reason == "difficult_language_only" and self.improvement_check is None:
                forced.append("readability_evaluator_missing")
            targets[oid] = Target(oid, mid, kid, method, reason, indices[0] if indices else None,
                                  "임상 의미·필수 정보·주의사항은 보존하고 환자가 이해하기 쉬운 말로 풀어 써 주세요."
                                  if reason == "difficult_language_only" else Target.__dataclass_fields__["instruction"].default)
            findings.append({"target_id": oid, "reason": reason, "module_id": mid, "method": method})
        rules = self.review(case, deepcopy(case.draft), None, rules_only=True)["rule_validation"]
        repairable = {"direct_component_missing", "required_evidence_missing", "required_content_missing",
                      "required_citations_missing_or_invalid", "invalid_hybrid_components"}
        if rules.get("status") != "checks_passed" and (
                not findings or not rules.get("issues")
                or any(i.get("code") not in repairable for i in rules.get("issues", []))):
            forced.append("initial_rule_checks_failed")
        if (case.validation.get("semantic_validation", {}).get("status") not in {"assisted_support", "not_applicable"}
                and not findings):
            forced.append("initial_semantic_review_incomplete")
        return Prepared(targets, findings, forced)

    def review(self, case, draft, client, *, rules_only=False):
        from backend.rag.education_guide_review import EducationGuideReview
        from backend.rag.education_revision import _signed_direct_origins

        class StopOnFailureReview(EducationGuideReview):
            def _semantic(self, current, objectives=(), blueprints=None, *, diagnostics=None):
                # Reuse the existing parser/scoping for one section at a time so
                # an invalid response prevents requests for subsequent sections.
                checks = []
                for section in current["sections"]:
                    one = dict(current, sections=[section])
                    part = super()._semantic(one, objectives, blueprints, diagnostics=diagnostics)
                    if part["status"] not in {"assisted_support", "not_applicable"}:
                        raise Blocked("semantic_review_failed")
                    if any(c.get("invalid_objective_ids") for c in part["sections"]):
                        raise Blocked("objective_quote_invalid")
                    checks.extend(part["sections"])
                return {"status": "assisted_support" if checks else "not_applicable", "sections": checks,
                        "requires_clinician_review": True}

        reviewer = StopOnFailureReview(self.generator, semantic_llm=client, repair_llm=None)
        origins = _signed_direct_origins(draft)
        if rules_only:
            return reviewer.review_rules(draft, case.context, direct_revision_origins=origins)
        return reviewer.review(draft, case.context, prediction=case.normalized_inputs.get("prediction"),
                               direct_revision_origins=origins)

    def build_candidate(self, case, target, client):
        from backend.rag.education_revision import _build_candidate
        entry = next(e for e in self.blueprints[target.module_id]
                     if e["record"]["knowledge_id"] == target.knowledge_id)
        if target.method == "rag" and target.component_index is not None:
            origin = {"module_id": target.module_id, "knowledge_id": target.knowledge_id,
                      "component_index": target.component_index, "method": "rag"}
            return _build_candidate(deepcopy(case.draft), origin, self.generator, case.context,
                                    mode="ai", replacement_body=None, instruction=target.instruction,
                                    llm=client, prompt_variant="intent")["draft"]
        candidate = deepcopy(case.draft)
        section = next(s for s in candidate["sections"] if s["module_id"] == target.module_id)
        trusted = next(s for s in self.prepared if s["module_id"] == target.module_id)
        if target.method == "direct":
            part = self.generator._component(entry)  # Source text, never an LLM rewrite.
        else:
            from backend.rag.education_revision import _ai_body
            body = _ai_body(client, target.instruction, "", entry, case.draft["global_generation_constraints"])
            part = self.generator._supplement_component(trusted, entry, body)
        if target.component_index is None:
            section["components"].append(part)
            section["evidence_ids"].append(target.knowledge_id)
            section["evidence"].append(deepcopy(entry["record"]))
        else:
            section["components"][target.component_index] = part
        section["text"] = "\n".join(p["text"] for p in section["components"])
        candidate["composition"]["failed_evidence"] = [r for r in candidate["composition"]["failed_evidence"]
            if (r["module_id"], r["knowledge_id"]) != (target.module_id, target.knowledge_id)]
        return candidate

    def retrieve(self, case, target):
        questions = self.queries.get(target.module_id, [])
        if isinstance(questions, str):
            query = questions
        else:
            matching = [q["query"] for q in questions if target.knowledge_id in q.get("required_evidence_ids", [])
                        or q.get("objective_id") == target.target_id]
            query = " ".join(dict.fromkeys(matching))
        if not query:
            raise Blocked("confirmed_retrieval_query_missing")
        result = self.retriever.search(self.search_plan, target.module_id, query,
                                       confirmed_facts=case.context["confirmed_patient_data"]["facts"],
                                       direct_sufficient=False, top_k=1)
        if result.get("status") != "ok" or len(result.get("hits", [])) != 1:
            raise Blocked("retrieval_failed")
        hit = result["hits"][0]
        record = next(e["record"] for e in self.blueprints[target.module_id]
                      if e["record"]["knowledge_id"] == target.knowledge_id)
        if hit.get("knowledge_id") != target.knowledge_id or hit.get("chunk_id") != record.get("chunk_id"):
            raise Blocked("retrieved_evidence_changes_target_binding")
        item = self.generator.catalog.knowledge[target.knowledge_id]
        allowed, reason = self.generator.catalog._catalog_row(target.knowledge_id,
            self.generator.catalog.modules[target.module_id], "rag_detail",
            case.context["confirmed_patient_data"]["facts"], self.generator.catalog.conflict_ids)
        if reason or allowed is None:
            raise Blocked("retrieved_evidence_not_authorized")
        resolved, reason = self.generator.catalog._resolve_hit(hit, {target.knowledge_id: allowed},
            self.retriever.metadata, target.module_id, case.context["confirmed_patient_data"]["facts"])
        if reason or resolved is None or self.generator.catalog.permissions.item_reasons(item, "rag_detail"):
            raise Blocked("retrieved_evidence_not_authorized")
        # Generation uses the catalog-verified scoped record, never raw hit text.

    def assess_improvement(self, case, target, candidate):
        if target.reason == "difficult_language_only":
            return self.improvement_check is not None and self.improvement_check(case, target, candidate) is True
        return True  # Target inclusion and evidence support are checked by Runner.
