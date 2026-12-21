"""Exercise v5 Agent orchestration with fake catalog data and mocked model calls."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from run_demo001_education_experiment import (
    ExperimentContext, ExperimentGenerator, SourcePermissions, SYNTHETIC_SCOPE, run_inputs,
)
from education_agent import _agent_candidates, run_goal_agent
from education_planner import _risk_policy
from education_response import build_education_response


MID, KID, OID = "EDU_08c", "KN_060", "EDU_08c.test_purpose"
OTHER, OTHER_KID = "EDU_01a", "KN_037"
OPTIONAL = "EDU_08c.optional"
BODY = "혈액요소질소 검사는 콩팥이 노폐물을 내보내는 데 문제가 없는지 살피는 데 도움이 됩니다."
ORIGINAL = "혈액요소질소 검사는 신장기능 평가에 사용됩니다."
TEST = {"code": "bun", "name": "혈액요소질소 검사"}
QUALITY = dict.fromkeys(("request_fulfilled", "readable", "no_semantic_duplicates", "meaning_preserved"), True)


def action(name, reason):
    return {OID: {"action": name, "reason": reason}}


class V5GoalAgentTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.builder = ExperimentContext.__new__(ExperimentContext)
        self.builder.instruction_policy = {"assembly": "independent_of_evidence"}
        self.builder.global_constraints = {}
        self.builder.knowledge = {KID: {"id": KID, "deduplication": {"canonical_render_key": KID}},
                                  OTHER_KID: {"id": OTHER_KID}}
        self.builder.conflict_ids = set()
        self.builder.slots = set()
        self.builder.modules = {
            MID: {"id": MID, "parent_education_ids": ["EDU_08"], "runtime_use_enabled": False,
                  "patient_release_enabled": False, "retrieval": {"rag_allowed_after_approval": True}},
            OTHER: {"id": OTHER, "parent_education_ids": ["EDU_01"]},
        }
        self.evidence = {"knowledge_id": KID, "method": "rag", "text": BODY,
                         "generation_constraints": {}, "sources": []}
        self.other = {"knowledge_id": OTHER_KID, "method": "direct", "text": "안내서를 읽고 궁금한 내용을 물어보세요.",
                      "generation_constraints": {}, "sources": []}
        self.link = {"knowledge_id": KID, "applicable": True, "lookup_mode": "rag_detail",
                     "render_mode": "inline", "confirmed_test_codes": ["bun"]}
        self.clinical = {"discharge_medications": None, "followup_appointments": None,
                         "followup_tests": [TEST], "other_confirmed_instructions": {}}
        self.builder._objective_catalog_row = Mock(return_value=({"title": "검사의 목적"}, None))
        self.builder._search_rag = Mock(side_effect=self.fake_search)
        self.semantic = []
        self.selection = []
        self.writing = []
        self.model.generate.side_effect = self.generate

    def fake_search(self, plan, selected, mid, facts, needs, query, found, rejected, rows, *, required_only):
        self.assertEqual(set(rows), {KID})
        self.assertEqual(needs, {KID})
        self.assertEqual(query, "검사의 목적")
        self.assertTrue(required_only)
        found.append(deepcopy(self.evidence))
        return "matched"

    def generate(self, prompt):
        if prompt.startswith("Select actions"):
            offered = json.loads(prompt.split("\n", 1)[1])
            self.assertNotIn(OPTIONAL, offered)
            self.assertNotIn("shap_value", prompt)
            choices = self.selection.pop(0)
            return json.dumps(choices)
        if prompt.startswith("Rewrite only"):
            return json.dumps({"body": self.writing.pop(0)})
        verified = self.semantic.pop(0)
        body = BODY if "Also assess the requested revision" in prompt else ORIGINAL
        return json.dumps({"verdict": "supported", "supported_evidence_ids": [KID],
                           "objective_mentions": {OID: body} if verified else {}, "revision_quality": QUALITY})

    def context(self, acquired):
        target = {"objective_id": OID, "kind": "fixed_required", "status": "unmet", "candidate_ids": [KID],
                  "confirmed_test_codes": ["bun"]}
        if acquired:
            self.builder._satisfy_objective(target, self.link, KID, None)
        return {"status": "internal_review_only", "patient_release_enabled": False,
                "confirmed_patient_data": {"facts": {}, "slots": {}}, "global_generation_constraints": {},
                "sections": [
                    {"module_id": OTHER, "evidence_keys": [OTHER_KID], "missing_evidence_ids": [],
                     "evidence_conflicts": [], "patient_slot_keys": []},
                    {"module_id": MID, "evidence_keys": [KID] if acquired else [], "evidence_conflicts": [],
                     "missing_evidence_ids": [] if acquired else [KID], "patient_slot_keys": [],
                     "objective_coverage": [target, {"objective_id": OPTIONAL, "kind": "optional", "status": "unmet",
                                                     "candidate_ids": [], "confirmed_test_codes": []}]}],
                "evidence": dict({OTHER_KID: self.other}, **({KID: self.evidence} if acquired else {}))}

    def prepare_generation(self, context, report):
        for state in context["sections"][1]["objective_coverage"]:
            entry = {"module_id": MID, "objective_id": state["objective_id"], "kind": state["kind"],
                     "evidence_status": state["status"], "content_status": "not_generated",
                     "confirmed_test_codes": state["confirmed_test_codes"], "candidate_ids": state["candidate_ids"]}
            if state["status"] == "satisfied":
                entry.update(knowledge_id=KID, rendered_in=MID, evidence_key=KID,
                             content_status="not_verified", confirmed_tests=[TEST])
            report.append(entry)
        prepared = [{"module_id": sec["module_id"], "evidence": [context["evidence"][k] for k in sec["evidence_keys"]],
                     "required_evidence_ids": sec["evidence_keys"], "generation_constraints": {}}
                    for sec in context["sections"] if sec["evidence_keys"]]
        return prepared, self.clinical, ""

    def hybrid_sections(self, prepared, clinical, context, report):
        return {section["module_id"]: [
            {"record": item, "source": item["text"], "medications": [], "tests": [TEST] if item["method"] == "rag" else [],
             "medication_scoped": False, "prescribed_names": []} for item in section["evidence"]]
            for section in prepared}, []

    def baseline(self, context):
        ledger = []
        prepared, _, _ = self.prepare_generation(context, ledger)
        entries, _ = self.hybrid_sections(prepared, self.clinical, context, ledger)
        sections = []
        for sec in prepared:
            mid = sec["module_id"]
            component = ExperimentGenerator._component(entries[mid][0], ORIGINAL)
            sections.append({"module_id": mid, "text": component["text"], "components": [component],
                             "evidence": sec["evidence"], "evidence_ids": sec["required_evidence_ids"],
                             "generation_constraints": {}})
        return {"status": "draft_requires_clinician_review", "patient_release_enabled": False,
                "global_generation_constraints": {"catalog": {}, "context": {}},
                "confirmed_clinical_plan": deepcopy(self.clinical), "objective_validation": ledger, "sections": sections,
                "composition": {"mode": "hybrid", "omitted_evidence": [], "failed_evidence": [], "batches": []}}

    def run_case(self, *, acquired, probability=0.6, enable=True):
        patient = {"subject_id": "SYN-MOCK", "hadm_id": "SYN-MOCK-A"}
        prediction = dict(patient, readmission_probability=probability, shap_status="computed", top_features=[
            {"feature": "bun_last", "direction": "increase", "shap_value_pp": 5, "value": 10}])
        plan = {"education_plan": {"status": "offline_candidates_only", "runtime_use_enabled": False,
            "patient_release_enabled": False, "risk_policy": _risk_policy(prediction),
            "selected": [{"module_id": MID, "rag_allowed_by_module_policy": True,
                          "evidence_objectives": [{"objective_id": OID, "kind": "fixed_required",
                                                   "candidates": [self.link]}]}],
            "goal_plan": {"goals": [{"goal_id": "GOAL_TEST", "module_id": MID, "knowledge_ids": [KID],
                                     "status": "candidate", "path": "confirmed_context"}]}},
            "modules": [{"module_id": mid, "route": "ready", "uncovered_test_codes": []} for mid in (OTHER, MID)]}
        context = self.context(acquired)
        withheld = [] if acquired else [{"module_id": MID, "reason": "required_objectives_need_review",
                                          "missing_evidence_ids": [KID], "uncovered_test_codes": []}]
        prepared = {"builder": self.builder, "plan": plan, "context": context, "ready": context, "withheld": withheld,
                    "permissions": SimpleNamespace(knowledge_v5=True, scope=SYNTHETIC_SCOPE, artifacts={}),
                    "timings": {}, "inventory": [], "retrieval_trace": [], "confirmed_facts": {}, "confirmed_data": {}}
        original = self.baseline(context)
        with (patch("run_demo001_education_experiment.prepare_education_inputs", return_value=prepared),
              patch.object(ExperimentGenerator, "generate", return_value=original) as generate,
              patch.object(ExperimentGenerator, "_prepare_generation", side_effect=self.prepare_generation),
              patch.object(ExperimentGenerator, "_hybrid_sections", side_effect=self.hybrid_sections),
              patch.object(ExperimentGenerator, "_clinical_plan", return_value=self.clinical)):
            result = run_inputs(patient, prediction, patient, enable_agent=enable, llm_factory=lambda: self.model)
        generate.assert_called_once()
        self.assertFalse(self.semantic)
        self.assertFalse(self.selection)
        self.assertFalse(self.writing)
        self.assertEqual(result["confirmed_clinical_plan"], self.clinical)
        self.assertEqual(result["generated_draft"]["sections"][0], original["sections"][0])
        return result

    def test_search_regenerate_and_publish_final_fields(self):
        for probability in (0.1, 0.6):
            with self.subTest(probability=probability):
                self.selection = [action("search", "evidence_insufficient"), action("regenerate", "content_missing")]
                self.writing, self.semantic = [BODY], [True]
                result = self.run_case(acquired=False, probability=probability)
                agent = result["agent_result"]
                self.assertEqual(agent["iterations"], 2)
                self.assertEqual(agent["llm_calls_by_stage"], {"selection": 2, "regeneration": 1, "revalidation": 1})
                self.assertEqual(agent["history"][0]["search_result"]["evidence_ids"], [KID])
                self.assertEqual(agent["attempt_counts"], {OID: 2})
                self.assertEqual(result["generated_draft"], result["validation"]["draft"])
                self.assertEqual(result["objective_validation"][0]["outcome"], "supported_inclusion")
                self.assertEqual(result["objective_validation"][1]["outcome"], "insufficient_evidence")
                self.assertEqual(result["withheld_modules"], [])
                self.assertEqual(result["education_categories"]["EDU_08"]["sections"][0]["text"], BODY)
                response = build_education_response(result, subject_id="SYN-MOCK", hadm_id="SYN-MOCK-A")
                self.assertEqual(response["education_categories"]["EDU_08"]["sections"][0]["text"], BODY)
                self.assertEqual([row["text"] for row in response["priority_education"]], [BODY] if probability == 0.6 else [])
                self.assertFalse(response["patient_release_enabled"])

    def test_targeted_rewrite_of_missing_inclusion_and_unsuitable_wording(self):
        for verified, reason in ((False, "content_missing"), (True, "wording_unsuitable")):
            with self.subTest(reason=reason):
                self.semantic = [verified, True]
                self.selection, self.writing = [action("regenerate", reason)], [BODY]
                result = self.run_case(acquired=True)
                self.assertEqual(result["generated_draft"]["sections"][1]["text"], BODY)
                self.assertEqual(result["agent_result"]["iterations"], 1)
                self.assertEqual(result["agent_result"]["llm_call_count"], 3)
                self.builder._search_rag.assert_not_called()

    def test_stop_and_agent_off_do_not_retry(self):
        self.selection, self.semantic = [action("stop", "no_change_needed")], [True]
        result = self.run_case(acquired=True)
        self.assertEqual(result["agent_result"]["status"], "completed")
        self.assertEqual(result["agent_result"]["llm_call_count"], 1)
        self.assertEqual(result["agent_result"]["attempt_counts"], {})
        self.assertEqual(result["generated_draft"]["sections"][1]["components"][0]["body"], ORIGINAL)
        self.semantic = [False]
        off = self.run_case(acquired=True, enable=False)
        self.assertNotIn("agent_result", off)
        self.assertEqual(off["validation"]["status"], "clinician_confirmation_required")

    def test_acquired_optional_v5_goals_can_be_repaired_without_retrying_omissions(self):
        for mid, kid in (("EDU_03a", "KN_088"), ("EDU_04a", "KN_085")):
            with self.subTest(knowledge_id=kid):
                oid = f"{mid}.{kid}"
                record = dict(self.evidence, knowledge_id=kid)
                review = {"draft": {"sections": [{"module_id": mid, "evidence": [record],
                    "components": [{"knowledge_id": kid, "body": "기존 교육 문장입니다."}]}]},
                    "rule_validation": {"status": "checks_passed"}, "objective_validation": [
                    {"objective_id": oid, "module_id": mid, "rendered_in": mid, "knowledge_id": kid,
                     "evidence_key": kid, "kind": "optional", "outcome": "optional_content_omitted"}]}
                candidates, _, _ = _agent_candidates(review, {"evidence": {kid: record}}, {}, {}, [])
                self.assertEqual(candidates[oid]["allowed_action_reasons"], {
                    "stop": ["clinician_confirmation_needed", "no_change_needed"],
                    "regenerate": ["content_missing", "wording_unsuitable"],
                })
                review["draft"]["sections"] = []
                candidates, _, _ = _agent_candidates(review, {"evidence": {kid: record}}, {}, {}, [])
                self.assertEqual(candidates, {})

    def test_failed_rule_validation_blocks_all_agent_actions(self):
        review = {"rule_validation": {"status": "blocked"}, "objective_validation": []}
        search, attach = Mock(), Mock()
        result, preserved, _ = run_goal_agent(review, {}, [], SimpleNamespace(semantic_llm=self.model), {},
                                             goals=[], search=search, attach=attach)
        self.model.generate.assert_not_called()
        search.assert_not_called()
        attach.assert_not_called()
        self.assertIs(preserved, review)
        self.assertEqual(result["status"], "clinician_review_required")
        self.assertEqual(result["iterations"], 0)

    def test_limit_and_unresolved_escalation(self):
        self.selection = [action("search", "evidence_insufficient"), action("search", "evidence_insufficient")]
        result = self.run_case(acquired=False)
        self.builder._search_rag.assert_called_once()
        self.assertEqual(result["agent_result"]["iterations"], 2)
        self.assertEqual(result["agent_result"]["attempt_counts"], {OID: 1})
        self.assertEqual(result["status"], "clinician_confirmation_required")
        self.assertEqual(result["validation"]["draft"]["sections"], result["generated_draft"]["sections"])
        self.assertEqual(result["agent_result"]["decisions"][0]["reason"], "action_safety_blocked")
        self.assertEqual(result["agent_result"]["decisions"][0]["rejection"], "action_not_allowed")

    def test_safety_blocks_numeric_instructions_and_unverified_revision(self):
        for unsafe, semantic in (("혈액요소질소 검사는 3일 후 받으세요.", [True]), (BODY, [True, False])):
            with self.subTest(unsafe=unsafe):
                self.selection = [action("regenerate", "wording_unsuitable")]
                self.writing, self.semantic = [unsafe], semantic
                result = self.run_case(acquired=True)
                self.assertFalse(result["agent_result"]["revalidation_accepted"])
                self.assertEqual(result["status"], "clinician_confirmation_required")
                self.assertEqual(result["generated_draft"]["sections"][1]["components"][0]["body"], ORIGINAL)

    def test_safe015_and_source_policy_block_search_before_retrieval(self):
        base = {"id": KID, "runtime_use_enabled": False, "patient_release_enabled": False,
                "evidence_refs": [{"source_id": "SRC_TEST", "locator": {"section": "Test"}}]}
        permissions = SourcePermissions.__new__(SourcePermissions)
        permissions.grants = {"SRC_TEST": {"rag_search"}}
        self.builder.permissions = permissions
        for item in (base, dict(base, id="KN_026", patient_generation_allowed_after_review=False)):
            with self.subTest(item=item["id"]):
                self.builder._objective_catalog_row.side_effect = lambda *args: (
                    (None, "knowledge_not_approved") if not self.builder._knowledge_allowed(item, "rag_detail")
                    else ({"title": "test"}, None))
                self.selection = [action("search", "evidence_insufficient")]
                result = self.run_case(acquired=False)
                self.builder._search_rag.assert_not_called()
                self.assertEqual(result["agent_result"]["history"][0]["search_result"]["status"], "skipped")
                self.assertEqual(result["agent_result"]["llm_call_count"], 1)


if __name__ == "__main__":
    unittest.main()
