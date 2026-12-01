"""Validate the confirmed DEMO-001 input and clinical evidence routing."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_patient_education_chunks import write_chunks
from education_evidence_planner import CASE_DIR, EducationEvidencePlanner, _shap_topics


class EducationEvidencePlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = EducationEvidencePlanner()

    def setUp(self):
        self.result, self.facts, self.data = self.planner.plan_fixture()

    def test_demo_modules_evidence_and_queries(self):
        routes = {row["module_id"]: row for row in self.result["modules"]}
        self.assertEqual(len(routes), 16)
        self.assertEqual(len(self.result["education_plan"]["excluded"]), 11)
        self.assertEqual(routes["EDU_02b"]["route"], "confirmed_data_only")
        self.assertEqual(routes["EDU_08a"]["route"], "confirmed_data_only")
        self.assertEqual(routes["EDU_01c"]["required_evidence_ids"], ["KN_056"])
        self.assertEqual(routes["EDU_01c"]["route"], "direct_sufficient_if_approved")
        self.assertEqual(routes["EDU_08c"]["required_evidence_ids"],
                         ["KN_059", "KN_060", "KN_062", "KN_063", "KN_065"])
        self.assertEqual(routes["EDU_08c"]["route"], "rag_needed_if_approved")
        self.assertEqual(routes["EDU_04a"]["route"], "direct_sufficient_if_approved")
        self.assertEqual(routes["EDU_04a"]["required_evidence_ids"], ["KN_083"])
        self.assertEqual(routes["EDU_09a"]["route"], "review_required")
        self.assertEqual(routes["EDU_09a"]["shared_module_ids"], ["EDU_SHARED_LAB_01"])
        self.assertEqual(list(self.result["queries"]), ["EDU_08c"])
        query = self.result["queries"]["EDU_08c"]
        for term in ("크레아티닌", "BUN", "나트륨", "칼륨"):
            self.assertIn(term, query)
        for token in ("DEMO-001", "ADM-001", "2026-12-04", "SHAP"):
            self.assertNotIn(token, query)

    def test_shap_changes_order_only(self):
        baseline = self.planner.plan(self.facts, self.data)
        self.assertEqual(self.result["education_plan"]["emphasis_order"][:2], ["EDU_SHARED_LAB_01", "EDU_09a"])
        for key in ("selected", "excluded"):
            self.assertEqual(self.result["education_plan"][key], baseline["education_plan"][key])
        for key in ("queries", "required_evidence", "modules"):
            self.assertEqual(self.result[key], baseline[key])
        self.assertEqual(_shap_topics({"shap_status": "unavailable", "top_features": [{"feature": "bun_first"}]}), [])

    def test_extended_medication_plan_splits_applicable_curriculum_evidence(self):
        result, facts, data = self.planner.plan_fixture(extended=True)
        mid = "EDU_02c"
        groups = result["queries"][mid]
        required = result["required_evidence"][mid]
        self.assertEqual(len(groups), 9)
        self.assertEqual(len({row["query"] for row in groups}), len(groups))
        self.assertEqual({kid for row in groups for kid in row["required_evidence_ids"]}, set(required))
        self.assertTrue(all(1 <= len(group["required_evidence_ids"]) <= 2 for group in groups))
        self.assertTrue(all(not token in row["query"] for row in groups for token in ("KN_", "DEMO-001", "디곡신", "엠파글리플로진")))
        self.assertEqual({row["topic"] for row in groups}, {
            "medication_overview", "arni_purpose", "beta_blocker_purpose", "mra_purpose",
            "diuretic_purpose", "raas_potassium_monitoring", "postural_dizziness",
            "diuretic_dehydration", "slow_pulse",
        })
        context = self.planner.build_context(result, facts, data)
        section = next(row for row in context["sections"] if row["module_id"] == mid)
        self.assertEqual(section["rag_status"], "approval_or_runtime_blocked")
        self.assertEqual(set(section["missing_evidence_ids"]), set(required))
        self.assertTrue(all(topic["missing_evidence_ids"] == topic["required_evidence_ids"]
                            for topic in section["topic_searches"]))
        self.assertFalse(context["patient_release_enabled"])

    def test_null_and_false_remain_distinct(self):
        self.assertIsNone(self.facts["confirmed_prior_admission_history"])
        self.assertIsNone(self.data["confirmed_fluid_instructions"])
        known_false = self.planner.plan(dict(self.facts, confirmed_prior_admission_history=False), self.data)
        def reason(result):
            return next(row["reason"] for row in result["education_plan"]["excluded"] if row["module_id"] == "EDU_11a")
        self.assertEqual(reason(self.result), "confirmation_required")
        self.assertEqual(reason(known_false), "applicability_not_met")

    def test_individual_lab_purpose_is_direct_and_unknown_test_is_reported(self):
        data = deepcopy(self.data)
        data["confirmed_followup_tests"] = [{"code": "bun"}]
        result = self.planner.plan(self.facts, data)
        self.assertEqual(result["required_evidence"]["EDU_08c"], ["KN_060"])
        self.assertNotIn("EDU_08c", result["queries"])
        data["confirmed_followup_tests"].append({"code": "ecg"})
        result = self.planner.plan(self.facts, data)
        row = next(row for row in result["modules"] if row["module_id"] == "EDU_08c")
        self.assertEqual(row["route"], "review_required")
        self.assertEqual(row["uncovered_test_codes"], ["ecg"])

    def test_confirmed_egfr_enables_result_trend_query_without_uacr(self):
        data = deepcopy(self.data)
        data["confirmed_followup_tests"].append({"code": "egfr"})
        result = self.planner.plan(self.facts, data)
        self.assertEqual(result["required_evidence"]["EDU_09a"], ["KN_025"])
        self.assertIn("eGFR", result["queries"]["EDU_09a"])
        self.assertNotIn("소변", result["queries"]["EDU_09a"])

    def test_context_preserves_confirmed_slots_and_blocks_unapproved_evidence(self):
        result = self.planner.build_context(self.result, self.facts, self.data)
        self.assertFalse(result["patient_release_enabled"])
        self.assertFalse(self.result["education_plan"]["rag_search_enabled"])
        self.assertEqual(result["evidence"], {})
        self.assertEqual(result["confirmed_patient_data"]["slots"]["confirmed_followup_tests"],
                         self.data["confirmed_followup_tests"])
        self.assertNotIn("confirmed_fluid_instructions", result["confirmed_patient_data"]["slots"])
        row = next(row for row in result["sections"] if row["module_id"] == "EDU_08c")
        self.assertEqual(row["rag_status"], "approval_or_runtime_blocked")
        symptoms = next(row for row in result["sections"] if row["module_id"] == "EDU_04a")
        self.assertEqual(symptoms["missing_evidence_ids"], ["KN_083"])
        self.assertEqual(symptoms["evidence_keys"], [])

    def test_symptom_direct_lookup_reuses_draft_and_leaves_existing_chunks_identical(self):
        knowledge = self.planner.planner.knowledge
        module = next(row for row in self.planner.planner.modules if row["id"] == "EDU_04a")
        direct = knowledge["KN_083"]
        self.assertEqual(direct["candidate_patient_education_text"], module["draft_education_text"])
        self.assertEqual(direct["evidence_refs"][0]["source_id"], "SRC_HFSA_SELF_CARE")
        self.assertEqual(direct["medical_review_status"], "not_reviewed")
        self.assertFalse(direct["patient_release_enabled"])
        self.assertEqual(knowledge["KN_018"]["intended_use_after_approval"], "rag_detail")
        self.assertNotIn("EDU_04a", self.result["queries"])
        published = self.planner.modules_path.with_name("patient_education_chunks_v3.json")
        existing = json.loads(published.read_text(encoding="utf-8"))
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "chunks.json"
            exported = write_chunks(self.planner.modules_path, output, version="v3")
        self.assertEqual(exported["chunks"], existing["chunks"])
        self.assertEqual(exported["counts"]["direct_lookup_excluded"], 40)
        self.assertIn({"knowledge_id": "KN_083", "reason": "direct_lookup"}, exported["excluded_items"])

    def test_fixture_rejects_mismatched_encounters(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in CASE_DIR.glob("DEMO-001*.json"):
                content = json.loads(path.read_text(encoding="utf-8-sig"))
                if path.name.endswith("prediction_response.json"):
                    content["hadm_id"] = "DIFFERENT"
                (root / path.name).write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                self.planner.plan_fixture(root)


if __name__ == "__main__":
    unittest.main()
