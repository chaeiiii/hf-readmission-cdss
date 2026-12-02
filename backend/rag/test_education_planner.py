"""Use the v4 module metadata with synthetic patient inputs."""

import json
import unittest

from education_planner import EducationPlanner


def by_module(rows):
    return {row["module_id"]: row for row in rows}


class EducationPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = EducationPlanner()

    def test_all_27_modules_have_a_selection_or_exclusion_reason(self):
        plan = self.planner.plan({"confirmed_heart_failure": True, "confirmed_ckd": False})
        included, excluded = by_module(plan["selected"]), by_module(plan["excluded"])
        self.assertEqual(len(included | excluded), 27)
        self.assertFalse(included.keys() & excluded.keys())
        self.assertEqual(included["EDU_01a"]["reason"], "baseline_applicable")
        self.assertEqual(excluded["EDU_09b"]["reason"], "applicability_not_met")
        self.assertEqual(excluded["EDU_02b"]["reason"], "confirmation_required")
        self.assertIn("confirmed_discharge_medications", excluded["EDU_02b"]["missing_slots"])
        self.assertIn("confirmed_fluid_instructions", included["EDU_06a"]["missing_slots"])

    def test_confirmed_medications_and_tests_select_only_matching_candidates(self):
        plan = self.planner.plan(
            {"confirmed_heart_failure": True, "confirmed_monitoring_plan": True},
            {"confirmed_hf_type": "HFimpEF",
             "confirmed_discharge_medications": [
                 {"name": "empagliflozin", "formulation": "tablet", "drug_class": "SGLT2i"}],
             "confirmed_followup_tests": [{"code": "serum_creatinine"}, {"code": "serum_potassium"}]})
        included = by_module(plan["selected"])
        self.assertEqual(included["EDU_01c"]["direct_candidate_ids"], ["KN_058"])
        self.assertIn("KN_069", included["EDU_02c"]["rag_candidate_ids"])
        self.assertIn("KN_070", included["EDU_02c"]["rag_candidate_ids"])
        self.assertNotIn("KN_050", included["EDU_02c"]["rag_candidate_ids"])
        self.assertEqual(included["EDU_08c"]["direct_candidate_ids"], ["KN_059", "KN_063"])
        self.assertEqual(included["EDU_08c"]["rag_candidate_ids"], ["KN_065"])
        self.assertIn("EDU_SHARED_LAB_01", plan["shared_module_ids"])
        self.assertFalse(plan["rag_search_enabled"])

    def test_raw_or_missing_information_cannot_create_a_type_or_prescription(self):
        plan = self.planner.plan(
            {"confirmed_heart_failure": True, "confirmed_discharge_medications": True},
            {"lvef": 30, "inpatient_medications": [{"name": "furosemide"}], "lab_results": {"bun": 50},
             "confirmed_discharge_medications": [{"drug_class": "diuretic"}]})
        excluded = by_module(plan["excluded"])
        self.assertTrue({"EDU_01c", "EDU_02b", "EDU_02c", "EDU_08c"} <= excluded.keys())
        self.assertEqual(excluded["EDU_02b"]["available_slots"], [])
        self.assertFalse(self.planner.plan({"confirmed_heart_failure": False})["selected"])

    def test_confirmed_empty_prescriptions_are_distinct_from_missing(self):
        plan = self.planner.plan({"confirmed_heart_failure": True}, {"confirmed_discharge_medications": []})
        self.assertIn("EDU_02b", by_module(plan["selected"]))
        self.assertIn("EDU_02c", by_module(plan["excluded"]))

    def test_shared_candidates_deduplicate_and_review_only_is_excluded(self):
        plan = self.planner.plan({
            "confirmed_heart_failure": True, "confirmed_ckd": True, "confirmed_ckd_education_need": True,
            "clinician_confirmed_fluid_tracking_need": True, "confirmed_food_preparation_barrier": True,
            "confirmed_diet_plan": True,
        })
        included = by_module(plan["selected"])
        all_ids = [kid for row in plan["selected"] for key in ("direct_candidate_ids", "rag_candidate_ids")
                   for kid in row[key]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertIn("KN_004", included["EDU_08b"]["direct_candidate_ids"])
        self.assertIn("KN_079", included["EDU_11b"]["rag_candidate_ids"])
        self.assertIn("KN_071", included["EDU_06b"]["direct_candidate_ids"])
        self.assertNotIn("KN_042", all_ids)
        self.assertIn({"id": "KN_042", "reason": "review_only"}, included["EDU_06b"]["excluded_candidates"])

    def test_shap_only_changes_emphasis_order(self):
        facts = {"confirmed_heart_failure": True, "confirmed_prior_admission_history": True}
        no_shap = self.planner.plan(facts)
        with_shap = self.planner.plan(facts, shap_top_features=["creatinine_first", "prior_admission_count", "potassium_last"])
        self.assertEqual(with_shap["emphasis_order"][0], "EDU_11a")
        for key in no_shap.keys() - {"emphasis_order"}:
            self.assertEqual(no_shap[key], with_shap[key])
        self.assertNotIn("EDU_09a", with_shap["emphasis_order"])
        self.assertNotIn("EDU_10a", with_shap["emphasis_order"])

    def test_shap_admission_count_does_not_select_unconfirmed_education(self):
        facts = {"confirmed_heart_failure": True}
        self.assertEqual(self.planner.plan(facts),
                         self.planner.plan(facts, shap_top_features=["prior_admission_count"]))
        self.assertNotIn("EDU_11a", by_module(self.planner.plan(facts)["selected"]))

    def test_shared_lab_module_owns_the_common_candidate_once(self):
        plan = self.planner.plan({"confirmed_heart_failure": True, "confirmed_ckd": True},
                                 {"confirmed_followup_tests": [{"code": "serum_creatinine"}]})
        included = by_module(plan["selected"])
        self.assertIn("KN_024", included["EDU_SHARED_LAB_01"]["direct_candidate_ids"])
        self.assertIn("KN_059", included["EDU_08c"]["direct_candidate_ids"])
        self.assertNotIn("KN_024", included["EDU_08c"]["direct_candidate_ids"])
        self.assertNotIn("KN_024", included["EDU_09a"]["direct_candidate_ids"])

    def test_confirmed_slots_are_reported_without_exporting_values_or_content(self):
        plan = self.planner.plan({"confirmed_heart_failure": True},
                                 {"confirmed_activity_instructions": "SYNTHETIC_INSTRUCTIONS",
                                  "confirmed_diet_instructions": "SYNTHETIC_DIET",
                                  "confirmed_followup_appointments": [{"location": "SYNTHETIC_APPOINTMENT"}]})
        self.assertIn("EDU_07a", by_module(plan["excluded"]))
        self.assertIn("EDU_05b", by_module(plan["excluded"]))
        summary = by_module(plan["selected"])["EDU_08a"]
        self.assertEqual(summary["available_slots"], ["confirmed_followup_appointments"])
        self.assertEqual(summary["missing_slots"], ["confirmed_followup_tests"])
        for fragment in ("SYNTHETIC_", "draft_education_text", "candidate_knowledge_summary_ko", "embedding_text"):
            self.assertNotIn(fragment, json.dumps(plan, ensure_ascii=False))
        for flag in ("direct_lookup_enabled", "rag_search_enabled", "runtime_use_enabled", "patient_release_enabled"):
            self.assertFalse(plan[flag])
        self.assertEqual(plan["risk_policy"], {"status": "pending_confirmation", "general": {"active": False},
                                               "intensive": {"active": False}, "assigned_group": None})

    def test_confirmation_requires_actual_booleans(self):
        with self.assertRaises(ValueError):
            self.planner.plan({"confirmed_heart_failure": "yes"})


if __name__ == "__main__":
    unittest.main()
