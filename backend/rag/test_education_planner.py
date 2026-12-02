"""Use the v4 module metadata with synthetic patient inputs."""

import json
import unittest

from education_planner import EducationPlanner, S5_RISK_THRESHOLD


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
        self.assertNotIn("EDU_SHARED_LAB_01", plan["shared_module_ids"])
        self.assertFalse(plan["rag_search_enabled"])

    def test_ckd_shared_lab_requires_current_diagnosis_and_renal_plan(self):
        for ckd, code, applies in ((True, "serum_creatinine", True), (None, "serum_creatinine", False),
                                   (False, "serum_creatinine", False), (True, "serum_potassium", False)):
            with self.subTest(ckd=ckd, code=code):
                plan = self.planner.plan({"confirmed_heart_failure": True, "confirmed_ckd": ckd},
                                         {"confirmed_followup_tests": [{"code": code}]})
                selected = by_module(plan["selected"])
                self.assertIs("EDU_SHARED_LAB_01" in selected, applies)
                self.assertIn("EDU_08c", selected)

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
        policy = plan["risk_policy"]
        self.assertEqual(policy["status"], "pending_confirmation")
        self.assertEqual(policy["reason"], "missing_prediction")
        self.assertIsNone(policy["assigned_group"])
        self.assertIsNone(policy["additional_followup_required"])

    def test_s5_group_has_inclusive_cutoff_and_does_not_change_education(self):
        facts = {"confirmed_heart_failure": True}
        baseline = self.planner.plan(facts)
        for probability, intensive in ((0, False), (S5_RISK_THRESHOLD - 0.0001, False), (S5_RISK_THRESHOLD, True), (1, True)):
            with self.subTest(probability=probability):
                plan = self.planner.plan(facts, prediction={"readmission_probability": probability})
                policy = plan.pop("risk_policy")
                self.assertEqual(policy["status"], "assigned")
                self.assertEqual(policy["assigned_group"], "\uc9d1\uc911\uad00\ub9ac\uad70"
                                 if intensive else "\ud45c\uc900\uad00\ub9ac\uad70")
                self.assertIs(policy["additional_followup_required"], intensive)
                self.assertIs(policy["general"]["active"], not intensive)
                self.assertIs(policy["intensive"]["active"], intensive)
                self.assertEqual(plan, {key: value for key, value in baseline.items() if key != "risk_policy"})

    def test_s5_group_withholds_missing_invalid_and_conflicting_predictions(self):
        cases = [
            (None, "missing_prediction"),
            ([], "invalid_prediction"),
            ({}, "missing_probability"),
            ({"readmission_probability": None}, "missing_probability"),
            *[({"readmission_probability": value}, "invalid_probability")
              for value in (True, "0.3", -0.1, 1.1, float("nan"), float("inf"))],
            ({"readmission_probability": 0.50, "threshold": 0.30004737}, "threshold_mismatch"),
            ({"readmission_probability": 0.20, "management_group": "\uc9d1\uc911\uad00\ub9ac\uad70"},
             "management_group_mismatch"),
            ({"readmission_probability": 0.35, "management_group": "unknown_external_code"},
             "management_group_mismatch"),
        ]
        for prediction, reason in cases:
            with self.subTest(prediction=prediction):
                policy = self.planner.plan(prediction=prediction)["risk_policy"]
                self.assertEqual(policy["status"], "pending_confirmation")
                self.assertEqual(policy["reason"], reason)
                self.assertIsNone(policy["assigned_group"])
                self.assertIsNone(policy["additional_followup_required"])
                self.assertFalse(policy["general"]["active"] or policy["intensive"]["active"])

    def test_confirmation_requires_actual_booleans(self):
        with self.assertRaises(ValueError):
            self.planner.plan({"confirmed_heart_failure": "yes"})


if __name__ == "__main__":
    unittest.main()
