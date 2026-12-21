"""Offline goal selection and evidence holds using synthetic patient inputs."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import education_planner
from education_planner import EducationPlanner, S5_RISK_THRESHOLD
from education_goal_planner import EducationGoalPlanner


def goals(result):
    return {row["goal_id"]: row for row in result["goal_plan"]["goals"]}


class EducationGoalPlannerTests(unittest.TestCase):
    def setUp(self):
        self.planner = EducationPlanner()
        self.facts = {"confirmed_heart_failure": True}

    def test_goal_planner_runs_before_module_selection(self):
        events = []
        original_goal = self.planner.goal_planner.plan
        original_objective = education_planner._objective_plan
        def goal(*args, **kwargs):
            events.append("goals")
            return original_goal(*args, **kwargs)
        def objective(*args, **kwargs):
            events.append("module_selection")
            return original_objective(*args, **kwargs)
        with patch.object(self.planner.goal_planner, "plan", side_effect=goal), \
                patch("education_planner._objective_plan", side_effect=objective):
            result = self.planner.plan(self.facts, {"confirmed_followup_tests": [{"code": "bun"}]})
        self.assertEqual(events[0], "goals")
        self.assertIn("module_selection", events)
        self.assertEqual(goals(result)["GOAL_EDU_08c"]["status"], "candidate")

    def test_module_selection_requires_a_goal_and_still_requires_existing_conditions(self):
        empty = {"goals": [], "priority_order": [], "status": "offline_goals_only",
                 "runtime_use_enabled": False, "patient_release_enabled": False}
        with patch.object(self.planner.goal_planner, "plan", return_value=empty):
            plan = self.planner.plan(self.facts)
        self.assertEqual(plan["selected"], [])
        self.assertTrue(any(row["reason"] == "no_selected_education_goal" for row in plan["excluded"]))
        self.assertTrue(any(row["reason"] == "confirmation_required" for row in plan["excluded"]))

    def test_standard_goals_use_clinical_context_and_intensive_goals_add_shap(self):
        patient = {"labs": {"items": [{"lab_code": "sodium", "last_value": 127} ]}}
        facts = dict(self.facts, confirmed_prior_admission_history=True)
        args = dict(patient=patient, shap_top_features=["sodium_last", "prior_admission_count_90d"])
        standard = self.planner.plan(facts, prediction={"readmission_probability": 0.2}, **args)
        intensive = self.planner.plan(facts, prediction={"readmission_probability": S5_RISK_THRESHOLD}, **args)
        self.assertTrue(all("shap" not in row["sources"] for row in goals(standard).values()))
        self.assertEqual(goals(standard)["GOAL_PERFORMED_KN_062"]["sources"], ["clinical"])
        self.assertEqual(goals(intensive)["GOAL_PERFORMED_KN_062"]["sources"], ["clinical", "shap"])
        self.assertEqual(intensive["goal_plan"]["priority_order"][0], "GOAL_PERFORMED_KN_062")

    def test_actual_lab_explanations_link_kn059_to065_and_remain_withheld(self):
        patient = {"labs": {"items": [{"lab_code": code, "last_value": 1} for code in
                   ("creatinine", "bun", "egfr", "sodium", "potassium", "albumin")]}}
        before = deepcopy(patient)
        plan = self.planner.plan(self.facts, patient=patient, prediction={"readmission_probability": 0.2})
        performed = [row for row in goals(plan).values() if row["path"] == "performed_test_explanation"]
        self.assertEqual({kid for row in performed for kid in row["candidate_knowledge_ids"]},
                         {f"KN_{n:03}" for n in range(59, 66)})
        self.assertNotIn("EDU_08c", {row["module_id"] for row in plan["selected"]})
        self.assertTrue(all(row["status"] == "withheld" for row in performed))
        for row in performed:
            self.assertEqual(row["reason"], "evidence_validation_required")
            for link in row["evidence_links"]:
                self.assertTrue(link["evidence_refs"])
                self.assertEqual(link["existing_applicability"], self.planner.knowledge[link["knowledge_id"]]["applicability"])
                self.assertFalse(link["runtime_use_enabled"] or link["patient_release_enabled"])
        self.assertIn("no_panel_or_schedule_inferred", goals(plan)["GOAL_PERFORMED_KN_065"]["scope"])
        self.assertEqual(patient, before)

    def test_missing_shap_only_or_nonfinite_lab_cannot_create_a_performed_test(self):
        for value in (None, float("inf"), float("nan"), "127", True):
            with self.subTest(value=value):
                plan = self.planner.plan(self.facts,
                    patient={"labs": {"items": [{"lab_code": "sodium", "last_value": value}]}},
                    prediction={"readmission_probability": 0.8}, shap_top_features=["sodium_last"])
                self.assertNotIn("GOAL_PERFORMED_KN_062", goals(plan))
                self.assertFalse(plan["patient_release_enabled"])

    def test_creatinine_does_not_infer_egfr_or_cmp_and_missingness_is_unsupported(self):
        plan = self.planner.plan(self.facts, patient={"labs": {"items": [{"lab_code": "creatinine", "last_value": 2}]}},
            prediction={"readmission_probability": 0.8}, shap_top_features=["bun_last_missing", "egfr_last"])
        self.assertIn("GOAL_PERFORMED_KN_059", goals(plan))
        self.assertNotIn("GOAL_PERFORMED_KN_061", goals(plan))
        self.assertNotIn("GOAL_PERFORMED_KN_065", goals(plan))
        self.assertEqual(goals(plan)["GOAL_UNSUPPORTED_bun_last_missing"]["hold_category"], "evidence_gap")

    def test_history_windows_merge_into_one_goal_without_summing_counts(self):
        features = ["prior_admission_count_30d", "prior_admission_count_90d", "prior_admission_count_365d", "prior_admission_count"]
        patient = {"prior_admissions": {"count": 10, "count_365d": 6, "count_90d": 3, "count_30d": 1}}
        facts = dict(self.facts, confirmed_prior_admission_history=True)
        plan = self.planner.plan(facts, patient=patient, shap_top_features=features,
                                 prediction={"readmission_probability": 0.8})
        row = goals(plan)["GOAL_EDU_11a"]
        self.assertEqual([r["feature"] for r in row["features"] if r["source"] == "shap"], features)
        self.assertEqual(row["knowledge_ids"], ["KN_030"])
        self.assertEqual(len([r for r in plan["goal_plan"]["goals"] if r["module_id"] == "EDU_11a"]), 1)
        self.assertNotIn("count", row)
        self.assertNotIn("feature_value", json.dumps(row))

    def test_unsupported_goals_distinguish_evidence_gaps_from_clinician_confirmation(self):
        plan = self.planner.plan(self.facts, prediction={"readmission_probability": 0.8},
            shap_top_features=["hemoglobin_last", "has_ihd_prior", "rx_unknown"])
        by_id = goals(plan)
        self.assertEqual(by_id["GOAL_UNSUPPORTED_hemoglobin"]["hold_category"], "evidence_gap")
        self.assertEqual(by_id["GOAL_UNSUPPORTED_has_ihd_prior"]["hold_category"], "clinician_confirmation_required")
        self.assertEqual(by_id["GOAL_UNSUPPORTED_rx_unknown"]["evidence_links"], [])

    def test_goals_cannot_override_false_diagnosis_medication_or_history_confirmations(self):
        facts = dict(self.facts, confirmed_ckd=False, confirmed_prior_admission_history=False,
                     confirmed_discharge_medications=False)
        patient = {"comorbidities": {"has_ckd_prior": 1}, "prior_admissions": {"count": 3},
                   "medications": {"flags": {"rx_loop_diuretic_pre48h_enteral": 1}}}
        plan = self.planner.plan(facts, patient=patient, prediction={"readmission_probability": 0.8},
                                 shap_top_features=["has_ckd_prior", "prior_admission_count_365d"])
        selected = {row["module_id"] for row in plan["selected"]}
        self.assertFalse(selected & {"EDU_09a", "EDU_09b", "EDU_11a", "EDU_02c"})
        self.assertEqual(goals(plan)["GOAL_EDU_11a"]["hold_category"], "clinician_confirmation_required")
        self.assertEqual(facts["confirmed_ckd"], False)

    def test_invalid_risk_does_not_enable_shap_goals(self):
        for prediction in (None, {}, {"readmission_probability": 0.8, "threshold": 0.1}):
            plan = self.planner.plan(self.facts, prediction=prediction, shap_top_features=["has_ihd_prior"])
            self.assertNotIn("GOAL_UNSUPPORTED_has_ihd_prior", goals(plan))



if __name__ == "__main__":
    unittest.main()
