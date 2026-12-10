"""Use the v4 module metadata with synthetic patient inputs."""

from copy import deepcopy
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

    def test_intensive_shap_changes_candidates_and_emphasis_without_bypassing_gates(self):
        facts = {"confirmed_heart_failure": True, "confirmed_prior_admission_history": True}
        prediction = {"readmission_probability": S5_RISK_THRESHOLD}
        no_shap = self.planner.plan(facts, prediction=prediction)
        with_shap = self.planner.plan(facts, prediction=prediction,
                                     shap_top_features=["creatinine_first", "prior_admission_count", "potassium_last"])
        self.assertEqual(with_shap["emphasis_order"][0], "EDU_11a")
        for key in no_shap.keys() - {"emphasis_order", "personalization", "goal_plan"}:
            self.assertEqual(no_shap[key], with_shap[key])
        self.assertEqual(with_shap["personalization"]["shap_candidates"][0]["knowledge_ids"], ["KN_030"])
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

    def test_general_uses_clinical_candidates_and_intensive_adds_shap_candidates(self):
        facts = {"confirmed_heart_failure": True, "confirmed_prior_admission_history": True}
        data = {"confirmed_followup_tests": [{"code": "bun"}]}
        patient = {"labs": {"items": [{"lab_code": "bun", "last_value": 30}]}}
        args = dict(patient=patient, shap_top_features=["prior_admission_count_90d"])
        general = self.planner.plan(facts, data, prediction={"readmission_probability": 0.2}, **args)
        intensive = self.planner.plan(facts, data, prediction={"readmission_probability": S5_RISK_THRESHOLD}, **args)
        clinical = general["personalization"]["clinical_candidates"]
        self.assertEqual([(r["module_id"], r["knowledge_ids"]) for r in clinical], [("EDU_08c", ["KN_060"])])
        self.assertEqual(intensive["personalization"]["clinical_candidates"], clinical)
        self.assertEqual(general["personalization"]["shap_candidates"], [])
        self.assertEqual(intensive["personalization"]["shap_candidates"][0]["module_id"], "EDU_11a")
        self.assertEqual(general["emphasis_order"][0], "EDU_08c")
        self.assertEqual(intensive["emphasis_order"][0], "EDU_11a")
        self.assertEqual(general["selected"], intensive["selected"])

    def test_unassigned_risk_never_uses_shap_for_personalization(self):
        facts = {"confirmed_heart_failure": True, "confirmed_prior_admission_history": True}
        for prediction in (None, {}, {"readmission_probability": 0.8, "threshold": 0.1},
                           {"readmission_probability": 0.8, "management_group": "unknown"}):
            with self.subTest(prediction=prediction):
                plan = self.planner.plan(facts, prediction=prediction, shap_top_features=["prior_admission_count"])
                self.assertEqual(plan["personalization"]["shap_candidates"], [])
                self.assertEqual(plan["risk_policy"]["status"], "pending_confirmation")

    def test_patient_observations_and_shap_cannot_create_confirmations(self):
        patient = {"comorbidities": {"has_ckd_prior": 1, "has_dm_prior": 1},
                   "medications": {"flags": {"rx_sglt2i_pre48h_enteral": 1}},
                   "echo": {"echo_lvef": 25}, "prior_admissions": {"count": 3},
                   "labs": {"items": [{"lab_code": "creatinine", "last_value": 4}]}}
        original = deepcopy(patient)
        for probability in (0.2, 0.8):
            for confirmation in (None, False):
                with self.subTest(probability=probability, confirmation=confirmation):
                    facts = {"confirmed_heart_failure": True, "confirmed_ckd": confirmation,
                             "confirmed_prior_admission_history": confirmation}
                    plan = self.planner.plan(facts, patient=patient, prediction={"readmission_probability": probability},
                        shap_top_features=["has_ckd_prior", "has_dm_prior", "echo_lvef", "prior_admission_count_30d",
                                           "rx_sglt2i_pre48h_enteral", "creatinine_last"])
                    self.assertEqual(plan["personalization"]["clinical_candidates"], [])
                    self.assertEqual(plan["personalization"]["shap_candidates"], [])
                    self.assertTrue({"EDU_01c", "EDU_02c", "EDU_08c", "EDU_09a", "EDU_09b", "EDU_11a"}
                                    <= by_module(plan["excluded"]).keys())
                    self.assertTrue(all(row["reason"] for row in plan["personalization"]["withheld"]))
                    self.assertFalse(plan["patient_release_enabled"] or plan["runtime_use_enabled"])
        self.assertEqual(patient, original)

    def test_s5_lab_medication_and_history_aliases_use_existing_knowledge(self):
        facts = {"confirmed_heart_failure": True, "confirmed_prior_admission_history": True}
        data = {"confirmed_followup_tests": [{"code": code} for code in
                ("serum_creatinine", "bun", "serum_sodium", "serum_potassium", "serum_albumin")],
                "confirmed_discharge_medications": [{"name": name, "drug_class": group} for name, group in
                (("enalapril", "acei"), ("losartan", "arb"), ("sacubitril/valsartan", "arni"),
                 ("carvedilol", "beta_blocker"), ("spironolactone", "mra"),
                 ("dapagliflozin", "sglt2i"), ("furosemide", "diuretic"))]}
        aliases = [(f"{lab}_{time}", kid) for lab, kid in
                   (("creatinine", "KN_059"), ("bun", "KN_060"), ("sodium", "KN_062"),
                    ("potassium", "KN_063"), ("albumin", "KN_064")) for time in ("first", "last")]
        aliases += [(f"prior_admission_count_{days}d", "KN_030") for days in (30, 90, 365)]
        aliases += [(f"rx_{group}_pre{hours}h_enteral", kid) for group, kid in
                    (("acei", "KN_007"), ("arb", "KN_007"), ("arni", "KN_008"),
                     ("beta_blocker", "KN_009"), ("mra", "KN_010"),
                     ("sglt2i", "KN_011"), ("loop_diuretic", "KN_012")) for hours in (24, 48)]
        for feature, expected in aliases:
            with self.subTest(feature=feature):
                plan = self.planner.plan(facts, data, shap_top_features=[feature],
                                         prediction={"readmission_probability": 0.8})
                ids = {kid for row in plan["personalization"]["shap_candidates"] for kid in row["knowledge_ids"]}
                self.assertIn(expected, ids)

    def test_missingness_and_unmapped_features_are_withheld_without_new_knowledge(self):
        features = ["bun_first_missing", "bun_last_is_missing", "wbc_last", "bicarbonate_first",
                    "hemoglobin_last", "glucose_first", "has_af_prior", "unknown_feature"]
        plan = self.planner.plan({"confirmed_heart_failure": True},
            {"confirmed_followup_tests": [{"code": "bun"}]}, shap_top_features=features,
            prediction={"readmission_probability": 0.8})
        self.assertEqual(plan["personalization"]["shap_candidates"], [])
        withheld = plan["personalization"]["withheld"]
        self.assertEqual([row["feature"] for row in withheld], features)
        self.assertEqual({row["reason"] for row in withheld}, {"no_existing_education_mapping"})

    def test_feature_mapping_requires_the_matching_confirmed_test_and_diagnosis(self):
        plan = self.planner.plan({"confirmed_heart_failure": True, "confirmed_diabetes": None},
            {"confirmed_followup_tests": [{"code": "bun"}],
             "confirmed_discharge_medications": [{"name": "dapagliflozin", "drug_class": "SGLT2i"}]},
            shap_top_features=["creatinine_last", "has_dm_prior"], prediction={"readmission_probability": 0.8})
        self.assertEqual(plan["personalization"]["shap_candidates"], [])
        self.assertEqual({row["reason"] for row in plan["personalization"]["withheld"]},
                         {"no_applicable_existing_knowledge"})

    def test_patient_lvef_does_not_override_confirmed_hf_type(self):
        facts = {"confirmed_heart_failure": True}
        data = {"confirmed_hf_type": "HFpEF"}
        patient = {"echo": {"echo_lvef": 20}}
        before = deepcopy((facts, data, patient))
        plan = self.planner.plan(facts, data, patient=patient, prediction={"readmission_probability": 0.2})
        row, = plan["personalization"]["clinical_candidates"]
        self.assertIn("KN_057", row["knowledge_ids"])
        self.assertFalse({"KN_055", "KN_056", "KN_058"} & set(row["knowledge_ids"]))
        self.assertEqual((facts, data, patient), before)
        with self.assertRaisesRegex(ValueError, "patient object"):
            self.planner.plan(patient=[])

    def test_missing_nonfinite_or_zero_flags_are_not_clinical_triggers(self):
        for value in (None, float("nan"), float("inf"), "30", True):
            with self.subTest(value=value):
                plan = self.planner.plan({"confirmed_heart_failure": True},
                    {"confirmed_followup_tests": [{"code": "bun"}]},
                    patient={"labs": {"items": [{"lab_code": "bun", "last_value": value}]},
                             "comorbidities": {"has_ckd_prior": 0}, "prior_admissions": {"count": 0}})
                self.assertEqual(plan["personalization"]["clinical_candidates"], [])
                self.assertEqual(plan["personalization"]["withheld"], [])


if __name__ == "__main__":
    unittest.main()
