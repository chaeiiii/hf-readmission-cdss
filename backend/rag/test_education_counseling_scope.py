"""Scoped counseling and performed-test selection, without runtime approval changes."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from education_planner import EducationPlanner, DEFAULT_MODULES
from education_evidence_planner import EducationEvidencePlanner
from education_context_builder import EducationContextBuilder
from prediction_contract import C2_MODEL_VERSION, C2_RISK_THRESHOLD

HF = {"confirmed_heart_failure": True}


def inputs(code="sodium", time="last", value=135, contribution=1):
    patient = {"labs": {"items": [{"lab_code": code, f"{time}_value": value}]}}
    prediction = {"model_version": C2_MODEL_VERSION, "readmission_probability": C2_RISK_THRESHOLD,
        "threshold": C2_RISK_THRESHOLD, "shap_status": "computed", "top_features": [
            {"feature": f"{code}_{time}", "direction": "increase", "shap_value_pp": contribution}]}
    return patient, prediction


class CounselingScopeTests(unittest.TestCase):
    def setUp(self):
        self.planner = EducationEvidencePlanner()

    def ids(self, result):
        return {kid for row in result["education_plan"]["selected"]
                for kid in row["direct_candidate_ids"] + row["rag_candidate_ids"]}

    def test_ckd_selects_general_counseling_without_individual_plan(self):
        facts = dict(HF, confirmed_ckd=True)
        before = deepcopy(facts)
        result = self.planner.plan(facts, {})
        self.assertTrue({"KN_022", "KN_023", "KN_026", "KN_027"} <= self.ids(result))
        self.assertTrue({"KN_022", "KN_023"} <= set(result["required_evidence"]["EDU_09b"]))
        self.assertTrue({"KN_026", "KN_027"} <= set(result["required_evidence"]["EDU_09b"]))
        self.assertIn("EDU_09b", result["queries"])
        self.assertFalse({"KN_074", "KN_075", "KN_076"} & self.ids(result))
        ckd = next(row for row in result["education_plan"]["selected"] if row["module_id"] == "EDU_09b")
        self.assertFalse({"KN_025", "KN_041", "KN_074", "KN_075", "KN_076"} &
                         set(ckd["direct_candidate_ids"] + ckd["rag_candidate_ids"]))
        # Explicitly unconfirmed individual education never suppresses general counseling.
        self.assertTrue({"KN_022", "KN_023", "KN_026", "KN_027"} <= self.ids(
            self.planner.plan(dict(facts, confirmed_ckd_education_need=False), {})))
        self.assertEqual(facts, before)
        for confirmed in (None, False):
            self.assertFalse({"KN_022", "KN_023", "KN_026", "KN_027"} &
                self.ids(self.planner.plan(dict(HF, confirmed_ckd=confirmed), {})))

    def test_unknown_or_absent_barriers_allow_only_conditional_counseling(self):
        for value in (None, False):
            facts = dict(HF, confirmed_execution_barrier_or_support_need=value)
            result = self.planner.plan(facts, {})
            self.assertTrue({"KN_032", "KN_034"} <= self.ids(result))
            self.assertFalse({"KN_033", "KN_054", "KN_077", "KN_078", "KN_079"} & self.ids(result))
            context = self.planner.build_context(result, facts, {})
            self.assertEqual(context["confirmed_patient_data"]["facts"].get("confirmed_execution_barrier_or_support_need"), value)
            self.assertEqual(context["evidence"], {})

    def test_performed_positive_shap_generalizes_without_future_test(self):
        for code, kid in [("creatinine", "KN_059"), ("bun", "KN_060"), ("egfr", "KN_061"),
                          ("sodium", "KN_062"), ("potassium", "KN_063"), ("albumin", "KN_064")]:
            for time in ("first", "last"):
                with self.subTest(code=code, time=time):
                    patient, prediction = inputs(code, time)
                    before = deepcopy((patient, prediction))
                    result = self.planner.plan(HF, {}, patient=patient, prediction=prediction)
                    self.assertIn(kid, self.ids(result))
                    self.assertIn(kid, result["required_evidence"]["EDU_08c"])
                    goal = next(g for g in result["education_plan"]["goal_plan"]["goals"]
                                if g["goal_id"] == f"GOAL_PERFORMED_{kid}")
                    self.assertEqual(goal["status"], "candidate")
                    context = self.planner.build_context(result, HF, {})
                    section = next(s for s in context["sections"] if s["module_id"] == "EDU_08c")
                    objective = next(o for o in section["objective_coverage"] if o["objective_id"] == f"EDU_08c.{kid}")
                    self.assertEqual(objective["status"], "withheld")
                    self.assertEqual(objective["confirmed_test_codes"], [])
                    self.assertNotIn("confirmed_followup_tests", context["confirmed_patient_data"]["slots"])
                    self.assertEqual(context["evidence"], {})
                    self.assertFalse(context["patient_release_enabled"])
                    self.assertEqual((patient, prediction), before)

    def test_missing_values_or_nonpositive_shap_never_activate_observed_path(self):
        variants = []
        for value in (None, "135", True, float("nan"), float("inf")):
            variants.append(inputs(value=value))
        for value in (-1, 0, None, True, float("nan"), float("inf")):
            variants.append(inputs(contribution=value))
        for field, value in [("shap_status", "pending"), ("readmission_probability", 0.1),
                             ("threshold", 0.1), ("top_features", [])]:
            p, r = inputs(); r[field] = value; variants.append((p, r))
        p, r = inputs(); r["top_features"][0]["direction"] = "decrease"; variants.append((p,r))
        p, r = inputs(); r["top_features"][0]["feature"] = "sodium_last_missing"; variants.append((p,r))
        p, r = inputs(); p["labs"]["items"][0] = {"lab_code": "sodium", "first_value": 135}; variants.append((p,r))
        for value in (None, "nan", "inf", float("inf"), True):
            p, r = inputs(); r["top_features"][0]["feature_value"] = value; variants.append((p,r))
        for patient, prediction in variants:
            with self.subTest(patient=patient, prediction=prediction):
                self.assertNotIn("KN_062", self.ids(self.planner.plan(HF, {}, patient=patient, prediction=prediction)))

    def test_context_rechecks_observation_and_never_changes_authorization(self):
        patient, prediction = inputs()
        result = self.planner.plan(HF, {}, patient=patient, prediction=prediction)
        plan = result["education_plan"]
        plan["performed_test_inputs"]["patient"]["labs"]["items"] = []
        context = self.planner.build_context(result, HF, {})
        section = next(s for s in context["sections"] if s["module_id"] == "EDU_08c")
        sodium = next(o for o in section["objective_coverage"] if o["objective_id"] == "EDU_08c.KN_062")
        self.assertEqual(sodium["status"], "not_applicable")
        self.assertEqual(context["evidence"], {})

    def test_only_synthetic_approved_catalog_can_acquire_direct_purpose(self):
        catalog = json.loads(DEFAULT_MODULES.read_text(encoding="utf-8-sig"))
        approved = {"runtime_use_enabled": True, "source_licensing_status": "approved_for_AI_ingestion",
                    "medical_review_status": "approved", "review_status": "approved"}
        # Isolated test material; production permission files are never replaced.
        catalog.update(approved)
        for row in catalog["modules"] + catalog["knowledge_items"] + catalog["source_registry"]:
            row.update(approved)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_catalog.json"
            path.write_text(json.dumps(catalog), encoding="utf-8")
            planner = EducationEvidencePlanner(path)
            patient, prediction = inputs()
            result = planner.plan(HF, {}, patient=patient, prediction=prediction)
            result["education_plan"].update(status="synthetic_approved", runtime_use_enabled=True,
                                            direct_lookup_enabled=True)
            context = planner.build_context(result, HF, {}, builder=EducationContextBuilder(path))
            self.assertIn("KN_062", {row["knowledge_id"] for row in context["evidence"].values()})
            self.assertNotIn("confirmed_followup_tests", context["confirmed_patient_data"]["slots"])
            self.assertFalse(context["patient_release_enabled"])


if __name__ == "__main__":
    unittest.main()
