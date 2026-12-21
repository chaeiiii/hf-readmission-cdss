"""C2 input-boundary tests; no model, GPU, retrieval or live LLM calls."""

from copy import deepcopy
from importlib.util import find_spec
import json
from math import fsum, nextafter
from pathlib import Path
import unittest
from unittest.mock import patch

from education_input_adapter import adapt_education_input
from education_planner import EducationPlanner, S5_RISK_THRESHOLD, _risk_policy
from prediction_contract import C2_FEATURE_DEFINITIONS, C2_MODEL_VERSION, SHAP_ADDITIVITY_TOLERANCE
from s5_prediction_adapter import adapt_prediction_payload, adapt_s5_payload


REFERENCES = Path(__file__).resolve().parents[2] / "model_api_c2" / "examples"


def load_reference(name):
    return json.loads((REFERENCES / name).read_text(encoding="utf-8-sig"))


def payload():
    prediction = load_reference("response_example.json")
    stamp = prediction["prediction_time"]
    encounter = {key: prediction[key] for key in ("subject_id", "hadm_id")}
    return {"is_synthetic": True, **encounter, "model_result": prediction,
        "clinical_context": {"age": 72, "gender": "F", "has_ckd_confirmed": None,
            "comorbidities": {"has_ckd_prior": 1, "has_dm_prior": 1},
            "prior_admissions": {"count": 3, "count_365d": 2},
            "inpatient_medication_snapshot": {"flags": {"beta_blocker": 1}}},
        "discharge_plan": {"education_as_of": stamp, "confirmations": {
            "medications_confirmed_at": stamp, "appointments_confirmed_at": stamp,
            "followup_tests_confirmed_at": stamp},
            "medications": None, "appointments": [], "followup_tests": None}}


def factor(feature, value, contribution=0.1, *, original_feature=None):
    row = {"feature": feature, "value": value, "shap_pp": contribution,
           "direction": "increase" if contribution > 0 else "decrease"}
    if original_feature is not None:
        row["original_feature"] = original_feature
    return row


def set_factors(request, factors):
    """Keep synthetic fixtures additive while testing values and feature semantics."""
    prediction = request["model_result"]
    explanation = prediction["explanation"]
    explanation["risk_increasing_factors"] = [r for r in factors if r["direction"] == "increase"]
    explanation["risk_decreasing_factors"] = [r for r in factors if r["direction"] == "decrease"]
    residual = (prediction["risk_probability"] - explanation["base_probability"]) * 100 - fsum(r["shap_pp"] for r in factors)
    explanation["other_contribution_pp"] = residual
    reconstructed = explanation["base_probability"] + fsum([*(r["shap_pp"] for r in factors), residual]) / 100
    explanation["reconstructed_probability"] = reconstructed
    explanation["additivity_error"] = abs(reconstructed - prediction["risk_probability"])


class C2PredictionAdapterTests(unittest.TestCase):
    def test_definitions_match_all_49_frozen_features_in_order(self):
        info = load_reference("model_info.json")
        self.assertEqual(info["model_version"], C2_MODEL_VERSION)
        self.assertEqual(info["threshold"], 0.33)
        self.assertEqual(list(C2_FEATURE_DEFINITIONS), info["feature_order"])
        self.assertEqual(len(C2_FEATURE_DEFINITIONS), 49)
        for definition in C2_FEATURE_DEFINITIONS.values():
            self.assertNotIn("unit", definition)
            self.assertEqual(definition["definition_status"], "defined_in_c2_contract")
        self.assertNotIn("uncertain", C2_FEATURE_DEFINITIONS["ecg_lbbb_status"]["allowed_values"])

    def test_reference_response_preserves_original_and_uses_calibrated_probability(self):
        request = payload()
        original = deepcopy(request)
        prediction = adapt_prediction_payload(request)["model_result"]
        self.assertEqual(prediction["model_version"], C2_MODEL_VERSION)
        self.assertEqual(prediction["readmission_probability"], original["model_result"]["risk_probability"])
        self.assertEqual(prediction["raw_probability"], original["model_result"]["raw_probability"])
        self.assertEqual(prediction["explanation"], original["model_result"]["explanation"])
        self.assertEqual(prediction["raw_shap"]["explanation"], original["model_result"]["explanation"])
        self.assertEqual(prediction["subject_id"], str(request["subject_id"]))
        self.assertEqual(request, original)

    def test_reference_retains_all_ten_factors_without_mutating_raw_lists(self):
        prediction = adapt_s5_payload(payload())["model_result"]
        context = prediction["shap_context"]
        self.assertEqual(len(prediction["top_features"]), 10)
        self.assertEqual(len(context["features"]), 10)
        self.assertEqual(len(context["education_management_features"]), 10)
        self.assertEqual(context["excluded_features"], [])
        context["education_management_features"][0]["value"] = 999
        self.assertEqual(context["features"][0]["value"], 72.0)
        self.assertEqual(prediction["raw_shap"]["explanation"]["risk_increasing_factors"][0]["value"], 72.0)

    def test_additivity_checks_original_ten_with_residual_before_filtering(self):
        request = payload()
        explanation = request["model_result"]["explanation"]
        # Simulate an imputed feature with an absent input value and a nonzero SHAP contribution.
        missing = next(row for row in explanation["risk_decreasing_factors"] if row["feature"] == "echo_lvedd")
        missing["value"] = None
        original = deepcopy(request)
        prediction = adapt_s5_payload(request)["model_result"]
        context = prediction["shap_context"]
        self.assertEqual(len(context["features"]), 10)
        self.assertEqual(len(context["education_management_features"]), 9)
        self.assertEqual(context["excluded_features"], [{"feature": "echo_lvedd",
            "original_feature": "echo_lvedd", "reason": "null_value"}])
        self.assertEqual(prediction["raw_shap"]["explanation"], original["model_result"]["explanation"])
        self.assertEqual(request, original)
        validation = context["additivity_validation"]
        self.assertEqual(validation["status"], "verified")
        self.assertAlmostEqual(validation["calculated_probability"], 0.18192109636356, places=12)
        self.assertAlmostEqual(validation["calculated_error"], 6.610501565584848e-08, places=12)
        self.assertEqual(prediction["shap_reconstruction_error"], validation["additivity_error"])
        self.assertEqual(validation["basis"], "all_unfiltered_factors_plus_other_contribution_pp")
        filtered_sum = sum(r["shap_value_pp"] for r in prediction["shap_context"]["education_management_features"])
        filtered_probability = validation["base_probability"] + (filtered_sum + validation["other_contribution_pp"]) / 100
        self.assertGreater(abs(filtered_probability - validation["calculated_probability"]), 0.01)

    def test_inconsistent_additivity_and_missing_metadata_are_rejected(self):
        for field, value in (("other_contribution_pp", 1), ("reconstructed_probability", 0.9),
                             ("additivity_error", 0.1), ("additivity_error", float("nan"))):
            with self.subTest(field=field):
                request = payload()
                request["model_result"]["explanation"][field] = value
                with self.assertRaisesRegex(ValueError, "SHAP"):
                    adapt_s5_payload(request)
        for field in ("other_contribution_pp", "reconstructed_probability", "additivity_error"):
            request = payload()
            del request["model_result"]["explanation"][field]
            with self.assertRaisesRegex(ValueError, "Missing C2 SHAP additivity"):
                adapt_s5_payload(request)

    def test_large_but_self_consistent_additivity_error_is_rejected(self):
        request = payload()
        explanation = request["model_result"]["explanation"]
        explanation["other_contribution_pp"] += 0.01
        explanation["reconstructed_probability"] += 0.0001
        explanation["additivity_error"] = abs(explanation["reconstructed_probability"] - request["model_result"]["risk_probability"])
        self.assertGreater(explanation["additivity_error"], SHAP_ADDITIVITY_TOLERANCE)
        with self.assertRaisesRegex(ValueError, "tolerance exceeded"):
            adapt_s5_payload(request)

    def test_inclusive_point_33_boundary_and_unrounded_probability(self):
        for probability, intensive in ((nextafter(0.33, 0), False), (0.33, True), (nextafter(0.33, 1), True)):
            with self.subTest(probability=probability):
                request = payload()
                prediction = request["model_result"]
                prediction.pop("explanation")
                prediction.update(risk_probability=probability, raw_probability=0 if intensive else 1,
                    management_group="집중관리군" if intensive else "표준관리군")
                normalized = adapt_s5_payload(request)["model_result"]
                policy = _risk_policy(normalized)
                self.assertEqual(policy["status"], "assigned")
                self.assertEqual(policy["threshold"], 0.33)
                self.assertIs(policy["intensive"]["active"], intensive)
                self.assertEqual(normalized["shap_status"], "not_computed")

    def test_wrong_model_threshold_group_or_probability_is_rejected(self):
        for changes in ({"threshold": S5_RISK_THRESHOLD}, {"management_group": "집중관리군"},
                        {"risk_probability": True}, {"risk_probability": float("inf")},
                        {"risk_probability": -0.1}, {"risk_probability": 1.1},
                        {"model_version": "C2_UNKNOWN"}, {"readmission_probability": 0.2}):
            with self.subTest(changes=changes):
                request = payload()
                request["model_result"].update(changes)
                with self.assertRaises(ValueError):
                    adapt_s5_payload(request)

    def test_only_four_exclusions_apply_and_zero_numeric_value_is_retained(self):
        request = payload()
        set_factors(request, [factor("bun_first_missing", 0), factor("echo_lvef", None),
            factor("rx_mra_pre24h_enteral", "Unknown"), factor("ecg_af_status", "no_ecg"), factor("age", 0)])
        context = adapt_s5_payload(request)["model_result"]["shap_context"]
        self.assertEqual([row["feature"] for row in context["education_management_features"]], ["age"])
        self.assertEqual({row["reason"] for row in context["excluded_features"]},
                         {"missing_indicator", "null_value", "unknown_value", "no_ecg"})

    def test_preserves_drug_zero_one_and_each_allowed_ecg_state(self):
        for feature, values in (("rx_arb_pre24h_enteral", (0, 1, "0", "1")),
                ("ecg_af_status", ("explicit", "uncertain", "unmentioned")),
                ("ecg_lbbb_status", ("explicit", "unmentioned")),
                ("ecg_lvh_status", ("explicit", "uncertain", "unmentioned"))):
            for value in values:
                with self.subTest(feature=feature, value=value):
                    request = payload()
                    set_factors(request, [factor(feature, value)])
                    row, = adapt_s5_payload(request)["model_result"]["shap_context"]["education_management_features"]
                    self.assertEqual(row["value"], value)
                    self.assertEqual(type(row["value"]), type(value))
                    self.assertEqual(row["clinical_authority"], "prediction_context_only_not_confirmed_facts")

    def test_preserves_first_last_original_names_directions_and_time_scopes(self):
        request = payload()
        set_factors(request, [factor("bun_first", 30, 0.2), factor("bun_last", 20, -0.1)])
        rows = adapt_s5_payload(request)["model_result"]["shap_context"]["education_management_features"]
        self.assertEqual([(r["feature"], r["original_feature"], r["direction"], r["shap_value_pp"]) for r in rows],
                         [("bun_first", "bun_first", "increase", 0.2), ("bun_last", "bun_last", "decrease", -0.1)])
        self.assertNotEqual(rows[0]["meaning"]["time_scope"], rows[1]["meaning"]["time_scope"])

    def test_unmapped_features_gender_and_tiny_contributions_are_preserved(self):
        request = payload()
        set_factors(request, [factor("gender", "F", 1e-14), factor("hemoglobin_last", 8.5, -1e-14),
                             factor("future_feature", "valid_unmapped_value", -0.1)])
        rows = adapt_s5_payload(request)["model_result"]["shap_context"]["education_management_features"]
        self.assertEqual([r["feature"] for r in rows], ["gender", "hemoglobin_last", "future_feature"])
        self.assertEqual(rows[-1]["meaning"]["definition_status"], "not_defined_in_c2_contract")
        self.assertIsNone(rows[-1]["meaning"]["label"])

    def test_original_feature_metadata_does_not_relabel_the_actual_variable(self):
        request = payload()
        set_factors(request, [factor("age", 72, original_feature="external_source_name")])
        row, = adapt_s5_payload(request)["model_result"]["shap_context"]["features"]
        self.assertEqual(row["feature"], "age")
        self.assertEqual(row["original_feature"], "external_source_name")
        self.assertEqual(row["meaning"], C2_FEATURE_DEFINITIONS["age"])

    def test_method_unit_direction_and_per_direction_five_item_limit_remain(self):
        for field, value in (("method", "Other SHAP"), ("unit", "probability"),
                             ("probability_type", "raw")):
            request = payload()
            request["model_result"]["explanation"][field] = value
            with self.assertRaisesRegex(ValueError, "Unsupported SHAP"):
                adapt_s5_payload(request)
        request = payload()
        set_factors(request, [factor(f"variable_{i}", 1) for i in range(6)])
        with self.assertRaisesRegex(ValueError, "Invalid SHAP list"):
            adapt_s5_payload(request)
        request = payload()
        request["model_result"]["explanation"]["risk_increasing_factors"][0]["direction"] = "decrease"
        with self.assertRaisesRegex(ValueError, "SHAP direction mismatch"):
            adapt_s5_payload(request)

    def test_clinical_and_confirmed_information_remain_separate_from_shap(self):
        request = payload()
        before = deepcopy(request)
        patient, prediction, discharge = adapt_education_input(adapt_s5_payload(request))
        self.assertEqual(patient["comorbidities"], before["clinical_context"]["comorbidities"])
        self.assertEqual(patient["prior_admissions"]["count"], 3)
        facts, data = discharge["confirmed_facts"], discharge["confirmed_data"]
        self.assertIsNone(facts["confirmed_ckd"])
        self.assertTrue(facts["confirmed_prior_admission_history"])
        self.assertIsNone(data["confirmed_discharge_medications"])
        self.assertIsNone(data["confirmed_followup_tests"])
        self.assertEqual(data["confirmed_followup_appointments"], [])
        self.assertEqual(prediction["shap_context"]["schema_version"], 1)
        plan = EducationPlanner().plan(facts, data, prediction=prediction)
        self.assertFalse(plan["patient_release_enabled"] or plan["runtime_use_enabled"])
        self.assertFalse({"EDU_02c", "EDU_08c", "EDU_09b"} & {r["module_id"] for r in plan["selected"]})
        self.assertEqual(request, before)

    def test_s5_original_history_window_survives_in_structured_context(self):
        from test_s5_prediction_adapter import payload as s5_payload
        request = s5_payload()
        prediction = adapt_s5_payload(request)["model_result"]
        self.assertEqual(prediction["top_features"][0]["feature"], "prior_admission_count")
        self.assertEqual(prediction["shap_context"]["features"][0]["feature"], "prior_admission_count_90d")
        self.assertEqual(prediction["raw_shap"]["top_features"], request["model_result"]["top_features"])


@unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "FastAPI/httpx required")
class C2ApiCompatibilityTests(unittest.TestCase):
    def setUp(self):
        from test_education_api import EducationApiRevisionTests
        from backend.rag import education_api as api
        self.api = api
        self.fixture = EducationApiRevisionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.generation_request = payload()
        self.fixture.inputs = adapt_education_input(adapt_s5_payload(self.fixture.generation_request))
        self.fixture.encounter = {k: self.fixture.inputs[0][k] for k in ("subject_id", "hadm_id")}
        self.fixture.report.update(self.fixture.encounter)
        self.enterContext(patch.object(api, "adapt_s5_payload", wraps=adapt_s5_payload))
        self.enterContext(patch.object(api, "adapt_education_input", wraps=adapt_education_input))

    def test_real_c2_adapter_is_shared_by_generation_and_ai_revision(self):
        fixture = self.fixture
        state = fixture.initial_state(guide_id="GUIDE")
        response = fixture.client.post(fixture.route, json=fixture.request_body(state,
            edit={"mode": "ai", "instruction": "Simplify the existing body."}), headers=fixture.auth)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "accepted")
        self.assertEqual(fixture.revise.call_args.kwargs["mode"], "ai")
        self.assertEqual(self.api.adapt_s5_payload.call_count, 2)
        prediction = fixture.generate.call_args.args[1]
        self.assertEqual(prediction["threshold"], 0.33)
        self.assertEqual(len(prediction["shap_context"]["education_management_features"]), 10)
        self.assertEqual(fixture.inputs[1]["shap_context"]["additivity_validation"]["status"], "verified")
        fixture.llm.return_value.generate.assert_not_called()
        fixture.llm.return_value.generate_with_metrics.assert_not_called()

    def test_changed_c2_input_still_invalidates_revision_state(self):
        fixture = self.fixture
        state = fixture.initial_state(guide_id="GUIDE")
        changed = deepcopy(fixture.generation_request)
        changed["clinical_context"]["age"] = 73
        response = fixture.client.post(fixture.route, json=fixture.request_body(state, generation_request=changed),
                                       headers=fixture.auth)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["reason"], "revision_generation_input_sha256_mismatch")
        fixture.revise.assert_not_called()
        fixture.llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
