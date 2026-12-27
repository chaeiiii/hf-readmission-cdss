"""Exercise S5 input normalization without invoking live models."""

from copy import deepcopy
import unittest

from education_guide_composition import compose_education_guide
from education_planner import S5_RISK_THRESHOLD
from s5_prediction_adapter import adapt_s5_payload


def payload():
    return {"is_synthetic": True, "subject_id": "D003", "hadm_id": "A003", "model_result": {
        "subject_id": "D003", "hadm_id": "A003", "model_version": "S5_48H_FP32",
        "readmission_probability": 0.2, "threshold": S5_RISK_THRESHOLD,
        "management_group": "\uc77c\ubc18\uad00\ub9ac\uad70", "shap_status": "computed",
        "top_features": [{"feature": "prior_admission_count_90d", "direction": "increase",
                          "feature_value": "3", "shap_value_pp": 5.0}],
    }}


class S5PredictionAdapterTests(unittest.TestCase):
    def test_flat_s5_normalizes_labels_and_history_and_excludes_raw_responses(self):
        request = payload()
        request["api_raw_responses"] = {"raw": 1}
        request["model_result"]["api_raw_responses"] = {"raw": 2}
        request["clinical_context"] = {"labs": [{"api_raw_responses": {"raw": 3}}]}
        original = deepcopy(request)
        result = adapt_s5_payload(request)
        prediction = result["model_result"]
        feature, = prediction["top_features"]
        self.assertEqual(prediction["management_group"], "\ud45c\uc900\uad00\ub9ac\uad70")
        self.assertEqual((feature["feature"], feature["original_feature"], feature["value"]),
                         ("prior_admission_count", "prior_admission_count_90d", "3"))
        self.assertEqual(feature["shap_value_pp"], 5.0)
        self.assertNotIn("api_raw_responses", repr(result))
        self.assertEqual(request, original)

    def test_s5_threshold_and_normalized_group_still_have_to_agree(self):
        for key, value, error in (("threshold", 0.3, "threshold mismatch"),
                                  ("readmission_probability", S5_RISK_THRESHOLD, "Management group mismatch"),
                                  ("hadm_id", "OTHER", "Encounter ID mismatch"),
                                  ("subject_id", "OTHER", "Encounter ID mismatch")):
            with self.subTest(key=key):
                request = payload()
                request["model_result"][key] = value
                with self.assertRaisesRegex(ValueError, error):
                    adapt_s5_payload(request)

    def test_matching_aliases_are_accepted_and_conflicting_aliases_are_rejected(self):
        request = payload()
        row = request["model_result"]["top_features"][0]
        row.update(value="3", shap_pp=5)
        self.assertEqual(adapt_s5_payload(request)["model_result"]["top_features"][0]["value"], "3")
        for key, value in (("value", 3), ("shap_pp", 4)):
            with self.subTest(key=key):
                changed = deepcopy(request)
                changed["model_result"]["top_features"][0][key] = value
                with self.assertRaisesRegex(ValueError, "Conflicting SHAP fields"):
                    adapt_s5_payload(changed)

    def test_legacy_s5_explanation_and_mock_inputs(self):
        request = payload()
        model = request["model_result"]
        model["risk_probability"] = model.pop("readmission_probability")
        model["explanation"] = {"method": "Permutation SHAP", "unit": "percentage_point",
                                "probability_type": "platt_calibrated", "base_probability": 0.3,
                                "risk_increasing_factors": [{"feature": "prior_admission_count_30d", "value": None,
                                                             "direction": "increase", "shap_pp": 1}],
                                "risk_decreasing_factors": []}
        prediction = adapt_s5_payload(request)["model_result"]
        self.assertEqual(prediction["readmission_probability"], 0.2)
        feature, = prediction["top_features"]
        self.assertEqual(feature["feature"], "prior_admission_count")
        self.assertIsNone(feature["value"])
        self.assertEqual(feature["shap_value_pp"], 1)

        request = payload()
        request["model_result"].update(model_version="MOCK_UI_TEST_NOT_CLINICAL", top_features=[])
        self.assertEqual(adapt_s5_payload(request)["model_result"]["top_features"], [])

    def test_missing_plan_items_and_confirmed_empty_items_have_distinct_text(self):
        for value, status, text in (
                (None, "unknown", "\ud655\uc778 \ud544\uc694"),
                ([], "confirmed_empty", "\ud655\uc815\ub41c \ud56d\ubaa9 \uc5c6\uc74c")):
            with self.subTest(status=status):
                plan = dict.fromkeys(("discharge_medications", "followup_appointments", "followup_tests"), value)
                guide = compose_education_guide({"confirmed_clinical_plan": plan})
                blocks = [block for category in guide["categories"] for block in category["blocks"]]
                self.assertEqual(len(blocks), 3)
                self.assertTrue(all(block["confirmation_status"] == status for block in blocks))
                self.assertTrue(all(block["lines"][0]["text"] == text for block in blocks))
