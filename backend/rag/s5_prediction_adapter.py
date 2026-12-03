
"""Adapt the S5 prediction API response to B's education input contract."""

from copy import deepcopy
from math import isfinite

if __package__:
    from .education_planner import S5_RISK_THRESHOLD
else:
    from education_planner import S5_RISK_THRESHOLD


FEATURE_ALIASES = {
    "prior_admission_count_365d": "prior_admission_count",
    "prior_admission_count_90d": "prior_admission_count",
    "prior_admission_count_30d": "prior_admission_count",
}


def _normalize_id(value):
    if type(value) is int:
        return str(value)

    if isinstance(value, str) and value.strip():
        return value.strip()

    raise ValueError("Invalid encounter ID")


def _number(value, field):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"Invalid numeric value: {field}")

    return value


def _validate_risk(prediction):
    probability = _number(
        prediction.get("readmission_probability"),
        "readmission_probability",
    )

    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1")

    threshold = _number(
        prediction.get("threshold"), "threshold"
    )

    if threshold != S5_RISK_THRESHOLD:
        raise ValueError("S5 threshold mismatch")

    expected = (
        "집중관리군"
        if probability >= threshold
        else "표준관리군"
    )

    if prediction.get("management_group") != expected:
        raise ValueError("Management group mismatch")


def _convert_explanation(explanation):
    if explanation is None:
        return {
            "top_features": [],
            "shap_status": "not_computed",
            "shap_base_probability": None,
            "shap_reconstruction_error": None,
        }

    if not isinstance(explanation, dict):
        raise ValueError("Expected SHAP explanation object")

    if (
        explanation.get("unit") != "percentage_point"
        or explanation.get("probability_type") != "platt_calibrated"
        or explanation.get("method") != "Permutation SHAP"
    ):
        raise ValueError("Unsupported SHAP explanation format")

    features = []

    for field, direction in (
        ("risk_increasing_factors", "increase"),
        ("risk_decreasing_factors", "decrease"),
    ):
        rows = explanation.get(field)

        if not isinstance(rows, list) or len(rows) > 5:
            raise ValueError(f"Invalid SHAP list: {field}")

        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Invalid SHAP feature")

            name = row.get("feature")

            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing SHAP feature name")

            contribution = _number(row.get("shap_pp"), "shap_pp")

            if row.get("direction") != direction:
                raise ValueError("SHAP direction mismatch")

            if direction == "increase" and contribution <= 0:
                raise ValueError("Invalid positive SHAP contribution")

            if direction == "decrease" and contribution >= 0:
                raise ValueError("Invalid negative SHAP contribution")

            features.append({
                "feature": FEATURE_ALIASES.get(name, name),
                "original_feature": name,
                "value": deepcopy(row.get("value")),
                "shap_value_pp": contribution,
                "direction": direction,
            })

    base = _number(
        explanation.get("base_probability"),
        "base_probability",
    )

    if not 0 <= base <= 1:
        raise ValueError("Invalid SHAP base probability")

    return {
        "top_features": features,
        "shap_status": "computed",
        "shap_base_probability": base,
        "shap_reconstruction_error": None,
    }


def adapt_s5_payload(payload):
    """Normalize a synthetic C payload without changing its input object."""

    if not isinstance(payload, dict):
        raise ValueError("Expected request object")

    if payload.get("is_synthetic") is not True:
        raise ValueError("Only synthetic test payloads are supported")

    result = deepcopy(payload)
    prediction = result.get("model_result")

    if not isinstance(prediction, dict):
        raise ValueError("Expected model_result object")

    for key in ("subject_id", "hadm_id"):
        outer_id = _normalize_id(result.get(key))
        model_id = _normalize_id(prediction.get(key))

        if outer_id != model_id:
            raise ValueError(f"Encounter ID mismatch: {key}")

        result[key] = outer_id
        prediction[key] = model_id

    if "risk_probability" in prediction:
        if prediction.get("model_version") != "S5_48H_FP32":
            raise ValueError("Unsupported S5 model version")

        if "readmission_probability" in prediction:
            raise ValueError("Ambiguous probability fields")

        explanation = prediction.get("explanation")

        prediction["readmission_probability"] = prediction.pop(
            "risk_probability"
        )

        prediction.update(_convert_explanation(explanation))

    elif prediction.get("model_version") != "MOCK_UI_TEST_NOT_CLINICAL":
        raise ValueError("Unsupported prediction format")

    _validate_risk(prediction)

    return result
