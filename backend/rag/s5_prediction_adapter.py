
"""Adapt C2/S5 prediction responses without changing B's public request shape."""

from copy import deepcopy
from math import isfinite

if __package__:
    from .education_planner import S5_RISK_THRESHOLD
    from .prediction_contract import (
        C2_MODEL_VERSION, C2_RISK_THRESHOLD, build_shap_context, validate_additivity,
    )
else:
    from education_planner import S5_RISK_THRESHOLD
    from prediction_contract import (
        C2_MODEL_VERSION, C2_RISK_THRESHOLD, build_shap_context, validate_additivity,
    )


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

    expected_threshold = C2_RISK_THRESHOLD if prediction.get("model_version") == C2_MODEL_VERSION else S5_RISK_THRESHOLD
    if threshold != expected_threshold:
        raise ValueError("Model threshold mismatch")

    expected = (
        "집중관리군"
        if probability >= threshold
        else "표준관리군"
    )

    if prediction.get("management_group") != expected:
        raise ValueError("Management group mismatch")


def _without_raw_responses(value):
    if isinstance(value, dict):
        return {key: _without_raw_responses(item) for key, item in value.items() if key != "api_raw_responses"}
    if isinstance(value, list):
        return [_without_raw_responses(item) for item in value]
    return value


def _feature_field(row, canonical, alias, *, numeric=False):
    values = [row[key] for key in (canonical, alias) if key in row]
    if numeric:
        values = [_number(value, canonical) for value in values]
    if len(values) == 2 and (values[0] != values[1] or
                             (not numeric and type(values[0]) is not type(values[1]))):
        raise ValueError(f"Conflicting SHAP fields: {canonical} and {alias}")
    if numeric and not values:
        raise ValueError(f"Invalid numeric value: {canonical}")
    return values[0] if values else None


def _convert_feature(row, expected_direction=None):
    if not isinstance(row, dict):
        raise ValueError("Invalid SHAP feature")
    name = row.get("feature")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing SHAP feature name")
    original_name = row.get("original_feature", name)
    if not isinstance(original_name, str) or not original_name.strip():
        raise ValueError("Invalid original SHAP feature name")
    direction = row.get("direction")
    if direction not in ("increase", "decrease") or (expected_direction is not None and direction != expected_direction):
        raise ValueError("SHAP direction mismatch")
    contribution = _feature_field(row, "shap_value_pp", "shap_pp", numeric=True)
    if (direction == "increase" and contribution <= 0) or (direction == "decrease" and contribution >= 0):
        raise ValueError("Invalid SHAP contribution for direction")
    return {
        "feature": FEATURE_ALIASES.get(name, name),
        "original_feature": original_name,
        "value": _feature_field(row, "value", "feature_value"),
        "shap_value_pp": contribution,
        "direction": direction,
    }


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

        features.extend(_convert_feature(row, direction) for row in rows)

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
        "shap_reconstruction_error": explanation.get("additivity_error"),
    }


def adapt_prediction_payload(payload):
    """Normalize a synthetic C payload without changing its input object."""

    if not isinstance(payload, dict):
        raise ValueError("Expected request object")

    if payload.get("is_synthetic") is not True:
        raise ValueError("Only synthetic test payloads are supported")

    result = _without_raw_responses(payload)
    prediction = result.get("model_result")

    if not isinstance(prediction, dict):
        raise ValueError("Expected model_result object")

    raw_shap = {"explanation": deepcopy(prediction.get("explanation")),
                "top_features": deepcopy(prediction.get("top_features"))}
    explanation_used = None

    for key in ("subject_id", "hadm_id"):
        outer_id = _normalize_id(result.get(key))
        model_id = _normalize_id(prediction.get(key))

        if outer_id != model_id:
            raise ValueError(f"Encounter ID mismatch: {key}")

        result[key] = outer_id
        prediction[key] = model_id

    version = prediction.get("model_version")
    if "risk_probability" in prediction:
        if version not in ("S5_48H_FP32", C2_MODEL_VERSION):
            raise ValueError("Unsupported prediction model version")
        if "readmission_probability" in prediction:
            raise ValueError("Ambiguous probability fields")
        prediction["readmission_probability"] = prediction.pop("risk_probability")
        explanation_used = prediction.get("explanation")
        prediction.update(_convert_explanation(explanation_used))
    elif version in ("S5_48H_FP32", "MOCK_UI_TEST_NOT_CLINICAL", C2_MODEL_VERSION):
        features = prediction.get("top_features", [])
        if not isinstance(features, list):
            raise ValueError("Invalid SHAP feature list")
        prediction["top_features"] = [_convert_feature(row) for row in features]
    else:
        raise ValueError("Unsupported prediction format")

    if prediction.get("management_group") == "일반관리군":
        prediction["management_group"] = "표준관리군"
    _validate_risk(prediction)
    features = prediction["top_features"]
    if version == C2_MODEL_VERSION and any(
            row["value"] is not None and (type(row["value"]) not in (int, float, str)
                or (type(row["value"]) in (int, float) and not isfinite(row["value"]))) for row in features):
        raise ValueError("Invalid C2 SHAP feature value")
    for direction in ("increase", "decrease"):
        if sum(row["direction"] == direction for row in features) > 5:
            raise ValueError(f"Invalid SHAP list: {direction}")
    additivity = validate_additivity(explanation_used, features, prediction["readmission_probability"],
                                     required=version == C2_MODEL_VERSION)
    source_features = ([*explanation_used["risk_increasing_factors"], *explanation_used["risk_decreasing_factors"]]
                       if explanation_used is not None else raw_shap["top_features"] or [])
    prediction["raw_shap"] = raw_shap
    prediction["shap_context"] = build_shap_context(features, version, additivity, source_features=source_features)
    return result


def adapt_s5_payload(payload):
    """Compatibility entry point used by both existing B API endpoints."""
    return adapt_prediction_payload(payload)
