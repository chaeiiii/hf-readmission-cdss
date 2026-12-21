import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from model_api_c2.config import (
    FEATURES, REQUEST_FEATURES, CATEGORY_VALUES,
    THRESHOLD, MODEL_VERSION, MODEL_DIR
)
from model_api_c2.schemas import PredictionRequest, PredictionResponse, PredictionWithExplanation
from model_api_c2.preprocessing import preprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments"))

import run_s5_history_48h as s5
import analyze_s5_c2_repeat_misses_48h as repeat

val, _ = repeat.load(Path(os.environ.get("HF_VALIDATION_ROOT", ROOT)))

assert len(val) == 926

design = s5.design_function(
    ROOT/"experiments/train_structured_48h.py"
)

expected = design(val, FEATURES)

assert expected.shape == (926, 49)

def make_payload(row, x):
    payload = {
        "subject_id": int(row.subject_id),
        "hadm_id": int(row.hadm_id),
        "admittime": pd.Timestamp(row.admittime).isoformat(),
        "prediction_time": pd.Timestamp(
            row.prediction_time
        ).isoformat()
    }

    for c in REQUEST_FEATURES:
        v = x[c]

        if pd.isna(v):
            v = "Unknown" if c.startswith("rx_") else None
        elif c in CATEGORY_VALUES:
            v = str(v)
        else:
            v = float(v)

        payload[c] = v

    return payload

errors = {}
schema_failures = 0
payloads = []

for i in range(len(val)):
    row = val.iloc[i]
    x = expected.iloc[i]

    payload = make_payload(row, x)

    try:
        request = PredictionRequest.model_validate_json(
            json.dumps(payload, allow_nan=False)
        )

        actual = preprocess(request).iloc[0]

    except Exception as e:
        schema_failures += 1
        if schema_failures <= 3:
            print("Schema failure:", type(e).__name__)
        payloads.append(None)
        continue

    payloads.append(payload)

    for c in FEATURES:
        a, b = actual[c], x[c]

        if c in CATEGORY_VALUES:
            match = str(a) == str(b)
        elif pd.isna(a) and pd.isna(b):
            match = True
        elif pd.isna(a) or pd.isna(b):
            match = False
        else:
            match = np.isclose(
                float(a), float(b),
                rtol=0, atol=1e-8
            )

        if not match:
            errors[c] = errors.get(c, 0) + 1

print("\n[C2 PREPROCESSING VERIFICATION]")
print("Model:", MODEL_VERSION)
print("Admissions:", len(val))
print("Features:", len(FEATURES))
print("Schema failures:", schema_failures)
print("Mismatched features:", len(errors))
print("Mismatch details:", errors)

assert schema_failures == 0
assert not errors

print("C2 PREPROCESSING PASS")

import httpx

FINAL = MODEL_DIR

reference = pd.read_csv(
    FINAL / "validation_raw_predictions.csv",
    float_precision="round_trip"
)

cal_ref = pd.read_csv(
    FINAL / "validation_reference_predictions.csv",
    float_precision="round_trip"
)

print("Raw reference columns:", reference.columns.tolist())
print("Calibrated reference columns:", cal_ref.columns.tolist())


# HTTP integration verification
ref = val[["subject_id", "hadm_id"]].merge(
    cal_ref,
    on=["subject_id", "hadm_id"],
    how="left",
    validate="one_to_one"
)

assert len(ref) == 926
assert ref.fitted_probability.notna().all()

p = ref.fitted_probability.to_numpy()
assert (p >= THRESHOLD).sum() == 237

# Risk distribution + threshold boundary + missingness
rank = np.argsort(p)

below = np.flatnonzero(p < THRESHOLD)
above = np.flatnonzero(p >= THRESHOLD)

cases = {
    "lowest_risk": int(rank[0]),
    "highest_risk": int(rank[-1]),
    "boundary_below": int(below[np.argmax(p[below])]),
    "boundary_above": int(above[np.argmin(p[above])]),
    "high_missingness": int(expected.isna().sum(axis=1).argmax())
}

indices = sorted(set(
    rank[np.linspace(0, len(rank)-1, 10, dtype=int)].tolist()
    + list(cases.values())
))

raw_errors = []
cal_errors = []

def verification_client():
    from model_api_c2.auth import API_KEY
    headers = {"X-API-Key": API_KEY}
    if "--in-process" in sys.argv:
        from fastapi.testclient import TestClient
        from model_api_c2.main import app
        return TestClient(app, headers=headers, client=("127.0.0.1", 50000))
    return httpx.Client(base_url="http://127.0.0.1:8010", headers=headers,
                        timeout=180.0, trust_env=False)


with verification_client() as client:

    health = client.get("/health")
    health.raise_for_status()

    assert health.json()["model_version"] == MODEL_VERSION

    info = client.get("/model-info")
    info.raise_for_status()

    assert info.json()["feature_count"] == 49
    assert info.json()["threshold"] == .33

    print("\n[HTTP PREDICTION VERIFICATION]")

    for i, idx in enumerate(indices, 1):
        response = client.post("/predict", json=payloads[idx])
        response.raise_for_status()
        result = response.json()

        PredictionResponse.model_validate(result)
        raw_error = abs(
            result["raw_probability"] - ref.iloc[idx].raw_probability
        )

        cal_error = abs(
            result["risk_probability"] - p[idx]
        )

        group = (
            "집중관리군" if p[idx] >= THRESHOLD
            else "표준관리군"
        )

        assert result["management_group"] == group
        assert result["model_version"] == MODEL_VERSION
        assert result["threshold"] == THRESHOLD
        assert raw_error <= 1e-5
        assert cal_error <= 1e-5

        raw_errors.append(raw_error)
        cal_errors.append(cal_error)

        print(
            f"Case {i:02d}: "
            f"raw_error={raw_error:.3e}, "
            f"cal_error={cal_error:.3e}, PASS"
        )

    print("\n[SHAP HTTP VERIFICATION]")

    import time

    for name, idx in cases.items():
        start = time.perf_counter()

        response = client.post(
            "/predict-with-explanation",
            json=payloads[idx]
        )
        response.raise_for_status()

        result = response.json()
        PredictionWithExplanation.model_validate(result)
        exp = result["explanation"]

        assert abs(result["risk_probability"] - p[idx]) <= 1e-5
        assert result["management_group"] == (
            "집중관리군" if p[idx] >= THRESHOLD
            else "표준관리군"
        )

        assert exp["method"] == "Permutation SHAP"
        assert exp["probability_type"] == "platt_calibrated"
        assert exp["unit"] == "percentage_point"
        assert exp["additivity_error"] <= 1e-5

        factors = (
            exp["risk_increasing_factors"]
            + exp["risk_decreasing_factors"]
        )

        assert len(exp["risk_increasing_factors"]) <= 5
        assert len(exp["risk_decreasing_factors"]) <= 5
        assert all(f["feature"] in FEATURES for f in factors)

        assert all(f["value"] is not None and not f["feature"].endswith("_missing")
                   for f in factors)
        assert all(f["shap_pp"] > 0 for f in exp["risk_increasing_factors"])
        assert all(f["shap_pp"] < 0 for f in exp["risk_decreasing_factors"])

        reconstructed = exp["base_probability"] + (
            sum(f["shap_pp"] for f in factors)
            + exp["other_contribution_pp"]
        ) / 100

        assert abs(
            reconstructed - result["risk_probability"]
        ) <= 1e-5

        print(
            name,
            f"additivity={exp['additivity_error']:.3e}",
            f"seconds={time.perf_counter()-start:.2f}",
            "PASS",
            flush=True
        )

    print("\n[INVALID REQUEST VERIFICATION]")

    invalid = {
        "removed_history": {"prior_admission_count": 3},
        "removed_comorbidity": {"has_af_prior": 1},
        "invalid_ecg_category": {"ecg_lbbb_status": "invalid"},
        "invalid_medication": {"rx_mra_pre24h_enteral": "invalid"},
        "invalid_age": {"age": -1},
        "invalid_time": {"prediction_time": "1900-01-01T00:00:00"}
    }

    for name, patch in invalid.items():
        payload = {**payloads[cases["highest_risk"]], **patch}
        response = client.post("/predict", json=payload)

        assert response.status_code == 422, name
        print(name, "PASS")

print("\n[FINAL SUMMARY]")
print("Prediction cases:", len(indices))
print("Maximum raw error:", max(raw_errors))
print("Maximum calibrated error:", max(cal_errors))
print("SHAP cases:", len(cases))
print("Invalid request cases:", len(invalid))
print("C2 API ALL CHECKS PASSED")
