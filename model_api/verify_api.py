from pathlib import Path

import json
import os
import argparse
from urllib.parse import urlsplit
import httpx
import numpy as np
import pandas as pd

from model_api.config import (
    FEATURES,
    REQUEST_FEATURES,
    CATEGORY_VALUES
)
from model_api.schemas import PredictionRequest
from model_api.preprocessing import preprocess

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

K = ["subject_id", "hadm_id"]

parser = argparse.ArgumentParser()
parser.add_argument("--preprocessing-only", action="store_true")
args = parser.parse_args()

clinical = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

clinical = clinical.loc[
    clinical.split.eq("test")
].copy()

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

extra = [
    c for c in FEATURES
    if c not in clinical.columns
]

test = clinical.merge(
    structured[K + extra],
    on=K,
    how="left",
    validate="one_to_one"
).reset_index(drop=True)

assert len(test) == 990

def json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value

def make_payload(row):

    payload = {
        "subject_id": int(row.subject_id),
        "hadm_id": int(row.hadm_id),
        "admittime": pd.Timestamp(
            row.admittime
        ).isoformat(),
        "prediction_time": pd.Timestamp(
            row.prediction_time
        ).isoformat()
    }

    for col in REQUEST_FEATURES:

        value = json_value(row[col])

        if col in CATEGORY_VALUES:
            if col.startswith("rx_") and value is None:
                value = "Unknown"
            else:
                value = str(value)

        elif col.startswith("has_"):
            value = (
                None if value is None
                else int(value)
            )

        elif col in [
            "prior_admission_count",
            "prior_admission_count_365d",
            "prior_admission_count_90d",
            "prior_admission_count_30d",
            "prior_hf_count",
            "prior_hf_count_365d",
            "prior_icu_count"
        ]:
            if value is not None:
                assert float(value).is_integer()
                value = int(value)

        payload[col] = value

    return payload

# Check API preprocessing against original inputs
errors = {}
schema_failures = 0
payloads = []

for _, row in test.iterrows():

    payload = make_payload(row)

    try:
        request = PredictionRequest.model_validate_json(
            json.dumps(payload, allow_nan=False)
        )
        actual = preprocess(request).iloc[0]

    except Exception as e:
        schema_failures += 1
        if schema_failures <= 3:
            print("[Schema failure]", type(e).__name__)
        payloads.append(None)
        continue

    payloads.append(payload)

    for col in FEATURES:

        a = actual[col]
        b = row[col]

        if col in CATEGORY_VALUES:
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
            if col not in errors:
                errors[col] = {
                    "count": 0
                }

            errors[col]["count"] += 1

print("\n[Preprocessing reproduction]")
print("Admissions:", len(test))
print("Features:", len(FEATURES))
print("Schema failures:", schema_failures)
print("Mismatched features:", len(errors))

for col, info in errors.items():
    print(col, info)

assert schema_failures == 0
assert not errors

print("[API preprocessing reproduction] PASS")

if args.preprocessing_only:
    raise SystemExit(0)

# Compare actual HTTP predictions
reference = pd.read_csv(
    ROOT / "results/final_s5_test_48h_01/test_predictions.csv",
    float_precision="round_trip"
)

ref = test[K].merge(
    reference,
    on=K,
    how="left",
    validate="one_to_one"
)

assert ref.calibrated_probability.notna().all()

indices = (
    ref.calibrated_probability
    .sort_values()
    .index.to_numpy()
)

selected = indices[
    np.linspace(0, 989, 10, dtype=int)
]

differences = []
group_mismatches = 0

base_url = os.environ.get(
    "HF_API_BASE_URL", "http://127.0.0.1:8001"
)

parsed = urlsplit(base_url)

if (
    parsed.scheme != "http"
    or parsed.hostname not in ("127.0.0.1", "::1")
    or parsed.username is not None
    or parsed.password is not None
    or parsed.path not in ("", "/")
    or parsed.query
    or parsed.fragment
):
    raise RuntimeError("HTTP verification requires a local API")

with httpx.Client(
    base_url=base_url,
    trust_env=False,
    follow_redirects=False,
    timeout=120.0
) as client:

    health = client.get("/health")
    health.raise_for_status()

    print("\n[Health]")
    print("HTTP health check PASS")

    for i, idx in enumerate(selected, 1):

        response = client.post(
            "/predict",
            json=payloads[idx]
        )

        if response.status_code != 200:
            print("HTTP status:", response.status_code)

        response.raise_for_status()

        result = response.json()

        error = abs(
            result["risk_probability"]
            - ref.iloc[idx].calibrated_probability
        )

        differences.append(error)

        expected = (
            "집중관리군"
            if ref.iloc[idx].selected_fixed_threshold
            else "표준관리군"
        )

        match = result["management_group"] == expected
        group_mismatches += int(not match)

        print(
            f"Case {i:02d}:",
            f"error={error:.3e}",
            f"group_match={match}"
        )

print("\n[HTTP prediction reproduction]")
print("Cases:", len(differences))
print("MAE:", np.mean(differences))
print("Maximum difference:", max(differences))
print("Group mismatches:", group_mismatches)

assert max(differences) <= 1e-5
assert group_mismatches == 0

print("[API INTEGRATION VERIFICATION] PASS")
