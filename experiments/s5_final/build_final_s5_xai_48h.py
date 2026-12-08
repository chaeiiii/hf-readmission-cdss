from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
import shap

from tabpfn.model_loading import load_fitted_tabpfn_model

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results/final_s5_48h_fp32"
TEST = ROOT / "results/final_s5_test_48h_01"
OUT = ROOT / "results/final_s5_xai_48h_01"

assert not OUT.exists()

# Reuse verified test input pipeline
source = ROOT / "experiments/s5_final/evaluate_final_s5_test_48h.py"
code = source.read_text()

marker = "# Verify final artifacts"
prefix = code.split(marker)[0]

prefix = prefix.replace(
    'OUT = ROOT / "results/final_s5_test_48h_01"',
    'OUT = ROOT / "results/final_s5_xai_48h_01"'
)

exec(compile(prefix, str(source), "exec"))

# Training background
clinical = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

clinical = clinical.loc[
    clinical.split.eq("train")
].copy()

train = clinical.merge(
    structured[K + extra],
    on=K,
    how="left",
    validate="one_to_one"
).reset_index(drop=True)

assert len(train) == 4540

design = namespace["design"]
xtrain = design(train, features)

assert xtest.shape == (990, 72)
assert xtrain.shape == (4540, 72)

assert not set(train.subject_id).intersection(
    test.subject_id
)

threshold = cfg["individual_selection"]["threshold"]

model = load_fitted_tabpfn_model(
    FINAL / "S5_48H_FP32.tabpfn_fit",
    device="cuda:0"
)

obj = joblib.load(
    FINAL / "platt_calibrator.joblib"
)

calibrator = obj["calibrator"]
eps = obj["epsilon"]
positive = list(model.classes_).index(1)

SEED = 42
MAX_EVALS = 725
ATOL = 1e-5

# Categorical encoding for SHAP masking only
CAT = [
    "gender",
    "rx_loop_diuretic_pre24h_enteral",
    "rx_beta_blocker_pre24h_enteral",
    "rx_acei_pre24h_enteral",
    "rx_arb_pre24h_enteral",
    "rx_mra_pre24h_enteral",
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status"
]

categories = {}

for col in CAT:
    assert xtrain[col].notna().all()
    assert xtest[col].notna().all()

    categories[col] = sorted(
        xtrain[col].astype(str).unique().tolist()
    )

    unseen = (
        set(xtest[col].astype(str))
        - set(categories[col])
    )

    assert not unseen, (col, unseen)

def encode(frame):
    result = np.empty(
        (len(frame), len(features)),
        dtype=np.float64
    )

    for i, col in enumerate(features):

        if col in CAT:
            mapping = {
                value: j
                for j, value in enumerate(categories[col])
            }

            result[:, i] = (
                frame[col].astype(str)
                .map(mapping)
                .to_numpy(dtype=float)
            )

        else:
            result[:, i] = pd.to_numeric(
                frame[col], errors="raise"
            ).to_numpy(dtype=float)

    return result

def decode(values):
    values = np.asarray(
        values, dtype=np.float64
    )

    if values.ndim == 1:
        values = values.reshape(1, -1)

    frame = pd.DataFrame(
        values, columns=features
    )

    for col in CAT:
        codes = frame[col].to_numpy()

        assert np.isfinite(codes).all()
        assert np.equal(codes, np.floor(codes)).all()

        codes = codes.astype(int)

        assert codes.min() >= 0
        assert codes.max() < len(categories[col])

        frame[col] = [
            categories[col][i] for i in codes
        ]

    return frame[features]

def predict_calibrated(frame):
    raw = model.predict_proba(
        frame
    )[:, positive].astype(np.float64)

    raw = np.clip(raw, eps, 1-eps)

    logits = np.log(
        raw / (1-raw)
    ).reshape(-1, 1)

    return calibrator.predict_proba(
        logits
    )[:, 1]

def predict_encoded(values):
    return predict_calibrated(
        decode(values)
    )

# Background: training admissions only
bg = xtrain.sample(
    n=8, random_state=SEED
)

background = encode(bg)

# Verify the SHAP wrapper preserves predictions
check = xtest.iloc[:10]

direct = predict_calibrated(check)
wrapped = predict_encoded(encode(check))

np.testing.assert_allclose(
    direct, wrapped, rtol=0, atol=ATOL
)

print("[SHAP input wrapper] PASS")

# Reference predictions
ref = pd.read_csv(
    TEST / "test_predictions.csv",
    float_precision="round_trip"
)

ref = test[K].merge(
    ref, on=K, how="left",
    validate="one_to_one"
)

p = ref.calibrated_probability.to_numpy()

assert np.isfinite(p).all()

fixed = p >= threshold

# Select cases by score and availability, not outcome
ecg = xtest[
    ["heart_rate", "qrs_duration", "qtc_bazett"]
].notna().any(axis=1).to_numpy()

echo = xtest[
    ["echo_lvef", "echo_lvedd", "echo_la_dimen"]
].notna().any(axis=1).to_numpy()

prior = xtest[
    "prior_admission_count_365d"
].to_numpy()

cases = {}

def add_case(name, mask, ranking):
    ix = np.flatnonzero(mask)

    if not len(ix):
        return

    for i in ix[np.argsort(ranking[ix])]:
        i = int(i)

        if i not in cases.values():
            cases[name] = i
            return

all_mask = np.ones(len(test), dtype=bool)

add_case("highest_risk", all_mask, -p)
add_case("lowest_risk", all_mask, p)

add_case(
    "boundary_above",
    fixed, np.abs(p-threshold)
)

add_case(
    "boundary_below",
    ~fixed, np.abs(p-threshold)
)

add_case(
    "ecg_echo_available",
    ecg & echo, np.abs(p-threshold)
)

add_case(
    "ecg_only",
    ecg & ~echo, np.abs(p-threshold)
)

add_case(
    "echo_only",
    ~ecg & echo, np.abs(p-threshold)
)

add_case(
    "neither_available",
    ~ecg & ~echo, np.abs(p-threshold)
)

add_case(
    "prior365d_zero",
    prior == 0, -p
)

add_case(
    "prior365d_6plus",
    prior >= 6, -p
)

assert len(cases) == 10

print("[XAI case selection] PASS")
print("Cases:", list(cases))

OUT.mkdir(parents=True)

joblib.dump(
    {
        "background": background,
        "features": features,
        "categorical_features": CAT,
        "categories": categories,
        "seed": SEED,
        "max_evals": MAX_EVALS,
        "source_split": "train",
        "background_size": 8
    },
    OUT / "shap_background.joblib"
)

# Build explainer
def make_explainer():
    masker = shap.maskers.Independent(
        background,
        max_samples=8
    )

    return shap.PermutationExplainer(
        predict_encoded,
        masker,
        feature_names=features,
        seed=SEED
    )

background_mean = float(
    predict_encoded(background).mean()
)

summary = []
all_features = []
payloads = []
saved_values = {}

def json_value(v):
    if pd.isna(v):
        return None

    if isinstance(v, np.generic):
        return v.item()

    return v

def explain_one(idx):

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    x = xtest.iloc[[idx]]
    z = encode(x)

    explainer = make_explainer()

    result = explainer(
        z,
        max_evals=MAX_EVALS,
        batch_size=128,
        silent=True
    )

    torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    peak_gpu = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    values = np.asarray(
        result.values
    ).reshape(-1)

    base = float(
        np.asarray(result.base_values)
        .reshape(-1)[0]
    )

    assert len(values) == 72
    assert np.isfinite(values).all()

    prediction = float(
        predict_encoded(z)[0]
    )

    reconstructed = float(
        base + values.sum()
    )

    error = abs(reconstructed - prediction)

    assert error <= ATOL

    assert abs(
        prediction-p[idx]
    ) <= ATOL

    assert abs(
        base-background_mean
    ) <= ATOL

    assert (
        prediction >= threshold
    ) == bool(fixed[idx])

    return {
        "values": values,
        "base": base,
        "prediction": prediction,
        "reconstructed": reconstructed,
        "error": error,
        "seconds": seconds,
        "peak_gpu": peak_gpu
    }

# Explain ten cases
for name, idx in cases.items():

    print(f"\n[Explaining {name}]", flush=True)

    result = explain_one(idx)

    values = result["values"]
    prediction = result["prediction"]
    base = result["base"]

    saved_values[name] = values.copy()

    factors = []

    for j, col in enumerate(features):

        contribution = float(values[j])

        factor = {
            "feature": col,
            "value": json_value(
                xtest.iloc[idx][col]
            ),
            "shap_pp": contribution*100,
            "direction": (
                "increase" if contribution > 0
                else "decrease" if contribution < 0
                else "neutral"
            )
        }

        factors.append(factor)

        all_features.append({
            "case": name,
            **factor
        })

    increases = sorted(
        [
            f for f in factors
            if f["direction"] == "increase"
        ],
        key=lambda f: -f["shap_pp"]
    )[:5]

    decreases = sorted(
        [
            f for f in factors
            if f["direction"] == "decrease"
        ],
        key=lambda f: f["shap_pp"]
    )[:5]

    shown = sum(
        f["shap_pp"]
        for f in increases + decreases
    )

    other = float(
        values.sum()*100 - shown
    )

    payload = {
        "case": name,
        "risk_probability": prediction,
        "management_group": (
            "집중관리군"
            if prediction >= threshold
            else "표준관리군"
        ),
        "threshold": threshold,
        "explanation": {
            "method": "Permutation SHAP",
            "probability_type": "platt_calibrated",
            "base_probability": base,
            "unit": "percentage_point",
            "risk_increasing_factors": increases,
            "risk_decreasing_factors": decreases,
            "other_contribution_pp": other,
            "reconstructed_probability":
                result["reconstructed"],
            "additivity_error": result["error"]
        }
    }

    # Strict JSON serialization: no NaN/Inf
    json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False
    )

    payloads.append(payload)

    row = {
        "case": name,
        "risk_probability": prediction,
        "group": payload["management_group"],
        "base_probability": base,
        "reconstruction_error": result["error"],
        "reference_probability_error":
            abs(prediction-p[idx]),
        "missing_features":
            int(xtest.iloc[idx].isna().sum()),
        "seconds": result["seconds"],
        "peak_gpu_gib": result["peak_gpu"],
        "positive_factors": len(increases),
        "negative_factors": len(decreases)
    }

    summary.append(row)

    print(row, flush=True)

    pd.DataFrame(summary).to_csv(
        OUT / "explanation_verification.csv",
        index=False
    )

    pd.DataFrame(all_features).to_csv(
        OUT / "all_feature_contributions.csv",
        index=False
    )

    (OUT / "explanation_examples.json").write_text(
        json.dumps(
            payloads,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

# Reproducibility: same seed and background
repeat_rows = []

for name in ["highest_risk", "boundary_below"]:

    print(f"\n[Repeat {name}]", flush=True)

    repeated = explain_one(cases[name])

    diff = np.abs(
        repeated["values"]-saved_values[name]
    )

    row = {
        "case": name,
        "shap_mae": float(diff.mean()),
        "shap_max_difference": float(diff.max()),
        "reproducible": bool(
            diff.max() <= ATOL
        )
    }

    repeat_rows.append(row)

    print(row, flush=True)

pd.DataFrame(repeat_rows).to_csv(
    OUT / "reproducibility.csv",
    index=False
)

assert all(
    r["reproducible"]
    for r in repeat_rows
)

# Final verification
summary_df = pd.DataFrame(summary)

assert len(summary_df) == 10
assert len(all_features) == 720
assert summary_df.reconstruction_error.max() <= ATOL

report = {
    "model": "S5_48H_FP32",
    "method": "Permutation SHAP",
    "feature_count": 72,
    "background_split": "train",
    "background_size": 8,
    "max_evals": MAX_EVALS,
    "seed": SEED,
    "probability_type": "platt_calibrated",
    "threshold": threshold,
    "cases_explained": len(summary),
    "repeat_cases": len(repeat_rows),
    "base_probability": background_mean,
    "max_additivity_error": float(
        summary_df.reconstruction_error.max()
    ),
    "mean_seconds": float(
        summary_df.seconds.mean()
    ),
    "median_seconds": float(
        summary_df.seconds.median()
    ),
    "max_seconds": float(
        summary_df.seconds.max()
    ),
    "max_gpu_gib": float(
        summary_df.peak_gpu_gib.max()
    ),
    "max_repeat_shap_difference": max(
        r["shap_max_difference"]
        for r in repeat_rows
    ),
    "json_serialization": "PASS",
    "model_retrained": False,
    "threshold_changed": False
}

(OUT / "xai_verification_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n[XAI Verification Summary]")
print(summary_df.round(6).to_string(index=False))

print("\n[Final XAI report]")
print(json.dumps(report, indent=2))

print("\nSaved:", OUT)
print("[FINAL S5 XAI VERIFICATION] PASS")
