from pathlib import Path
import hashlib
import json
import shutil
import importlib.metadata as md

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

SOURCE = RES / "structured_48h_fp32_01"
OUT = RES / "final_s5_48h_fp32"

MODEL = SOURCE / "models/S5.tabpfn_fit"
PRED = SOURCE / "predictions/S5.csv"

EPS = 1e-6
TOP_K = 186

assert not OUT.exists()
assert MODEL.is_file()

# 1. Existing model configuration
cfg = json.loads(
    (SOURCE / "run_config.json").read_text()
)

features = cfg["feature_sets"]["S5"]
params = cfg["model_config"]

assert len(features) == 72
assert len(set(features)) == 72
assert params["random_state"] == 42

# 2. Validation predictions
df = pd.read_csv(PRED)

assert len(df) == 926
assert df.subject_id.nunique() == 631
assert df.label.sum() == 248

assert not df.duplicated(
    ["subject_id", "hadm_id"]
).any()

p = df.risk_probability.to_numpy(dtype=float)
y = df.label.to_numpy(dtype=int)

assert np.isfinite(p).all()
assert ((p >= 0) & (p <= 1)).all()

def logit(p):
    p = np.clip(p, EPS, 1-EPS)
    return np.log(p / (1-p)).reshape(-1, 1)

# 3. Final Platt calibrator
calibrator = LogisticRegression(
    C=np.inf,
    solver="lbfgs",
    max_iter=2000
)

calibrator.fit(logit(p), y)

intercept = float(calibrator.intercept_[0])
slope = float(calibrator.coef_[0, 0])

assert slope > 0

p_cal = calibrator.predict_proba(
    logit(p)
)[:, 1]

assert np.isfinite(p_cal).all()
assert ((p_cal >= 0) & (p_cal <= 1)).all()

# 4. Ranking preservation
hadm = df.hadm_id.to_numpy()

raw_order = np.lexsort((hadm, -p))
cal_order = np.lexsort((hadm, -p_cal))

raw_selected = np.zeros(len(df), dtype=bool)
cal_selected = np.zeros(len(df), dtype=bool)

raw_selected[raw_order[:TOP_K]] = True
cal_selected[cal_order[:TOP_K]] = True

assert np.array_equal(
    raw_selected, cal_selected
)

assert y[raw_selected].sum() == 86

# 5. Fixed threshold derived from Validation
raw_threshold = float(p[raw_order[TOP_K-1]])

cal_threshold = float(
    calibrator.predict_proba(
        logit(np.array([raw_threshold]))
    )[0, 1]
)

fixed_selected = p_cal >= cal_threshold

tp = int(y[fixed_selected].sum())
fp = int(fixed_selected.sum() - tp)
fn = int(y.sum() - tp)
tn = int((y == 0).sum() - fp)

threshold_metrics = {
    "raw_threshold": raw_threshold,
    "calibrated_threshold": cal_threshold,
    "selected": int(fixed_selected.sum()),
    "selected_fraction": float(fixed_selected.mean()),
    "captured": tp,
    "precision": tp / (tp + fp),
    "recall": tp / (tp + fn),
    "specificity": tn / (tn + fp),
    "matches_top20": bool(
        np.array_equal(fixed_selected, raw_selected)
    )
}

# 6. Save frozen model and calibration objects
OUT.mkdir(parents=True)

model_path = OUT / "S5_48H_FP32.tabpfn_fit"

shutil.copy2(MODEL, model_path)

joblib.dump(
    {
        "calibrator": calibrator,
        "input_type": "logit_probability",
        "epsilon": EPS,
        "intercept": intercept,
        "slope": slope,
        "fit_split": "validation"
    },
    OUT / "platt_calibrator.joblib"
)

# 7. Verify saved artifacts
def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

assert sha256(MODEL) == sha256(model_path)

loaded = joblib.load(
    OUT / "platt_calibrator.joblib"
)

p_reload = loaded["calibrator"].predict_proba(
    logit(p)
)[:, 1]

np.testing.assert_array_equal(
    p_cal, p_reload
)

print("[Model copy integrity] PASS")
print("[Calibrator reload] PASS")
print("[Top-20 ranking preservation] PASS")

# 8. Save feature specification
pd.DataFrame({
    "position": np.arange(1, 73),
    "feature": features
}).to_csv(
    OUT / "feature_order.csv",
    index=False
)

# 9. Save validation reference predictions
reference = df[
    ["subject_id", "hadm_id", "label"]
].copy()

reference["raw_probability"] = p
reference["calibrated_probability"] = p_cal

reference["selected_top20"] = raw_selected
reference["selected_fixed_threshold"] = fixed_selected

reference.to_csv(
    OUT / "validation_reference_predictions.csv",
    index=False
)

# 10. Freeze configuration
config = {
    "model_name": "S5_TabPFN_48h_FP32",
    "cutoff_hours": 48,
    "feature_set": "S5",
    "feature_count": len(features),
    "feature_order": features,
    "model_config": params,
    "train_admissions": 4540,
    "calibration_admissions": 926,
    "calibration_patients": 631,
    "calibration_method": "platt_logit",
    "calibration_intercept": intercept,
    "calibration_slope": slope,
    "calibration_epsilon": EPS,
    "calibration_fit_split": "validation",
    "display_probability": "calibrated_probability",
    "batch_selection": {
        "method": "top_fraction",
        "fraction": 0.20,
        "rounding": "ceil",
        "ranking_probability": "raw_probability",
        "tie_breaker": "hadm_id_ascending"
    },
    "individual_selection": {
        "method": "fixed_threshold",
        "probability": "calibrated_probability",
        "threshold": cal_threshold,
        "operator": ">=",
        "derived_from": "validation_top20_boundary"
    },
    "management_labels": {
        "positive": "집중관리군",
        "negative": "표준관리군"
    },
    "validation_threshold_metrics": threshold_metrics,
    "model_retrained": False,
    "test_evaluated": False,
    "model_sha256": sha256(model_path),
    "calibrator_sha256": sha256(
        OUT / "platt_calibrator.joblib"
    ),
    "versions": {
        name: md.version(name)
        for name in [
            "tabpfn", "torch", "scikit-learn",
            "numpy", "pandas", "joblib"
        ]
    }
}

(OUT / "final_config.json").write_text(
    json.dumps(
        config,
        indent=2,
        ensure_ascii=False,
        default=str
    )
)

# 11. Report
print("\n[Final calibration parameters]")
print("Intercept:", intercept)
print("Slope:", slope)
print("Original mean probability:", p.mean())
print("Calibrated mean probability:", p_cal.mean())
print("Observed readmission rate:", y.mean())

print("\n[Final operating threshold]")

for key, value in threshold_metrics.items():
    print(key, ":", value)

print("\n[Final model package]")
print("Features:", len(features))
print("Model SHA256:", config["model_sha256"])
print("Saved:", OUT)

print("\n[ALL FREEZE CHECKS] PASS")
