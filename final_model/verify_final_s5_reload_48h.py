from pathlib import Path
import ast
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch

from tabpfn.model_loading import (
    load_fitted_tabpfn_model
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
FINAL = ROOT / "results/final_s5_48h_fp32"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

ATOL = 1e-5

cfg = json.loads(
    (FINAL / "final_config.json").read_text()
)

features = cfg["feature_order"]

assert len(features) == 72
assert cfg["batch_selection"]["fraction"] == 0.25

# Load validation data only
clinical = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

clinical = clinical.loc[
    clinical.split.eq("validation")
].copy()

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

extra = [
    c for c in features
    if c not in clinical.columns
]

assert len(extra) == 9

val = clinical.merge(
    structured[K + extra],
    on=K,
    how="left",
    validate="one_to_one"
).reset_index(drop=True)

assert len(val) == 926
assert val.subject_id.nunique() == 631
assert val[TARGET].sum() == 248

# Reuse original structured preprocessing
source = ROOT / "experiments/model_48h/train_structured_48h.py"

tree = ast.parse(source.read_text())

node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "design"
)

namespace = {
    "np": np,
    "pd": pd,
    "categorical": [
        "ecg_af_status",
        "ecg_lbbb_status",
        "ecg_lvh_status",
        "cxr_cardiomegaly",
        "cxr_pleural_effusion",
        "cxr_edema"
    ],
    "numeric": [
        "heart_rate",
        "qrs_duration",
        "qtc_bazett",
        "echo_lvef",
        "echo_lvedd",
        "echo_la_dimen"
    ]
}

exec(
    compile(
        ast.Module(
            body=[node],
            type_ignores=[]
        ),
        str(source),
        "exec"
    ),
    namespace
)

xv = namespace["design"](val, features)

assert xv.shape == (926, 72)
assert xv.columns.tolist() == features

y = val[TARGET].to_numpy(dtype=int)

# Align saved reference predictions
reference = pd.read_csv(
    FINAL / "validation_reference_predictions.csv",
    float_precision="round_trip"
)

reference = val[K + [TARGET]].merge(
    reference,
    on=K,
    how="left",
    validate="one_to_one"
)

assert reference.label.eq(
    reference[TARGET]
).all()

assert reference.selected_top25.sum() == 232

print("[Validation input verification] PASS")

# Verify artifact integrity
def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

model_path = FINAL / "S5_48H_FP32.tabpfn_fit"
cal_path = FINAL / "platt_calibrator.joblib"

assert sha256(model_path) == cfg["model_sha256"]
assert sha256(cal_path) == cfg["calibrator_sha256"]

print("[Artifact integrity] PASS")

# Load frozen model
model = load_fitted_tabpfn_model(
    model_path,
    device="cuda:0"
)

assert model.n_estimators == 4
assert len(model.ensemble_configs_) == 4
assert model.random_state == 42
assert model.inference_precision == torch.float32

print("[Model loading] PASS")

# Predict validation
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

torch.cuda.synchronize()
start = time.perf_counter()

positive = list(model.classes_).index(1)

p_raw = model.predict_proba(
    xv
)[:, positive].astype(np.float64)

torch.cuda.synchronize()

seconds = time.perf_counter() - start

peak_gpu = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

assert np.isfinite(p_raw).all()
assert ((p_raw >= 0) & (p_raw <= 1)).all()

# Apply frozen Platt calibrator
obj = joblib.load(cal_path)

eps = obj["epsilon"]

p = np.clip(p_raw, eps, 1-eps)

logits = np.log(
    p / (1-p)
).reshape(-1, 1)

p_cal = obj["calibrator"].predict_proba(
    logits
)[:, 1]

# Probability reproduction
raw_ref = reference.raw_probability.to_numpy()
cal_ref = reference.calibrated_probability.to_numpy()

raw_diff = np.abs(p_raw - raw_ref)
cal_diff = np.abs(p_cal - cal_ref)

print("\n[Prediction reproduction]")
print("Raw MAE:", raw_diff.mean())
print("Raw maximum difference:", raw_diff.max())
print("Calibrated MAE:", cal_diff.mean())
print("Calibrated maximum difference:", cal_diff.max())

np.testing.assert_allclose(
    p_raw,
    raw_ref,
    rtol=0,
    atol=ATOL
)

np.testing.assert_allclose(
    p_cal,
    cal_ref,
    rtol=0,
    atol=ATOL
)

# Top-25 ranking reproduction
order = np.lexsort((
    val.hadm_id.to_numpy(),
    -p_raw
))

top25 = np.zeros(len(val), dtype=bool)
top25[order[:232]] = True

ref_top25 = reference.selected_top25.to_numpy(
    dtype=bool
)

assert np.array_equal(top25, ref_top25)

assert top25.sum() == 232
assert y[top25].sum() == 100

print("[Top-25 reproduction] PASS")

# Fixed-threshold reproduction
threshold = cfg["individual_selection"]["threshold"]

fixed = p_cal >= threshold

ref_fixed = (
    reference.selected_fixed_threshold.to_numpy(
        dtype=bool
    )
)

mismatch = fixed != ref_fixed

print("\n[Fixed-threshold reproduction]")
print("Threshold:", repr(threshold))
print("Selected:", int(fixed.sum()))
print("Captured:", int(y[fixed].sum()))
print("Overlap:", int((fixed & ref_fixed).sum()))
print("Mismatch:", int(mismatch.sum()))

# Check exact boundary differences separately
if mismatch.any():

    boundary_diff = np.abs(
        cal_ref[mismatch] - threshold
    )

    print(
        "Mismatch reference distances:",
        boundary_diff.tolist()
    )

    print(
        "Mismatch reproduction distances:",
        np.abs(
            p_cal[mismatch] - threshold
        ).tolist()
    )

    assert (boundary_diff <= ATOL).all()

    print(
        "[Fixed threshold] "
        "BOUNDARY DIFFERENCE - REVIEW REQUIRED"
    )

else:
    print("[Fixed threshold] PASS")

# Final validation metrics
def metrics(p):
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(
            average_precision_score(y, p)
        ),
        "Brier": float(brier_score_loss(y, p)),
        "LogLoss": float(log_loss(y, p)),
        "Mean_probability": float(p.mean())
    }

print("\n[Raw probability metrics]")
print(metrics(p_raw))

print("\n[Calibrated probability metrics]")
print(metrics(p_cal))

print("\n[Inference resources]")
print("Seconds:", seconds)
print("Peak GPU GiB:", peak_gpu)

report = {
    "validation_admissions": len(val),
    "validation_patients": int(
        val.subject_id.nunique()
    ),
    "features": len(features),
    "raw_mae": float(raw_diff.mean()),
    "raw_max_difference": float(raw_diff.max()),
    "calibrated_mae": float(cal_diff.mean()),
    "calibrated_max_difference": float(
        cal_diff.max()
    ),
    "probability_tolerance": ATOL,
    "top25_selected": int(top25.sum()),
    "top25_captured": int(y[top25].sum()),
    "top25_exact_match": True,
    "fixed_threshold": threshold,
    "fixed_selected": int(fixed.sum()),
    "fixed_captured": int(y[fixed].sum()),
    "fixed_mismatches": int(mismatch.sum()),
    "fixed_exact_match": not mismatch.any(),
    "raw_metrics": metrics(p_raw),
    "calibrated_metrics": metrics(p_cal),
    "predict_seconds": seconds,
    "peak_gpu_gib": peak_gpu,
    "test_evaluated": False
}

(FINAL / "reload_verification.json").write_text(
    json.dumps(report, indent=2)
)

if mismatch.any():
    print("\n[RELOAD VERIFICATION] REVIEW REQUIRED")
else:
    print("\n[ALL RELOAD CHECKS] PASS")
