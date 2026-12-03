from pathlib import Path
import hashlib
import json
import shutil

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/final_s5_48h_fp32"

CONFIG = FINAL / "final_config.json"
REFERENCE = FINAL / "validation_reference_predictions.csv"
MODEL = FINAL / "S5_48H_FP32.tabpfn_fit"
CALIBRATOR = FINAL / "platt_calibrator.joblib"

BACKUP = FINAL / "final_config_top20_backup.json"
REFERENCE_BACKUP = (
    FINAL / "validation_reference_predictions_top20_backup.csv"
)

assert not BACKUP.exists()
assert not REFERENCE_BACKUP.exists()

cfg = json.loads(CONFIG.read_text())

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()

# Verify existing frozen artifacts
assert sha256(MODEL) == cfg["model_sha256"]
assert sha256(CALIBRATOR) == cfg["calibrator_sha256"]

df = pd.read_csv(
    REFERENCE,
    float_precision="round_trip"
)

assert len(df) == 926
assert df.subject_id.nunique() == 631
assert df.label.sum() == 248
assert len(cfg["feature_order"]) == 72

p_raw = df.raw_probability.to_numpy()
p_cal = df.calibrated_probability.to_numpy()
y = df.label.to_numpy(dtype=int)
hadm = df.hadm_id.to_numpy()

# Verify calibrated probabilities
obj = joblib.load(CALIBRATOR)

eps = obj["epsilon"]

p = np.clip(p_raw, eps, 1-eps)

logits = np.log(
    p / (1-p)
).reshape(-1, 1)

p_reproduced = (
    obj["calibrator"].predict_proba(logits)[:, 1]
)

np.testing.assert_allclose(
    p_cal,
    p_reproduced,
    rtol=0,
    atol=1e-12
)

# Preserve previous threshold result
old_threshold = cfg["individual_selection"]["threshold"]

old_selected = p_cal >= old_threshold

assert old_selected.sum() == 186
assert y[old_selected].sum() == 86

# New top-25 policy
fraction = 0.25
k = int(np.ceil(len(df) * fraction))

assert k == 232

order = np.lexsort((hadm, -p_raw))

top25 = np.zeros(len(df), dtype=bool)
top25[order[:k]] = True

raw_threshold = float(p_raw[order[k-1]])
cal_threshold = float(p_cal[order[k-1]])

selected = p_cal >= cal_threshold

assert selected.sum() == 232
assert np.array_equal(selected, top25)
assert y[selected].sum() == 100

tp = int(y[selected].sum())
fp = int(selected.sum() - tp)
fn = int(y.sum() - tp)
tn = int((y == 0).sum() - fp)

metrics = {
    "raw_threshold": raw_threshold,
    "calibrated_threshold": cal_threshold,
    "selected": int(selected.sum()),
    "selected_fraction": float(selected.mean()),
    "captured": tp,
    "TP": tp,
    "FP": fp,
    "FN": fn,
    "TN": tn,
    "precision": tp / (tp + fp),
    "recall": tp / (tp + fn),
    "specificity": tn / (tn + fp),
    "F1": 2*tp / (2*tp + fp + fn),
    "F2": 5*tp / (5*tp + fp + 4*fn),
    "matches_top25": True
}

# Update final policy configuration
cfg["batch_selection"]["fraction"] = fraction

cfg["individual_selection"].update({
    "threshold": cal_threshold,
    "derived_from": "validation_top25_boundary"
})

cfg["validation_threshold_metrics"] = metrics

cfg["threshold_update"] = {
    "previous_threshold": old_threshold,
    "previous_fraction": 0.20,
    "current_fraction": 0.25,
    "selection_basis": (
        "validation_threshold_optimization"
    ),
    "model_retrained": False,
    "calibrator_retrained": False
}

cfg["hyperparameter_search"] = {
    "completed": True,
    "additional_configurations": 17,
    "decision": "retain_existing_S5",
    "n_estimators": 4
}

# Update validation reference
df["selected_top25"] = top25
df["selected_fixed_threshold"] = selected

# Back up existing configuration
shutil.copy2(CONFIG, BACKUP)
shutil.copy2(REFERENCE, REFERENCE_BACKUP)

# Write updated artifacts
config_tmp = CONFIG.with_suffix(".json.tmp")
reference_tmp = REFERENCE.with_suffix(".csv.tmp")

config_tmp.write_text(
    json.dumps(
        cfg,
        indent=2,
        ensure_ascii=False
    )
)

df.to_csv(reference_tmp, index=False)

# Verify serialized threshold and selection
check = pd.read_csv(
    reference_tmp,
    float_precision="round_trip"
)

check_cfg = json.loads(config_tmp.read_text())

check_selected = (
    check.calibrated_probability.to_numpy()
    >= check_cfg["individual_selection"]["threshold"]
)

assert np.array_equal(check_selected, selected)
assert check_selected.sum() == 232

config_tmp.replace(CONFIG)
reference_tmp.replace(REFERENCE)

# Verify unchanged model and calibrator
assert sha256(MODEL) == cfg["model_sha256"]
assert sha256(CALIBRATOR) == cfg["calibrator_sha256"]

print("[Model integrity] PASS")
print("[Calibrator integrity] PASS")
print("[Top-25 selection] PASS")
print("[Threshold serialization] PASS")

print("\n[Final threshold metrics]")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\n[Updated files]")
print(CONFIG)
print(REFERENCE)

print("\n[Previous policy backups]")
print(BACKUP)
print(REFERENCE_BACKUP)

print("\n[FINAL THRESHOLD UPDATE] PASS")
