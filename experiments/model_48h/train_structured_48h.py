import gc
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
G0 = ROOT / "results/g0_48h_candidate_fp32"
OUT = ROOT / "results/structured_48h_fp32_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

assert not OUT.exists(), f"Already exists: {OUT}"
assert torch.cuda.is_available()

# 1. Model configuration
cfg = json.loads((G0 / "run_config.json").read_text())
params = cfg["model_config"].copy()
g0 = cfg["features"]

assert len(g0) == 63

ECG = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
]

CXR = [
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema",
]

ECHO = [
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen",
]

experiments = {
    "S1": g0 + ECG,
    "S2": g0 + CXR,
    "S3": g0 + ECHO,
    "S4": g0 + ECG + CXR,
    "S5": g0 + ECG + ECHO,
    "S6": g0 + CXR + ECHO,
    "S7": g0 + ECG + CXR + ECHO,
}

# 2. Merge clinical and structured features
clinical_path = DATA / "hf_clinical_master_48h.parquet"
structured_path = DATA / "hf_multimodal_structured_48h.parquet"

clinical = pd.read_parquet(clinical_path)
structured = pd.read_parquet(structured_path)

metadata = K + ["split", "prediction_time", "cutoff_hours"]

assert not clinical.duplicated(K).any()
assert not structured.duplicated(K).any()

pd.testing.assert_frame_equal(
    clinical[metadata].sort_values(K).reset_index(drop=True),
    structured[metadata].sort_values(K).reset_index(drop=True),
    check_dtype=False,
)

df = clinical.merge(
    structured[K + ECG + CXR + ECHO],
    on=K,
    how="left",
    validate="one_to_one",
)

train = df[df.split.eq("train")].reset_index(drop=True)
val = df[df.split.eq("validation")].reset_index(drop=True)

assert (len(train), len(val)) == (4540, 926)
assert set(train.subject_id).isdisjoint(val.subject_id)

assert train[TARGET].isin([0, 1]).all()
assert val[TARGET].isin([0, 1]).all()

yt = train[TARGET].astype(int).to_numpy()
yv = val[TARGET].astype(int).to_numpy()

assert (yt.sum(), yv.sum()) == (1192, 248)

# 3. Input preparation
categorical = ECG[3:] + CXR
numeric = ECG[:3] + ECHO

def design(frame, features):
    x = frame[features].copy()

    for col in categorical:
        if col in x:
            assert x[col].notna().all(), col
            x[col] = x[col].astype(str)

    for col in numeric:
        if col in x:
            x[col] = pd.to_numeric(x[col], errors="raise")

    assert x.columns.tolist() == features
    assert not np.isinf(
        x.select_dtypes("number").to_numpy(dtype=float)
    ).any()

    return x

# 4. Evaluation
N_TOP = 186

def evaluate(p):
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    rank = np.lexsort((val.hadm_id.to_numpy(), -p))
    selected = np.zeros(len(p), dtype=bool)
    selected[rank[:N_TOP]] = True

    captured = int(yv[selected].sum())
    selected030 = p >= 0.30

    return {
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Mean_probability": float(p.mean()),
        "Selected@20": N_TOP,
        "Captured@20": captured,
        "Precision@20": captured / N_TOP,
        "Recall@20": captured / yv.sum(),
        "Selected@0.30": int(selected030.sum()),
        "Captured@0.30": int(yv[selected030].sum()),
    }, selected

# 5. Reuse G0 predictions
old = pd.read_csv(G0 / "validation_predictions.csv")

aligned = val[K + [TARGET]].merge(
    old, on=K, how="left", validate="one_to_one"
)

assert aligned["label"].eq(aligned[TARGET]).all()
assert aligned.risk_probability.notna().all()

p0 = aligned.risk_probability.to_numpy()
m0, s0 = evaluate(p0)

assert m0["Captured@20"] == 82

# 6. Output directories
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

config = {
    "cutoff_hours": 48,
    "model_config": params,
    "feature_sets": {"G0": g0, **experiments},
    "train_n": len(train),
    "validation_n": len(val),
    "top_k": N_TOP,
    "clinical_sha256": hashlib.sha256(
        clinical_path.read_bytes()
    ).hexdigest(),
    "structured_sha256": hashlib.sha256(
        structured_path.read_bytes()
    ).hexdigest(),
    "tabpfn_version": tabpfn.__version__,
    "torch_version": torch.__version__,
    "test_evaluated": False,
    "calibration": "none",
    "selection_basis": "acquisition_time",
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

results = []

def save_result(name, features, p, seconds=None):
    metrics, selected = evaluate(p)

    results.append({
        "model": name,
        "n_features": len(features),
        **metrics,
        "seconds": seconds,
    })

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected
    pred["selected_030"] = p >= 0.30

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUT / "validation_metrics.csv",
        index=False
    )

    print(metrics, flush=True)

save_result("G0", g0, p0)

print("[Input validation] PASS", flush=True)

# 7. Train structured models
for i, (name, features) in enumerate(experiments.items(), 1):
    print(
        f"\n[{i}/7] {name} | features={len(features)}",
        flush=True
    )

    start = time.perf_counter()

    xt = design(train, features)
    xv = design(val, features)

    clf = TabPFNClassifier(
        **{**params, "inference_precision": torch.float32}
    )

    clf.fit(xt, yt)

    p = clf.predict_proba(xv)[
        :, list(clf.classes_).index(1)
    ]

    clf.save_fit_state(
        OUT / "models" / f"{name}.tabpfn_fit"
    )

    save_result(
        name, features, p,
        time.perf_counter() - start
    )

    del clf, xt, xv
    gc.collect()
    torch.cuda.empty_cache()

# 8. Final comparison
result = pd.DataFrame(results).sort_values(
    ["Captured@20", "AUPRC", "AUROC"],
    ascending=False
)

print("\n[Final Structured Comparison]")
print(result.round(4).to_string(index=False))
print("\nSaved:", OUT)
print("[ALL MODELS COMPLETED]")
