from pathlib import Path
import ast
import gc
import json
import time

import numpy as np
import pandas as pd
import torch

from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RES = ROOT / "results"
STRUCT = RES / "structured_48h_fp32_01"
OUT = RES / "embedding_comparison_48h_fp32_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
TOP_K = 186

assert not OUT.exists()
assert torch.cuda.is_available()

# 1. Existing configuration
config = json.loads(
    (STRUCT / "run_config.json").read_text()
)

S5 = config["feature_sets"]["S5"]
S7 = config["feature_sets"]["S7"]

assert len(S5) == 72
assert len(S7) == 75
assert set(S5).issubset(S7)

ECG = [f"ecg_pca_{i:03d}" for i in range(64)]
CXR = [f"cxr_pca_{i:03d}" for i in range(32)]

feature_sets = {
    "S5": S5,
    "S7": S7,
    "E1": S5 + ECG,
    "E2": S5 + CXR,
    "E3": S5 + ECG + CXR,
    "E4": S7 + CXR,
    "E5": S7 + ECG + CXR
}

expected_dims = {
    "S5": 72, "S7": 75,
    "E1": 136, "E2": 104,
    "E3": 168, "E4": 107, "E5": 171
}

for name, features in feature_sets.items():
    assert len(features) == expected_dims[name]
    assert len(features) == len(set(features))

# 2. Load train and validation
base = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

base = base.loc[
    base.split.isin(["train", "validation"])
].copy()

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

struct_cols = [
    c for c in S7 if c not in base.columns
]

base = base.merge(
    structured[K + struct_cols],
    on=K,
    how="left",
    validate="one_to_one"
)

for filename, cols in [
    ("hf_ecg_waveform_pca64_48h.csv", ECG),
    ("hf_cxr_image_pca32_48h.csv", CXR)
]:
    df = pd.read_csv(
        DATA / filename,
        usecols=K + cols
    )

    base = base.merge(
        df,
        on=K,
        how="left",
        validate="one_to_one"
    )

train = base.loc[
    base.split.eq("train")
].reset_index(drop=True)

val = base.loc[
    base.split.eq("validation")
].reset_index(drop=True)

yt = train[TARGET].to_numpy(dtype=int)
yv = val[TARGET].to_numpy(dtype=int)

assert len(train) == 4540
assert len(val) == 926
assert yt.sum() == 1192
assert yv.sum() == 248

assert not set(train.subject_id).intersection(
    val.subject_id
)

# 3. Reuse structured model design function
source = ROOT / "experiments/model_48h/train_structured_48h.py"

tree = ast.parse(source.read_text())

design_node = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "design"
)

categorical = [
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema"
]

numeric = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen"
] + ECG + CXR

namespace = {
    "pd": pd,
    "np": np,
    "categorical": categorical,
    "numeric": numeric
}

exec(
    compile(
        ast.Module(
            body=[design_node],
            type_ignores=[]
        ),
        str(source),
        "exec"
    ),
    namespace
)

design = namespace["design"]

assert train[ECG].notna().all(axis=1).sum() == 3891
assert val[ECG].notna().all(axis=1).sum() == 770
assert train[CXR].notna().all(axis=1).sum() == 1896
assert val[CXR].notna().all(axis=1).sum() == 385

print("[Input validation] PASS")
print("Train:", len(train))
print("Validation:", len(val))

# 4. Existing TabPFN FP32 settings
params = config["model_config"].copy()

params["device"] = "cuda:0"
params["inference_precision"] = torch.float32

print("[Model configuration]")
print(params)

# Validate constructor before creating outputs
probe = TabPFNClassifier(**params)
del probe

# 5. Output and metrics
OUT.mkdir(parents=True)

for name in ["models", "predictions"]:
    (OUT / name).mkdir()

results = []
predictions = {}

def select(p):
    order = np.lexsort((
        val.hadm_id.to_numpy(), -p
    ))

    mask = np.zeros(len(p), dtype=bool)
    mask[order[:TOP_K]] = True

    return mask

def evaluate(name, p, seconds=None):
    assert len(p) == len(val)
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    selected = select(p)
    captured = int(yv[selected].sum())

    ref = select(predictions["S5"])

    gained = int(yv[selected & ~ref].sum())
    lost = int(yv[ref & ~selected].sum())

    row = {
        "model": name,
        "n_features": len(feature_sets[name]),
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Mean_probability": float(p.mean()),
        "Captured@20": captured,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / yv.sum(),
        "Selected@0.30": int((p >= 0.30).sum()),
        "Captured@0.30": int(yv[p >= 0.30].sum()),
        "Overlap_with_S5": int((selected & ref).sum()),
        "Gained_readmissions": gained,
        "Lost_readmissions": lost,
        "seconds": seconds
    }

    results.append(row)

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

    print(row, flush=True)

# 6. Reuse existing S5 and S7 predictions
for name in ["S5", "S7"]:
    old = pd.read_csv(
        STRUCT / "predictions" / f"{name}.csv"
    )

    aligned = val[K + [TARGET]].merge(
        old[K + ["label", "risk_probability"]],
        on=K,
        how="left",
        validate="one_to_one"
    )

    assert aligned.label.eq(aligned[TARGET]).all()

    p = aligned.risk_probability.to_numpy()
    predictions[name] = p

    evaluate(name, p)

assert yv[select(predictions["S5"])].sum() == 86
assert yv[select(predictions["S7"])].sum() == 84

# 7. Train E1-E5
for i, name in enumerate(
    ["E1", "E2", "E3", "E4", "E5"], 1
):
    features = feature_sets[name]

    print(f"\n[{i}/5] Training {name}")

    xt = design(train, features)
    xv = design(val, features)

    assert xt.shape == (4540, len(features))
    assert xv.shape == (926, len(features))

    start = time.perf_counter()

    model = TabPFNClassifier(**params)
    model.fit(xt, yt)

    positive = list(model.classes_).index(1)
    p = model.predict_proba(xv)[:, positive]

    predictions[name] = p

    model.save_fit_state(
        str(OUT / "models" / f"{name}.tabpfn_fit")
    )

    evaluate(
        name, p,
        time.perf_counter() - start
    )

    del model, xt, xv
    gc.collect()
    torch.cuda.empty_cache()

# 8. Save configuration
(OUT / "run_config.json").write_text(
    json.dumps({
        "cutoff_hours": 48,
        "feature_sets": feature_sets,
        "model_config": params,
        "train_n": len(train),
        "validation_n": len(val),
        "top_k": TOP_K,
        "pca_fit_split": "train",
        "pca_fit_unit": "unique_study",
        "embedding_missing_policy": "retain_nan",
        "availability_flags_included": False,
        "test_evaluated": False
    }, indent=2, default=str)
)

result = pd.DataFrame(results).sort_values(
    ["Captured@20", "AUPRC", "AUROC"],
    ascending=False
)

print("\n[Final embedding comparison]")
print(result.round(4).to_string(index=False))

print("\nSaved:", OUT)
print("[ALL MODELS COMPLETED]")
