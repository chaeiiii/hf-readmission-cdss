import ast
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
CLIN = ROOT / "results/clinical_v2/comparison_48h_fp32_01"
STRUCT = ROOT / "results/structured_48h_fp32_01"
OUT = ROOT / "results/structured_combination_48h_fp32_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

assert not OUT.exists(), f"Already exists: {OUT}"
assert torch.cuda.is_available()

# 1. Reuse previous configurations
ccfg = json.loads((CLIN / "run_config.json").read_text())
scfg = json.loads((STRUCT / "run_config.json").read_text())

params = ccfg["model_config"].copy()
assert params == scfg["model_config"]

g0_features = ccfg["feature_sets"]["G0"]
assert g0_features == scfg["feature_sets"]["G0"]

added = [
    c for c in scfg["feature_sets"]["S5"]
    if c not in g0_features
]

assert len(added) == 9

parents = {
    "S8": "expanded__C4",
    "S9": "combination__C8-a",
    "S10": "combination__C8-b",
}

experiments = {
    name: ccfg["feature_sets"][parent] + added
    for name, parent in parents.items()
}

assert {
    k: len(v) for k, v in experiments.items()
} == {"S8": 137, "S9": 102, "S10": 74}

for cols in experiments.values():
    assert len(cols) == len(set(cols))

# 2. Load verified data
clinical_path = DATA / "hf_clinical_master_48h.parquet"
structured_path = DATA / "hf_multimodal_structured_48h.parquet"

clinical = pd.read_parquet(clinical_path)
structured = pd.read_parquet(structured_path)

metadata = K + ["split", "prediction_time", "cutoff_hours"]

pd.testing.assert_frame_equal(
    clinical[metadata].sort_values(K).reset_index(drop=True),
    structured[metadata].sort_values(K).reset_index(drop=True),
    check_dtype=False,
)

df = clinical.merge(
    structured[K + added],
    on=K,
    how="left",
    validate="one_to_one",
)

train = df[df.split.eq("train")].reset_index(drop=True)
val = df[df.split.eq("validation")].reset_index(drop=True)

assert (len(train), len(val)) == (4540, 926)
assert set(train.subject_id).isdisjoint(val.subject_id)

yt = train[TARGET].astype(int).to_numpy()
yv = val[TARGET].astype(int).to_numpy()

assert (yt.sum(), yv.sum()) == (1192, 248)

# 3. Reuse exact preprocessing functions
# Import function definitions only, without running training scripts.
def load_design(path, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    nodes = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "design"
    ]
    assert len(nodes) == 1

    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]),
            str(path),
            "exec"
        ),
        namespace
    )

    return namespace["design"]

clinical_design = load_design(
    ROOT / "experiments/model_48h/train_clinical_48h.py",
    {
        "pd": pd,
        "np": np,
        "g0_features": g0_features
    }
)

structured_design = load_design(
    ROOT / "experiments/model_48h/train_structured_48h.py",
    {
        "pd": pd,
        "np": np,
        "categorical": [
            c for c in added if c.startswith("ecg_")
        ],
        "numeric": [
            c for c in added if not c.startswith("ecg_")
        ]
    }
)

def design(frame, name):
    base_cols = ccfg["feature_sets"][parents[name]]

    x = pd.concat([
        clinical_design(frame, base_cols),
        structured_design(frame, added)
    ], axis=1)

    assert x.columns.tolist() == experiments[name]
    assert not x.columns.duplicated().any()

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
    threshold = p >= 0.30

    return {
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Selected@20": N_TOP,
        "Captured@20": captured,
        "Precision@20": captured / N_TOP,
        "Recall@20": captured / yv.sum(),
        "Selected@0.30": int(threshold.sum()),
        "Captured@0.30": int(yv[threshold].sum()),
    }, selected

# 5. Validate inputs before training
for name in experiments:
    xt = design(train, name)
    xv = design(val, name)

    print(
        name, "Train:", xt.shape,
        "Validation:", xv.shape
    )

print("[Input validation] PASS", flush=True)

# 6. Prepare output
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

config = {
    "cutoff_hours": 48,
    "model_config": params,
    "feature_sets": experiments,
    "parent_models": parents,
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
    "calibration": "none"
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

results = []

# 7. Train three additional models
for name, cols in experiments.items():
    print(f"\n[Training {name}]", flush=True)

    start = time.perf_counter()

    xt = design(train, name)
    xv = design(val, name)

    clf = TabPFNClassifier(
        **{**params, "inference_precision": torch.float32}
    )

    clf.fit(xt, yt)

    p = clf.predict_proba(xv)[
        :, list(clf.classes_).index(1)
    ]

    metrics, selected = evaluate(p)

    clf.save_fit_state(
        OUT / "models" / f"{name}.tabpfn_fit"
    )

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected
    pred["selected_030"] = p >= 0.30

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

    results.append({
        "model": name,
        "n_features": len(cols),
        **metrics,
        "seconds": time.perf_counter() - start
    })

    pd.DataFrame(results).to_csv(
        OUT / "validation_metrics.csv",
        index=False
    )

    print(metrics, flush=True)

    del clf, xt, xv
    gc.collect()
    torch.cuda.empty_cache()

# 8. Compare with previous candidates
cm = pd.read_csv(CLIN / "validation_metrics.csv")
sm = pd.read_csv(STRUCT / "validation_metrics.csv")

comparison = pd.concat([
    cm[cm.model.isin([
        "G0", *parents.values()
    ])],
    sm[sm.model.eq("S5")],
    pd.DataFrame(results)
], ignore_index=True)

display_cols = [
    "model", "n_features", "AUROC", "AUPRC",
    "Brier", "LogLoss", "Captured@20",
    "Precision@20", "Recall@20"
]

comparison = comparison[display_cols].sort_values(
    ["Captured@20", "AUPRC", "AUROC"],
    ascending=False
)

comparison.to_csv(
    OUT / "candidate_comparison.csv", index=False
)

print("\n[Final Candidate Comparison]")
print(comparison.round(4).to_string(index=False))
print("\nSaved:", OUT)
print("[ALL MODELS COMPLETED]")
