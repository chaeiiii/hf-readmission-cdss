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
OUT = RES / "multiseed_48h_01"

STRUCT = RES / "structured_48h_fp32_01"
CLINICAL = RES / "clinical_v2/comparison_48h_fp32_01"
ABLATION = RES / "admission_group_ablation_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
SEEDS = [42, 43, 97]
TOP_K = 186

assert not OUT.exists()

def load_config(path):
    return json.loads(
        (path / "run_config.json").read_text()
    )

struct_cfg = load_config(STRUCT)
clinical_cfg = load_config(CLINICAL)

S5 = struct_cfg["feature_sets"]["S5"]
C4 = clinical_cfg["feature_sets"]["expanded__C4"]

REMOVE = [
    "prior_admission_count",
    "prior_admission_count_365d",
    "prior_admission_count_90d",
    "prior_admission_count_30d"
]

A74 = [c for c in S5 if c not in REMOVE]

assert len(S5) == 72
assert len(C4) == 128
assert len(A74) == 68

features = {
    "S5_TabPFN": S5,
    "C4_TabPFN": C4,
    "A7-4_TabPFN": A74
}

# Load common dataset
base = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

base = base.loc[
    base.split.isin(["train", "validation"])
].copy()

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

extra = [c for c in S5 if c not in base.columns]

base = base.merge(
    structured[K + extra],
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

# Reuse existing preprocessing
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
        "ecg_lvh_status"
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
        ast.Module(body=[node], type_ignores=[]),
        str(source),
        "exec"
    ),
    namespace
)

design = namespace["design"]

params = struct_cfg["model_config"].copy()
params["device"] = "cuda:0"
params["inference_precision"] = torch.float32

# Locate existing A7-4 predictions
matches = [
    p for p in ABLATION.rglob("*.csv")
    if p.stem.lower().replace("_", "-").startswith("a7-4")
]

matches = [
    p for p in matches
    if {"subject_id", "hadm_id", "risk_probability"}
    .issubset(pd.read_csv(p, nrows=0).columns)
]

assert len(matches) == 1, matches

references = {
    "S5_TabPFN": STRUCT / "predictions/S5.csv",
    "C4_TabPFN": CLINICAL / "predictions/expanded__C4.csv",
    "A7-4_TabPFN": matches[0]
}

def load_reference(path):
    df = pd.read_csv(path)

    aligned = val[K + [TARGET]].merge(
        df[K + ["label", "risk_probability"]],
        on=K,
        how="left",
        validate="one_to_one"
    )

    assert aligned.label.eq(aligned[TARGET]).all()

    p = aligned.risk_probability.to_numpy()

    assert np.isfinite(p).all()

    return p

ref = {
    name: load_reference(path)
    for name, path in references.items()
}

def select(p):
    order = np.lexsort(
        (val.hadm_id.to_numpy(), -p)
    )

    mask = np.zeros(len(p), dtype=bool)
    mask[order[:TOP_K]] = True

    return mask

assert yv[select(ref["S5_TabPFN"])].sum() == 86
assert yv[select(ref["C4_TabPFN"])].sum() == 88
assert yv[select(ref["A7-4_TabPFN"])].sum() == 85

print("[Input and reference validation] PASS")

OUT.mkdir(parents=True)
(OUT / "predictions").mkdir()

results = []

def evaluate(name, seed, p, seconds=None):
    selected = select(p)
    original = select(ref[name])
    captured = int(yv[selected].sum())

    row = {
        "model": name,
        "seed": seed,
        "n_features": len(features[name]),
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Captured@20": captured,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / yv.sum(),
        "Overlap_with_seed42": int(
            (selected & original).sum()
        ),
        "MAE_vs_seed42": float(
            np.abs(p - ref[name]).mean()
        ),
        "seconds": seconds
    }

    results.append(row)

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected

    pred.to_csv(
        OUT / "predictions" / f"{name}_seed{seed}.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUT / "tabpfn_seed_metrics.csv",
        index=False
    )

    print(row, flush=True)

for name, cols in features.items():

    evaluate(name, 42, ref[name])

    xt = design(train, cols)
    xv = design(val, cols)

    for seed in [43, 97]:

        print(f"\n[Training {name}, seed={seed}]")

        model_params = params.copy()
        model_params["random_state"] = seed

        start = time.perf_counter()

        model = TabPFNClassifier(**model_params)
        model.fit(xt, yt)

        positive = list(model.classes_).index(1)
        p = model.predict_proba(xv)[:, positive]

        evaluate(
            name, seed, p,
            time.perf_counter() - start
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()

metrics = pd.DataFrame(results)

summary = metrics.groupby("model")[
    ["AUROC", "AUPRC", "Brier", "Captured@20",
     "Overlap_with_seed42"]
].agg(["mean", "std", "min", "max"])

summary.to_csv(
    OUT / "tabpfn_seed_summary.csv"
)

(OUT / "run_config.json").write_text(
    json.dumps({
        "feature_sets": features,
        "model_config": params,
        "seeds": SEEDS,
        "train_n": len(train),
        "validation_n": len(val),
        "fixed_patient_split": True,
        "test_evaluated": False
    }, indent=2, default=str)
)

print("\n[Seed-level metrics]")
print(metrics.round(4).to_string(index=False))

print("\n[Multi-seed summary]")
print(summary.round(4).to_string())

print("\nSaved:", OUT)
print("[ALL TABPFN MULTI-SEED COMPLETED]")
