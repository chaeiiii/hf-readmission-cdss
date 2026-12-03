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
FINAL = RES / "final_s5_48h_fp32"
OUT = RES / "hyperparameter_h1_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

ESTIMATORS = [4, 8, 16, 32, 64]
SEED = 42

assert not OUT.exists()

# 1. Reuse existing feature and model settings
cfg = json.loads(
    (STRUCT / "run_config.json").read_text()
)

features = cfg["feature_sets"]["S5"]
params = cfg["model_config"].copy()

frozen = json.loads(
    (FINAL / "final_config.json").read_text()
)

assert features == frozen["feature_order"]
assert len(features) == 72
assert params["n_estimators"] == 4
assert params["random_state"] == SEED

params["device"] = "cuda:0"
params["inference_precision"] = torch.float32

# 2. Load train and validation only
base = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

base = base.loc[
    base.split.isin(["train", "validation"])
].copy()

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

extra = [c for c in features if c not in base.columns]

assert len(extra) == 9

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

assert not set(train.subject_id).intersection(
    val.subject_id
)

# 3. Reuse original S5 preprocessing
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
        ast.Module(body=[node], type_ignores=[]),
        str(source),
        "exec"
    ),
    namespace
)

design = namespace["design"]

xt = design(train, features)
xv = design(val, features)

assert xt.shape == (4540, 72)
assert xv.shape == (926, 72)

# 4. Existing S5 reference predictions
reference = pd.read_csv(
    STRUCT / "predictions/S5.csv",
    float_precision="round_trip"
)

aligned = val[K + [TARGET]].merge(
    reference[K + ["label", "risk_probability"]],
    on=K,
    how="left",
    validate="one_to_one"
)

assert aligned.label.eq(aligned[TARGET]).all()

p_ref = aligned.risk_probability.to_numpy()

assert np.isfinite(p_ref).all()

hadm = val.hadm_id.to_numpy()

def select(p, fraction):
    k = int(np.ceil(len(p) * fraction))

    order = np.lexsort((hadm, -p))

    selected = np.zeros(len(p), dtype=bool)
    selected[order[:k]] = True

    return selected

ref20 = select(p_ref, .20)
ref25 = select(p_ref, .25)

assert ref20.sum() == 186
assert ref25.sum() == 232
assert yv[ref20].sum() == 86
assert yv[ref25].sum() == 100

print("[Input and reference validation] PASS")

# 5. Output directories
OUT.mkdir(parents=True)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

rows = []
failures = []

def evaluate(n, p, fit_sec=None,
             predict_sec=None, peak_gpu=None):

    selected20 = select(p, .20)
    selected25 = select(p, .25)

    cap20 = int(yv[selected20].sum())
    cap25 = int(yv[selected25].sum())

    row = {
        "model": f"S5_n{n}",
        "n_estimators": n,
        "seed": SEED,
        "n_features": len(features),
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Mean_probability": p.mean(),
        "Captured@20": cap20,
        "Precision@20": cap20 / 186,
        "Recall@20": cap20 / yv.sum(),
        "Captured@25": cap25,
        "Precision@25": cap25 / 232,
        "Recall@25": cap25 / yv.sum(),
        "Overlap@25": int(
            (selected25 & ref25).sum()
        ),
        "Gained_readmissions@25": int(
            yv[selected25 & ~ref25].sum()
        ),
        "Lost_readmissions@25": int(
            yv[ref25 & ~selected25].sum()
        ),
        "MAE_vs_n4": float(
            np.abs(p - p_ref).mean()
        ),
        "Fit_seconds": fit_sec,
        "Predict_seconds": predict_sec,
        "Peak_GPU_GiB": peak_gpu
    }

    rows.append(row)

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected20
    pred["selected_top25"] = selected25

    pred.to_csv(
        OUT / "predictions" / f"S5_n{n}.csv",
        index=False
    )

    pd.DataFrame(rows).to_csv(
        OUT / "validation_metrics.csv",
        index=False
    )

    print(row, flush=True)

# 6. Reuse baseline
print("\n[Baseline: n_estimators=4]")
evaluate(4, p_ref)

# 7. Train additional configurations
for n in ESTIMATORS[1:]:

    print(f"\n[Training n_estimators={n}]", flush=True)

    model = None

    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        run_params = params.copy()
        run_params["n_estimators"] = n

        start = time.perf_counter()

        model = TabPFNClassifier(**run_params)
        model.fit(xt, yt)

        torch.cuda.synchronize()
        fit_sec = time.perf_counter() - start

        start = time.perf_counter()

        positive = list(model.classes_).index(1)
        p = model.predict_proba(xv)[:, positive]

        torch.cuda.synchronize()
        predict_sec = time.perf_counter() - start

        peak_gpu = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        assert len(p) == len(val)
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        model.save_fit_state(
            OUT / "models" / f"S5_n{n}.tabpfn_fit"
        )

        evaluate(
            n, p,
            fit_sec,
            predict_sec,
            peak_gpu
        )

    except torch.cuda.OutOfMemoryError as e:

        failures.append({
            "n_estimators": n,
            "reason": "CUDA OOM",
            "message": str(e)
        })

        print(f"[OOM: n_estimators={n}]")

    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()

# 8. Final summary
metrics = pd.DataFrame(rows)

metrics.to_csv(
    OUT / "validation_metrics.csv",
    index=False
)

baseline = metrics.loc[
    metrics.n_estimators.eq(4)
].iloc[0]

delta = metrics[
    ["model", "n_estimators"]
].copy()

for metric in [
    "AUROC", "AUPRC", "Brier",
    "LogLoss", "Captured@20", "Captured@25"
]:
    delta[f"Delta_{metric}"] = (
        metrics[metric] - baseline[metric]
    )

delta.to_csv(
    OUT / "comparison_vs_n4.csv",
    index=False
)

config = {
    "model": "S5_TabPFN",
    "cutoff_hours": 48,
    "feature_order": features,
    "fixed_model_config": params,
    "tuned_parameter": "n_estimators",
    "candidate_values": ESTIMATORS,
    "completed_values": (
        metrics.n_estimators.tolist()
    ),
    "failures": failures,
    "train_admissions": len(train),
    "validation_admissions": len(val),
    "primary_capacity": .25,
    "calibration_applied": False,
    "existing_model_modified": False,
    "test_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2, default=str)
)

print("\n[H1 Performance comparison]")

cols = [
    "model", "AUROC", "AUPRC",
    "Brier", "LogLoss",
    "Captured@20", "Captured@25",
    "Precision@25", "Recall@25",
    "Overlap@25",
    "Predict_seconds", "Peak_GPU_GiB"
]

print(
    metrics[cols].round(4).to_string(index=False)
)

print("\n[Difference vs baseline n4]")
print(delta.round(4).to_string(index=False))

print("\n[Failed configurations]")
print(failures)

print("\nSaved:", OUT)
print("[H1 ESTIMATOR SEARCH COMPLETED]")
