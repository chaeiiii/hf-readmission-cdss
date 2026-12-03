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
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
STRUCT = ROOT / "results/structured_48h_fp32_01"
OUT = ROOT / "results/admission_group_ablation_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
TOP_K = 186

assert not OUT.exists(), OUT
assert torch.cuda.is_available()

# 1. Reuse S5 configuration
cfg = json.loads((STRUCT / "run_config.json").read_text())

params = cfg["model_config"].copy()
features = cfg["feature_sets"]["S5"]
g0 = cfg["feature_sets"]["G0"]

assert len(features) == 72

added = [c for c in features if c not in g0]

removed = {'A7-4': ['prior_admission_count', 'prior_admission_count_365d', 'prior_admission_count_90d', 'prior_admission_count_30d'], 'A7-5': ['prior_admission_count', 'prior_admission_count_365d', 'prior_admission_count_90d', 'prior_admission_count_30d', 'prior_mean_interval_days', 'prior_min_interval_days', 'prior_std_interval_days', 'prior_interval_delta_days', 'prior_hf_count', 'prior_hf_count_365d', 'prior_icu_count', 'last_prior_los_days', 'prior_mean_los_days', 'prior_max_los_days', 'prior_los_delta_days'], 'A7-6': ['prior_admission_count', 'prior_admission_count_365d', 'prior_admission_count_90d', 'prior_admission_count_30d', 'prior_mean_interval_days', 'prior_min_interval_days', 'prior_std_interval_days', 'prior_interval_delta_days', 'prior_hf_count', 'prior_hf_count_365d', 'prior_icu_count', 'last_prior_los_days', 'prior_mean_los_days', 'prior_max_los_days', 'prior_los_delta_days', 'has_af_prior', 'has_ihd_prior', 'has_htn_prior', 'has_vhd_prior', 'has_ckd_prior', 'has_dm_prior', 'has_copd_prior']}

experiments = {}

for name, drop in removed.items():
    assert set(drop).issubset(features), name

    experiments[name] = [
        c for c in features if c not in drop
    ]

assert {
    k: len(v) for k, v in experiments.items()
} == {"A7-4": 68, "A7-5": 57, "A7-6": 50}

print("[Admission history-related features]")
print([
    c for c in features
    if any(s in c.lower() for s in [
        "prior", "admission", "readmission",
        "hospitalization", "utilization"
    ])
])

# 2. Load existing data
clinical = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

df = clinical.merge(
    structured[K + added],
    on=K,
    how="left",
    validate="one_to_one"
)

train = df[df.split.eq("train")].reset_index(drop=True)
val = df[df.split.eq("validation")].reset_index(drop=True)

assert (len(train), len(val)) == (4540, 926)
assert set(train.subject_id).isdisjoint(val.subject_id)

yt = train[TARGET].to_numpy(dtype=int)
yv = val[TARGET].to_numpy(dtype=int)

assert (yt.sum(), yv.sum()) == (1192, 248)

# 3. Reuse exact S5 preprocessing
script = ROOT / "experiments/model_48h/train_structured_48h.py"
tree = ast.parse(script.read_text())

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "design"
]

assert len(nodes) == 1

namespace = {
    "pd": pd,
    "np": np,
    "categorical": [
        c for c in added if c.startswith("ecg_")
    ],
    "numeric": [
        c for c in added if not c.startswith("ecg_")
    ]
}

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(script),
        "exec"
    ),
    namespace
)

design = namespace["design"]

# 4. Reuse S5 predictions
old = pd.read_csv(STRUCT / "predictions/S5.csv")

aligned = val[K + [TARGET]].merge(
    old[K + ["label", "risk_probability"]],
    on=K,
    how="left",
    validate="one_to_one"
)

assert aligned.label.eq(aligned[TARGET]).all()

p0 = aligned.risk_probability.to_numpy()

assert np.isfinite(p0).all()

def select(p):
    order = np.lexsort(
        (val.hadm_id.to_numpy(), -p)
    )

    selected = np.zeros(len(p), dtype=bool)
    selected[order[:TOP_K]] = True

    return selected

s0 = select(p0)

assert yv[s0].sum() == 86

# 5. Define admission history subgroups
prior = val.prior_admission_count_365d

assert prior.notna().all()
assert prior.ge(0).all()
assert prior.mod(1).eq(0).all()

groups = {
    "0": prior.eq(0).to_numpy(),
    "1-2": prior.between(1, 2).to_numpy(),
    "3-5": prior.between(3, 5).to_numpy(),
    "6+": prior.ge(6).to_numpy()
}

assert [
    int(m.sum()) for m in groups.values()
] == [369, 318, 183, 56]

assert [
    int(yv[m].sum()) for m in groups.values()
] == [71, 81, 63, 33]

print("[Input validation] PASS")

# 6. Evaluation
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

overall = []
subgroups = []
changes = []

def evaluate(name, cols, p, seconds=None):
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    selected = select(p)
    captured = int(yv[selected].sum())

    overall.append({
        "model": name,
        "n_features": len(cols),
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Captured@20": captured,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / yv.sum(),
        "seconds": seconds
    })

    gained = int(yv[selected & ~s0].sum())
    lost = int(yv[s0 & ~selected].sum())

    changes.append({
        "model": name,
        "selection_overlap": int((selected & s0).sum()),
        "overlap_rate": (selected & s0).sum() / TOP_K,
        "gained_readmissions": gained,
        "lost_readmissions": lost,
        "net_capture_change": gained - lost,
        "probability_MAE": np.abs(p - p0).mean()
    })

    assert gained - lost == captured - 86

    for group, mask in groups.items():
        yg = yv[mask]
        pg = p[mask]
        sg = selected[mask]

        n = int(mask.sum())
        pos = int(yg.sum())
        n_selected = int(sg.sum())
        n_captured = int(yg[sg].sum())

        subgroups.append({
            "model": name,
            "group": group,
            "admissions": n,
            "readmissions": pos,
            "AUROC": roc_auc_score(yg, pg),
            "AUPRC": average_precision_score(yg, pg),
            "Brier": brier_score_loss(yg, pg),
            "selected_global20": n_selected,
            "selection_rate": n_selected / n,
            "captured_global20": n_captured,
            "precision": (
                n_captured / n_selected
                if n_selected else np.nan
            ),
            "recall": n_captured / pos
        })

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

    for filename, rows in [
        ("validation_metrics.csv", overall),
        ("admission_subgroup_metrics.csv", subgroups),
        ("selection_capture_changes.csv", changes)
    ]:
        pd.DataFrame(rows).to_csv(
            OUT / filename, index=False
        )

    print(overall[-1], flush=True)

# 7. Baseline
evaluate("S5", features, p0)

# 8. Train ablation candidates
for name, cols in experiments.items():
    print(f"\n[Training {name}]", flush=True)
    print("Removed:", removed[name])

    start = time.perf_counter()

    xt = design(train, cols)
    xv = design(val, cols)

    assert xt.columns.tolist() == cols
    assert xv.columns.tolist() == cols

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

    evaluate(
        name, cols, p,
        time.perf_counter() - start
    )

    del clf, xt, xv
    gc.collect()
    torch.cuda.empty_cache()

# 9. Final comparison
metrics = pd.DataFrame(overall)
sub = pd.DataFrame(subgroups)
change = pd.DataFrame(changes)

for name, g in sub.groupby("model"):
    assert g.admissions.sum() == 926
    assert g.readmissions.sum() == 248
    assert g.selected_global20.sum() == TOP_K

    assert g.captured_global20.sum() == (
        metrics.loc[
            metrics.model.eq(name), "Captured@20"
        ].iloc[0]
    )

print("\n[Overall metrics]")
print(metrics.round(4).to_string(index=False))

print("\n[Subgroup AUROC]")
print(sub.pivot(
    index="model",
    columns="group",
    values="AUROC"
).round(4).to_string())

print("\n[Subgroup selection counts]")
print(sub.pivot(
    index="model",
    columns="group",
    values="selected_global20"
).to_string())

print("\n[Subgroup captured readmissions]")
print(sub.pivot(
    index="model",
    columns="group",
    values="captured_global20"
).to_string())

print("\n[Subgroup recall]")
print(sub.pivot(
    index="model",
    columns="group",
    values="recall"
).round(4).to_string())

print("\n[Selection changes vs S5]")
print(change.round(4).to_string(index=False))

config = {
    "cutoff_hours": 48,
    "baseline": "S5",
    "model_config": params,
    "feature_sets": {
        "S5": features,
        **experiments
    },
    "removed_features": removed,
    "train_n": len(train),
    "validation_n": len(val),
    "top_k": TOP_K,
    "test_evaluated": False,
    "subgroup_selection": "global_top20"
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Aggregate verification] PASS")
print("Saved:", OUT)
print("[ALL MODELS COMPLETED]")
