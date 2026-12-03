from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RES = ROOT / "results"

PRED = (
    RES / "embedding_comparison_48h_fp32_01"
    / "predictions"
)

OUT = RES / "embedding_subgroups_48h_01"

K = ["subject_id", "hadm_id"]
MODELS = ["S5", "S7", "E1", "E2", "E3", "E4", "E5"]

assert not OUT.exists()

# 1. Load existing predictions
base = pd.read_csv(PRED / "S5.csv")[
    K + ["label", "risk_probability"]
].rename(columns={"risk_probability": "S5"})

for name in MODELS[1:]:
    df = pd.read_csv(PRED / f"{name}.csv")

    base = base.merge(
        df[K + ["label", "risk_probability"]].rename(
            columns={
                "label": f"label_{name}",
                "risk_probability": name
            }
        ),
        on=K,
        how="left",
        validate="one_to_one"
    )

    assert base.label.eq(base[f"label_{name}"]).all()
    base = base.drop(columns=f"label_{name}")

# 2. Embedding availability
for mod, file in [
    ("ecg", "hf_ecg_waveform_pca64_48h.csv"),
    ("cxr", "hf_cxr_image_pca32_48h.csv")
]:
    cols = [
        f"has_{mod}",
        f"has_{mod}_embedding"
    ]

    df = pd.read_csv(DATA / file, usecols=K + cols)

    base = base.merge(
        df, on=K, how="left",
        validate="one_to_one"
    )

assert len(base) == 926
assert base.label.sum() == 248
assert not base.duplicated(K).any()
assert np.isfinite(base[MODELS].to_numpy()).all()

e = base.has_ecg_embedding.eq(1)
c = base.has_cxr_embedding.eq(1)

assert e.sum() == 770
assert c.sum() == 385

groups = {
    "all": np.ones(len(base), dtype=bool),
    "ECG_available": e,
    "CXR_available": c,
    "both_available": e & c,
    "ECG_only": e & ~c,
    "CXR_only": ~e & c,
    "neither": ~e & ~c
}

assert sum(
    groups[g].sum()
    for g in [
        "both_available", "ECG_only",
        "CXR_only", "neither"
    ]
) == 926

references = {
    "S5": "S5",
    "S7": "S5",
    "E1": "S5",
    "E2": "S5",
    "E3": "S5",
    "E4": "S7",
    "E5": "S7"
}

print("[Input validation] PASS")

# 3. Subgroup evaluation
def evaluate(df, name):
    y = df.label.to_numpy(dtype=int)
    p = df[name].to_numpy()

    n = len(y)
    positives = int(y.sum())

    if n == 0:
        return None

    k = int(np.ceil(n * 0.20))

    order = np.lexsort((
        df.hadm_id.to_numpy(), -p
    ))

    captured = int(y[order[:k]].sum())

    return {
        "model": name,
        "n": n,
        "positives": positives,
        "prevalence": positives / n,
        "AUROC": (
            roc_auc_score(y, p)
            if np.unique(y).size == 2
            else np.nan
        ),
        "AUPRC": (
            average_precision_score(y, p)
            if positives > 0
            else np.nan
        ),
        "Brier": brier_score_loss(y, p),
        "LogLoss": log_loss(y, p, labels=[0, 1]),
        "Selected@20": k,
        "Captured@20": captured,
        "Precision@20": captured / k,
        "Recall@20": (
            captured / positives
            if positives else np.nan
        )
    }

results = []
counts = []

for group, mask in groups.items():
    df = base.loc[mask].copy()

    counts.append({
        "group": group,
        "admissions": len(df),
        "patients": df.subject_id.nunique(),
        "readmissions": int(df.label.sum()),
        "prevalence": df.label.mean()
    })

    if df.empty:
        continue

    metrics = {
        name: evaluate(df, name)
        for name in MODELS
    }

    for name, row in metrics.items():
        ref_name = references[name]
        ref = metrics[ref_name]

        row["group"] = group
        row["reference"] = ref_name

        for metric in [
            "AUROC", "AUPRC", "Brier",
            "LogLoss", "Captured@20"
        ]:
            row[f"delta_{metric}"] = (
                row[metric] - ref[metric]
            )

        results.append(row)

counts = pd.DataFrame(counts)
results = pd.DataFrame(results)

# 4. Save
OUT.mkdir(parents=True)

counts.to_csv(
    OUT / "subgroup_counts.csv", index=False
)

results.to_csv(
    OUT / "subgroup_metrics.csv", index=False
)

(OUT / "run_config.json").write_text(
    json.dumps({
        "cutoff_hours": 48,
        "evaluation_split": "validation",
        "subgroup_top_fraction": 0.20,
        "top_k_rounding": "ceil",
        "references": references,
        "retraining": False,
        "test_evaluated": False
    }, indent=2)
)

# 5. Print results
print("\n[Subgroup distribution]")
print(counts.round(4).to_string(index=False))

cols = [
    "model", "AUROC", "AUPRC", "Brier",
    "Captured@20", "delta_AUROC",
    "delta_AUPRC", "delta_Brier",
    "delta_Captured@20"
]

for group in groups:
    print(f"\n[{group}]")

    df = results.loc[results.group.eq(group)]

    print(df[cols].round(4).to_string(index=False))

print("\nSaved:", OUT)
print("[ALL SUBGROUP ANALYSES COMPLETED]")
