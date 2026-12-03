from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = R / "ensemble_policy_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
TOP_K = 186

assert not OUT.exists(), OUT

# 1. Load existing Validation data
df = pd.read_parquet(
    ROOT / "data/processed/hf_clinical_master_48h.parquet",
    columns=K + [
        "split", TARGET,
        "prior_admission_count_365d"
    ]
)

df = df[df.split.eq("validation")].copy()
df = df.sort_values(K).reset_index(drop=True)

y = df[TARGET].to_numpy(dtype=int)
N = len(df)
POS = int(y.sum())
ids = df.hadm_id.to_numpy()

assert (N, POS) == (926, 248)

sources = {
    "G0": R / "structured_48h_fp32_01/predictions/G0.csv",
    "C4": R / "clinical_v2/comparison_48h_fp32_01/predictions/expanded__C4.csv",
    "C8-a": R / "clinical_v2/comparison_48h_fp32_01/predictions/combination__C8-a.csv",
    "S5": R / "structured_48h_fp32_01/predictions/S5.csv",
}

pred = {}

for name, path in sources.items():
    p = pd.read_csv(path)

    aligned = df[K + [TARGET]].merge(
        p[K + ["label", "risk_probability"]],
        on=K,
        how="left",
        validate="one_to_one"
    )

    assert aligned.label.eq(aligned[TARGET]).all()

    pred[name] = aligned.risk_probability.to_numpy()

    assert np.isfinite(pred[name]).all()
    assert ((pred[name] >= 0) & (pred[name] <= 1)).all()

def top(score, k, mask=None):
    if mask is None:
        mask = np.ones(N, dtype=bool)

    idx = np.flatnonzero(mask)
    order = np.lexsort((ids[idx], -score[idx]))

    selected = np.zeros(N, dtype=bool)
    selected[idx[order[:k]]] = True

    return selected

def selection_metrics(selected):
    assert selected.sum() == TOP_K

    captured = int(y[selected].sum())

    return {
        "selected": int(selected.sum()),
        "captured": captured,
        "precision": captured / TOP_K,
        "recall": captured / POS,
        "lift": (captured / TOP_K) / y.mean(),
    }

def probability_metrics(p):
    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "LogLoss": log_loss(y, p),
    }

for name, expected in [
    ("G0", 82), ("C4", 88),
    ("C8-a", 86), ("S5", 86)
]:
    assert y[top(pred[name], TOP_K)].sum() == expected

print("[Input validation] PASS")

OUT.mkdir(parents=True, exist_ok=False)

# 2. A5: Probability ensemble
rows = []
ensemble_predictions = {}

for i in range(11):
    w = i / 10

    name = f"ENS_S5_{i * 10:03d}"
    p = w * pred["S5"] + (1 - w) * pred["C4"]

    ensemble_predictions[name] = p

    rows.append({
        "model": name,
        "S5_weight": w,
        "C4_weight": 1 - w,
        **probability_metrics(p),
        **selection_metrics(top(p, TOP_K))
    })

a5 = pd.DataFrame(rows)

a5.to_csv(
    OUT / "A5_ensemble_metrics.csv",
    index=False
)

print("\n[A5. Ensemble comparison]")
print(a5.round(4).to_string(index=False))

# 3. Define admission history groups
prior = df.prior_admission_count_365d

assert prior.notna().all()
assert prior.ge(0).all()
assert prior.mod(1).eq(0).all()

groups = {
    "0": prior.eq(0).to_numpy(),
    "1-2": prior.between(1, 2).to_numpy(),
    "3-5": prior.between(3, 5).to_numpy(),
    "6+": prior.ge(6).to_numpy(),
}

assert np.stack(list(groups.values())).sum(axis=0).min() == 1
assert np.stack(list(groups.values())).sum(axis=0).max() == 1

# P1: Proportional allocation
# Largest remainder method, total fixed at 186
sizes = np.array([m.sum() for m in groups.values()])
raw_quota = TOP_K * sizes / N
quota = np.floor(raw_quota).astype(int)

remaining = TOP_K - quota.sum()

order = np.argsort(
    -(raw_quota - quota),
    kind="stable"
)

quota[order[:remaining]] += 1

assert quota.sum() == TOP_K

print("\n[P1 allocation]")
print(dict(zip(groups.keys(), quota.tolist())))

def proportional_policy(p):
    selected = np.zeros(N, dtype=bool)

    for mask, k in zip(groups.values(), quota):
        selected |= top(p, k, mask)

    return selected

# P2: Minimum allocation to prior admission = 0
def minimum_policy(p, minimum):
    selected = top(p, minimum, groups["0"])

    selected |= top(
        p,
        TOP_K - selected.sum(),
        ~selected
    )

    return selected

# P3: Global and within-group percentile ranks
def percentile(score):
    return pd.Series(score).rank(
        method="average",
        pct=True
    ).to_numpy()

def mixed_rank_policy(p, alpha):
    global_rank = percentile(p)
    within_rank = np.zeros(N)

    for mask in groups.values():
        within_rank[mask] = percentile(p[mask])

    score = (
        (1 - alpha) * global_rank
        + alpha * within_rank
    )

    return top(score, TOP_K)

# 4. A6: Selection policies
# Include original models and pre-specified equal ensemble
policy_models = {
    **pred,
    "ENS_50_50": ensemble_predictions["ENS_S5_050"]
}

overall_rows = []
group_rows = []

for name, p in policy_models.items():

    policies = {
        "P0_global": top(p, TOP_K),
        "P1_proportional": proportional_policy(p),
    }

    for minimum in [10, 20, 30]:
        policies[f"P2_min0_{minimum}"] = (
            minimum_policy(p, minimum)
        )

    for alpha in [0.25, 0.50, 0.75]:
        policies[f"P3_mix_{alpha:.2f}"] = (
            mixed_rank_policy(p, alpha)
        )

    baseline = int(y[policies["P0_global"]].sum())

    for policy, selected in policies.items():
        metrics = selection_metrics(selected)

        row = {
            "model": name,
            "policy": policy,
            **metrics,
            "capture_change": metrics["captured"] - baseline,
        }

        for group, mask in groups.items():
            n = int(mask.sum())
            pos = int(y[mask].sum())

            selected_n = int((mask & selected).sum())
            captured = int(y[mask & selected].sum())

            row[f"selected_{group}"] = selected_n
            row[f"captured_{group}"] = captured
            row[f"recall_{group}"] = captured / pos

            group_rows.append({
                "model": name,
                "policy": policy,
                "group": group,
                "admissions": n,
                "readmissions": pos,
                "selected": selected_n,
                "selection_rate": selected_n / n,
                "captured": captured,
                "recall": captured / pos,
                "precision": (
                    captured / selected_n
                    if selected_n else np.nan
                ),
            })

        assert sum(
            row[f"selected_{g}"] for g in groups
        ) == TOP_K

        assert sum(
            row[f"captured_{g}"] for g in groups
        ) == metrics["captured"]

        overall_rows.append(row)

a6 = pd.DataFrame(overall_rows)
subgroups = pd.DataFrame(group_rows)

a6.to_csv(
    OUT / "A6_policy_metrics.csv",
    index=False
)

subgroups.to_csv(
    OUT / "A6_policy_subgroups.csv",
    index=False
)

display = [
    "model", "policy", "captured",
    "capture_change", "precision", "recall",
    "captured_0", "captured_1-2",
    "captured_3-5", "captured_6+"
]

print("\n[A6. Policy comparison]")
print(a6[display].round(4).to_string(index=False))

# 5. Save ensemble predictions
output = df[K].copy()
output["label"] = y

for name, p in ensemble_predictions.items():
    output[name] = p

output.to_csv(
    OUT / "A5_ensemble_predictions.csv",
    index=False
)

config = {
    "cutoff_hours": 48,
    "split": "validation",
    "admissions": N,
    "readmissions": POS,
    "top_k": TOP_K,
    "ensemble": "C4_S5_probability_average",
    "ensemble_weights": [i / 10 for i in range(11)],
    "policy_models": list(policy_models),
    "proportional_quota": dict(
        zip(groups.keys(), quota.tolist())
    ),
    "minimum_group0": [10, 20, 30],
    "mixed_rank_alpha": [0.25, 0.50, 0.75],
    "tie_break": "hadm_id_ascending",
    "retraining": False,
    "test_evaluated": False,
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Aggregate verification] PASS")
print("Saved:", OUT)
print("[ALL ANALYSES COMPLETED]")
