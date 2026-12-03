from pathlib import Path
from itertools import combinations
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RESULTS = ROOT / "results"

OUT = RESULTS / "candidate_analysis_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
MODELS = ["G0", "C4", "C8-a", "S5"]

CLIN = RESULTS / "clinical_v2/comparison_48h_fp32_01"

sources = {
    "G0": RESULTS / "structured_48h_fp32_01/predictions/G0.csv",
    "C4": CLIN / "predictions/expanded__C4.csv",
    "C8-a": CLIN / "predictions/combination__C8-a.csv",
    "S5": RESULTS / "structured_48h_fp32_01/predictions/S5.csv",
}

assert not OUT.exists(), OUT

# 1. Load Validation data only
clinical = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet",
    columns=K + [
        "split",
        TARGET,
        "prior_admission_count_365d"
    ]
)

mm = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet",
    columns=K + [
        "ecg_study_id",
        "echo_lvef",
        "echo_lvedd",
        "echo_la_dimen",
    ]
)

df = clinical.loc[
    clinical.split.eq("validation")
].merge(
    mm, on=K, how="left", validate="one_to_one"
)

df = df.sort_values(K).reset_index(drop=True)

assert len(df) == 926
assert df.subject_id.nunique() == 631
assert df[TARGET].sum() == 248
assert not df.duplicated(K).any()

y = df[TARGET].to_numpy(dtype=int)
N = len(df)
N_POS = int(y.sum())
TOP_K = 186
PREV = y.mean()

# 2. Align existing predictions
expected_capture = {
    "G0": 82,
    "C4": 88,
    "C8-a": 86,
    "S5": 86,
}

def select_top(p, k):
    order = np.lexsort((
        df.hadm_id.to_numpy(),
        -p
    ))

    selected = np.zeros(N, dtype=bool)
    selected[order[:k]] = True
    return selected

predictions = {}
selections = {}

for name, path in sources.items():
    pred = pd.read_csv(path)

    assert len(pred) == N, name
    assert not pred.duplicated(K).any(), name

    aligned = df[K + [TARGET]].merge(
        pred[K + ["label", "risk_probability"]],
        on=K,
        how="left",
        validate="one_to_one"
    )

    assert aligned.label.eq(aligned[TARGET]).all(), name

    p = aligned.risk_probability.to_numpy(dtype=float)

    assert np.isfinite(p).all(), name
    assert ((p >= 0) & (p <= 1)).all(), name

    selected = select_top(p, TOP_K)

    assert y[selected].sum() == expected_capture[name], name

    predictions[name] = p
    selections[name] = selected

print("[Prediction alignment] PASS")

OUT.mkdir(parents=True, exist_ok=False)

def save(name, rows):
    result = pd.DataFrame(rows)
    result.to_csv(OUT / f"{name}.csv", index=False)
    return result

# A1. Pairwise selection and capture comparison
rows = []

for a, b in combinations(MODELS, 2):
    sa, sb = selections[a], selections[b]
    pa, pb = predictions[a], predictions[b]

    overlap = int((sa & sb).sum())
    union = int((sa | sb).sum())

    added = sb & ~sa
    removed = sa & ~sb

    gained = int(y[added].sum())
    lost = int(y[removed].sum())

    rows.append({
        "reference": a,
        "comparison": b,
        "overlap": overlap,
        "overlap_rate": overlap / TOP_K,
        "jaccard": overlap / union,
        "new_selected": int(added.sum()),
        "removed_selected": int(removed.sum()),
        "shared_readmissions": int(y[sa & sb].sum()),
        "gained_readmissions": gained,
        "lost_readmissions": lost,
        "net_capture_change": gained - lost,
        "spearman": spearmanr(pa, pb).statistic,
        "probability_MAE": np.abs(pa - pb).mean(),
        "probability_max_diff": np.abs(pa - pb).max(),
    })

    assert gained - lost == (
        expected_capture[b] - expected_capture[a]
    )

a1 = save("A1_pairwise_selection", rows)

print("\n[A1. Pairwise selection]")
print(a1.round(4).to_string(index=False))

# A2. Selection capacity sensitivity
rows = []

for rate in [5, 10, 15, 20, 25, 30, 40, 50]:
    k = math.ceil(N * rate / 100)

    for name, p in predictions.items():
        selected = select_top(p, k)

        captured = int(y[selected].sum())
        precision = captured / k

        rows.append({
            "model": name,
            "selection_pct": rate,
            "selected": k,
            "captured": captured,
            "precision": precision,
            "recall": captured / N_POS,
            "lift": precision / PREV,
        })

a2 = save("A2_capacity_sensitivity", rows)

print("\n[A2. Captured readmissions by capacity]")
print(a2.pivot(
    index="selection_pct",
    columns="model",
    values="captured"
).to_string())

# Common subgroup metrics
def subgroup_metrics(name, mask):
    p = predictions[name]
    selected = selections[name]

    yg = y[mask]
    pg = p[mask]
    sg = selected[mask]

    n = int(mask.sum())
    positives = int(yg.sum())
    selected_n = int(sg.sum())
    captured = int(yg[sg].sum())

    both_classes = np.unique(yg).size == 2

    return {
        "model": name,
        "admissions": n,
        "readmissions": positives,
        "prevalence": positives / n if n else np.nan,
        "AUROC": (
            roc_auc_score(yg, pg)
            if both_classes else np.nan
        ),
        "AUPRC": (
            average_precision_score(yg, pg)
            if both_classes else np.nan
        ),
        "Brier": (
            brier_score_loss(yg, pg)
            if n else np.nan
        ),
        "selected_global20": selected_n,
        "selection_rate": selected_n / n if n else np.nan,
        "captured_global20": captured,
        "precision": (
            captured / selected_n
            if selected_n else np.nan
        ),
        "recall": (
            captured / positives
            if positives else np.nan
        ),
    }

# A3. Modality availability
has_ecg = df.ecg_study_id.notna().to_numpy()

has_echo = df[
    ["echo_lvef", "echo_lvedd", "echo_la_dimen"]
].notna().any(axis=1).to_numpy()

groups = {
    "ECG+Echo": has_ecg & has_echo,
    "ECG_only": has_ecg & ~has_echo,
    "Echo_only": ~has_ecg & has_echo,
    "Neither": ~has_ecg & ~has_echo,
}

assert sum(int(v.sum()) for v in groups.values()) == N

rows = []

for group, mask in groups.items():
    for name in ["G0", "S5"]:
        rows.append({
            "group": group,
            **subgroup_metrics(name, mask)
        })

a3 = save("A3_modality_subgroups", rows)

print("\n[A3. Modality availability subgroups]")
print(a3.round(4).to_string(index=False))

# A4. Prior admission frequency
prior = df.prior_admission_count_365d

assert prior.notna().all()
assert prior.ge(0).all()
assert prior.mod(1).eq(0).all()

groups = {
    "0": prior.eq(0),
    "1-2": prior.between(1, 2),
    "3-5": prior.between(3, 5),
    "6+": prior.ge(6),
}

assert sum(int(v.sum()) for v in groups.values()) == N

rows = []

for group, mask in groups.items():
    for name in MODELS:
        rows.append({
            "group": group,
            **subgroup_metrics(name, mask.to_numpy())
        })

a4 = save("A4_prior_admission_subgroups", rows)

print("\n[A4. Prior admission subgroups]")
print(a4.round(4).to_string(index=False))

# 5. Aggregate consistency
for table in [a3, a4]:
    for name, g in table.groupby("model"):
        assert g.admissions.sum() == N
        assert g.readmissions.sum() == N_POS
        assert g.selected_global20.sum() == TOP_K
        assert g.captured_global20.sum() == expected_capture[name]

config = {
    "cutoff_hours": 48,
    "split": "validation",
    "admissions": N,
    "patients": int(df.subject_id.nunique()),
    "readmissions": N_POS,
    "models": MODELS,
    "top_k": TOP_K,
    "subgroup_selection": "global_top20",
    "tie_break": "hadm_id_ascending",
    "ecg_availability": "selected_study_exists",
    "echo_availability": "any_of_three_values",
    "prior_admission_window_days": 365,
    "prediction_sources": {
        k: str(v) for k, v in sources.items()
    },
    "retraining": False,
    "test_evaluated": False,
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Aggregate verification] PASS")
print("Saved:", OUT)
print("[ALL ANALYSES COMPLETED]")
