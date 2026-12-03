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
RES = ROOT / "results"
OUT = RES / "patient_bootstrap_48h_01"

MULTI = RES / "multiseed_48h_01/predictions"
ML = RES / "ml_comparison_48h_01/predictions"

K = ["subject_id", "hadm_id"]

N_BOOT = 2000
SEED = 42
FRACTION = 0.20
REFERENCE = "S5_TabPFN"

PATHS = {
    "S5_TabPFN": MULTI / "S5_TabPFN_seed42.csv",
    "A7-4_TabPFN": MULTI / "A7-4_TabPFN_seed42.csv",
    "S5_TabM": MULTI / "S5_TabM_seed42.csv",
    "S5_LogisticRegression": ML / "LogisticRegression.csv",
    "C4_TabPFN": MULTI / "C4_TabPFN_seed42.csv"
}

assert not OUT.exists()

# 1. Align existing predictions
base = None

for name, path in PATHS.items():

    df = pd.read_csv(path)[
        K + ["label", "risk_probability"]
    ]

    assert len(df) == 926
    assert not df.duplicated(K).any()
    assert df.label.sum() == 248

    assert np.isfinite(df.risk_probability).all()
    assert df.risk_probability.between(0, 1).all()

    df = df.rename(columns={
        "risk_probability": name
    })

    if base is None:
        base = df.copy()
    else:
        base = base.merge(
            df.rename(columns={
                "label": f"label_{name}"
            }),
            on=K,
            how="left",
            validate="one_to_one"
        )

        assert base.label.eq(
            base[f"label_{name}"]
        ).all()

        base = base.drop(
            columns=f"label_{name}"
        )

assert len(base) == 926
assert base.subject_id.nunique() == 631

MODELS = list(PATHS)

assert np.isfinite(
    base[MODELS].to_numpy()
).all()

y = base.label.to_numpy(dtype=int)
hadm = base.hadm_id.to_numpy()

prob = {
    name: base[name].to_numpy()
    for name in MODELS
}

# 2. Patient-level clusters
clusters = [
    g.index.to_numpy()
    for _, g in base.groupby("subject_id")
]

N_PATIENTS = len(clusters)

assert N_PATIENTS == 631

print("[Input validation] PASS")
print("Admissions:", len(base))
print("Patients:", N_PATIENTS)
print("Readmissions:", y.sum())

# 3. Metrics
METRICS = [
    "AUROC",
    "AUPRC",
    "Brier",
    "LogLoss",
    "Captured@20",
    "Precision@20",
    "Recall@20"
]

def evaluate(y, p, hadm):

    k = int(np.ceil(len(y) * FRACTION))

    order = np.lexsort((hadm, -p))
    captured = int(y[order[:k]].sum())

    return np.array([
        roc_auc_score(y, p),
        average_precision_score(y, p),
        brier_score_loss(y, p),
        log_loss(y, p, labels=[0, 1]),
        captured,
        captured / k,
        captured / y.sum()
    ], dtype=float)

point = {
    name: evaluate(y, prob[name], hadm)
    for name in MODELS
}

expected_capture = {
    "S5_TabPFN": 86,
    "A7-4_TabPFN": 85,
    "S5_TabM": 87,
    "S5_LogisticRegression": 86,
    "C4_TabPFN": 88
}

for name in MODELS:
    assert point[name][4] == expected_capture[name]

print("[Reference metric validation] PASS")

# 4. Paired cluster bootstrap
rng = np.random.default_rng(SEED)

boot = np.empty((
    N_BOOT,
    len(MODELS),
    len(METRICS)
), dtype=float)

sizes = []

completed = 0
skipped = 0

while completed < N_BOOT:

    sampled = rng.integers(
        0,
        N_PATIENTS,
        size=N_PATIENTS
    )

    idx = np.concatenate([
        clusters[i] for i in sampled
    ])

    yb = y[idx]
    hb = hadm[idx]

    if np.unique(yb).size < 2:
        skipped += 1
        continue

    for j, name in enumerate(MODELS):
        boot[completed, j] = evaluate(
            yb, prob[name][idx], hb
        )

    sizes.append({
        "iteration": completed + 1,
        "admissions": len(idx),
        "readmissions": int(yb.sum()),
        "selected_top20": int(
            np.ceil(len(idx) * FRACTION)
        )
    })

    completed += 1

    if completed % 500 == 0:
        print(
            f"Bootstrap: {completed}/{N_BOOT}",
            flush=True
        )

assert np.isfinite(boot).all()

# 5. Individual confidence intervals
rows = []

for j, name in enumerate(MODELS):

    for m, metric in enumerate(METRICS):

        values = boot[:, j, m]

        lower, upper = np.percentile(
            values, [2.5, 97.5]
        )

        rows.append({
            "model": name,
            "metric": metric,
            "point_estimate": point[name][m],
            "bootstrap_mean": values.mean(),
            "bootstrap_std": values.std(ddof=1),
            "CI_lower": lower,
            "CI_upper": upper
        })

ci = pd.DataFrame(rows)

# 6. Paired difference confidence intervals
ref_idx = MODELS.index(REFERENCE)

differences = []

for j, name in enumerate(MODELS):

    if name == REFERENCE:
        continue

    for m, metric in enumerate(METRICS):

        delta = (
            boot[:, j, m]
            - boot[:, ref_idx, m]
        )

        lower, upper = np.percentile(
            delta, [2.5, 97.5]
        )

        excludes_zero = bool(
            lower > 0 or upper < 0
        )

        lower_is_better = metric in [
            "Brier", "LogLoss"
        ]

        if not excludes_zero:
            direction = "uncertain"
        elif lower_is_better:
            direction = (
                "better" if upper < 0 else "worse"
            )
        else:
            direction = (
                "better" if lower > 0 else "worse"
            )

        differences.append({
            "model": name,
            "reference": REFERENCE,
            "metric": metric,
            "point_delta": (
                point[name][m]
                - point[REFERENCE][m]
            ),
            "bootstrap_mean_delta": delta.mean(),
            "CI_lower": lower,
            "CI_upper": upper,
            "CI_excludes_zero": excludes_zero,
            "direction_vs_reference": direction
        })

diff = pd.DataFrame(differences)

# 7. Save outputs
OUT.mkdir(parents=True)

ci.to_csv(
    OUT / "model_confidence_intervals.csv",
    index=False
)

diff.to_csv(
    OUT / "paired_difference_intervals.csv",
    index=False
)

pd.DataFrame(sizes).to_csv(
    OUT / "bootstrap_sample_sizes.csv",
    index=False
)

np.savez_compressed(
    OUT / "bootstrap_distributions.npz",
    values=boot,
    models=np.array(MODELS),
    metrics=np.array(METRICS)
)

config = {
    "cutoff_hours": 48,
    "split": "validation",
    "bootstrap_unit": "subject_id",
    "paired": True,
    "sampling": "patient_with_replacement",
    "n_patients": N_PATIENTS,
    "n_admissions": len(base),
    "n_bootstrap": N_BOOT,
    "skipped_samples": skipped,
    "bootstrap_seed": SEED,
    "model_seed": 42,
    "confidence_level": 0.95,
    "ci_method": "percentile",
    "top_fraction": FRACTION,
    "top_k_recomputed_per_sample": True,
    "reference_model": REFERENCE,
    "prediction_sources": {
        k: str(v) for k, v in PATHS.items()
    },
    "model_retraining": False,
    "multiple_comparison_adjustment": False,
    "test_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

# 8. Report
print("\n[Model confidence intervals]")

for metric in METRICS:
    print(f"\n[{metric}]")
    print(
        ci.loc[ci.metric.eq(metric), [
            "model", "point_estimate",
            "CI_lower", "CI_upper"
        ]].round(4).to_string(index=False)
    )

print("\n[Paired differences vs S5_TabPFN]")

for metric in METRICS:
    print(f"\n[{metric}]")
    print(
        diff.loc[diff.metric.eq(metric), [
            "model", "point_delta",
            "CI_lower", "CI_upper",
            "CI_excludes_zero",
            "direction_vs_reference"
        ]].round(4).to_string(index=False)
    )

print("\n[Bootstrap sample sizes]")
print(pd.DataFrame(sizes).describe().round(2))

print("\nSaved:", OUT)
print("[ALL BOOTSTRAP ANALYSES COMPLETED]")
