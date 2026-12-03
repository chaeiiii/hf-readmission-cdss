import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)

ROOT = Path("results/final_test_20261202_111405")
OUT = ROOT / "bootstrap"
N_BOOT = 2000
SEED = 42
THRESHOLD = 0.30

df = pd.read_csv(ROOT / "test_predictions.csv")

assert len(df) == 1212
assert df.subject_id.nunique() == 741
assert df.label.sum() == 309
assert not df.duplicated(["subject_id", "hadm_id"]).any()

y = df.label.to_numpy(dtype=int)
p = df.risk_probability.to_numpy()
hadm = df.hadm_id.to_numpy()

assert np.isfinite(p).all()
assert ((p >= 0) & (p <= 1)).all()

groups = list(
    df.groupby("subject_id", sort=True).indices.values()
)

n_patients = len(groups)

def evaluate(indices):
    yy = y[indices]
    pp = p[indices]
    hh = hadm[indices]

    if len(np.unique(yy)) != 2:
        return None

    k = int(np.ceil(len(yy) * 0.20))

    rank = np.lexsort((hh, -pp))
    captured = yy[rank[:k]].sum()

    selected = pp >= THRESHOLD

    tn, fp, fn, tp = confusion_matrix(
        yy, selected, labels=[0, 1]
    ).ravel()

    def div(a, b):
        return a / b if b else np.nan

    return {
        "AUROC": roc_auc_score(yy, pp),
        "AUPRC": average_precision_score(yy, pp),
        "Brier": brier_score_loss(yy, pp),
        "LogLoss": log_loss(yy, pp),
        "Precision@20": captured / k,
        "Recall@20": captured / yy.sum(),
        "Lift@20": (captured / k) / yy.mean(),
        "SelectedRate@0.30": selected.mean(),
        "Precision@0.30": div(tp, tp + fp),
        "Recall@0.30": div(tp, tp + fn),
        "Specificity@0.30": div(tn, tn + fp),
        "NPV@0.30": div(tn, tn + fn),
        "F1@0.30": div(2 * tp, 2 * tp + fp + fn),
        "Accuracy@0.30": (tp + tn) / len(yy),
        "Prevalence": yy.mean(),
        "MeanPrediction": pp.mean(),
    }

point = evaluate(np.arange(len(df)))

reference = (
    pd.read_csv(ROOT / "metrics.csv")
    .set_index("split")
    .loc["test"]
)

for metric in [
    "AUROC", "AUPRC", "Brier",
    "Precision@20", "Recall@20",
    "Precision@0.30", "Recall@0.30",
]:
    np.testing.assert_allclose(
        point[metric],
        reference[metric],
        atol=1e-8,
        rtol=0,
    )

print("[Point estimate reproduction] PASS")

rng = np.random.default_rng(SEED)

results = []

for i in range(N_BOOT):

    sampled_patients = rng.integers(
        0, n_patients, size=n_patients
    )

    indices = np.concatenate([
        groups[j] for j in sampled_patients
    ])

    result = evaluate(indices)

    if result is not None:
        results.append({
            "iteration": i + 1,
            "n_admissions": len(indices),
            **result,
        })

    if (i + 1) % 500 == 0:
        print(f"[Bootstrap] {i + 1}/{N_BOOT}")

boot = pd.DataFrame(results)

assert len(boot) >= N_BOOT * 0.99

rows = []

for metric, estimate in point.items():

    values = boot[metric].dropna()

    rows.append({
        "metric": metric,
        "estimate": estimate,
        "ci_lower_95": values.quantile(0.025),
        "ci_upper_95": values.quantile(0.975),
        "bootstrap_mean": values.mean(),
        "bootstrap_std": values.std(),
        "valid_replicates": len(values),
    })

summary = pd.DataFrame(rows)

OUT.mkdir(parents=True, exist_ok=False)

boot.to_csv(
    OUT / "bootstrap_replicates.csv",
    index=False,
)

summary.to_csv(
    OUT / "bootstrap_95ci.csv",
    index=False,
)

config = {
    "method": "patient_cluster_bootstrap",
    "n_bootstrap": N_BOOT,
    "valid_replicates": len(boot),
    "n_patients": n_patients,
    "n_admissions": len(df),
    "seed": SEED,
    "confidence_level": 0.95,
    "ci_method": "percentile",
    "threshold": THRESHOLD,
    "model_refitted": False,
    "model_reinferred": False,
}

(OUT / "bootstrap_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Final Test performance with 95% CI]")

print(
    summary[
        [
            "metric",
            "estimate",
            "ci_lower_95",
            "ci_upper_95",
            "valid_replicates",
        ]
    ].round(6).to_string(index=False)
)

print("\nOutput:", OUT)
print("[ALL CHECKS] PASS")
