from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"

SOURCE = RES / "structured_48h_fp32_01/predictions/S5.csv"
OUT = RES / "calibration_48h_01"

SEED = 42
N_SPLITS = 5
N_BINS = 10
EPS = 1e-6
TOP_K = 186

assert not OUT.exists()

# 1. Load existing predictions
df = pd.read_csv(SOURCE)

K = ["subject_id", "hadm_id"]

assert len(df) == 926
assert df.subject_id.nunique() == 631
assert df.label.sum() == 248
assert not df.duplicated(K).any()
assert df.risk_probability.between(0, 1).all()

y = df.label.to_numpy(dtype=int)
p = df.risk_probability.to_numpy(dtype=float)
groups = df.subject_id.to_numpy()
hadm = df.hadm_id.to_numpy()

assert np.isfinite(p).all()

def logit(p):
    p = np.clip(p, EPS, 1-EPS)
    return np.log(p / (1-p)).reshape(-1, 1)

print("[Input validation] PASS")

# 2. Patient-grouped calibration CV
cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

predictions = {
    "Original": p.copy(),
    "Platt": np.full(len(df), np.nan),
    "Isotonic": np.full(len(df), np.nan)
}

fold_id = np.full(len(df), -1, dtype=int)
fold_rows = []

for fold, (tr, va) in enumerate(
    cv.split(p.reshape(-1, 1), y, groups),
    1
):

    assert not set(groups[tr]).intersection(
        groups[va]
    )

    assert np.unique(y[tr]).size == 2
    assert np.unique(y[va]).size == 2

    # Platt scaling on original probability logits
    platt = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000
    )

    platt.fit(logit(p[tr]), y[tr])

    predictions["Platt"][va] = (
        platt.predict_proba(logit(p[va]))[:, 1]
    )

    # Non-parametric monotonic calibration
    isotonic = IsotonicRegression(
        y_min=0,
        y_max=1,
        out_of_bounds="clip"
    )

    isotonic.fit(p[tr], y[tr])

    predictions["Isotonic"][va] = (
        isotonic.predict(p[va])
    )

    assert (fold_id[va] == -1).all()
    fold_id[va] = fold

    fold_rows.append({
        "fold": fold,
        "fit_admissions": len(tr),
        "evaluation_admissions": len(va),
        "fit_patients": len(set(groups[tr])),
        "evaluation_patients": len(set(groups[va])),
        "evaluation_readmissions": int(y[va].sum())
    })

assert (fold_id > 0).all()

for name, z in predictions.items():
    assert np.isfinite(z).all()
    assert ((z >= 0) & (z <= 1)).all()

print("[Patient-grouped calibration CV] PASS")

# 3. Expected calibration error
def ece(y, p):

    bins = np.linspace(0, 1, N_BINS + 1)

    ids = np.clip(
        np.digitize(p, bins[1:-1]),
        0, N_BINS-1
    )

    value = 0.0

    for b in range(N_BINS):
        mask = ids == b

        if mask.any():
            value += (
                mask.mean()
                * abs(y[mask].mean() - p[mask].mean())
            )

    return float(value)

# 4. Calibration intercept and slope
def calibration_parameters(y, p):

    x = logit(p)

    reg = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000
    )

    reg.fit(x, y)

    return (
        float(reg.intercept_[0]),
        float(reg.coef_[0, 0])
    )

# 5. Top-20 selection
def select_top20(p):

    order = np.lexsort((hadm, -p))

    selected = np.zeros(len(p), dtype=bool)
    selected[order[:TOP_K]] = True

    return selected

reference_selected = select_top20(p)

assert y[reference_selected].sum() == 86

# 6. Compare calibration methods
metrics = []
curves = []

for name, z in predictions.items():

    intercept, slope = calibration_parameters(y, z)

    selected = select_top20(z)

    captured = int(y[selected].sum())

    metrics.append({
        "method": name,
        "AUROC": roc_auc_score(y, z),
        "AUPRC": average_precision_score(y, z),
        "Brier": brier_score_loss(y, z),
        "LogLoss": log_loss(
            y, np.clip(z, EPS, 1-EPS)
        ),
        "ECE": ece(y, z),
        "Calibration_intercept": intercept,
        "Calibration_slope": slope,
        "Mean_probability": z.mean(),
        "Observed_rate": y.mean(),
        "Mean_bias": z.mean() - y.mean(),
        "Captured@20": captured,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / y.sum(),
        "Overlap_with_original": int(
            (selected & reference_selected).sum()
        )
    })

    observed, predicted = calibration_curve(
        y,
        z,
        n_bins=N_BINS,
        strategy="quantile"
    )

    for i, (a, b) in enumerate(
        zip(predicted, observed), 1
    ):
        curves.append({
            "method": name,
            "bin": i,
            "mean_predicted_probability": a,
            "observed_readmission_rate": b
        })

metrics = pd.DataFrame(metrics)
curves = pd.DataFrame(curves)

# 7. Compare raw probability thresholds
thresholds = []

for name, z in predictions.items():

    for threshold in np.arange(.15, .51, .025):

        selected = z >= threshold

        tp = int(y[selected].sum())
        fp = int(selected.sum() - tp)
        fn = int(y.sum() - tp)
        tn = int((y == 0).sum() - fp)

        thresholds.append({
            "method": name,
            "threshold": round(float(threshold), 3),
            "selected": int(selected.sum()),
            "selected_pct": selected.mean(),
            "captured": tp,
            "precision": (
                tp / (tp + fp)
                if tp + fp else np.nan
            ),
            "recall": tp / (tp + fn),
            "specificity": tn / (tn + fp)
        })

thresholds = pd.DataFrame(thresholds)

# 8. Capacity-based selection
capacity = []

for name, z in predictions.items():

    order = np.lexsort((hadm, -z))

    for fraction in [.10, .15, .20, .25, .30]:

        k = int(np.ceil(len(df) * fraction))

        captured = int(y[order[:k]].sum())

        capacity.append({
            "method": name,
            "top_fraction": fraction,
            "selected": k,
            "captured": captured,
            "precision": captured / k,
            "recall": captured / y.sum(),
            "boundary_probability": z[order[k-1]]
        })

capacity = pd.DataFrame(capacity)

# 9. Save analysis outputs
OUT.mkdir(parents=True)

metrics.to_csv(
    OUT / "calibration_metrics.csv",
    index=False
)

curves.to_csv(
    OUT / "calibration_curve.csv",
    index=False
)

thresholds.to_csv(
    OUT / "threshold_metrics.csv",
    index=False
)

capacity.to_csv(
    OUT / "capacity_metrics.csv",
    index=False
)

pd.DataFrame(fold_rows).to_csv(
    OUT / "cv_fold_summary.csv",
    index=False
)

oof = df[K + ["label"]].copy()
oof["calibration_fold"] = fold_id

for name, z in predictions.items():
    oof[name] = z

oof.to_csv(
    OUT / "calibration_oof_predictions.csv",
    index=False
)

config = {
    "model": "S5_TabPFN",
    "cutoff_hours": 48,
    "model_seed": 42,
    "calibration_cv_seed": SEED,
    "calibration_cv_folds": N_SPLITS,
    "grouping": "subject_id",
    "calibration_methods": list(predictions),
    "ece_bins": N_BINS,
    "ece_strategy": "uniform",
    "curve_strategy": "quantile",
    "logloss_clip": EPS,
    "model_retrained": False,
    "final_calibrator_fitted": False,
    "test_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

# 10. Report
print("\n[Calibration CV folds]")
print(pd.DataFrame(fold_rows).to_string(index=False))

print("\n[Calibration comparison]")
print(metrics.round(4).to_string(index=False))

print("\n[Calibration curve]")
print(curves.round(4).to_string(index=False))

print("\n[Fixed threshold 0.30]")
print(
    thresholds.loc[
        thresholds.threshold.eq(.30)
    ].round(4).to_string(index=False)
)

print("\n[Capacity comparison]")
print(capacity.round(4).to_string(index=False))

print("\nSaved:", OUT)
print("[ALL CALIBRATION ANALYSES COMPLETED]")
