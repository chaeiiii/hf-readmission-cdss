"""Summarize ECG/CXR embedding experiments and compare top-20 selections."""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "embedding_comparison"

KEYS = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

SETTINGS = {
    "ECG": {
        "folder": ROOT / "results/ecg_waveform",
        "n": 971,
        "positive": 239,
        "k": 195,
        "models": [
            "E1", "E2",
            "E3_PCA16", "E3_PCA32", "E3_PCA64",
            "E3_PCA128", "E3_PCA256", "E3_Raw1024",
            "E4_PCA32", "E4_PCA64",
            "E5_PCA32", "E5_PCA64",
            "E6_Baseline", "E6_PCA32", "E6_PCA64",
        ],
        "pairs": [
            ("E1", "E2"),
            ("E1", "E4_PCA32"),
            ("E1", "E4_PCA64"),
            ("E2", "E5_PCA32"),
            ("E2", "E5_PCA64"),
            ("E6_Baseline", "E6_PCA32"),
            ("E6_Baseline", "E6_PCA64"),
        ],
    },
    "CXR": {
        "folder": ROOT / "results/cxr_image",
        "n": 454,
        "positive": 122,
        "k": 91,
        "models": [
            "C1", "C2",
            "C3_PCA8", "C3_PCA16", "C3_PCA32",
            "C3_PCA64", "C3_PCA128", "C3_PCA256",
            "C3_Raw1024",
            "C4_PCA32", "C4_PCA256",
            "C5_PCA32", "C5_PCA256",
            "C6_Baseline", "C6_PCA32", "C6_PCA256",
        ],
        "pairs": [
            ("C1", "C2"),
            ("C1", "C4_PCA32"),
            ("C1", "C4_PCA256"),
            ("C2", "C5_PCA32"),
            ("C2", "C5_PCA256"),
            ("C6_Baseline", "C6_PCA32"),
            ("C6_Baseline", "C6_PCA256"),
            ("C2", "C6_Baseline"),
        ],
    },
}


def select_top(p, hadm_ids, k):
    order = np.lexsort((hadm_ids, -p))

    mask = np.zeros(len(p), dtype=bool)
    mask[order[:k]] = True

    return mask


def compare_pair(modality, base, candidate, a, b, k):

    pd.testing.assert_frame_equal(
        a[KEYS + [TARGET]].reset_index(drop=True),
        b[KEYS + [TARGET]].reset_index(drop=True),
        check_dtype=False
    )

    y = a[TARGET].to_numpy(dtype=int)
    ids = a["hadm_id"].to_numpy()

    pa = a["risk_probability"].to_numpy()
    pb = b["risk_probability"].to_numpy()

    sa = select_top(pa, ids, k)
    sb = select_top(pb, ids, k)

    common = sa & sb
    added = ~sa & sb
    removed = sa & ~sb
    union = sa | sb

    captured_a = int(y[sa].sum())
    captured_b = int(y[sb].sum())

    gained = int(y[added].sum())
    lost = int(y[removed].sum())

    assert sa.sum() == sb.sum() == k
    assert added.sum() == removed.sum()
    assert captured_b - captured_a == gained - lost

    diff = np.abs(pb - pa)

    return {
        "modality": modality,
        "baseline": base,
        "candidate": candidate,
        "validation_samples": len(y),
        "validation_readmissions": int(y.sum()),
        "selected_each": k,
        "common_selected": int(common.sum()),
        "newly_selected": int(added.sum()),
        "removed_selected": int(removed.sum()),
        "retention_pct": common.sum() / k * 100,
        "jaccard": common.sum() / union.sum(),
        "baseline_captured": captured_a,
        "candidate_captured": captured_b,
        "newly_captured_readmissions": gained,
        "lost_readmissions": lost,
        "net_captured_change": captured_b - captured_a,
        "baseline_precision": captured_a / k,
        "candidate_precision": captured_b / k,
        "baseline_recall": captured_a / y.sum(),
        "candidate_recall": captured_b / y.sum(),
        "spearman": float(spearmanr(pa, pb).statistic),
        "probability_mae": float(diff.mean()),
        "probability_median_abs_diff": float(np.median(diff)),
        "probability_p95_abs_diff": float(np.quantile(diff, 0.95)),
        "probability_max_abs_diff": float(diff.max()),
    }


def main():

    metrics_path = OUT / "all_embedding_metrics.csv"
    paired_path = OUT / "paired_selection_comparison.csv"

    for path in [metrics_path, paired_path]:
        if path.exists():
            raise FileExistsError(path)

    all_metrics = []
    comparisons = []

    for modality, cfg in SETTINGS.items():

        predictions = {}
        captured = {}
        reference = None

        for name in cfg["models"]:

            metric = pd.read_csv(
                cfg["folder"] / f"{name}_metrics.csv"
            )

            pred = pd.read_csv(
                cfg["folder"] / f"{name}_predictions.csv"
            )

            assert len(metric) == 1
            assert len(pred) == cfg["n"]
            assert not pred.duplicated(KEYS).any()
            assert pred[TARGET].isin([0, 1]).all()
            assert pred[TARGET].sum() == cfg["positive"]

            p = pred["risk_probability"].to_numpy()

            assert np.isfinite(p).all()
            assert ((p >= 0) & (p <= 1)).all()

            current = pred[KEYS + [TARGET]].reset_index(drop=True)

            if reference is None:
                reference = current
            else:
                pd.testing.assert_frame_equal(
                    reference, current, check_dtype=False
                )

            row = metric.iloc[0].to_dict()
            row["modality"] = modality
            row["experiment"] = name
            row["validation_samples"] = len(pred)
            row["validation_readmissions"] = cfg["positive"]

            all_metrics.append(row)
            predictions[name] = pred
            captured[name] = int(row["Captured@20"])

        for base, candidate in cfg["pairs"]:

            result = compare_pair(
                modality,
                base,
                candidate,
                predictions[base],
                predictions[candidate],
                cfg["k"]
            )

            assert result["baseline_captured"] == captured[base]
            assert result["candidate_captured"] == captured[candidate]

            comparisons.append(result)

    metrics = pd.DataFrame(all_metrics)
    paired = pd.DataFrame(comparisons)

    assert len(metrics) == 31
    assert len(paired) == 15

    assert not metrics.duplicated(
        ["modality", "experiment"]
    ).any()

    assert not paired.duplicated(
        ["modality", "baseline", "candidate"]
    ).any()

    OUT.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(metrics_path, index=False, mode="x")
    paired.to_csv(paired_path, index=False, mode="x")

    print("[Integrated model results]")
    print(metrics.groupby("modality").size())
    print("Total models:", len(metrics))

    cols = [
        "modality",
        "baseline",
        "candidate",
        "common_selected",
        "newly_selected",
        "removed_selected",
        "retention_pct",
        "jaccard",
        "baseline_captured",
        "candidate_captured",
        "newly_captured_readmissions",
        "lost_readmissions",
        "net_captured_change",
        "spearman",
        "probability_mae",
    ]

    print("\n[Paired selection comparison]")
    print(paired[cols].round(4).to_string(index=False))

    print("\nTotal comparisons:", len(paired))

    print("Saved:", metrics_path)
    print("Saved:", paired_path)

    print("\nIntegrated analysis: PASS")


if __name__ == "__main__":
    main()
