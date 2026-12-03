"""E1: compare M4 and M4_All CatBoost with nine last-minus-first lab features."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/threshold"))

from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.metadata
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from run_tabpfn import (
    CATEGORICAL, COMORBIDITY, LAB_FIRST_LAST, LAB_NAMES, M0_NUMERIC,
    MISSING, TARGET, load_split, make_features,
)
from run_threshold_comparison import evaluate

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
KEYS = ["subject_id", "hadm_id"]
EXTRA_NUMERIC = [
    "heart_rate", "qrs_duration", "qtc_bazett",
    "echo_lvef", "echo_lvedd", "echo_la_dimen",
]
EXTRA_CATEGORICAL = [
    "ecg_af_status", "ecg_lbbb_status", "ecg_lvh_status",
    "cxr_cardiomegaly", "cxr_pleural_effusion", "cxr_edema",
]
PARAMETERS = dict(
    iterations=500, learning_rate=0.05, depth=5, l2_leaf_reg=3.0,
    loss_function="Logloss", random_seed=42, thread_count=4,
    task_type="CPU", nan_mode="Min", verbose=False, allow_writing_files=False,
)


def inputs(frame):
    features, _ = make_features(frame, "M4")
    numeric = M0_NUMERIC + COMORBIDITY + LAB_FIRST_LAST + MISSING
    # Match the original CatBoost experiment's feature order and numeric types.
    features = features[numeric + CATEGORICAL].copy()
    for column in numeric:
        features[column] = features[column].astype(float)
    for column in EXTRA_NUMERIC:
        features[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
    for column in EXTRA_CATEGORICAL:
        features[column] = frame[column].astype("string").fillna("Unknown").astype(str)
    for lab in LAB_NAMES:
        first, last = features[f"{lab}_first"], features[f"{lab}_last"]
        delta = last - first
        if not delta.isna().equals(first.isna() | last.isna()):
            raise ValueError(f"{lab}: unexpected delta missingness")
        features[f"{lab}_delta"] = delta
    if np.isinf(features.select_dtypes(include="number").to_numpy()).any():
        raise ValueError("Infinite feature value")
    return features, numeric


def main():
    paths = {
        "clinical": DATA / "hf_baseline_merged.csv",
        "split": DATA / "hf_split_index.csv",
        "multimodal": DATA / "hf_multimodal_features.csv",
    }
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    clinical, split, multimodal = (frames[name] for name in paths)
    for name, frame in frames.items():
        if len(frame) != 8077 or not frame.hadm_id.is_unique or frame[KEYS].isna().any().any():
            raise ValueError(f"{name}: cohort IDs invalid")
        expected = clinical[KEYS].sort_values("hadm_id").reset_index(drop=True)
        actual = frame[KEYS].sort_values("hadm_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, actual)
    if not clinical[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid labels")
    data = clinical.merge(
        multimodal[KEYS + EXTRA_NUMERIC + EXTRA_CATEGORICAL],
        on=KEYS, how="left", validate="one_to_one",
    )
    assigned = load_split(data, split)
    train = assigned.loc[assigned.split.eq("train")].copy()
    val = assigned.loc[assigned.split.eq("validation")].copy()
    train_features, numeric = inputs(train)
    val_features, _ = inputs(val)
    labels = val[TARGET].to_numpy(dtype=int)
    deltas = [f"{lab}_delta" for lab in LAB_NAMES]
    missingness = []
    for name, features in (("train", train_features), ("validation", val_features)):
        for delta in deltas:
            missingness.append(dict(
                split=name, feature=delta, missing=int(features[delta].isna().sum()),
                total=len(features),
            ))
    output = ROOT / "results" / "lab_delta_comparison" / datetime.now(
        ZoneInfo("Asia/Seoul")
    ).strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    metrics, predictions, targets, configurations, reproduction = [], [], [], {}, []
    historical = pd.read_csv(
        ROOT / "results/multimodal_comparison/20261116_105320_393340/multimodal_predictions.csv",
        float_precision="round_trip",
    )
    for variant in ("M4", "M4_All"):
        nums = numeric + (EXTRA_NUMERIC if variant == "M4_All" else [])
        cats = CATEGORICAL + (EXTRA_CATEGORICAL if variant == "M4_All" else [])
        for with_delta in (False, True):
            name = f"{variant}{'_delta' if with_delta else ''}_CatBoost"
            columns = nums + cats + (deltas if with_delta else [])
            expected_count = (66 if variant == "M4_All" else 54) + 9 * with_delta
            if len(columns) != expected_count:
                raise ValueError("Unexpected feature count")
            print(f"Training {name}, features={len(columns)}", flush=True)
            model = CatBoostClassifier(**PARAMETERS)
            model.fit(train_features[columns], train[TARGET], cat_features=cats)
            probability = model.predict_proba(val_features[columns])[:, list(model.classes_).index(1)]
            if not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
                raise ValueError("Invalid predictions")
            metrics.append(dict(
                model=name, input_columns=len(columns),
                AUROC=roc_auc_score(labels, probability),
                AUPRC=average_precision_score(labels, probability),
                Brier_Score=brier_score_loss(labels, probability),
                **evaluate(labels, probability, 0.5),
            ))
            pred = val[KEYS + [TARGET]].copy()
            pred.insert(0, "model", name)
            pred["risk_probability"] = probability
            predictions.append(pred)
            configurations[name] = dict(features=columns, categorical=cats)
            if not with_delta:
                old_name = "M4_Baseline_CatBoost" if variant == "M4" else "M4_All_CatBoost"
                old = historical.loc[historical.model.eq(old_name)].set_index("hadm_id").sort_index()
                new = pred.set_index("hadm_id").sort_index()
                pd.testing.assert_series_equal(old[TARGET], new[TARGET])
                reproduction.append(dict(
                    model=name,
                    max_abs_probability_difference=float(np.max(np.abs(
                        old.risk_probability.to_numpy() - new.risk_probability.to_numpy()
                    ))),
                ))
            positive = np.sort(probability[labels == 1])[::-1]
            for percent in (70, 80, 90):
                required = (len(positive) * percent + 99) // 100
                threshold = float(positive[required - 1])
                result = evaluate(labels, probability, threshold)
                if result["TP"] < required or np.sum((probability > threshold) & (labels == 1)) >= required:
                    raise ValueError("Target recall threshold is not maximal")
                targets.append(dict(
                    model=name, target_recall=percent / 100, threshold=threshold, **result,
                ))
            print(json.dumps(metrics[-1]), flush=True)

    metric_frame = pd.DataFrame(metrics)
    target_frame = pd.DataFrame(targets)
    comparison = []
    for variant in ("M4", "M4_All"):
        before = metric_frame.set_index("model").loc[f"{variant}_CatBoost"]
        after = metric_frame.set_index("model").loc[f"{variant}_delta_CatBoost"]
        row = dict(variant=variant)
        for key in ("AUROC", "AUPRC", "Brier_Score"):
            row[f"{key}_before"] = before[key]
            row[f"{key}_after"] = after[key]
            row[f"{key}_change"] = after[key] - before[key]
        comparison.append(row)
    for filename, frame in (
        ("metrics.csv", metric_frame), ("predictions.csv", pd.concat(predictions, ignore_index=True)),
        ("target_recall_thresholds.csv", target_frame),
        ("comparison.csv", pd.DataFrame(comparison)),
        ("delta_missingness.csv", pd.DataFrame(missingness)),
        ("baseline_reproduction.csv", pd.DataFrame(reproduction)),
    ):
        frame.to_csv(output / filename, index=False, encoding="utf-8-sig")
    manifest = dict(
        status="completed", experiment="E1 last minus first", parameters=PARAMETERS,
        configurations=configurations, multimodal_version="original",
        split_counts={"train": 5705, "validation": 1153, "test": 1219},
        test_evaluated=False, delta_missing="NaN if either endpoint is missing",
        AUPRC="sklearn average_precision_score", early_stopping=False,
        input_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
        code_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__), ROOT / "experiments/run_tabpfn.py",
            ROOT / "experiments/threshold/run_threshold_comparison.py",
        )},
        versions={name: importlib.metadata.version(name) for name in (
            "catboost", "numpy", "pandas", "scikit-learn",
        )},
    )
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(comparison).to_string(index=False))
    print(target_frame[["model", "target_recall", "intensive_count", "precision"]].to_string(index=False))
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()

