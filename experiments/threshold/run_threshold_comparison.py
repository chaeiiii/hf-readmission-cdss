from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"
TARGET = "readmission_30d_unplanned"
PROBABILITY = "risk_probability"
PREDICTIONS = "multimodal_predictions.csv"
RUN_NAME = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9]{6}")
THRESHOLDS = [percent / 100 for percent in range(5, 51, 5)]
TARGET_RECALLS = (70, 80, 90)


def prediction_path(root, reference_run, explicit_run):
    if explicit_run is not None:
        if not RUN_NAME.fullmatch(explicit_run):
            raise ValueError(f"Expected a timestamped run directory name: {explicit_run}")
        path = root / explicit_run / PREDICTIONS
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    reference = root / reference_run / PREDICTIONS
    if reference.is_file():
        return reference

    candidates = sorted(
        path for path in root.glob(f"*/{PREDICTIONS}")
        if RUN_NAME.fullmatch(path.parent.name) and path.is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No timestamped run contains {PREDICTIONS} under {root}")
    runs = ", ".join(path.parent.name for path in candidates)
    option = "--new-run" if root.name.endswith("_updated") else "--old-run"
    raise ValueError(f"Multiple runs under {root}. Select one with {option}: {runs}")


def read_predictions(path):
    columns = ["model", "hadm_id", TARGET, PROBABILITY]
    try:
        return pd.read_csv(
            path, usecols=columns, dtype={"hadm_id": "string"},
            float_precision="round_trip",
        )
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def select_validation(data, model_key, path):
    selected = data.loc[data["model"].eq(model_key)].copy()
    context = f"{path} [{model_key}]"
    if len(selected) != 1153:
        raise ValueError(f"{context}: expected 1153 rows, found {len(selected)}")
    if selected["hadm_id"].isna().any() or not selected["hadm_id"].is_unique:
        raise ValueError(f"{context}: missing or duplicate hadm_id")
    labels = pd.to_numeric(selected[TARGET], errors="coerce")
    if not labels.isin([0, 1]).all() or labels.sum() != 288:
        raise ValueError(f"{context}: expected binary labels and 288 readmissions")
    probabilities = pd.to_numeric(selected[PROBABILITY], errors="coerce")
    if not probabilities.between(0, 1).all():
        raise ValueError(f"{context}: invalid risk probability")
    selected[TARGET] = labels.astype(int)
    selected[PROBABILITY] = probabilities
    return selected.set_index("hadm_id").sort_index()


def evaluate(labels, probabilities, threshold):
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "intensive_count": int(tp + fp),
        "intensive_ratio": float(predicted.mean()),
        "standard_count": int(tn + fn),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def main():
    parser = ArgumentParser(description="Compare 30-day readmission risk thresholds.")
    parser.add_argument("--old-run", help="Timestamped directory of the original experiment")
    parser.add_argument("--new-run", help="Timestamped directory of the updated experiment")
    args = parser.parse_args()

    old_path = prediction_path(
        RESULTS / "multimodal_comparison", "20261116_105320_393340", args.old_run
    )
    new_path = prediction_path(
        RESULTS / "multimodal_comparison_updated", "20261117_121038_868577", args.new_run
    )
    tabpfn_path = RESULTS / "tabpfn_multimodal" / "tabpfn_multimodal_predictions.csv"
    inputs = {path: read_predictions(path) for path in (old_path, new_path, tabpfn_path)}
    models = {
        "ECG_CatBoost_old": (old_path, "M4_ECG_CatBoost"),
        "All_LightGBM_old": (old_path, "M4_All_LightGBM"),
        "All_CatBoost_new": (new_path, "M4_All_CatBoost"),
        "All_TabPFN_old": (tabpfn_path, "M4_All_TabPFN"),
    }
    threshold_rows = []
    target_rows = []
    reference_labels = None
    for model, (path, key) in models.items():
        data = select_validation(inputs[path], key, path)
        if reference_labels is None:
            reference_labels = data[TARGET]
        elif not data[TARGET].equals(reference_labels):
            raise ValueError(f"{path} [{key}]: validation IDs or labels differ from the original cohort")
        labels = data[TARGET].to_numpy()
        probabilities = data[PROBABILITY].to_numpy()
        print(f"{model} | admissions={len(data)} | readmissions={labels.sum()} | {path}")

        for threshold in THRESHOLDS:
            threshold_rows.append({
                "model": model,
                "threshold": threshold,
                **evaluate(labels, probabilities, threshold),
            })

        positive_scores = np.sort(probabilities[labels == 1])[::-1]
        for percent in TARGET_RECALLS:
            required_tp = (len(positive_scores) * percent + 99) // 100
            # Include every admission tied at the highest threshold meeting the target.
            threshold = float(positive_scores[required_tp - 1])
            metrics = evaluate(labels, probabilities, threshold)
            recall = metrics.pop("recall")
            metrics.pop("f1")
            target_rows.append({
                "model": model,
                "target_recall": percent / 100,
                "threshold": threshold,
                "actual_recall": recall,
                **metrics,
            })

    output_dir = RESULTS / "threshold_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("threshold_metrics.csv", threshold_rows),
        ("target_recall_thresholds.csv", target_rows),
    ):
        output = output_dir / filename
        frame = pd.DataFrame(rows)
        frame.to_csv(output, index=False, encoding="utf-8-sig")
        print(f"\n{frame.round(6).to_string(index=False)}")
        print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
