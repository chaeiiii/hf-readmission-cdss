import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import gc
import json

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier
from tabpfn.model_loading import load_fitted_tabpfn_model

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from run_tabpfn import load_split, make_features, evaluate
from run_tabpfn_multimodal import (
    ECG, CXR, ECHO, NUMERIC_EXTRA,
    CATEGORICAL_EXTRA, predict_positive_batched,
)

DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "tabpfn_multimodal"

TARGET = "readmission_30d_unplanned"
SEED = 42
RATIOS = [0.25, 0.50, 0.75, 1.00]

MODEL_PATH = OUT / "M4_All_TabPFN.tabpfn_fit"
FEATURES_PATH = OUT / "M4_All_TabPFN_features.json"

METRICS_PATH = OUT / "tabpfn_sample_size_metrics.csv"
PREDICTIONS_PATH = OUT / "tabpfn_sample_size_predictions.csv"


def prepare_data():
    clinical = pd.read_csv(DATA / "hf_baseline_merged.csv")
    multimodal = pd.read_csv(DATA / "hf_multimodal_features.csv")
    split = pd.read_csv(DATA / "hf_split_index.csv")

    assert len(clinical) == 8077
    assert len(multimodal) == 8077
    assert clinical["hadm_id"].is_unique
    assert multimodal["hadm_id"].is_unique

    keys = ["subject_id", "hadm_id"]
    assert clinical[keys].notna().all().all()
    assert multimodal[keys].notna().all().all()

    data = clinical.merge(
        multimodal[["hadm_id"] + ECG + CXR + ECHO],
        on="hadm_id",
        how="left",
        validate="one_to_one",
    )

    df = load_split(data, split)
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "validation"].copy()

    assert len(train) == 5705
    assert len(val) == 1153
    assert set(train.subject_id).isdisjoint(set(val.subject_id))

    X_train, train_features = make_features(train, "M4")
    X_val, val_features = make_features(val, "M4")

    assert train_features == val_features
    assert len(train_features) == 54
    assert X_train.index.equals(train.index)
    assert X_val.index.equals(val.index)

    for col in ECG + CXR + ECHO:
        if col in NUMERIC_EXTRA:
            X_train[col] = pd.to_numeric(
                train[col], errors="raise"
            ).astype(float)
            X_val[col] = pd.to_numeric(
                val[col], errors="raise"
            ).astype(float)

        elif col in CATEGORICAL_EXTRA:
            X_train[col] = (
                train[col].astype("string")
                .fillna("Unknown").astype(str)
            )
            X_val[col] = (
                val[col].astype("string")
                .fillna("Unknown").astype(str)
            )

    assert X_train.shape[1] == 66
    assert X_val.shape[1] == 66
    assert X_train.columns.tolist() == X_val.columns.tolist()

    y_train = train[TARGET].astype(int)
    y_val = val[TARGET].astype(int)

    return train, val, X_train, X_val, y_train, y_val


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 필요합니다.")

    train, val, X_train, X_val, y_train, y_val = prepare_data()

    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError("저장된 최종 모델 또는 변수 파일이 없습니다.")

    saved_columns = json.loads(
        FEATURES_PATH.read_text(encoding="utf-8")
    )
    assert saved_columns == X_train.columns.tolist()

    patients = np.sort(train["subject_id"].unique())
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(patients)

    metrics = []
    predictions = []

    for ratio in RATIOS:
        n_patients = int(len(patients) * ratio)
        selected = shuffled[:n_patients]
        mask = train["subject_id"].isin(selected)

        X_subset = X_train.loc[mask]
        y_subset = y_train.loc[mask]

        assert y_subset.nunique() == 2

        print(f"\n[Train {ratio:.0%}]")
        print("환자:", n_patients)
        print("입원:", len(X_subset))
        print("재입원율:", round(y_subset.mean(), 4))

        if ratio == 1.00:
            print("저장된 최종 모델 재사용")
            model = load_fitted_tabpfn_model(
                MODEL_PATH, device="cuda"
            )
        else:
            model = TabPFNClassifier(
                device="cuda",
                n_estimators=4,
                random_state=SEED,
                fit_mode="low_memory",
                memory_saving_mode="auto",
            )
            model.fit(X_subset, y_subset.to_numpy())

        positive_index = list(model.classes_).index(1)
        prob = predict_positive_batched(
            model, X_val, positive_index
        )

        model_name = f"M4_All_{int(ratio * 100)}pct_TabPFN"
        result = evaluate(
            y_val.to_numpy(), prob, model_name
        )

        result["model"] = model_name
        result["train_ratio"] = ratio
        result["train_patients"] = n_patients
        result["train_admissions"] = len(X_subset)
        result["train_readmission_rate"] = y_subset.mean()

        metrics.append(result)

        predictions.append(pd.DataFrame({
            "model": model_name,
            "subject_id": val["subject_id"].to_numpy(),
            "hadm_id": val["hadm_id"].to_numpy(),
            TARGET: y_val.to_numpy(),
            "risk_probability": prob,
        }))

        print(
            f"AUROC={result['AUROC']:.4f} "
            f"AUPRC={result['AUPRC']:.4f} "
            f"Brier={result['Brier_Score']:.4f}"
        )

        pd.DataFrame(metrics).to_csv(
            METRICS_PATH, index=False, encoding="utf-8-sig"
        )
        pd.concat(predictions, ignore_index=True).to_csv(
            PREDICTIONS_PATH, index=False, encoding="utf-8-sig"
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n[학습 표본 크기별 최종 성능]")
    print(
        pd.DataFrame(metrics)[[
            "train_ratio", "train_patients",
            "train_admissions", "AUROC",
            "AUPRC", "Brier_Score"
        ]].to_string(index=False)
    )

    print("\n결과 저장 완료:", OUT)


def run_seed_experiments():
    train, val, X_train, X_val, y_train, y_val = prepare_data()

    # 기존 Seed 42 실험 결과 재사용
    old_metrics_path = OUT / "tabpfn_sample_size_metrics.csv"
    old_preds_path = OUT / "tabpfn_sample_size_predictions.csv"

    if not old_metrics_path.exists() or not old_preds_path.exists():
        raise FileNotFoundError("기존 Seed 42 실험 결과가 없습니다.")

    old_metrics = pd.read_csv(old_metrics_path)
    old_predictions = pd.read_csv(old_preds_path)

    assert len(old_metrics) == 4
    assert len(old_predictions) == 4 * len(val)
    assert set(np.round(old_metrics["train_ratio"], 2)) == {
        0.25, 0.50, 0.75, 1.00
    }

    # 최종 모델과 입력 변수 구성 확인
    saved_columns = json.loads(
        FEATURES_PATH.read_text(encoding="utf-8")
    )
    assert saved_columns == X_train.columns.tolist()

    old_metrics["sample_seed"] = 42
    old_predictions["sample_seed"] = 42

    metric_records = old_metrics.to_dict("records")
    prediction_frames = [old_predictions]

    patients = np.sort(train["subject_id"].unique())
    assert len(patients) == 3464
    assert X_train.index.equals(train.index)

    sample_seeds = [7, 21, 123, 2026]
    ratios = [0.25, 0.50, 0.75]

    metrics_out = OUT / "tabpfn_sample_size_seed_metrics.csv"
    predictions_out = OUT / "tabpfn_sample_size_seed_predictions.csv"
    summary_out = OUT / "tabpfn_sample_size_seed_summary.csv"

    for sample_seed in sample_seeds:
        rng = np.random.default_rng(sample_seed)
        shuffled = rng.permutation(patients)

        for ratio in ratios:
            n_patients = int(len(patients) * ratio)
            selected = shuffled[:n_patients]

            mask = train["subject_id"].isin(selected)
            X_subset = X_train.loc[mask]
            y_subset = y_train.loc[mask]

            assert X_subset.shape[1] == 66
            assert y_subset.nunique() == 2
            assert train.loc[mask, "subject_id"].nunique() == n_patients

            print(f"\n[Seed {sample_seed} | Train {ratio:.0%}]")
            print("환자:", n_patients)
            print("입원:", len(X_subset))
            print("재입원율:", round(y_subset.mean(), 4))

            model = TabPFNClassifier(
                device="cuda",
                n_estimators=4,
                random_state=SEED,  # 모델 Seed는 42로 고정
                fit_mode="low_memory",
                memory_saving_mode="auto",
            )

            model.fit(X_subset, y_subset.to_numpy())

            positive_index = list(model.classes_).index(1)
            prob = predict_positive_batched(
                model, X_val, positive_index
            )

            model_name = (
                f"M4_All_{int(ratio * 100)}pct_"
                f"seed{sample_seed}_TabPFN"
            )

            result = evaluate(
                y_val.to_numpy(), prob, model_name
            )

            result.update({
                "model": model_name,
                "sample_seed": sample_seed,
                "train_ratio": ratio,
                "train_patients": n_patients,
                "train_admissions": len(X_subset),
                "train_readmission_rate": y_subset.mean(),
            })

            metric_records.append(result)

            prediction_frames.append(pd.DataFrame({
                "model": model_name,
                "sample_seed": sample_seed,
                "subject_id": val["subject_id"].to_numpy(),
                "hadm_id": val["hadm_id"].to_numpy(),
                TARGET: y_val.to_numpy(),
                "risk_probability": prob,
            }))

            print(
                f"AUROC={result['AUROC']:.4f} "
                f"AUPRC={result['AUPRC']:.4f} "
                f"Brier={result['Brier_Score']:.4f}"
            )

            # 실험별 결과 저장
            pd.DataFrame(metric_records).to_csv(
                metrics_out, index=False, encoding="utf-8-sig"
            )
            pd.concat(prediction_frames, ignore_index=True).to_csv(
                predictions_out, index=False, encoding="utf-8-sig"
            )

            del model
            gc.collect()
            torch.cuda.empty_cache()

    # 비율별 평균 및 표준편차
    metrics_df = pd.DataFrame(metric_records)

    summary = metrics_df.groupby("train_ratio").agg(
        n_runs=("AUROC", "count"),
        AUROC_mean=("AUROC", "mean"),
        AUROC_std=("AUROC", "std"),
        AUPRC_mean=("AUPRC", "mean"),
        AUPRC_std=("AUPRC", "std"),
        Brier_mean=("Brier_Score", "mean"),
        Brier_std=("Brier_Score", "std"),
    ).reset_index()

    summary.to_csv(
        summary_out, index=False, encoding="utf-8-sig"
    )

    print("\n[Seed별 반복 실험 요약]")
    print(summary.round(4).to_string(index=False))
    print("\n결과 저장 완료:", OUT)


if __name__ == "__main__":
    run_seed_experiments()
