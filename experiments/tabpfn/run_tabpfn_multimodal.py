"""TabPFN M4 멀티모달 Validation 비교 실험."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import argparse
import json
import gc

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from run_tabpfn import (
    M4_PREDICTIONS_FILENAME,
    load_split,
    make_features,
    evaluate,
)

DATA = ROOT / "data" / "processed"
CLINICAL = DATA / "hf_baseline_merged.csv"
SPLIT = DATA / "hf_split_index.csv"
MULTIMODAL = DATA / "hf_multimodal_features.csv"

OUT = ROOT / "results" / "tabpfn_multimodal"

TARGET = "readmission_30d_unplanned"
SEED = 42
PREDICT_BATCH_SIZE = 32

MODEL_PATH = OUT / "M4_All_TabPFN.tabpfn_fit"
FEATURES_PATH = OUT / "M4_All_TabPFN_features.json"
CONFIG_PATH = OUT / "m4_all_run_config.json"
METRICS_PATH = OUT / "m4_all_tabpfn_metrics.csv"
PREDICTIONS_PATH = OUT / M4_PREDICTIONS_FILENAME

ECG = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
]

CXR = [
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema",
]

ECHO = [
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen",
]

NUMERIC_EXTRA = [
    "heart_rate", "qrs_duration", "qtc_bazett",
    "echo_lvef", "echo_lvedd", "echo_la_dimen",
]

CATEGORICAL_EXTRA = [
    "ecg_af_status", "ecg_lbbb_status",
    "ecg_lvh_status",
    "cxr_cardiomegaly",
    "cxr_pleural_effusion", "cxr_edema",
]

EXPERIMENTS = {
    "M4_All": ECG + CXR + ECHO,
}


def predict_positive_batched(model, frame, positive_index):
    probabilities = []
    for start in range(0, len(frame), PREDICT_BATCH_SIZE):
        batch = frame.iloc[start:start + PREDICT_BATCH_SIZE]
        probabilities.append(model.predict_proba(batch)[:, positive_index])
    return np.concatenate(probabilities)


def run_config(base_feature_count):
    return {
        "algorithm": "TabPFNClassifier",
        "n_estimators": 4,
        "device": "cuda",
        "fit_mode": "low_memory",
        "memory_saving_mode": "auto",
        "predict_batch_size": PREDICT_BATCH_SIZE,
        "seed": SEED,
        "test_evaluated": False,
        "experiments": EXPERIMENTS,
        "base_feature_count": base_feature_count,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Check the published M4 configuration without data or GPU")
    modes.add_argument("--shap-check", action="store_true", help="Check one validation case using a saved model")
    modes.add_argument("--shap-importance", action="store_true", help="Include aggregate SHAP importance in a full run")
    modes.add_argument("--model-check", action="store_true", help="Check predictions using a saved model")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        if json.loads(CONFIG_PATH.read_text(encoding="utf-8")) != run_config(54):
            raise ValueError("Published M4 configuration differs from the training settings")
        print(f"M4_All_TabPFN: {PREDICTIONS_PATH.name}, {METRICS_PATH.name}, {CONFIG_PATH.name}")
        return

    if (args.shap_check or args.model_check) and not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.model_loading import (
        save_fitted_tabpfn_model,
        load_fitted_tabpfn_model,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")

    print("[GPU 환경]")
    print("GPU:", torch.cuda.get_device_name(0))

    for path in [CLINICAL, SPLIT, MULTIMODAL]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUT.mkdir(parents=True, exist_ok=True)
    clinical = pd.read_csv(CLINICAL)
    split = pd.read_csv(SPLIT)
    multimodal = pd.read_csv(MULTIMODAL)

    # 기존 코호트 검증
    assert len(clinical) == 8077
    assert len(multimodal) == 8077
    assert clinical["hadm_id"].is_unique
    assert multimodal["hadm_id"].is_unique
    assert int(clinical[TARGET].sum()) == 2047

    keys = ["subject_id", "hadm_id"]

    for frame in [clinical, multimodal]:
        assert frame[keys].notna().all().all()

    # 환자 및 입원 ID 일치 검증
    check = clinical[keys].merge(
        multimodal[keys],
        on="hadm_id",
        how="outer",
        suffixes=("_clinical", "_multimodal"),
        indicator=True,
        validate="one_to_one",
    )

    assert check["_merge"].eq("both").all()
    assert (
        check["subject_id_clinical"]
        == check["subject_id_multimodal"]
    ).all()

    extra_cols = ECG + CXR + ECHO

    assert set(extra_cols).issubset(multimodal.columns)
    assert not (set(extra_cols) & set(clinical.columns))

    # 임상 + 멀티모달 통합
    data = clinical.merge(
        multimodal[["hadm_id"] + extra_cols],
        on="hadm_id",
        how="left",
        validate="one_to_one",
    )

    # 기존 TabPFN 분할 함수 재사용
    df = load_split(data, split)

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "validation"].copy()

    assert len(train) == 5705
    assert len(val) == 1153

    # 기존 M4 전처리 재사용
    X_train_base, base_features = make_features(
        train, "M4"
    )
    X_val_base, val_features = make_features(
        val, "M4"
    )

    assert base_features == val_features
    assert len(base_features) == 54

    y_train = train[TARGET].astype(int).to_numpy()
    y_val = val[TARGET].astype(int).to_numpy()

    metrics = []
    predictions = []

    for experiment, added in EXPERIMENTS.items():

        print(f"\n[{experiment}]")

        X_train = X_train_base.copy()
        X_val = X_val_base.copy()

        for col in added:
            if col in NUMERIC_EXTRA:
                X_train[col] = pd.to_numeric(
                    train[col], errors="raise"
                ).astype(float)

                X_val[col] = pd.to_numeric(
                    val[col], errors="raise"
                ).astype(float)

            elif col in CATEGORICAL_EXTRA:
                # 범주형 상태를 그대로 유지
                X_train[col] = (
                    train[col]
                    .astype("string")
                    .fillna("Unknown")
                    .astype(str)
                )

                X_val[col] = (
                    val[col]
                    .astype("string")
                    .fillna("Unknown")
                    .astype(str)
                )

        assert X_train.columns.tolist() == (
            X_val.columns.tolist()
        )

        assert X_train.shape[1] == 54 + len(added)

        print("Train:", X_train.shape)
        print("Validation:", X_val.shape)

        feature_columns = X_train.columns.tolist()

        if MODEL_PATH.exists():
            print("\n[저장된 모델 불러오기]")

            if not FEATURES_PATH.exists():
                raise FileNotFoundError(FEATURES_PATH)

            saved_columns = json.loads(
                FEATURES_PATH.read_text(encoding="utf-8")
            )

            if saved_columns != feature_columns:
                raise ValueError("저장된 모델과 입력 변수 구성이 다릅니다.")

            model = load_fitted_tabpfn_model(
                MODEL_PATH,
                device="cuda",
            )

        else:
            print("\n[모델 학습 및 저장]")

            model = TabPFNClassifier(
                device="cuda",
                n_estimators=4,
                random_state=SEED,
                fit_mode="low_memory",
                memory_saving_mode="auto",
            )

            model.fit(X_train, y_train)

            # 저장 전 기준 예측
            check_X = X_val.iloc[:10]
            positive_index = list(model.classes_).index(1)

            prob_before = predict_positive_batched(
                model, check_X, positive_index
            )

            # 학습 완료 모델 저장
            save_fitted_tabpfn_model(model, MODEL_PATH)

            FEATURES_PATH.write_text(
                json.dumps(feature_columns, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            print("모델 저장 완료:", MODEL_PATH)

            # 기존 모델 객체 제거
            del model
            gc.collect()
            torch.cuda.empty_cache()

            # 저장된 모델 다시 불러오기
            model = load_fitted_tabpfn_model(
                MODEL_PATH,
                device="cuda",
            )

            positive_index = list(model.classes_).index(1)

            prob_after = predict_positive_batched(
                model, check_X, positive_index
            )

            difference = np.abs(prob_before - prob_after).max()

            print(f"재로딩 후 최대 예측 확률 차이: {difference:.8f}")

            np.testing.assert_allclose(
                prob_before,
                prob_after,
                rtol=1e-4,
                atol=1e-5,
            )

            print("모델 저장·불러오기 검증 PASS")

        # 이후 예측에도 불러온 모델 사용
        positive_index = list(model.classes_).index(1)

        if args.model_check:
            print("\n모델 불러오기 및 예측 동작 확인")

            check_prob = predict_positive_batched(
                model, X_val.iloc[:10], positive_index
            )

            print("예측 확률:", check_prob)
            print("모델 저장·재사용 단계 완료")
            return

        probability = predict_positive_batched(model, X_val, positive_index)

        assert np.isfinite(probability).all()
        assert (
            (probability >= 0)
            & (probability <= 1)
        ).all()

        # 기존 평가 함수 재사용
        result = evaluate(
            y_val, probability, experiment
        )

        result["input_columns"] = X_train.shape[1]
        metrics.append(result)

        pred = pd.DataFrame({
            "model": result["model"],
            "subject_id": val["subject_id"].to_numpy(),
            "hadm_id": val["hadm_id"].to_numpy(),
            TARGET: y_val,
            "risk_probability": probability,
        })

        predictions.append(pred)

        print(
            f"AUROC={result['AUROC']:.4f} "
            f"AUPRC={result['AUPRC']:.4f} "
            f"Brier={result['Brier_Score']:.4f} "
            f"F1={result['F1']:.4f}"
        )

        if experiment == "M4_All" and (args.shap_check or args.shap_importance):
            import shap

            # Train 8건을 기준으로 Validation 1건 또는 20건의 예측을 설명
            background = X_train.sample(n=8, random_state=SEED)
            sample = X_val.sample(
                n=1 if args.shap_check else 20,
                random_state=SEED,
            )
            columns = X_train.columns

            # 두 표본에 동일한 범주 코드를 부여합니다.
            combined = pd.concat([background, sample], ignore_index=True)
            encoded = combined.copy()
            categories = {}

            for col in columns:
                if not pd.api.types.is_numeric_dtype(X_train[col]):
                    cat = pd.Categorical(combined[col])
                    categories[col] = cat.categories
                    encoded[col] = cat.codes  # 결측값은 -1

            encoded = encoded.astype(float)
            bg = encoded.iloc[:len(background)]
            xs = encoded.iloc[len(background):]

            def predict_risk(values):
                frame = pd.DataFrame(values, columns=columns).copy()
                for col, levels in categories.items():
                    frame[col] = pd.Categorical.from_codes(
                        frame[col].to_numpy(dtype=int), categories=levels
                    )
                frame = frame.astype(X_train.dtypes)
                return predict_positive_batched(model, frame, positive_index)

            # 범주 복원 후에도 기존 검증 예측 확률이 재현되는지 확인합니다.
            expected = predict_positive_batched(model, sample, positive_index)
            np.testing.assert_allclose(
                predict_risk(xs), expected, rtol=1e-4, atol=1e-5
            )

            explainer = shap.PermutationExplainer(
                predict_risk, bg, seed=SEED
            )
            values = explainer(xs, max_evals=5 * (2 * len(columns) + 1))

            if args.shap_check:
                base_value = float(values.base_values[0])
                shap_values = values.values[0]

                predicted = float(predict_risk(xs)[0])
                reconstructed = base_value + shap_values.sum()

                difference = abs(predicted - reconstructed)

                print("\n[환자별 SHAP 검증]")
                print(f"TabPFN 예측 확률: {predicted:.6f}")
                print(f"SHAP 기준값: {base_value:.6f}")
                print(f"SHAP 기여도 합계: {shap_values.sum():.6f}")
                print(f"재구성된 확률: {reconstructed:.6f}")
                print(f"절대 차이: {difference:.8f}")

                np.testing.assert_allclose(
                    reconstructed,
                    predicted,
                    atol=1e-3,
                    rtol=0
                )

                print("SHAP 검증 PASS")

                # 설명 대상 환자의 입원 ID 확인
                sample_position = X_val.index.get_indexer(sample.index)[0]
                patient = val.iloc[sample_position]

                # 환자별 SHAP 결과
                patient_shap = pd.DataFrame({
                    "model": "M4_All_TabPFN",
                    "subject_id": patient["subject_id"],
                    "hadm_id": patient["hadm_id"],
                    "feature": columns.tolist(),
                    "feature_value": sample.iloc[0].astype(str).tolist(),
                    "shap_value_pp": shap_values * 100,
                    "abs_shap_pp": np.abs(shap_values) * 100,
                    "direction": np.where(
                        shap_values > 0,
                        "increase",
                        np.where(shap_values < 0, "decrease", "neutral")
                    ),
                    "base_probability": base_value,
                    "predicted_probability": predicted,
                    "reconstructed_probability": reconstructed,
                    "absolute_difference": difference,
                })

                # 중요도 순서대로 정렬
                patient_shap = patient_shap.sort_values(
                    "abs_shap_pp",
                    ascending=False
                )

                # 예측 확률 상승에 기여한 변수만 추출
                positive_shap = patient_shap[
                    patient_shap["shap_value_pp"] > 0
                ]

                # 상승 기여도가 높은 상위 5개 변수
                top5_positive = positive_shap.nlargest(
                    5, "shap_value_pp"
                )

                print("\n[환자별 예측 확률 상승 기여 변수 TOP 5]")

                print(
                    top5_positive[
                        ["feature", "feature_value", "shap_value_pp"]
                    ].to_string(index=False)
                )

                # CSV 저장
                output_path = OUT / "M4_All_patient_shap_validation.csv"

                patient_shap.to_csv(
                    output_path,
                    index=False,
                    encoding="utf-8-sig"
                )

                print(f"환자별 SHAP 결과 저장 완료: {output_path}")

                return

            ranking = (
                pd.Series(
                    np.abs(values.values).mean(axis=0) * 100,
                    index=columns,
                    name="mean_abs_shap_pp",
                )
                .rename_axis("feature")
                .sort_values(ascending=False)
            )

            print("\n[M4_All 주요 예측 변수 상위 15개]")
            print(ranking.head(15).round(3).to_string())
            ranking.to_csv(OUT / "M4_All_shap_importance.csv", encoding="utf-8-sig")

        # GPU 메모리 정리
        del model, X_train, X_val
        gc.collect()
        torch.cuda.empty_cache()

    metrics_df = pd.DataFrame(metrics)
    predictions_df = pd.concat(
        predictions, ignore_index=True
    )

    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    CONFIG_PATH.write_text(
        json.dumps(
            run_config(len(base_features)),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n[Validation 성능 비교]")
    print(
        metrics_df[
            ["model", "AUROC", "AUPRC",
             "Brier_Score", "F1"]
        ].to_string(index=False)
    )

    print("\n저장 완료:", OUT)


if __name__ == "__main__":
    main()