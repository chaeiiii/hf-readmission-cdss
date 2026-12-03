"""딥러닝 모델 학습 전 M4_All 입력 변수 확인."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import argparse

import numpy as np
import pandas as pd

from run_tabpfn import (
    load_split,
    make_features,
    CATEGORICAL,
    TARGET,
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"

CLINICAL = DATA / "hf_baseline_merged.csv"
SPLIT = DATA / "hf_split_index.csv"
MULTIMODAL = DATA / "hf_multimodal_features.csv"

NUMERIC_EXTRA = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen",
]

CATEGORICAL_EXTRA = [
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema",
]

EXTRA_COLS = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema",
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen",
]


def main(target_subject=None, target_hadm=None):
    # 1. 데이터 불러오기
    clinical = pd.read_csv(CLINICAL)
    split = pd.read_csv(SPLIT)
    multimodal = pd.read_csv(MULTIMODAL)

    # 2. 임상 및 멀티모달 데이터 통합
    keys = ["subject_id", "hadm_id"]

    assert clinical[keys].notna().all().all()
    assert multimodal[keys].notna().all().all()
    assert clinical["hadm_id"].is_unique
    assert multimodal["hadm_id"].is_unique

    assert len(clinical) == len(multimodal) == 8077
    assert not set(EXTRA_COLS).intersection(clinical.columns)

    data = clinical.merge(
        multimodal[keys + EXTRA_COLS],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    assert data["_merge"].eq("both").all()
    data = data.drop(columns="_merge")

    # 3. 기존 데이터 분할 적용
    df = load_split(data, split)

    train = df[df["split"].eq("train")].copy()

    # 4. 기존 M4 변수 구성
    X_train, base_features = make_features(train, "M4")

    assert len(base_features) == 54

    # 5. 멀티모달 변수 추가
    for col in EXTRA_COLS:
        if col in NUMERIC_EXTRA:
            X_train[col] = pd.to_numeric(
                train[col], errors="raise"
            ).astype(float)

        else:
            X_train[col] = (
                train[col]
                .astype("string")
                .fillna("Unknown")
                .astype(str)
            )

    assert X_train.shape == (5705, 66)
    assert X_train.index.equals(train.index)

    # 6. 데이터 기본 정보 확인
    print("\n[전체 데이터]")
    print("환자 수:", df["subject_id"].nunique())
    print("입원 건수:", df["hadm_id"].nunique())
    print("재입원 건수:", df[TARGET].sum())

    print("\n[Train 데이터]")
    print("환자 수:", train["subject_id"].nunique())
    print("입원 건수:", train["hadm_id"].nunique())
    print("입력 변수 개수:", X_train.shape[1])

    # 7. 변수별 자료형 및 결측치 확인
    summary = pd.DataFrame({
        "dtype": X_train.dtypes,
        "missing_count": X_train.isna().sum(),
        "missing_pct": X_train.isna().mean() * 100,
        "unique_count": X_train.nunique(),
    })

    print("\n[변수별 자료형 및 결측치]")
    print(summary.round(2).to_string())

    # 8. 수치형 변수 분포 확인
    numeric = X_train.select_dtypes(include=np.number)

    stats = numeric.describe().T

    stats["IQR"] = stats["75%"] - stats["25%"]

    print("\n[수치형 변수 기초 통계량]")
    print(stats.round(3).to_string())

    # 9. IQR이 0인 변수 확인
    print("\n[IQR이 0인 변수]")
    print(stats.loc[stats["IQR"].eq(0), ["IQR"]])

    # 10. 전체 결측인 수치형 변수 확인
    print("\n[전체 결측인 수치형 변수]")
    print(numeric.columns[numeric.isna().all()].tolist())

    # 11. 범주형 변수 분포 확인
    print("\n[범주형 변수별 값 분포]")

    for col in CATEGORICAL + CATEGORICAL_EXTRA:
        print(f"\n[{col}]")
        print(X_train[col].value_counts(dropna=False))

    # 12. 무한대 값 확인
    print("\n[무한대 값 개수]")
    print(np.isinf(numeric.to_numpy(dtype=float)).sum())

    # 13. QRS duration 극단값 확인
    print("\n[QRS duration 상위 20건]")

    print(
        train[
            [
                "subject_id",
                "hadm_id",
                "qrs_duration",
                "heart_rate",
                "qtc_bazett",
            ]
        ]
        .sort_values("qrs_duration", ascending=False)
        .head(20)
        .to_string(index=False)
    )

    print("\n[QRS duration 극단값 분포]")

    for threshold in [200, 250, 300, 500, 1000]:
        count = train["qrs_duration"].gt(threshold).sum()
        print(f"{threshold} 초과: {count}건")

    # 14. QRS duration 이상치 원본 추적
    if target_subject is not None and target_hadm is not None:
        filenames = [
            "ecg_features_inpatient.csv",
            "ecg_features_180d.csv",
            "ecg_features_365d.csv",
            "hf_multimodal_features.csv",
        ]

        for filename in filenames:
            paths = sorted((ROOT / "data").rglob(filename))

            if not paths:
                print(f"\n[파일 없음] {filename}")
                continue

            for path in paths:
                print(f"\n[{path}]")

                source = pd.read_csv(path)

                if not {"subject_id", "hadm_id"}.issubset(source.columns):
                    print("환자 또는 입원 식별자 없음")
                    continue

                rows = source.loc[
                    source["subject_id"].eq(target_subject)
                    & source["hadm_id"].eq(target_hadm)
                ]

                if rows.empty:
                    print("해당 입원 기록 없음")
                else:
                    print(rows.T.to_string())

    # 15. 전체 데이터 QRS duration 오류 의심값 확인
    qrs = pd.to_numeric(
        df["qrs_duration"], errors="raise"
    )

    invalid = qrs.gt(1000)

    print("\n[QRS duration 오류 의심값]")

    print(
        df.loc[
            invalid,
            [
                "subject_id",
                "hadm_id",
                "split",
                "qrs_duration",
            ],
        ].to_string(index=False)
    )

    print("\n[데이터셋별 오류 의심값 개수]")

    for name in ["train", "validation", "test"]:
        count = (invalid & df["split"].eq(name)).sum()
        print(f"{name}: {count}건")

    # 16. QRS duration 오류값 결측 처리 검증
    qrs_clean = qrs.mask(qrs.gt(1000))

    print("\n[QRS duration 처리 전후 비교]")

    for name in ["train", "validation", "test"]:
        mask = df["split"].eq(name)

        before = qrs.loc[mask]
        after = qrs_clean.loc[mask]

        print(f"\n[{name}]")
        print("처리 전 결측치:", before.isna().sum())
        print("처리 후 결측치:", after.isna().sum())
        print("처리 전 최댓값:", before.max())
        print("처리 후 최댓값:", after.max())
        print("추가 결측치:", after.isna().sum() - before.isna().sum())

    # 입원 건수 유지 확인
    assert len(qrs_clean) == len(qrs) == 8077

    # 오류값 제거 확인
    assert not qrs_clean.gt(1000).any()

    # 기존 정상 범위 데이터 변경 여부 확인
    pd.testing.assert_series_equal(
        qrs.loc[~invalid],
        qrs_clean.loc[~invalid],
    )

    print("\nQRS duration 오류값 처리 검증 PASS")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-id", type=int, help="Patient ID for tracing a QRS outlier")
    parser.add_argument("--hadm-id", type=int, help="Admission ID for the same record")
    args = parser.parse_args()
    if (args.subject_id is None) != (args.hadm_id is None):
        parser.error("--subject-id and --hadm-id must be supplied together")
    main(args.subject_id, args.hadm_id)