"""M4_All 기반 딥러닝 모델 공통 전처리."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))



import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, OneHotEncoder

from run_tabpfn import (
    load_split,
    make_features,
    LAB_FIRST_LAST,
    COMORBIDITY,
    CATEGORICAL,
    MISSING,
    TARGET,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "deep_learning"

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

NUMERIC_COLS = [
    "age",
    "los_days",
    "prior_admission_count",
    "prior_admission_count_365d",
] + LAB_FIRST_LAST + NUMERIC_EXTRA

CATEGORICAL_COLS = CATEGORICAL + CATEGORICAL_EXTRA

NEW_MISSING = [
    f"{col}_missing" for col in NUMERIC_EXTRA
]

BINARY_COLS = (
    ["has_prior_admission"]
    + COMORBIDITY
    + MISSING
    + NEW_MISSING
)


def load_data():
    """기존 데이터 및 환자 단위 분할 재사용."""

    clinical = pd.read_csv(CLINICAL)
    multimodal = pd.read_csv(MULTIMODAL)
    split = pd.read_csv(SPLIT)

    keys = ["subject_id", "hadm_id"]

    assert len(clinical) == len(multimodal) == 8077
    assert clinical["hadm_id"].is_unique
    assert multimodal["hadm_id"].is_unique

    assert clinical[keys].notna().all().all()
    assert multimodal[keys].notna().all().all()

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

    assert len(data) == 8077
    assert data["subject_id"].nunique() == 4949
    assert data[TARGET].sum() == 2047

    return load_split(data, split)


def prepare_features(frame):
    """M4_All 변수 구성 및 오류값 처리."""

    X, base_features = make_features(frame, "M4")

    assert len(base_features) == 54

    # 멀티모달 변수 추가
    for col in EXTRA_COLS:

        if col in NUMERIC_EXTRA:
            X[col] = pd.to_numeric(
                frame[col], errors="raise"
            ).astype(float)

        else:
            X[col] = (
                frame[col]
                .astype("string")
                .fillna("Unknown")
                .astype(str)
            )

    assert X.shape[1] == 66

    # QRS duration 오류값 처리
    invalid = X["qrs_duration"].gt(1000)

    print("QRS 오류값 처리:", invalid.sum(), "건")

    X.loc[invalid, "qrs_duration"] = np.nan

    # 신규 결측치 지시 변수 생성
    for col in NUMERIC_EXTRA:
        X[f"{col}_missing"] = X[col].isna().astype("int8")

    # 모든 결측치 지시 변수 검증
    for col in LAB_FIRST_LAST + NUMERIC_EXTRA:
        assert X[f"{col}_missing"].eq(
            X[col].isna().astype("int8")
        ).all()

    assert X.shape[1] == 72
    assert X.index.equals(frame.index)

    expected_cols = (
        NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS
    )

    assert len(expected_cols) == len(set(expected_cols))
    assert set(X.columns) == set(expected_cols)

    assert not X["qrs_duration"].gt(1000).any()

    return X


def build_preprocessor():
    """수치형, 범주형, 이진 변수별 전처리 정의."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])

    categorical_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        drop=None,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("categorical", categorical_encoder, CATEGORICAL_COLS),
            ("binary", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def validate_transformed(X, original, feature_names):
    """전처리 결과 검증."""

    assert len(X) == len(original)
    assert X.shape[1] == len(feature_names)
    assert len(feature_names) == len(set(feature_names))

    assert np.isfinite(X).all()
    assert X.dtype == np.float32

    # 이진 변수 값과 순서 유지 확인
    binary_indices = [
        feature_names.index(col)
        for col in BINARY_COLS
    ]

    np.testing.assert_array_equal(
        X[:, binary_indices],
        original[BINARY_COLS].to_numpy(dtype=np.float32),
    )


def main():

    df = load_data()

    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()

    print("\n[Train 입력 변수 구성]")
    X_train_raw = prepare_features(train)

    print("\n[Validation 입력 변수 구성]")
    X_val_raw = prepare_features(val)

    assert X_train_raw.columns.tolist() == (
        X_val_raw.columns.tolist()
    )

    # 전체 결측인 수치형 변수 확인
    assert not X_train_raw[NUMERIC_COLS].isna().all().any()

    # 전처리 객체 생성
    preprocessor = build_preprocessor()

    # Train에서만 기준값 학습
    X_train = preprocessor.fit_transform(
        X_train_raw
    ).astype(np.float32)

    # Validation에는 동일한 기준 적용
    X_val = preprocessor.transform(
        X_val_raw
    ).astype(np.float32)

    feature_names = (
        preprocessor.get_feature_names_out().tolist()
    )

    y_train = train[TARGET].to_numpy(dtype=np.float32)
    y_val = val[TARGET].to_numpy(dtype=np.float32)

    # 전처리 결과 검증
    validate_transformed(
        X_train, X_train_raw, feature_names
    )

    validate_transformed(
        X_val, X_val_raw, feature_names
    )

    assert X_train.shape == (5705, 104)
    assert X_val.shape == (1153, 104)

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)

    assert y_train.sum() == 1449
    assert y_val.sum() == 288

    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}

    # 중앙값 대체 후 IQR 확인
    numeric_pipeline = (
        preprocessor.named_transformers_["numeric"]
    )

    imputed = numeric_pipeline.named_steps[
        "imputer"
    ].transform(X_train_raw[NUMERIC_COLS])

    iqr = (
        np.percentile(imputed, 75, axis=0)
        - np.percentile(imputed, 25, axis=0)
    )

    print("\n[중앙값 대체 후 IQR이 0인 변수]")
    print(
        np.array(NUMERIC_COLS)[iqr == 0].tolist()
    )

    # One-Hot Encoding 미등록 범주 확인
    encoder = preprocessor.named_transformers_[
        "categorical"
    ]

    print("\n[Validation 미등록 범주]")

    for col, categories in zip(
        CATEGORICAL_COLS, encoder.categories_
    ):
        unseen = set(X_val_raw[col]) - set(categories)
        print(col, sorted(unseen))

    # 결과 출력
    print("\n[최종 전처리 결과]")

    for name, X, frame, y in [
        ("Train", X_train, train, y_train),
        ("Validation", X_val, val, y_val),
    ]:
        print(f"\n[{name}]")
        print("환자 수:", frame["subject_id"].nunique())
        print("입원 건수:", len(X))
        print("입력 변수 개수:", X.shape[1])
        print("재입원 건수:", int(y.sum()))
        print("결측값:", np.isnan(X).sum())
        print("무한대 값:", np.isinf(X).sum())
        print("자료형:", X.dtype)

    # 전처리 객체 저장
    OUT.mkdir(parents=True, exist_ok=True)

    path = OUT / "dl_preprocessor.joblib"

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "raw_feature_names": X_train_raw.columns.tolist(),
            "qrs_invalid_threshold": 1000,
        },
        path,
    )

    # 저장 및 재로딩 검증
    loaded = joblib.load(path)

    X_reload = loaded["preprocessor"].transform(
        X_val_raw
    ).astype(np.float32)

    np.testing.assert_array_equal(X_val, X_reload)

    print("\n전처리 결과 검증 PASS")
    print("전처리 객체 저장 및 재로딩 검증 PASS")
    print("저장 경로:", path)


if __name__ == "__main__":
    main()