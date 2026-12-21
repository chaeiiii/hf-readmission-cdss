
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. 경로 설정
# ==========================================

BASE = Path(__file__).resolve().parents[1]

ECHO = BASE / "echo"
FEATURE_DIR = ECHO / "features"
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

INPUT = ECHO / "echo_features_180d.csv"
COHORT = BASE / "data" / "cohort.csv"

OUTPUT = (
    FEATURE_DIR / "echo_features_180d_model.csv"
)

KEYS = ["subject_id", "hadm_id"]

VARIABLES = {
    "lvef_last": "echo_lvef",
    "lvedd_last": "echo_lvedd",
    "la_dimen_last": "echo_la_dimen",
}

NUMERIC_COLS = list(VARIABLES.values())

# ==========================================
# 2. 데이터 로드 및 검증
# ==========================================

df = pd.read_csv(INPUT)

cohort = pd.read_csv(
    COHORT,
    usecols=KEYS,
)

required = KEYS + list(VARIABLES)

missing = sorted(set(required) - set(df.columns))

if missing:
    raise ValueError(f"누락 컬럼: {missing}")

assert len(df) == 8077
assert df["hadm_id"].is_unique

assert len(cohort) == 8077
assert cohort["hadm_id"].is_unique

assert df[KEYS].notna().all().all()
assert cohort[KEYS].notna().all().all()

assert set(df["hadm_id"]) == set(
    cohort["hadm_id"]
)

# 입원 ID 및 환자 ID 일치 확인
check = df[KEYS].merge(
    cohort,
    on="hadm_id",
    how="outer",
    suffixes=("_echo", "_cohort"),
    indicator=True,
    validate="one_to_one",
)

assert check["_merge"].eq("both").all()

assert check["subject_id_echo"].eq(
    check["subject_id_cohort"]
).all()

print("[원본 Echo 180일 데이터]")
print("전체 입원:", len(df))
print("고유 환자:", df["subject_id"].nunique())
print("중복 hadm_id:", int(df["hadm_id"].duplicated().sum()))

# ==========================================
# 3. 핵심 Echo 변수 3개 추출
# ==========================================

model = df[
    KEYS + list(VARIABLES)
].copy()

model = model.rename(columns=VARIABLES)

for col in NUMERIC_COLS:

    model[col] = pd.to_numeric(
        model[col],
        errors="raise",
    )

    # 무한대는 결측 처리
    model[col] = model[col].replace(
        [np.inf, -np.inf],
        np.nan,
    )

# ==========================================
# 4. LVEF 0값 처리
# ==========================================

zero_lvef = model["echo_lvef"].eq(0)

print("\n[LVEF 0값 확인]")
print("처리 대상:", int(zero_lvef.sum()))

if zero_lvef.any():

    print(
        model.loc[
            zero_lvef,
            ["subject_id", "hadm_id", "echo_lvef"],
        ].to_string(index=False)
    )

# 기존 365일 모델과 동일한 처리:
# 원본 인코딩 규칙 미확정이므로 0은 NaN 처리
model.loc[
    zero_lvef, "echo_lvef"
] = np.nan

# ==========================================
# 5. 최종 품질 검증
# ==========================================

assert len(model) == 8077
assert model["hadm_id"].is_unique

assert model[KEYS].notna().all().all()

assert not np.isinf(
    model[NUMERIC_COLS].to_numpy(dtype=float)
).any()

assert not model["echo_lvef"].eq(0).any()

assert model["echo_lvef"].dropna().between(
    0, 100, inclusive="both"
).all()

# 입력 원본과 결측 처리 후 값 비교
for source_col, output_col in VARIABLES.items():

    original = pd.to_numeric(
        df[source_col],
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if output_col == "echo_lvef":
        original = original.mask(
            original.eq(0)
        )

    np.testing.assert_allclose(
        model[output_col].to_numpy(dtype=float),
        original.to_numpy(dtype=float),
        rtol=0,
        atol=0,
        equal_nan=True,
    )

print("\n[변수별 확보 현황]")

for col in NUMERIC_COLS:

    count = int(model[col].notna().sum())
    missing_count = int(model[col].isna().sum())
    coverage_pct = count / len(model) * 100
    missing_pct = missing_count / len(model) * 100

    print(
        f"{col:18s} "
        f"확보 {count:5d}건 "
        f"({coverage_pct:6.2f}%) / "
        f"결측 {missing_count:5d}건 "
        f"({missing_pct:6.2f}%)"
    )

has_echo = model[NUMERIC_COLS].notna().any(axis=1)

print("\n[Echo 전체 확보 현황]")
print(
    "세 변수 중 하나 이상 확보:",
    int(has_echo.sum())
)
print(
    "세 변수 모두 미확보:",
    int((~has_echo).sum())
)
print(
    f"확보율: {has_echo.mean() * 100:.2f}%"
)

print("\n[최종 QC]")
print("전체 입원:", len(model))
print("hadm_id 중복:", int(model["hadm_id"].duplicated().sum()))
print("LVEF 0값:", int(model["echo_lvef"].eq(0).sum()))
print("입력 변수:", NUMERIC_COLS)

# ==========================================
# 6. 데이터셋 저장
# ==========================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

model.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig",
)

# ==========================================
# 7. 저장 파일 재검증
# ==========================================

saved = pd.read_csv(OUTPUT)

assert saved.shape == (8077, 5)
assert saved["hadm_id"].is_unique

pd.testing.assert_frame_equal(
    model.reset_index(drop=True),
    saved.reset_index(drop=True),
    check_dtype=False,
    check_exact=False,
    rtol=1e-10,
    atol=1e-10,
)

print("\n저장 파일 검증: PASS")
print("데이터셋 저장 완료:", OUTPUT)
