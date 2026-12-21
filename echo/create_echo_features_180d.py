
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ECHO = BASE / "echo"

RAW = ECHO / "structured-measurement.csv.gz"
COHORT = BASE / "data" / "cohort.csv"
REFERENCE = ECHO / "echo_features_365d.csv"

OUT_365 = ECHO / "echo_features_365d_reproduced.csv"
OUT_180 = ECHO / "echo_features_180d.csv"

KEYS = ["subject_id", "hadm_id"]

MEASUREMENTS = [
    "lvef",
    "lvedd",
    "septal_thickness",
    "la_dimen",
    "mv_peak_e_a",
]

VALUE_COLS = [
    f"{name}_{position}"
    for name in MEASUREMENTS
    for position in ("first", "last")
]

# ==========================================
# 1. 코호트
# ==========================================

cohort = pd.read_csv(COHORT)

assert len(cohort) == 8077
assert cohort["hadm_id"].is_unique

cohort["admittime"] = pd.to_datetime(
    cohort["admittime"]
)
cohort["dischtime"] = pd.to_datetime(
    cohort["dischtime"]
)

assert cohort["dischtime"].ge(
    cohort["admittime"]
).all()

patients = set(cohort["subject_id"])

# ==========================================
# 2. 원본 검사 연결
# ==========================================

matched_chunks = []
raw_count = 0
invalid_numeric = 0

usecols = [
    "subject_id",
    "measurement_id",
    "measurement_datetime",
    "test_type",
    "measurement",
    "result",
]

print("[원본 Echo 추출 시작]")

reader = pd.read_csv(
    RAW,
    compression="gzip",
    usecols=usecols,
    chunksize=200000,
    low_memory=False,
)

for i, chunk in enumerate(reader, start=1):

    raw_count += len(chunk)

    chunk = chunk.loc[
        chunk["subject_id"].isin(patients)
        & chunk["test_type"].eq("tte")
        & chunk["measurement"].isin(MEASUREMENTS)
    ].copy()

    if chunk.empty:
        continue

    chunk["measurement_datetime"] = pd.to_datetime(
        chunk["measurement_datetime"],
        errors="coerce",
    )

    raw_result = chunk["result"]
    chunk["value"] = pd.to_numeric(
        raw_result, errors="coerce"
    )

    invalid_numeric += int(
        (
            raw_result.notna()
            & chunk["value"].isna()
        ).sum()
    )

    chunk["value"] = chunk["value"].replace(
        [np.inf, -np.inf], np.nan
    )

    chunk = chunk.dropna(
        subset=[
            "measurement_datetime",
            "measurement_id",
            "value",
        ]
    )

    if chunk.empty:
        continue

    # 같은 환자의 여러 기준 입원에 연결 가능
    matched = chunk.merge(
        cohort[
            KEYS + ["admittime", "dischtime"]
        ],
        on="subject_id",
        how="inner",
        validate="many_to_many",
    )

    # 넓은 기준인 365일에 먼저 연결
    start_365 = (
        matched["admittime"]
        - pd.Timedelta(days=365)
    )

    mask = (
        matched["measurement_datetime"].ge(start_365)
        & matched["measurement_datetime"].le(
            matched["dischtime"]
        )
    )

    matched = matched.loc[
        mask,
        [
            "subject_id",
            "hadm_id",
            "measurement_id",
            "measurement_datetime",
            "measurement",
            "value",
            "admittime",
            "dischtime",
        ],
    ]

    if not matched.empty:
        matched_chunks.append(matched)

    if i % 10 == 0:
        print(
            f"청크 {i}개 처리 / "
            f"원본 {raw_count:,}행"
        )

if not matched_chunks:
    raise ValueError("조건에 맞는 Echo 측정값이 없습니다.")

matched_365 = pd.concat(
    matched_chunks, ignore_index=True
)

print("\n[원본 연결 결과]")
print("원본 확인 행:", raw_count)
print("숫자 변환 실패:", invalid_numeric)
print("365일 연결 측정 기록:", len(matched_365))

# ==========================================
# 3. first / last 특성 생성
# ==========================================

def make_features(records):

    records = records.sort_values(
        [
            "hadm_id",
            "measurement",
            "measurement_datetime",
            "measurement_id",
        ],
        kind="stable",
    ).copy()

    grouped = records.groupby(
        ["hadm_id", "measurement"],
        sort=False,
    )

    first = (
        grouped.first()["value"]
        .unstack("measurement")
        .reindex(columns=MEASUREMENTS)
        .add_suffix("_first")
    )

    last = (
        grouped.last()["value"]
        .unstack("measurement")
        .reindex(columns=MEASUREMENTS)
        .add_suffix("_last")
    )

    features = first.join(last)

    features = features.reindex(
        columns=VALUE_COLS
    )

    result = cohort[KEYS].merge(
        features.reset_index(),
        on="hadm_id",
        how="left",
        validate="one_to_one",
    )

    assert len(result) == 8077
    assert result["hadm_id"].is_unique

    return result


features_365 = make_features(matched_365)

# ==========================================
# 4. 기존 365일 데이터와 비교
# ==========================================

print("\n[기존 365일 데이터 재현 검증]")

reference = pd.read_csv(REFERENCE)

assert len(reference) == 8077
assert reference["hadm_id"].is_unique

comparison = features_365[
    ["hadm_id"] + VALUE_COLS
].merge(
    reference[["hadm_id"] + VALUE_COLS],
    on="hadm_id",
    suffixes=("_new", "_old"),
    validate="one_to_one",
)

total_mismatches = 0

for col in VALUE_COLS:

    new = pd.to_numeric(
        comparison[f"{col}_new"],
        errors="coerce"
    )

    old = pd.to_numeric(
        comparison[f"{col}_old"],
        errors="coerce"
    )

    equal = np.isclose(
        new.to_numpy(dtype=float),
        old.to_numpy(dtype=float),
        rtol=1e-5,
        atol=1e-5,
        equal_nan=True,
    )

    mismatch = int((~equal).sum())
    total_mismatches += mismatch

    print(
        f"{col:25s} 불일치 {mismatch:5d}건"
    )

print("전체 변수값 불일치:", total_mismatches)

# 재현 결과는 검증용으로 별도 저장
features_365.to_csv(
    OUT_365,
    index=False,
    encoding="utf-8-sig",
)

# ==========================================
# 5. 입원 전 180일~퇴원 데이터
# ==========================================

start_180 = (
    matched_365["admittime"]
    - pd.Timedelta(days=180)
)

mask_180 = (
    matched_365["measurement_datetime"].ge(start_180)
    & matched_365["measurement_datetime"].le(
        matched_365["dischtime"]
    )
)

matched_180 = matched_365.loc[
    mask_180
].copy()

features_180 = make_features(matched_180)

# 180일 데이터는 365일의 부분집합이어야 함
assert len(features_180) == 8077

for col in VALUE_COLS:

    count_180 = int(
        features_180[col].notna().sum()
    )

    count_365 = int(
        features_365[col].notna().sum()
    )

    assert count_180 <= count_365, (
        f"{col}: 180일 확보 수가 365일보다 많음"
    )

print("\n[180일 Echo 확보율]")

for col in VALUE_COLS:

    count = int(
        features_180[col].notna().sum()
    )

    if col.endswith("_last"):
        print(
            f"{col:25s} "
            f"{count:5d}건 "
            f"({count / 8077 * 100:.2f}%)"
        )

features_180.to_csv(
    OUT_180,
    index=False,
    encoding="utf-8-sig",
)

print("\n[최종 결과]")
print("365일 재현 불일치:", total_mismatches)
print("180일 전체 입원:", len(features_180))
print("180일 중복 입원:", features_180["hadm_id"].duplicated().sum())
print("365일 재현 파일:", OUT_365)
print("180일 신규 파일:", OUT_180)
