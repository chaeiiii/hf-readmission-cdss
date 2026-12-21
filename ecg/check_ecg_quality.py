import os
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(os.environ["HF_COHORT_DIR"]).resolve()
ECG_DIR = BASE_DIR / "ecg"

MEAS_PATH = ECG_DIR / "machine_measurements.csv"
RECORD_PATH = ECG_DIR / "record_list.csv"
COHORT_PATH = BASE_DIR / "data" / "cohort.csv"

OUT_DIR = ECG_DIR / "quality_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RAW_COLS = [
    "rr_interval", "p_onset", "p_end",
    "qrs_onset", "qrs_end", "t_end",
    "p_axis", "qrs_axis", "t_axis"
]

# 1. 원본 로드
df = pd.read_csv(MEAS_PATH, low_memory=False)
records = pd.read_csv(
    RECORD_PATH,
    usecols=["subject_id", "study_id", "ecg_time"]
)
cohort = pd.read_csv(
    COHORT_PATH,
    usecols=["subject_id", "hadm_id", "admittime", "dischtime"]
)

print("[원본 데이터]")
print("자동 측정값 행 수:", len(df))
print("고유 ECG 검사 수:", df["study_id"].nunique())
print("고유 환자 수:", df["subject_id"].nunique())
print("study_id 중복:", df["study_id"].duplicated().sum())
print("식별자 결측:", df[["subject_id", "study_id"]].isna().sum().to_dict())

# 2. 식별자 및 검사 시각 일치 여부
keys = ["subject_id", "study_id"]

print("\n[파일 간 연결 검증]")
print("record_list 고유 검사:", records["study_id"].nunique())
print("record_list study_id 중복:", records["study_id"].duplicated().sum())

shared = records.merge(
    df[keys + ["ecg_time"]],
    on=keys,
    how="inner",
    suffixes=("_record", "_machine")
)

time_mismatch = (
    pd.to_datetime(shared["ecg_time_record"], errors="coerce")
    != pd.to_datetime(shared["ecg_time_machine"], errors="coerce")
).sum()

print("공통 검사 행 수:", len(shared))
print("검사 시각 불일치:", time_mismatch)

# 3. 측정값 숫자 변환
for col in RAW_COLS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 특수값 후보 빈도
sentinel_rows = []
for col in RAW_COLS:
    sentinel_rows.append({
        "variable": col,
        "count_29999": int((df[col] == 29999).sum()),
        "percent_29999": round(
            (df[col] == 29999).mean() * 100, 2
        )
    })

sentinel = pd.DataFrame(sentinel_rows)

print("\n[29999 발생 현황]")
print(sentinel.to_string(index=False))

# 29999는 원본을 보존한 상태에서
# 분석용 복사본에서만 결측 처리
clean = df.copy()
clean[RAW_COLS] = clean[RAW_COLS].replace(29999, np.nan)

# 4. 파생 변수 생성
clean["heart_rate"] = np.where(
    clean["rr_interval"] > 0,
    60000 / clean["rr_interval"],
    np.nan
)

clean["p_duration"] = clean["p_end"] - clean["p_onset"]
clean["pr_interval"] = clean["qrs_onset"] - clean["p_onset"]
clean["qrs_duration"] = clean["qrs_end"] - clean["qrs_onset"]
clean["qt_interval"] = clean["t_end"] - clean["qrs_onset"]

# QTc: Bazett 보정, RR 단위는 초
rr_sec = clean["rr_interval"] / 1000

clean["qtc_bazett"] = np.where(
    rr_sec > 0,
    clean["qt_interval"] / np.sqrt(rr_sec),
    np.nan
)

FEATURE_COLS = RAW_COLS + [
    "heart_rate", "p_duration", "pr_interval",
    "qrs_duration", "qt_interval", "qtc_bazett"
]

# 5. 물리적으로 불가능한 파생값 확인
derived = [
    "heart_rate", "p_duration", "pr_interval",
    "qrs_duration", "qt_interval", "qtc_bazett"
]

invalid_rows = []
for col in derived:
    invalid_rows.append({
        "variable": col,
        "zero_or_negative": int((clean[col] <= 0).sum()),
        "valid_count": int(clean[col].notna().sum())
    })

invalid = pd.DataFrame(invalid_rows)

# 6. 결측률 및 분포 분석
def summarize(data, name):
    result = []

    for col in FEATURE_COLS:
        s = data[col].replace([np.inf, -np.inf], np.nan)

        result.append({
            "variable": col,
            "total": len(data),
            "valid": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "missing_percent": round(s.isna().mean() * 100, 2),
            "min": s.min(),
            "p01": s.quantile(0.01),
            "median": s.median(),
            "p99": s.quantile(0.99),
            "max": s.max()
        })

    result = pd.DataFrame(result)
    result.to_csv(
        OUT_DIR / f"{name}_quality.csv",
        index=False
    )
    return result

all_quality = summarize(clean, "ecg_all")

print("\n[전체 ECG 측정값 품질]")
print(all_quality.to_string(index=False))

print("\n[파생 변수 0 이하 확인]")
print(invalid.to_string(index=False))

# 7. 심부전 코호트 연결 검사만 분석
cohort["admittime"] = pd.to_datetime(cohort["admittime"])
cohort["dischtime"] = pd.to_datetime(cohort["dischtime"])
clean["ecg_time"] = pd.to_datetime(clean["ecg_time"])

matched = cohort.merge(
    clean,
    on="subject_id",
    how="inner",
    validate="many_to_many"
)

inpatient_mask = (
    (matched["ecg_time"] >= matched["admittime"])
    & (matched["ecg_time"] <= matched["dischtime"])
)

window_180_mask = (
    (matched["ecg_time"] >=
     matched["admittime"] - pd.Timedelta(days=180))
    & (matched["ecg_time"] <= matched["dischtime"])
)

window_365_mask = (
    (matched["ecg_time"] >=
     matched["admittime"] - pd.Timedelta(days=365))
    & (matched["ecg_time"] <= matched["dischtime"])
)

for name, mask in [
    ("inpatient", inpatient_mask),
    ("180d", window_180_mask),
    ("365d", window_365_mask)
]:
    subset = matched.loc[mask].copy()

    print(f"\n[{name} ECG]")
    print("연결 검사 수:", subset["study_id"].nunique())
    print("연결 입원 수:", subset["hadm_id"].nunique())

    quality = summarize(subset, f"ecg_{name}")
    print(
        quality[
            ["variable", "valid", "missing_percent"]
        ].to_string(index=False)
    )

# 8. 보고서 저장
sentinel.to_csv(
    OUT_DIR / "ecg_sentinel_29999.csv", index=False
)
invalid.to_csv(
    OUT_DIR / "ecg_invalid_derived.csv", index=False
)

print("\n품질 검증 완료")
print("저장 위치:", OUT_DIR)