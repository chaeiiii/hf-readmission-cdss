
from pathlib import Path
import re
import numpy as np
import pandas as pd

# ==================================================
# 1. 경로 및 설정
# ==================================================

BASE = Path(__file__).resolve().parents[1]
ECG_DIR = BASE / "ecg"
OUT = ECG_DIR / "features"
OUT.mkdir(parents=True, exist_ok=True)

COHORT_PATH = BASE / "data" / "cohort.csv"

KEYS = ["subject_id", "study_id"]
REPORT_COLS = [f"report_{i}" for i in range(18)]

RAW_COLS = [
    "rr_interval", "p_onset", "p_end",
    "qrs_onset", "qrs_end", "t_end",
    "p_axis", "qrs_axis", "t_axis"
]

# 앞선 품질 검증에서 식별한 특수값 후보
SENTINELS = [29999, 32767, -32768, 65535, 65534]

# 검사 기간: 입원 시작 이전 허용 일수
WINDOWS = {
    "inpatient": 0,
    "180d": 180,
    "365d": 365
}

# ==================================================
# 2. 데이터 로드
# ==================================================

cohort = pd.read_csv(
    COHORT_PATH,
    usecols=[
        "subject_id", "hadm_id",
        "admittime", "dischtime"
    ],
    parse_dates=["admittime", "dischtime"]
)

records = pd.read_csv(
    ECG_DIR / "record_list.csv",
    usecols=KEYS + ["ecg_time"],
    parse_dates=["ecg_time"]
)

machine = pd.read_csv(
    ECG_DIR / "machine_measurements.csv",
    usecols=KEYS + ["ecg_time"]
            + RAW_COLS + REPORT_COLS,
    parse_dates=["ecg_time"],
    low_memory=False
)

assert len(cohort) == 8077
assert cohort["hadm_id"].is_unique
assert records["study_id"].is_unique
assert machine["study_id"].is_unique

assert cohort[
    ["subject_id", "hadm_id", "admittime", "dischtime"]
].notna().all().all()

assert (cohort["dischtime"] >= cohort["admittime"]).all()

print("[데이터 로드]")
print("기준 입원:", len(cohort))
print("ECG 검사:", len(records))
print("자동 측정값:", len(machine))

# ==================================================
# 3. ECG 검사 시각 검증
# ==================================================

ecg = records.merge(
    machine,
    on=KEYS,
    how="inner",
    suffixes=("_record", "_machine"),
    validate="one_to_one"
)

assert len(ecg) == len(records) == len(machine)

ecg["time_consistent"] = (
    ecg["ecg_time_record"]
    == ecg["ecg_time_machine"]
)

print("\n[검사 시각 검증]")
print("전체 ECG:", len(ecg))
print(
    "시각 불일치:",
    int(ecg["time_consistent"].eq(False).sum())
)

# 기본 분석은 시각 일치 ECG만 사용
ecg = ecg.loc[
    ecg["time_consistent"].eq(True)
].copy()

ecg["ecg_time"] = ecg["ecg_time_record"]

# 심부전 코호트 환자만 유지
ecg = ecg[
    ecg["subject_id"].isin(cohort["subject_id"])
].copy()

# ==================================================
# 4. 정량 측정값 정제
# ==================================================

for col in RAW_COLS:
    ecg[col] = pd.to_numeric(
        ecg[col], errors="coerce"
    )

    ecg[col] = ecg[col].mask(
        ecg[col].isin(SENTINELS)
    )

# 전기축의 물리적 범위 초과 값 제거
for col in ["p_axis", "qrs_axis", "t_axis"]:
    ecg[col] = ecg[col].where(
        ecg[col].between(-180, 180)
    )

# RR 간격은 양수만 사용
ecg["rr_interval"] = ecg["rr_interval"].where(
    ecg["rr_interval"] > 0
)

# 심박수
ecg["heart_rate"] = (
    60000 / ecg["rr_interval"]
)

# 시간 간격 파생 변수
ecg["p_duration"] = (
    ecg["p_end"] - ecg["p_onset"]
)

ecg["pr_interval"] = (
    ecg["qrs_onset"] - ecg["p_onset"]
)

ecg["qrs_duration"] = (
    ecg["qrs_end"] - ecg["qrs_onset"]
)

ecg["qt_interval"] = (
    ecg["t_end"] - ecg["qrs_onset"]
)

# QTc: Bazett 보정
ecg["qtc_bazett"] = (
    ecg["qt_interval"]
    / np.sqrt(ecg["rr_interval"] / 1000)
)

# 지속시간 0 이하 제거
DURATION_COLS = [
    "p_duration", "pr_interval",
    "qrs_duration", "qt_interval"
]

for col in DURATION_COLS:
    ecg[col] = ecg[col].where(ecg[col] > 0)

# QT가 유효하지 않으면 QTc도 결측
ecg["qtc_bazett"] = ecg["qtc_bazett"].where(
    ecg["qt_interval"].notna()
)

ecg.replace([np.inf, -np.inf], np.nan, inplace=True)

NUMERIC_FEATURES = [
    "heart_rate",
    "pr_interval",
    "p_duration",
    "qrs_duration",
    "qt_interval",
    "qtc_bazett",
    "p_axis",
    "qrs_axis",
    "t_axis"
]

# ==================================================
# 5. ECG 자동 판독문 결합
# ==================================================

ecg["report_text"] = (
    ecg[REPORT_COLS]
    .fillna("")
    .astype(str)
    .agg(" | ".join, axis=1)
    .str.strip(" | ")
)

PATTERNS = {
    "af": r"\b(?:atrial fibrillation|a[\s-]?fib|afib)\b",
    "atrial_flutter": r"\b(?:atrial flutter|a[\s-]?flutter)\b",
    "lbbb": r"\b(?:lbbb|left bundle branch block)\b",
    "rbbb": r"\b(?:rbbb|right bundle branch block)\b",
    "lvh": r"\b(?:lvh|left ventricular hypertrophy)\b",
    "sinus_tachycardia": r"\bsinus tachycardia\b",
    "av_block": (
        r"\b(?:av block|a-v block|"
        r"atrioventricular block|"
        r"(?:first|second|third|1st|2nd|3rd)"
        r"[\s-]+degree[\s-]+(?:a-v|av) block)\b"
    ),
    "st_t_abnormality": (
        r"\b(?:st[\s-]?t (?:changes|abnormalit\w*)|"
        r"st (?:elevation|depression)|"
        r"t wave (?:changes|inversion|abnormalit\w*))\b"
    )
}

UNCERTAIN = re.compile(
    r"\b(?:possible|probable|suspected|"
    r"cannot rule out|can't rule out|"
    r"consider|borderline|questionable|"
    r"may be|suggestive of)\b",
    re.IGNORECASE
)

NEGATIVE = re.compile(
    r"\b(?:no|without|negative for|"
    r"no evidence of|absence of)\b",
    re.IGNORECASE
)

def classify_finding(text, pattern):
    """
    탐색용 자동 판독 범주.
    문구 단위의 명시/의심/부정을 구분한다.
    최종 임상 확진 라벨이 아님.
    """
    if not isinstance(text, str) or not text.strip():
        return "no_report"

    mentions = []

    # 각 report 문장을 별도로 처리
    for segment in text.split("|"):
        segment = segment.strip()

        for match in re.finditer(
            pattern, segment, flags=re.IGNORECASE
        ):
            # 키워드 앞 문맥 확인
            prefix = segment[
                max(0, match.start() - 60):match.start()
            ]

            if NEGATIVE.search(prefix):
                mentions.append("negative")
            elif UNCERTAIN.search(prefix):
                mentions.append("uncertain")
            else:
                mentions.append("explicit")

    if not mentions:
        return "unmentioned"

    # 여러 표현이 함께 나오면 명시적 소견 우선
    for status in ["explicit", "uncertain", "negative"]:
        if status in mentions:
            return status

    return "unmentioned"

for name, pattern in PATTERNS.items():
    ecg[f"ecg_{name}_status"] = ecg["report_text"].map(
        lambda text: classify_finding(text, pattern)
    )

STATUS_FEATURES = [
    f"ecg_{name}_status" for name in PATTERNS
]

# ==================================================
# 6. 입원별 마지막 ECG 선택
# ==================================================

def build_features(window_name, days):

    print(f"\n[{window_name} ECG 생성]")

    matched = cohort.merge(
        ecg,
        on="subject_id",
        how="inner",
        validate="many_to_many"
    )

    start_time = (
        matched["admittime"]
        - pd.Timedelta(days=days)
    )

    mask = (
        matched["ecg_time"].ge(start_time)
        & matched["ecg_time"].le(matched["dischtime"])
    )

    matched = matched.loc[mask].copy()

    # 기간 내 가장 마지막 가용 ECG
    last = (
        matched.sort_values(
            ["hadm_id", "ecg_time", "study_id"]
        )
        .drop_duplicates("hadm_id", keep="last")
        .copy()
    )

    # 마지막 검사부터 퇴원까지 경과일
    last["ecg_recency_days"] = (
        last["dischtime"] - last["ecg_time"]
    ).dt.total_seconds() / 86400

    selected_cols = (
        ["hadm_id", "study_id", "ecg_time"]
        + NUMERIC_FEATURES
        + STATUS_FEATURES
        + ["ecg_recency_days"]
    )

    features = last[selected_cols].copy()

    features = features.rename(columns={
        "study_id": "ecg_study_id",
        "ecg_time": "ecg_last_time"
    })

    # 전체 8077건 유지
    result = cohort[
        ["subject_id", "hadm_id"]
    ].merge(
        features,
        on="hadm_id",
        how="left",
        validate="one_to_one"
    )

    result["has_ecg"] = (
        result["ecg_study_id"].notna().astype(int)
    )

    # ECG 자체가 없는 경우 별도 구분
    for col in STATUS_FEATURES:
        result[col] = result[col].fillna("no_ecg")

    # 측정값 확보 여부
    for col in NUMERIC_FEATURES:
        result[f"{col}_available"] = (
            result[col].notna().astype(int)
        )

    # QC
    assert len(result) == 8077
    assert result["hadm_id"].is_unique
    assert result["hadm_id"].notna().all()

    assert (
        result["has_ecg"].sum()
        == result["ecg_study_id"].notna().sum()
    )

    assert (
        result.loc[
            result["has_ecg"] == 1,
            "ecg_recency_days"
        ] >= 0
    ).all()

    # 파일 저장
    path = OUT / f"ecg_features_{window_name}.csv"
    result.to_csv(path, index=False)

    print("ECG 확보 입원:", int(result["has_ecg"].sum()))
    print(
        "확보율:",
        round(result["has_ecg"].mean() * 100, 2),
        "%"
    )
    print("전체 행 수:", len(result))
    print("hadm_id 중복:", result["hadm_id"].duplicated().sum())
    print("저장:", path)

    return result

# ==================================================
# 7. 기간별 데이터셋 생성
# ==================================================

datasets = {}

for window_name, days in WINDOWS.items():
    datasets[window_name] = build_features(
        window_name, days
    )

# ==================================================
# 8. 변수별 확보율 보고서
# ==================================================

quality_rows = []

for window_name, data in datasets.items():

    for col in NUMERIC_FEATURES:
        quality_rows.append({
            "window": window_name,
            "variable": col,
            "valid_count": int(data[col].notna().sum()),
            "missing_count": int(data[col].isna().sum()),
            "missing_percent": round(
                data[col].isna().mean() * 100, 2
            )
        })

quality = pd.DataFrame(quality_rows)

quality.to_csv(
    OUT / "ecg_feature_quality.csv",
    index=False
)

# 판독 범주별 분포
status_rows = []

for window_name, data in datasets.items():
    for col in STATUS_FEATURES:
        counts = data[col].value_counts(dropna=False)
        for status, count in counts.items():
            status_rows.append({
                "window": window_name,
                "variable": col,
                "status": status,
                "count": int(count)
            })

pd.DataFrame(status_rows).to_csv(
    OUT / "ecg_report_status_summary.csv",
    index=False
)

print("\n모든 ECG 특성 데이터셋 생성 완료")
print("저장 위치:", OUT)
