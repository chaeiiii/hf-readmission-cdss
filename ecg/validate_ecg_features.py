
import os
from pathlib import Path
import numpy as np
import pandas as pd

# ==================================================
# 1. 경로 및 설정
# ==================================================

BASE = Path(os.environ["HF_COHORT_DIR"]).resolve()
ECG = BASE / "ecg"
FEATURE_DIR = ECG / "features"
OUT = ECG / "quality_results"
OUT.mkdir(parents=True, exist_ok=True)

COHORT_PATH = BASE / "data" / "cohort.csv"

WINDOWS = {
    "inpatient": 0,
    "180d": 180,
    "365d": 365
}

NUMERIC = [
    "heart_rate", "pr_interval", "p_duration",
    "qrs_duration", "qt_interval", "qtc_bazett",
    "p_axis", "qrs_axis", "t_axis"
]

FINDINGS = [
    "af", "atrial_flutter", "lbbb", "rbbb",
    "lvh", "sinus_tachycardia", "av_block",
    "st_t_abnormality"
]

STATUS_COLS = [
    f"ecg_{name}_status" for name in FINDINGS
]

ALLOWED_STATUS = {
    "explicit", "uncertain", "negative",
    "unmentioned", "no_report", "no_ecg"
}

# 탐색용 범위: 범위 이탈 = 오류 확정 아님
RANGES = {
    "heart_rate": (30, 200),
    "pr_interval": (80, 400),
    "p_duration": (40, 200),
    "qrs_duration": (40, 250),
    "qt_interval": (200, 700),
    "qtc_bazett": (250, 700),
    "p_axis": (-180, 180),
    "qrs_axis": (-180, 180),
    "t_axis": (-180, 180)
}

cohort = pd.read_csv(
    COHORT_PATH,
    usecols=[
        "subject_id", "hadm_id",
        "admittime", "dischtime"
    ],
    parse_dates=["admittime", "dischtime"]
)

assert len(cohort) == 8077
assert cohort["hadm_id"].is_unique

datasets = {}
qc_rows = []
numeric_rows = []
status_rows = []

# ==================================================
# 2. 기간별 데이터셋 검증
# ==================================================

for window, days in WINDOWS.items():

    print(f"\n{'=' * 55}")
    print(f"[{window} ECG 품질 검증]")
    print("=" * 55)

    path = FEATURE_DIR / f"ecg_features_{window}_v3.csv"

    df = pd.read_csv(
        path,
        parse_dates=["ecg_last_time"]
    )

    required = [
        "subject_id", "hadm_id", "has_ecg",
        "ecg_study_id", "ecg_last_time",
        "ecg_recency_days"
    ] + NUMERIC + STATUS_COLS

    missing_cols = sorted(set(required) - set(df.columns))
    assert not missing_cols, f"누락 컬럼: {missing_cols}"

    # 2-1. 기본 무결성
    checks = {
        "row_count_8077": len(df) == 8077,
        "unique_hadm_id": df["hadm_id"].is_unique,
        "no_missing_id": df[
            ["subject_id", "hadm_id"]
        ].notna().all().all(),
        "same_hadm_ids": (
            set(df["hadm_id"]) == set(cohort["hadm_id"])
        )
    }

    # 2-2. 코호트와 환자 ID 일치
    joined = df.merge(
        cohort,
        on="hadm_id",
        how="left",
        suffixes=("", "_cohort"),
        validate="one_to_one"
    )

    checks["subject_id_matches"] = (
        joined["subject_id"]
        .eq(joined["subject_id_cohort"])
        .all()
    )

    has_ecg = df["has_ecg"].eq(1)
    no_ecg = df["has_ecg"].eq(0)

    checks["valid_has_ecg"] = (
        df["has_ecg"].isin([0, 1]).all()
    )

    checks["ecg_id_consistency"] = (
        df["ecg_study_id"].notna().eq(has_ecg).all()
    )

    # 2-3. ECG 없는 입원의 결측 일관성
    checks["no_ecg_numeric_missing"] = (
        df.loc[no_ecg, NUMERIC]
        .isna().all().all()
    )

    checks["no_ecg_status_consistency"] = (
        df.loc[no_ecg, STATUS_COLS]
        .eq("no_ecg").all().all()
    )

    checks["no_ecg_time_missing"] = (
        df.loc[
            no_ecg,
            ["ecg_last_time", "ecg_recency_days"]
        ].isna().all().all()
    )

    checks["ecg_time_present"] = (
        df.loc[has_ecg, "ecg_last_time"]
        .notna().all()
    )

    # 2-4. 검사 시점 검증
    time_valid = (
        joined["ecg_last_time"].ge(
            joined["admittime"] - pd.Timedelta(days=days)
        )
        & joined["ecg_last_time"].le(joined["dischtime"])
    )

    checks["time_window_valid"] = (
        time_valid.loc[has_ecg].all()
    )

    recency_calc = (
        joined["dischtime"] - joined["ecg_last_time"]
    ).dt.total_seconds() / 86400

    checks["recency_matches"] = np.allclose(
        df.loc[has_ecg, "ecg_recency_days"],
        recency_calc.loc[has_ecg],
        rtol=0,
        atol=1e-6,
        equal_nan=False
    )

    checks["recency_nonnegative"] = (
        df.loc[has_ecg, "ecg_recency_days"]
        .ge(0).all()
    )

    # 2-5. 판독 소견 검증
    checks["status_values_valid"] = (
        df[STATUS_COLS]
        .isin(ALLOWED_STATUS)
        .all().all()
    )

    checks["no_ecg_status_on_record"] = (
        ~df.loc[has_ecg, STATUS_COLS]
        .eq("no_ecg").any().any()
    )

    # 2-6. 측정값 가용 여부 검증
    for col in NUMERIC:
        flag = f"{col}_available"
        checks[f"{col}_flag_valid"] = (
            flag in df.columns
            and df[flag].eq(df[col].notna().astype(int)).all()
        )

    # 검사 결과 출력
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

        qc_rows.append({
            "window": window,
            "check": name,
            "passed": bool(passed)
        })

    # 2-7. 정량 변수 품질
    print("\n[정량 변수 품질: ECG 확보 입원 기준]")

    for col in NUMERIC:
        values = df.loc[has_ecg, col].replace(
            [np.inf, -np.inf], np.nan
        )

        lower, upper = RANGES[col]
        outlier = (
            values.notna()
            & ~values.between(lower, upper)
        )

        row = {
            "window": window,
            "variable": col,
            "ecg_admissions": int(has_ecg.sum()),
            "valid": int(values.notna().sum()),
            "missing": int(values.isna().sum()),
            "missing_pct": round(
                values.isna().mean() * 100, 2
            ),
            "outlier_count": int(outlier.sum()),
            "outlier_pct_valid": round(
                outlier.sum() / values.notna().sum() * 100
                if values.notna().sum() else 0,
                2
            ),
            "min": values.min(),
            "median": values.median(),
            "max": values.max()
        }

        numeric_rows.append(row)

        print(
            f"{col:16s} "
            f"결측 {row['missing_pct']:6.2f}% "
            f"범위 이탈 {row['outlier_count']:4d}건"
        )

    # 2-8. 판독 소견 분포
    for col in STATUS_COLS:
        counts = df[col].value_counts(dropna=False)

        for status, count in counts.items():
            status_rows.append({
                "window": window,
                "finding": col,
                "status": status,
                "count": int(count)
            })

    print("\n[판독 소견 상태별 합계]")
    print(
        df.loc[has_ecg, STATUS_COLS]
        .apply(pd.Series.value_counts)
        .fillna(0)
        .sum(axis=1)
        .astype(int)
    )

    print("\n[확보 현황]")
    print("전체 입원:", len(df))
    print("ECG 확보:", int(has_ecg.sum()))
    print("확보율:", round(has_ecg.mean() * 100, 2), "%")

    datasets[window] = df

# ==================================================
# 3. 기간별 확보 일관성
# ==================================================

print("\n[기간별 ECG 확보 일관성]")

id_sets = {
    name: set(
        data.loc[
            data["has_ecg"].eq(1), "hadm_id"
        ]
    )
    for name, data in datasets.items()
}

subset_checks = {
    "inpatient_subset_180d": (
        id_sets["inpatient"] <= id_sets["180d"]
    ),
    "180d_subset_365d": (
        id_sets["180d"] <= id_sets["365d"]
    )
}

for name, passed in subset_checks.items():
    print(f"{'PASS' if passed else 'FAIL'} | {name}")

    qc_rows.append({
        "window": "cross_window",
        "check": name,
        "passed": bool(passed)
    })

# 동일한 최신 ECG가 선택됐는지 확인
for small, large in [
    ("inpatient", "180d"),
    ("180d", "365d")
]:
    a = datasets[small][
        ["hadm_id", "ecg_study_id"]
    ].rename(columns={"ecg_study_id": "study_a"})

    b = datasets[large][
        ["hadm_id", "ecg_study_id"]
    ].rename(columns={"ecg_study_id": "study_b"})

    compare = a.merge(
        b, on="hadm_id", validate="one_to_one"
    )

    both = compare["study_a"].notna()

    changed = (
        compare.loc[both, "study_a"]
        != compare.loc[both, "study_b"]
    ).sum()

    print(
        f"{small} -> {large} "
        f"공통 확보 입원의 마지막 ECG 변경: {changed}건"
    )

    qc_rows.append({
        "window": "cross_window",
        "check": f"same_last_ecg_{small}_{large}",
        "passed": bool(changed == 0)
    })

# ==================================================
# 4. 결과 저장
# ==================================================

qc = pd.DataFrame(qc_rows)
numeric = pd.DataFrame(numeric_rows)
statuses = pd.DataFrame(status_rows)

qc.to_csv(
    OUT / "ecg_final_qc.csv", index=False
)

numeric.to_csv(
    OUT / "ecg_final_numeric_quality.csv", index=False
)

statuses.to_csv(
    OUT / "ecg_final_status_quality.csv", index=False
)

print("\n[최종 QC 결과]")
print("PASS:", int(qc["passed"].sum()))
print("FAIL:", int((~qc["passed"]).sum()))

if not qc["passed"].all():
    print("주의: FAIL 항목을 확인해야 합니다.")

print("\n결과 저장 완료:", OUT)
