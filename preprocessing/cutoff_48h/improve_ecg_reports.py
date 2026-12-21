
from pathlib import Path
import os
import re
import pandas as pd

BASE = Path(os.environ.get("HF_COHORT", "hf_cohort")).expanduser()
ECG = BASE / "ecg"
FEATURES = ECG / "features"
OUT = ECG / "quality_results" / "report_v3"
OUT.mkdir(parents=True, exist_ok=True)

WINDOWS = ["inpatient", "180d", "365d"]
REPORT_COLS = [f"report_{i}" for i in range(18)]

PATTERNS = {
    "af": r"\b(?:atrial fibrillation|a[\s-]?fib|afib)\b",
    "atrial_flutter": r"\b(?:atrial flutter|a[\s-]?flutter)\b",
    "lbbb": r"\b(?:lbbb|left bundle branch block)\b",
    "rbbb": r"\b(?:rbbb|right bundle branch block)\b",
    "lvh": r"\b(?:lvh|left ventricular hypertrophy)\b",
    "sinus_tachycardia": r"\bsinus tachycardia\b",
    "av_block": (
        r"\b(?:a[\s-]?v|atrioventricular)"
        r"\s+block\b"
    ),
    "st_t_abnormality": (
        r"\b(?:"
        r"st[\s-]?t\s+(?:changes|abnormalit\w*)"
        r"|st(?:\s+segment)?\s+"
        r"(?:changes|elevation|depression|abnormalit\w*)"
        r"|t[\s-]?wave\s+"
        r"(?:changes|inversion|abnormalit\w*)"
        r")\b"
    )
}

# 의심 표현이 대상 소견 바로 앞에 있는 경우
UNCERTAIN_BEFORE = re.compile(
    r"(?:possible|probable|suspected|"
    r"cannot rule out|can't rule out|"
    r"consider|borderline|questionable|"
    r"suggestive of)\s+(?:an?\s+)?$",
    re.I
)

NEGATIVE_BEFORE = re.compile(
    r"(?:no evidence of|negative for|"
    r"absence of|without|no)\s+(?:an?\s+)?$",
    re.I
)


def classify_segment(segment, finding, pattern):
    statuses = []

    for match in re.finditer(pattern, segment, re.I):
        prefix = segment[:match.start()]
        local = prefix[-100:].lower()

        # 심방조동의 전도비와 병적 AV Block 구분
        if finding == "av_block":
            flutter_ratio = re.search(
                r"atrial flutter.*?\b\d+\s*:\s*\d+"
                r"\s*a[\s-]?v block\b",
                segment,
                re.I
            )

            degree_block = re.search(
                r"\b(?:1st|2nd|3rd|first|second|third)"
                r"[\s-]+degree",
                segment,
                re.I
            )

            if flutter_ratio and not degree_block:
                continue

        negative = re.search(
            r"(?:no evidence of|negative for|"
            r"absence of|without|no)\s+"
            r"(?:an?\s+)?$",
            local
        )

        uncertain = re.search(
            r"(?:possible|probable|suspected|"
            r"cannot rule out|can't rule out|"
            r"consider(?:\s+acute)?|questionable|suggestive of|"
            r"borderline)"
            r"\s+(?:an?\s+)?"
            r"(?:atypical\s+|incomplete\s+)?$",
            local
        )

        borderline_degree = re.search(
            r"\bborderline\s+"
            r"(?:1st|2nd|3rd|first|second|third)"
            r"[\s-]+degree\s+"
            r"(?:a[\s-]?v\s*)?$",
            local
        )

        may_be_due_to = (
            finding == "lvh"
            and re.search(
                r"\bmay be due to\s+$",
                local
            )
        )

        possible_lvh_stt = (
            finding == "st_t_abnormality"
            and re.search(
                r"\b(?:possible|probable)\s+"
                r"(?:lvh|left ventricular hypertrophy)"
                r"\s+with\s+$",
                local
            )
        )

        if negative:
            status = "negative"
        elif (
            uncertain
            or borderline_degree
            or may_be_due_to
            or possible_lvh_stt
        ):
            status = "uncertain"
        else:
            status = "explicit"

        statuses.append(status)

    return statuses



def classify_finding(text, finding, pattern):
    if not isinstance(text, str) or not text.strip():
        return "no_report"

    statuses = []

    for segment in text.split("|"):
        statuses.extend(
            classify_segment(segment.strip(), finding, pattern)
        )

    if not statuses:
        return "unmentioned"

    # 복수 기록이 있으면 명시적 소견 우선
    for status in ["explicit", "uncertain", "negative"]:
        if status in statuses:
            return status

    return "unmentioned"


# --------------------------------------------------
# 1. 기존 특성 CSV 로드
# --------------------------------------------------

datasets = {}

for window in WINDOWS:
    df = pd.read_csv(
        FEATURES / f"ecg_features_{window}.csv",
        dtype={"ecg_study_id": "Int64"}
    )

    assert len(df) == 8077
    assert df["hadm_id"].is_unique

    datasets[window] = df

# 세 데이터셋에서 실제 선택된 ECG만 추출
selected_ids = set()

for df in datasets.values():
    selected_ids.update(
        df["ecg_study_id"].dropna().astype(int).tolist()
    )

print("[재분류 대상]")
print("고유 ECG 검사:", len(selected_ids))


# --------------------------------------------------
# 2. 원본 자동 판독문 로드
# --------------------------------------------------

machine = pd.read_csv(
    ECG / "machine_measurements.csv",
    usecols=["study_id", "subject_id"] + REPORT_COLS,
    low_memory=False
)

machine = machine[
    machine["study_id"].isin(selected_ids)
].copy()

assert machine["study_id"].is_unique
assert set(machine["study_id"]) == selected_ids

machine["report_text"] = (
    machine[REPORT_COLS]
    .fillna("")
    .astype(str)
    .agg(" | ".join, axis=1)
    .str.strip(" | ")
)

# --------------------------------------------------
# 3. 개선 분류 함수 적용
# --------------------------------------------------

for finding, pattern in PATTERNS.items():
    col = f"ecg_{finding}_status"

    machine[col] = machine["report_text"].map(
        lambda text: classify_finding(
            text, finding, pattern
        )
    )

# 불완전 각차단 별도 플래그
for name in ["lbbb", "rbbb"]:
    pattern = PATTERNS[name]

    def has_incomplete(text):
        if not isinstance(text, str):
            return 0

        for segment in text.split("|"):
            if re.search(
                r"\bincomplete\b.{0,25}" + pattern,
                segment,
                re.I
            ):
                return 1
        return 0

    machine[f"ecg_{name}_incomplete"] = (
        machine["report_text"].map(has_incomplete)
    )

STATUS_COLS = [
    f"ecg_{name}_status" for name in PATTERNS
]

EXTRA_COLS = [
    "ecg_lbbb_incomplete",
    "ecg_rbbb_incomplete"
]

# --------------------------------------------------
# 4. 기존 데이터셋의 판독 컬럼만 교체
# --------------------------------------------------

comparison_rows = []
changed_examples = []

for window, old in datasets.items():

    new_status_cols = STATUS_COLS + EXTRA_COLS

    # 기존 판독 관련 컬럼만 제거
    base = old.drop(
        columns=STATUS_COLS + EXTRA_COLS,
        errors="ignore"
    )

    report = machine[
        ["subject_id", "study_id", "report_text"]
        + new_status_cols
    ].rename(
        columns={"study_id": "ecg_study_id"}
    )

    new = base.merge(
        report,
        on=["subject_id", "ecg_study_id"],
        how="left",
        validate="many_to_one"
    )

    # ECG 미확보와 소견 미언급 구분
    no_ecg = new["has_ecg"].eq(0)

    for col in STATUS_COLS:
        new.loc[no_ecg, col] = "no_ecg"

    for col in EXTRA_COLS:
        new.loc[no_ecg, col] = 0

    assert len(new) == 8077
    assert new["hadm_id"].is_unique

    # 기존 정량값·검사 선택이 유지됐는지 검증
    assert (
        old["ecg_study_id"].fillna(-1).tolist()
        == new["ecg_study_id"].fillna(-1).tolist()
    )

    assert (
        old["has_ecg"].tolist()
        == new["has_ecg"].tolist()
    )

    for name in PATTERNS:
        col = f"ecg_{name}_status"

        compare = pd.DataFrame({
            "old": old[col],
            "new": new[col]
        })

        changed = compare["old"].ne(compare["new"])
        n_changed = int(changed.sum())

        comparison_rows.append({
            "window": window,
            "finding": name,
            "changed_count": n_changed,
            "explicit_before": int(
                old[col].eq("explicit").sum()
            ),
            "explicit_after": int(
                new[col].eq("explicit").sum()
            ),
            "uncertain_before": int(
                old[col].eq("uncertain").sum()
            ),
            "uncertain_after": int(
                new[col].eq("uncertain").sum()
            )
        })

        if n_changed:
            temp = new.loc[
                changed,
                ["hadm_id", "ecg_study_id", "report_text"]
            ].copy()

            temp["window"] = window
            temp["finding"] = name
            temp["old_status"] = old.loc[changed, col].values
            temp["new_status"] = new.loc[changed, col].values

            changed_examples.append(temp)

    # 원본 판독문은 검토용에만 보관
    new = new.drop(columns=["report_text"])

    output = FEATURES / f"ecg_features_{window}_v3.csv"
    new.to_csv(output, index=False)

    print(f"\n[{window}]")
    print("행 수:", len(new))
    print("ECG 확보:", int(new["has_ecg"].sum()))
    print("저장:", output)

# --------------------------------------------------
# 5. 수정 전후 비교 저장
# --------------------------------------------------

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    OUT / "ecg_report_v3_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

if changed_examples:
    examples = pd.concat(
        changed_examples,
        ignore_index=True
    )

    # 중복 검토 기록 제거
    examples = examples.drop_duplicates(
        ["window", "hadm_id", "finding"]
    )

    examples.to_csv(
        OUT / "ecg_report_v3_changed_examples.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n[분류 변경 건수]")
print(
    comparison.pivot(
        index="finding",
        columns="window",
        values="changed_count"
    ).to_string()
)

print("\n작업 완료:", OUT)


print("\n[180일 기준 분류 변경 상세]")

old = datasets["180d"]

new = pd.read_csv(
    FEATURES / "ecg_features_180d_v3.csv"
)

for name in PATTERNS:
    col = f"ecg_{name}_status"

    transitions = pd.crosstab(
        old[col],
        new[col],
        rownames=["before"],
        colnames=["after"]
    )

    print(f"\n[{name}]")
    print(transitions.to_string())



