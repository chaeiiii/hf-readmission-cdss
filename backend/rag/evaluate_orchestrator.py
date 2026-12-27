
"""HeartLink Baseline vs Orchestrator 비교 평가."""

import json
import time
from pathlib import Path

from heartlink_orchestrator import run_orchestrator
from patient_guide_validator import validate_patient_guide


BASE = Path("experiments/baseline_v2/results")
OUT = Path("experiments/orchestrator_v1")
OUT.mkdir(parents=True, exist_ok=True)


def detail_missing(report):
    """자동 재작성 대상으로 정의한 환자정보 누락만 집계."""
    return sum(
        (
            "EDU_04:" in notice
            and "입력된 증상" in notice
            and "안내문에 없음" in notice
        ) or (
            "EDU_09:" in notice
            and "CKD 과거력" in notice
            and "명시되지 않았습니다" in notice
        )
        for notice in report["notices"]
    )


summary = []

for case_id in "ABCDE":
    print(f"\n===== 환자 {case_id} =====", flush=True)

    source = BASE / f"{case_id}.json"
    draft = json.loads(source.read_text(encoding="utf-8"))

    # 같은 Validator로 기존 결과 재평가
    before = validate_patient_guide(draft)

    start = time.perf_counter()

    output = run_orchestrator(draft)

    elapsed = round(time.perf_counter() - start, 2)

    improved = output["draft"]
    after = validate_patient_guide(improved)

    safety_log = output["orchestrator_log"]["safety_repair"]
    detail_logs = output["orchestrator_log"]["detail_repairs"]

    attempted = int(safety_log["attempted"])
    accepted = int(safety_log["accepted"])

    attempted += sum(
        int(log["attempted"]) for log in detail_logs
    )
    accepted += sum(
        int(log["accepted"]) for log in detail_logs
    )

    row = {
        "case_id": case_id,
        "before_errors": before["error_count"],
        "after_errors": after["error_count"],
        "before_warnings": before["warning_count"],
        "after_warnings": after["warning_count"],
        "before_detail_missing": detail_missing(before),
        "after_detail_missing": detail_missing(after),
        "repair_attempted": attempted,
        "repair_accepted": accepted,
        "workflow_status": improved["status"],
        "elapsed_seconds": elapsed,
    }

    summary.append(row)

    (OUT / f"{case_id}.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"경고: {row['before_warnings']} → "
        f"{row['after_warnings']}"
    )
    print(
        f"환자정보 누락: {row['before_detail_missing']} → "
        f"{row['after_detail_missing']}"
    )
    print(f"재작성 채택: {accepted}/{attempted}")
    print(f"처리 상태: {improved['status']}")
    print(f"소요 시간: {elapsed}초", flush=True)

(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== 전체 평가 요약 =====")
print("평가 환자 수:", len(summary))
print(
    "경고 합계:",
    sum(x["before_warnings"] for x in summary),
    "→",
    sum(x["after_warnings"] for x in summary),
)
print(
    "환자정보 누락 합계:",
    sum(x["before_detail_missing"] for x in summary),
    "→",
    sum(x["after_detail_missing"] for x in summary),
)
print(
    "재작성 채택:",
    sum(x["repair_accepted"] for x in summary),
    "/",
    sum(x["repair_attempted"] for x in summary),
)
print("평가 결과:", OUT / "summary.json")
