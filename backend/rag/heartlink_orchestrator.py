
"""HeartLink 통합 Orchestrator - 1차."""

import copy
import json
from pathlib import Path

from guide_orchestrator import repair_draft
from patient_detail_repair import repair_patient_details
from patient_guide_validator import validate_patient_guide


def run_orchestrator(draft):
    # 원본 보존
    result = copy.deepcopy(draft)

    # 1. 확인되지 않은 검사 일정 표현 수정 (EDU_08)
    result, safety_log = repair_draft(result)

    # 2. 환자정보 누락 보완 (EDU_04, EDU_09)
    result, detail_logs = repair_patient_details(result)

    # 3. 최종 검증
    result["validation"] = validate_patient_guide(result)

    # 재작성 실패 여부를 반영한 최종 상태
    safety_failed = (
        safety_log.get("workflow_status")
        == "repair_failed_review_required"
    )

    detail_failed = any(
        log.get("attempted") and not log.get("accepted")
        for log in detail_logs
    )

    validation_failed = (
        result["validation"]["validation_status"]
        != "checks_passed"
    )

    if safety_failed or detail_failed or validation_failed:
        result["status"] = "repair_failed_review_required"
    else:
        result["status"] = "draft_review_required"

    return {
        "draft": result,
        "orchestrator_log": {
            "safety_repair": safety_log,
            "detail_repairs": detail_logs,
        },
    }


if __name__ == "__main__":
    source = Path("experiments/D_prompt_improved.json")
    draft = json.loads(source.read_text(encoding="utf-8"))

    output = run_orchestrator(draft)

    path = Path("experiments/D_integrated_orchestrated.json")
    path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for log in output["orchestrator_log"]["detail_repairs"]:
        print(log["edu_id"], "채택:", log["accepted"])

    print(
        "최종 검증:",
        output["draft"]["validation"]["validation_status"]
    )
    print("저장 위치:", path)
