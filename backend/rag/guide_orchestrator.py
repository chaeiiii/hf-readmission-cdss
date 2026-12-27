
"""HeartLink Orchestrator 1차 실험.
미확정 검사 일정 관련 경고가 있는 EDU_08만 1회 재작성한다.
의료진 승인이나 임상적 안전성 검증을 대신하지 않는다.
"""

import copy
import json
from pathlib import Path

if __package__:
    from .llm_client import OllamaClient
    from .patient_guide_validator import validate_patient_guide
else:
    from llm_client import OllamaClient
    from patient_guide_validator import validate_patient_guide


TARGET_ID = "EDU_08"
TARGET_WARNING = "확인되지 않은 검사 일정"


def target_warnings(report):
    return [
        w for w in report.get("warnings", [])
        if w.startswith(TARGET_ID + ":")
        and TARGET_WARNING in w
    ]


def repair_draft(draft, *, llm=None):
    result = copy.deepcopy(draft)
    original_report = validate_patient_guide(result)
    result["validation"] = original_report

    log = {
        "target": TARGET_ID,
        "attempted": False,
        "accepted": False,
        "workflow_status": "draft_review_required",
        "reason": None,
        "before_warnings": original_report["warnings"],
    }

    if not target_warnings(original_report):
        log["reason"] = "재작성 대상 경고 없음"
        return result, log

    section = next(
        (s for s in result["sections"] if s["id"] == TARGET_ID),
        None,
    )

    if section is None:
        log["reason"] = "대상 교육 항목 없음"
        return result, log

    patient_data = section.get("patient_data", {})

    # 검사 일정이 확인된 환자는 이번 실험 대상에서 제외
    if patient_data.get("lab_follow_up") is not None:
        log["reason"] = "검사 일정 정보 존재: 자동 재작성 제외"
        return result, log

    original_text = section["final_draft_text"]

    prompt = f"""
당신은 의료진 검토 전 심부전 퇴원교육 초안을
수정하는 보조 시스템입니다.

[환자정보]
{json.dumps(patient_data, ensure_ascii=False)}

[기존 안내문]
{original_text}

[수정 목적]
확정되지 않은 검사 일정이나 검사 계획을
이미 안내받았거나 예약된 것처럼 표현한 부분을 수정하세요.

[필수 규칙]
1. 검사 일정이 확인되지 않았으므로
   검사가 예약되었거나 예정되었다고 단정하지 마세요.
2. 확정된 외래 일정은 정확하게 유지하세요.
3. 증상 기록, 외래 방문 등 기존의 안전한 교육 내용은 유지하세요.
4. 새로운 약물, 진단, 검사 날짜, 치료 지시를 만들지 마세요.
5. 환자가 이해하기 쉬운 자연스러운 한국어로 작성하세요.
6. 교육 문장은 2~3문장으로 작성하세요.
7. 의료진 검토가 필요한 초안입니다.

JSON 객체만 출력하세요.

{{
  "final_draft_text": "수정된 교육 문장"
}}
"""

    log["attempted"] = True

    try:
        client = OllamaClient() if llm is None else llm
        response = json.loads(client.generate(prompt))

        new_text = response.get("final_draft_text")

        if not isinstance(new_text, str) or not new_text.strip():
            raise ValueError("수정된 문장이 비어 있습니다.")

        new_text = new_text.strip()

        # 원본은 보존하고 후보 문장에서만 검증한다.
        candidate = copy.deepcopy(result)
        candidate_section = next(
            s for s in candidate["sections"]
            if s["id"] == TARGET_ID
        )
        candidate_section["final_draft_text"] = new_text

        candidate_report = validate_patient_guide(candidate)

        log["original_text"] = original_text
        log["candidate_text"] = new_text
        log["after_warnings"] = candidate_report["warnings"]

        # 대상 경고가 남아 있거나 새로운 오류·경고가
        # 생겼으면 후보를 자동 채택하지 않는다.
        other_original_warnings = [
            w for w in original_report["warnings"]
            if w not in target_warnings(original_report)
        ]

        if (
            candidate_report["errors"]
            or target_warnings(candidate_report)
            or any(
                w not in other_original_warnings
                for w in candidate_report["warnings"]
            )
        ):
            log["workflow_status"] = "repair_failed_review_required"
            log["reason"] = "재검증 실패: 원본 유지"
            return result, log

        candidate["validation"] = candidate_report
        log["accepted"] = True
        log["reason"] = "규칙 기반 재검증 통과: 수정 초안 채택"

        return candidate, log

    except Exception as exc:
        log["workflow_status"] = "repair_failed_review_required"
        log["reason"] = f"재작성 실패: {exc}"
        return result, log


if __name__ == "__main__":
    source = Path("experiments/D_after_info_status.json")
    draft = json.loads(source.read_text(encoding="utf-8"))

    repaired, log = repair_draft(draft)

    output = Path("experiments/D_orchestrated.json")
    output.write_text(
        json.dumps(
            {
                "draft": repaired,
                "orchestrator_log": log,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("재작성 시도:", log["attempted"])
    print("수정 초안 채택:", log["accepted"])
    print("처리 결과:", log["reason"])

    if "original_text" in log:
        print("\n[수정 전]")
        print(log["original_text"])

        print("\n[수정 후보]")
        print(log["candidate_text"])

    print("\n[최종 검증]")
    print(json.dumps(
        repaired["validation"],
        ensure_ascii=False,
        indent=2,
    ))
