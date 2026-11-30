
"""HeartLink: 환자정보 누락 항목의 선택적 재작성 실험."""

import copy
import json
from pathlib import Path

from llm_client import OllamaClient
from patient_guide_validator import validate_patient_guide


TARGET_RULES = {
    "EDU_04": "확인된 증상을 일반화하지 말고 정확히 명시",
    "EDU_09": "확인된 만성콩팥병(CKD) 과거력을 명확히 명시",
}


def missing_detail_notices(report, edu_id):
    notices = report.get("notices", [])

    if edu_id == "EDU_04":
        return [
            n for n in notices
            if n.startswith("EDU_04:")
            and "입력된 증상" in n
            and "안내문에 없음" in n
        ]

    if edu_id == "EDU_09":
        return [
            n for n in notices
            if n.startswith("EDU_09:")
            and "CKD 과거력" in n
            and "명시되지 않았습니다" in n
        ]

    return []


def repair_patient_details(draft):
    result = copy.deepcopy(draft)
    client = OllamaClient()
    logs = []

    for edu_id, rule in TARGET_RULES.items():
        before = validate_patient_guide(result)

        if not missing_detail_notices(before, edu_id):
            continue

        section = next(
            (s for s in result["sections"] if s["id"] == edu_id),
            None,
        )
        if section is None:
            continue

        original_text = section["final_draft_text"]
        patient_data = section.get("patient_data", {})

        log = {
            "edu_id": edu_id,
            "attempted": True,
            "accepted": False,
            "original_text": original_text,
        }

        prompt = f"""
당신은 의료진 검토 전 환자 퇴원교육 초안을
수정하는 보조 시스템입니다.

[교육 영역]
{edu_id}

[확인된 환자정보]
{json.dumps(patient_data, ensure_ascii=False)}

[기존 교육문]
{original_text}

[수정 목표]
{rule}

[필수 규칙]
1. 확인된 환자정보만 정확히 반영하세요.
2. EDU_04의 실제 증상은 일반적인 증상과 구분하세요.
3. EDU_09에서 has_ckd_prior가 1이면
   만성콩팥병 과거력임을 명확히 표현하세요.
4. 수치 변화만으로 질환 악화나 치료 필요성을
   단정하지 마세요.
5. 새로운 진단, 약물 지시, 검사 일정,
   치료 방법, 제한량을 만들어내지 마세요.
6. 기존의 증상 악화 대응 등 안전한 교육 내용은
   가능한 한 유지하세요.
7. 환자가 이해하기 쉬운 한국어로 작성하세요.
8. 의료진이 검토할 초안입니다.

JSON 객체만 출력하세요.

{{
  "final_draft_text": "수정된 전체 교육문"
}}
"""

        try:
            response = json.loads(client.generate(prompt))
            new_text = response.get("final_draft_text")

            if not isinstance(new_text, str) or not new_text.strip():
                raise ValueError("수정된 교육문이 비어 있습니다.")

            candidate = copy.deepcopy(result)
            target = next(
                s for s in candidate["sections"]
                if s["id"] == edu_id
            )
            target["final_draft_text"] = new_text.strip()

            after = validate_patient_guide(candidate)

            new_errors = [
                e for e in after["errors"]
                if e not in before["errors"]
            ]
            new_warnings = [
                w for w in after["warnings"]
                if w not in before["warnings"]
            ]

            unresolved = missing_detail_notices(after, edu_id)

            if new_errors or new_warnings or unresolved:
                log["reason"] = "재검증 실패: 수정 후보 거부"
                log["new_errors"] = new_errors
                log["new_warnings"] = new_warnings
                log["unresolved_notices"] = unresolved
            else:
                result = candidate
                log["accepted"] = True
                log["reason"] = "환자정보 반영 규칙 통과"

            log["candidate_text"] = new_text.strip()

        except Exception as exc:
            log["reason"] = f"재작성 실패: {exc}"

        logs.append(log)

    result["validation"] = validate_patient_guide(result)
    result["status"] = "draft_review_required"

    return result, logs


if __name__ == "__main__":
    source = Path("experiments/D_prompt_improved.json")
    draft = json.loads(source.read_text(encoding="utf-8"))

    repaired, logs = repair_patient_details(draft)

    output = Path("experiments/D_patient_detail_repaired.json")
    output.write_text(
        json.dumps(
            {"draft": repaired, "repair_logs": logs},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for log in logs:
        print(f"\n===== {log['edu_id']} =====")
        print("수정 후보 채택:", log["accepted"])
        print("결과:", log["reason"])
        print("\n[수정 전]")
        print(log["original_text"])
        print("\n[수정 후보]")
        print(log.get("candidate_text", "생성 실패"))

    print("\n===== 최종 검증 =====")
    validation = repaired["validation"]
    print("검증 상태:", validation["validation_status"])
    print("오류:", validation["error_count"])
    print("경고:", validation["warning_count"])
    print("검토 사항:", validation["notice_count"])
    print("\n남은 검토 사항:")
    for notice in validation["notices"]:
        print("-", notice)

    print("\n저장 위치:", output)
