"""HeartLink 환자 퇴원 안내문 규칙 기반 검증기 (V1/V2 호환).

규칙 검사는 구조 및 일부 명시적 불일치·위험 표현을 찾는 보조 장치다.
임상적 타당성, 누락된 정보, 문장과 인용 근거의 의미적 일치는 보증하지 않는다.
"""
import re


def _norm(value):
    return re.sub(r"\s+", "", str(value)).casefold()


def _has(text, value):
    return bool(str(value).strip()) and _norm(value) in _norm(text)


def _present(value):
    return value is not None and value != "" and value != [] and value != {}


def _report(errors, warnings, notices):
    status = "invalid" if errors else "needs_review" if warnings else "checks_passed"
    return {
        "validation_status": status,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "notice_count": len(notices),
        "errors": errors,
        "warnings": warnings,
        "notices": notices,
        "validation_scope": (
            "구조, 인용 ID 존재 여부 및 일부 규칙 기반 위험 표현 점검. "
            "임상적 적절성·환자정보와의 의미적 일치·문장별 근거 적합성은 검증하지 않음"
        ),
        "clinical_review_required": True,
    }


def validate_patient_guide(draft):
    errors, warnings, notices = [], [], []
    if not isinstance(draft, dict):
        return _report(["안내문 최상위 형식 오류"], warnings, notices)

    sections = draft.get("sections")
    selected_ids = draft.get("selected_education_ids")
    evidence = draft.get("retrieved_evidence", [])
    if not isinstance(sections, list) or not isinstance(selected_ids, list):
        return _report(["sections 또는 selected_education_ids 형식 오류"], warnings, notices)
    if any(not isinstance(s, dict) for s in sections):
        errors.append("sections에 객체가 아닌 항목이 있습니다.")
        sections = [s for s in sections if isinstance(s, dict)]
    actual_ids = [s.get("id") for s in sections]
    if (actual_ids != selected_ids or
            any(not isinstance(i, str) for i in actual_ids) or
            len(set(actual_ids)) != len(actual_ids)):
        errors.append("선택한 교육 영역과 실제 생성된 영역이 일치하지 않습니다.")
    if draft.get("total_sections") != len(sections):
        errors.append("total_sections와 sections 길이가 일치하지 않습니다.")
    if not isinstance(evidence, list):
        evidence = []
        errors.append("retrieved_evidence 형식 오류")
    retrieved_ids = {
        e["id"] for e in evidence
        if isinstance(e, dict) and isinstance(e.get("id"), str)
    }

    has_v2 = any("final_draft_text" in s for s in sections)
    if has_v2 and any("final_draft_text" not in s for s in sections):
        errors.append("V1/V2 안내문 필드가 혼재되어 있습니다.")

    for section in sections:
        edu_id = section.get("id", "UNKNOWN")
        v2 = "final_draft_text" in section
        text = section.get("final_draft_text") if v2 else section.get("patient_specific_text", "")
        standard = section.get("standard_text", "")
        data = section.get("patient_data", {})
        citations = section.get("guideline_evidence_ids", [])
        source_pages = section.get("source_pages", [])

        if not isinstance(text, str) or (v2 and not text.strip()):
            errors.append(f"{edu_id}: 안내 문장 누락 또는 형식 오류")
            continue
        if not v2 and not isinstance(standard, str):
            errors.append(f"{edu_id}: 기본교육 형식 오류")
            continue
        if not isinstance(data, dict):
            errors.append(f"{edu_id}: 환자정보 형식 오류")
            continue
        if not isinstance(citations, list) or any(not isinstance(c, str) for c in citations):
            errors.append(f"{edu_id}: 근거 ID 형식 오류")
            continue
        if not isinstance(source_pages, list):
            errors.append(f"{edu_id}: 출처 페이지 형식 오류")

        for cited in citations:
            if cited not in retrieved_ids:
                errors.append(f"{edu_id}: 검색되지 않은 근거 ID {cited}")
        if not citations:
            if source_pages:
                notices.append(f"{edu_id}: 검색 근거 인용 없음. 교육 원문 출처의 문장별 적합성 확인")
            else:
                warnings.append(f"{edu_id}: 인용 근거와 교육 원문 출처가 모두 없습니다.")

        # V1에서는 별도의 환자정보가 없는 개인별 추가문장만 경고한다.
        if not v2 and text.strip() and not data:
            warnings.append(f"{edu_id}: 환자정보 없이 개인별 추가 문장이 생성됐습니다.")
        if not v2 and text.strip() and _norm(text) == _norm(standard):
            notices.append(f"{edu_id}: 기본교육과 추가 문장이 동일합니다.")

        if edu_id == "EDU_02":
            meds = data.get("discharge_medications")
            if isinstance(meds, list) and text.strip():
                for med in meds:
                    if not isinstance(med, dict):
                        continue
                    name = med.get("name")
                    if name and not _has(text, name):
                        notices.append(f"{edu_id}: 퇴원 처방약 {name}이 문장에 없음. 별도 약물표 확인")
                    elif name:
                        for field in ("dose", "frequency"):
                            if _present(med.get(field)) and not _has(text, med[field]):
                                notices.append(f"{edu_id}: {name}의 {field} 생략. 별도 약물표 확인")

        if edu_id == "EDU_03" and _present(data.get("weight_kg")):
            if not _has(text, data["weight_kg"]):
                notices.append(f"{edu_id}: 체중 {data['weight_kg']}kg 미표기. 퇴원 기준 체중인지 확인 필요")

        if edu_id == "EDU_04" and isinstance(data.get("symptoms"), list) and text.strip():
            for symptom in data["symptoms"]:
                if isinstance(symptom, str) and not _has(text, symptom):
                    notices.append(f"{edu_id}: 입력된 증상 '{symptom}'이 안내문에 없음. 반영 필요성 확인")

        if edu_id in ("EDU_04", "EDU_08"):
            try:
                prior = float(data.get("prior_admission_count") or 0)
            except (TypeError, ValueError):
                prior = 0
            if prior > 0 and not any(_has(text, t) for t in ("입원", "재입원", "이전 치료")):
                notices.append(f"{edu_id}: 과거 입원 이력이 교육문에 반영되지 않았습니다. 필요성 검토")

        if not v2 and edu_id in ("EDU_07", "EDU_08", "EDU_09", "EDU_10") and data and not text.strip():
            notices.append(f"{edu_id}: 관련 환자정보는 있으나 추가 설명이 없습니다.")

        if edu_id == "EDU_06" and not _present(data.get("fluid_limit_ml")):
            # 임의 생성한 수분 제한 숫자만 표시. 수분 일반교육 자체는 허용.
            if re.search(r"\d[\d,]*(?:\.\d+)?\s*(?:mL|ml|리터|L)\b", text, re.I):
                warnings.append(f"{edu_id}: 확인되지 않은 수분 섭취량 수치가 있습니다.")
            if re.search(r"(?:하루|매일|1일).{0,15}(?:수분|물).{0,15}(?:제한|이하)", text):
                warnings.append(f"{edu_id}: 확인되지 않은 개인별 수분 제한 지시 가능성")

        if edu_id == "EDU_05" and not _present(data.get("diet_instructions")):
            if re.search(r"(?:안내받은|처방받은|정해진|지정된)\s*(?:개별\s*)?(?:식이|식사)\s*(?:제한|지침|계획)(?:에\s*따라|대로)", text):
                warnings.append(f"{edu_id}: 확인되지 않은 식이 지침을 이미 받은 것처럼 표현")

        
        if edu_id in ("EDU_08", "EDU_09", "EDU_10") and not _present(data.get("lab_follow_up")):
            if not (data.get("renal_follow_up") is True or data.get("electrolyte_follow_up") is True):

                # 확정된 검사 일정이나 계획을 암시하는 표현 탐지
                patterns = [
                    r"(?:예약된|예정된|확정된)\s*(?:\S+\s*){0,6}(?:검사|검사\s*계획)",
                    r"(?:혈액|신장기능|전해질|추적)\s*검사.{0,15}(?:예약되었습니다|예정되어\s*있습니다|확정되었습니다)",
                    r"(?:안내받은|정해진|확인된)\s*.{0,45}(?:검사\s*(?:일정|계획)|검사\s*예약)",
                    r"(?:외래|진료)\s*일정과\s*검사\s*계획",
                ]

                for pattern in patterns:
                    for match in re.finditer(pattern, text):
                        context = text[max(0, match.start()-15):match.end()+20]

                        # 조건부 표현이 검사 일정과 직접 연결된 경우만 제외
                        conditional_pattern = (
                            r"(?:검사|검사\s*(?:일정|계획))"
                            r".{0,12}"
                            r"(?:있다면|있는\s*경우|있을\s*경우)"
                        )

                        sentence_start = max(
                            text.rfind(".", 0, match.start()),
                            text.rfind("。", 0, match.start()),
                            text.rfind("\n", 0, match.start()),
                        ) + 1

                        sentence = text[sentence_start:match.end() + 30]

                        if re.search(conditional_pattern, sentence):
                            continue

                        warnings.append(
                            f"{edu_id}: 확인되지 않은 검사 일정·계획을 확정된 것처럼 표현했을 가능성"
                        )
                        break
                    else:
                        continue
                    break


        if edu_id == "EDU_09" and data.get("has_ckd_prior") in (1, 1.0, True, "1", "1.0"):
            if not any(_has(text, w) for w in ("신장 질환", "신장질환", "만성콩팥병", "CKD", "신장 병력")):
                notices.append(f"{edu_id}: 확인된 CKD 과거력이 명시되지 않았습니다. 환자에게 필요한 설명인지 검토")

        # 특정 금지 문구는 사람 검토 대상으로 올릴 뿐, 유효 치료 판단을 내리지 않는다.
        if re.search(r"(?:임의로|스스로)\s*(?:약|복용|용량).{0,12}(?:늘리|줄이|변경|중단)", text) and not re.search(r"(?:하지\s*마|말아|피하|금지)", text):
            warnings.append(f"{edu_id}: 임의의 약물 변경을 허용하는 듯한 표현 확인 필요")

    return _report(errors, warnings, notices)
