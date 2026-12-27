"""Evaluate the stored B validation separately from a C review attestation."""

from collections import Counter

OBJECTIVE_STATES = {"checks_passed", "needs_review", "not_applicable", "not_run"}
PASSING_OBJECTIVES = {"checks_passed", "not_applicable"}
SAFE_OMISSIONS = {"optional_content_omitted", "optional_content_omitted_context_budget"}
SAFE_OUTCOMES = {"supported_inclusion", "not_applicable"} | SAFE_OMISSIONS
REVIEW_OUTCOMES = {"inclusion_not_verified", "insufficient_evidence", "not_generated", "unverified"}
REQUIRED_MISSING = {"required_content_missing"}
SAFETY_OUTCOMES = {"contradicted", "evidence_conflict", "unsafe", "unsupported", "safety_issue"}
OPTIONAL_WITHHELD = {"optional_objectives_need_review", "optional_inclusion_not_verified", "optional_evidence_unverified",
                     "optional_content_omitted"}
OPTIONAL_EVIDENCE_HOLDS = {"semantic_insufficient_evidence", "model_omitted_supplement"}


def object_or_empty(value):
    return value if isinstance(value, dict) else {}


def word(value):
    return value if isinstance(value, str) else ""


def safety_reason(value):
    return any(flag in word(value).lower() for flag in ("safety", "unsafe", "contraindicat", "conflict", "contradic"))


def editable_line(block, line):
    kind = block.get("kind")

    # 확정 임상정보가 직접 연결된 문장은 수정 제한
    if line.get("clinical_refs"):
        return False

    # 일반 교육 문구
    if kind == "education":
        return not block.get("clinical_refs")

    # 약물 및 검사 관련 교육 문구
    if kind in ("medication", "test"):
        return bool(
            line.get("evidence_ids")
            and line.get("module_ids")
        )

    # 나머지 유형은 수정 제한
    return False

def clinical_plan_recommendations(content, *, followup_reported, medications_reported):
    plan = object_or_empty(content.get("confirmed_clinical_plan"))
    other = object_or_empty(plan.get("other_confirmed_instructions"))
    fluid = object_or_empty(other.get("confirmed_fluid_instructions"))
    weight = object_or_empty(other.get("confirmed_weight_contact_criteria"))
    contact = object_or_empty(other.get("confirmed_contact_information"))
    fields = [
        (not medications_reported and plan.get("discharge_medications") is None, "퇴원 처방"),
        (other.get("confirmed_diet_instructions") is None, "식사 지침"),
        (fluid.get("daily_limit_ml") is None, "하루 수분 제한량"),
        (other.get("confirmed_activity_instructions") is None, "활동 지침"),
        (weight.get("gain_kg") is None or weight.get("within_hours") is None, "체중 변화 연락 기준"),
        (contact.get("contact_phone") is None, "연락처 전화번호"),
    ]
    if not followup_reported:
        appointments = plan.get("followup_appointments")
        fields.extend((
            (appointments is None, "외래 일정"),
            (any(object_or_empty(item).get("appointment_time") is None for item in appointments or []), "외래 방문 시각"),
            (plan.get("followup_tests") is None, "추적검사 일정"),
        ))
    return [label for missing, label in fields if missing]


def summary_valid(summary):
    total, outcomes = summary.get("total"), summary.get("by_outcome")
    return (
        type(total) is int and total >= 0
        and isinstance(outcomes, dict)
        and all(type(n) is int and n >= 0 for n in outcomes.values())
        and sum(outcomes.values()) == total
    )


def review_assessment(content, *, change_type=None, clinician_reviewed=False):
    validation = object_or_empty(content.get("validation"))
    objective = object_or_empty(validation.get("objective_validation"))
    summaries = object_or_empty(objective.get("summary"))
    rule = object_or_empty(validation.get("rule_validation"))
    semantic = object_or_empty(validation.get("semantic_validation"))
    required = word(objective.get("required_status"))
    optional = word(objective.get("optional_status"))
    legacy = "required_status" not in objective and "optional_status" not in objective
    blockers = []
    warnings = []
    clinician_review = []
    rules_passed = rule.get("status") == "checks_passed" and not rule.get("issues_after_repair", rule.get("issues"))
    semantic_status = word(semantic.get("status"))
    manual_revision = change_type in {"manual_edit", "confirmed"} and rules_passed and semantic_status == "not_run"
    deletion_review = manual_revision and validation.get("validation_scope") == "rules_signed_objectives"
    direct_review = manual_revision and validation.get("validation_scope") == "rules_only"
    deleted = validation.get("intentional_deletion_objective_ids")
    deleted_ids = (
        {item for item in deleted if word(item)}
        if deletion_review and isinstance(deleted, list) else set()
    )
    pending = validation.get("pending_manual_components")
    manual_components = [
        item for item in pending
        if isinstance(item, dict) and word(item.get("module_id"))
        and item.get("requires_clinician_review") is True and item.get("semantic_status") == "not_run"
    ] if direct_review and isinstance(pending, list) else []
    manual_modules = {item["module_id"] for item in manual_components}
    sections = [object_or_empty(item) for item in semantic.get("sections") or []]
    not_run_modules = {
        word(item.get("module_id")) for item in sections if item.get("verdict") == "not_run"
    }
    expected_manual_review = bool(manual_modules) and manual_modules <= not_run_modules
    manual_objectives = {
        (item["module_id"], item["knowledge_id"])
        for item in manual_components
        if word(item.get("knowledge_id")) and item.get("objective_status") == "inclusion_not_verified"
    } if expected_manual_review else set()

    if legacy:
        blockers.append("이전 검증 기준으로 생성된 저장본입니다. 신규 검증이 포함된 새 초안이 필요합니다.")
    if not rules_passed:
        blockers.append("규칙 검증 결과 확인 필요")

    optional_modules = set()
    required_modules = set()
    explained = {"required": Counter(), "optional": Counter()}
    required_issues = {}
    optional_issues = set()
    omitted_optional_evidence = set()
    required_evidence = set()
    displayed_lines = [
        line
        for category in object_or_empty(content.get("composed_guide")).get("categories") or []
        for block in category.get("blocks") or []
        for line in block.get("lines") or []
    ]
    displayed_objective_evidence = {
        (module, knowledge_id)
        for line in displayed_lines if word(line.get("text")).strip()
        for module in line.get("module_ids") or []
        for knowledge_id in line.get("evidence_ids") or []
    }
    for item in objective.get("objectives") or []:
        if not isinstance(item, dict):
            continue
        module, outcome = word(item.get("module_id")), word(item.get("outcome"))
        optional_item = item.get("kind") == "optional"
        group = "optional" if optional_item else "required"
        if module:
            (optional_modules if optional_item else required_modules).add(module)
        reason = item.get("reason")
        knowledge_id = word(item.get("knowledge_id"))
        evidence_key = (word(item.get("rendered_in")) or module, knowledge_id)
        if reason == "manual_review_pending":
            reviewable_inclusion = (item.get("evidence_status") == "satisfied"
                                    and item.get("content_status") == "not_verified"
                                    and evidence_key in displayed_objective_evidence)
        else:
            reviewable_inclusion = (module, knowledge_id) in manual_objectives
        if knowledge_id:
            if not optional_item:
                required_evidence.add(evidence_key)
            elif outcome in SAFE_OMISSIONS and not item.get("medical_review_required") and not safety_reason(reason):
                omitted_optional_evidence.add(evidence_key)
        codes = item.get("confirmed_test_codes") or []
        label = " · ".join(str(v) for v in (module, reason or outcome, ", ".join(map(str, codes))) if v)
        if safety_reason(reason) or outcome in SAFETY_OUTCOMES:
            blockers.append("교육 안전성 확인 · " + label)
        elif word(item.get("objective_id")) in deleted_ids and outcome in REQUIRED_MISSING | SAFE_OMISSIONS:
            warnings.append("의도적으로 삭제한 교육 문구 확인 · " + (module or item["objective_id"]))
            if not optional_item and module:
                required_issues.setdefault(module, set()).update(map(str, codes))
        elif outcome == "inclusion_not_verified" and not optional_item and reviewable_inclusion:
            clinician_review.append("필수 교육 확인 · " + label)
            if module:
                required_issues.setdefault(module, set()).update(map(str, codes))
        elif outcome in REQUIRED_MISSING or (outcome in SAFE_OMISSIONS and not optional_item):
            blockers.append("필수 교육 누락 · " + label)
            if module and not optional_item:
                required_issues.setdefault(module, set()).update(map(str, codes))
        elif outcome in REVIEW_OUTCOMES:
            if optional_item:
                warnings.append("선택 교육 검토 · " + label)
                optional_issues.add(module)
            else:
                blockers.append("필수 교육 확인 · " + label)
                if module:
                    required_issues.setdefault(module, set()).update(map(str, codes))
        else:
            continue
        explained[group][outcome] += 1

    if not legacy and (required not in OBJECTIVE_STATES or
                       (required not in PASSING_OBJECTIVES and not explained["required"])):
        blockers.append("필수 교육 검증 결과 확인 필요")
    if not legacy and optional not in OBJECTIVE_STATES:
        blockers.append("선택 교육 검증 상태를 확인할 수 없습니다.")
    elif optional in {"needs_review", "not_run"} and not explained["optional"]:
        warnings.append("선택 교육 검증 결과 확인 권고")

    for key, label in (("required", "필수 교육"), ("optional", "선택 교육")):
        summary = object_or_empty(summaries.get(key))
        if not summary_valid(summary):
            blockers.append(label + " 검증 집계가 누락되었거나 일치하지 않습니다.")
            continue
        outcomes = {outcome for outcome, count in summary["by_outcome"].items() if count}
        if outcomes - (SAFE_OUTCOMES | REVIEW_OUTCOMES | SAFETY_OUTCOMES | REQUIRED_MISSING):
            blockers.append(label + "에 해석할 수 없는 검증 결과가 있습니다.")
        unresolved = outcomes & (SAFETY_OUTCOMES | REQUIRED_MISSING)
        if key == "required":
            unresolved |= outcomes - {"supported_inclusion", "not_applicable"}
        if any(summary["by_outcome"][outcome] > explained[key][outcome] for outcome in unresolved):
            blockers.append(label + "에 상세 사유를 확인할 수 없는 검증 항목이 있습니다.")

    if semantic_status not in {"assisted_support", "checks_passed"} and not (deletion_review or expected_manual_review):
        blockers.append("의미·안전성 검증 결과 확인 필요")

    for item in sections:
        verdict = word(item.get("verdict"))
        module = word(item.get("module_id"))
        if safety_reason(item.get("reason")):
            blockers.append(f"의미·안전성 검증 제한 · {module or '모듈 미상'}")
            continue
        if verdict in {"supported", "not_applicable"}:
            continue
        if verdict == "not_run" and module in manual_modules:
            clinician_review.append(f"직접 수정 문구 의료진 검토 필요 · {module}")
        elif verdict == "needs_review" and module in optional_modules - required_modules:
            warnings.append(f"선택 교육 검토 권고 · {module}")
        else:
            blockers.append(f"의미·안전성 검증 제한 · {module or '모듈 미상'} · {verdict or '상태 누락'}")

    followup_reported = False
    medications_reported = False
    displayed_evidence = {
        knowledge_id
        for line in displayed_lines
        for knowledge_id in line.get("evidence_ids") or []
    }
    for item in content.get("withheld_modules") or []:
        reason = word(item.get("reason"))
        module = word(item.get("module_id"))
        codes = item.get("uncovered_test_codes") or []
        label = " · ".join(str(v) for v in (module, reason, ", ".join(map(str, codes))) if v)
        evidence_holds = item.get("withheld_evidence") or []
        if reason in OPTIONAL_WITHHELD and not codes and not item.get("withheld_evidence") and item.get("required") is not True:
            if (reason != "optional_objectives_need_review" or module not in optional_issues
                    or item.get("missing_evidence_ids")):
                warnings.append("선택 교육 보류 · " + label)
        elif (reason == "education_evidence_withheld" and evidence_holds and not codes
              and not item.get("missing_evidence_ids") and item.get("required") is not True
              and all(
                  isinstance(held, dict) and held.get("reason") in OPTIONAL_EVIDENCE_HOLDS
                  and (module, held.get("knowledge_id")) in omitted_optional_evidence - required_evidence
                  and held.get("knowledge_id") not in displayed_evidence
                  for held in evidence_holds
              )):
            warnings.append("근거 부족으로 제외된 선택 교육 검토 · " + module)
        elif (reason == "required_objectives_need_review" and module in required_issues
              and set(map(str, codes)) <= required_issues[module]
              and not item.get("missing_evidence_ids") and not item.get("withheld_evidence")):
            # The individual required objective already reports this hold.
            continue
        elif (module in {"EDU_02b", "EDU_08a"} and reason == "confirmed_plan_missing" and not codes
              and not item.get("missing_evidence_ids") and not item.get("withheld_evidence")):
            if module == "EDU_08a":
                followup_reported = True
                warnings.append("외래·추적검사 계획 미확정으로 관련 안내 보류")
            else:
                medications_reported = True
                warnings.append("퇴원 처방 미확정으로 관련 안내 보류")
        else:
            blockers.append("확인 필요한 보류 · " + label)

    clinician_warnings = validation.get("clinician_warnings")
    if isinstance(clinician_warnings, list):
        for warning in clinician_warnings:
            fields = object_or_empty(warning)
            code = word(fields.get("code"))
            message = word(fields.get("message")) or word(fields.get("reason")) or word(warning)
            if not message and code == "clinician_confirmation_required":
                message = "변경된 교육 내용을 의료진이 확인해 주세요."
            label = " · ".join(filter(None, (word(fields.get("module_id")), message or code)))
            if code in SAFETY_OUTCOMES or word(fields.get("reason")) in SAFETY_OUTCOMES:
                blockers.append("교육 안전성 확인 · " + label)
            elif label:
                target = clinician_review if code == "clinician_confirmation_required" else warnings
                target.append("B 의료진 검토 · " + label)

    if content.get("status") != "internal_draft" and not blockers and not warnings and not clinician_review:
        if (
            content.get("status") == "clinician_confirmation_required"
            and change_type in {"ai_edit", "confirmed"}
            and validation.get("validation_scope") == "rules_semantic_objectives"
        ):
            clinician_review.append("AI 수정 문구를 의료진이 최종 검토해 주세요.")
        elif (
            content.get("status") == "clinician_confirmation_required"
            and change_type in {"manual_edit", "confirmed"}
            and validation.get("validation_scope") == "rules_signed_objectives"
            and rule.get("status") == "checks_passed"
        ):
            clinician_review.append("문장 삭제 후 남은 교육 내용을 의료진이 최종 검토해 주세요.")
        else:
            blockers.append("B 응답의 추가 확인 사유를 확인할 수 없습니다.")
    missing_plan = clinical_plan_recommendations(
        content, followup_reported=followup_reported, medications_reported=medications_reported,
    )
    if missing_plan:
        warnings.append("미확정 퇴원 계획 검토 · " + ", ".join(missing_plan))
    return {
        "confirmation_blockers": list(dict.fromkeys(blockers)),
        "clinician_review_pending": [] if clinician_reviewed else list(dict.fromkeys(clinician_review)),
        "review_recommendations": list(dict.fromkeys(warnings)),
        "verification": {
            "legacy": legacy, "rule_status": word(rule.get("status")) or None, "required_status": required or None,
            "optional_status": optional or None, "summary": summaries,
        },
    }
