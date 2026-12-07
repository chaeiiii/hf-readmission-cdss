"""Deterministic presentation of reviewed education and confirmed discharge instructions."""


_TITLES = ("심부전 이해", "약물 복용", "체중 관리", "증상 관찰과 연락", "식사", "수분",
           "신체활동", "외래와 추적 검사", "신장 관리", "전해질 관리", "퇴원 후 관리")
_PLAN_REF = "/confirmed_clinical_plan"
_OTHER_FIELDS = (
    ("EDU_03", "confirmed_discharge_reference_weight", "기준 체중", "kg"),
    ("EDU_03", "confirmed_weight_contact_criteria", "체중 변화 연락 기준", None),
    ("EDU_04", "confirmed_contact_information", "확정 연락처", None),
    ("EDU_05", "confirmed_diet_instructions", "확정 식이 지침", None),
    ("EDU_06", "confirmed_fluid_instructions", "확정 수분 지침", None),
    ("EDU_07", "confirmed_activity_instructions", "확정 활동 지침", None),
)
_FIELDS = {
    "confirmed_weight_contact_criteria": (("gain_kg", "체중 증가량", "kg"), ("within_hours", "기준 시간", "시간"),
                                          ("instructions", "", None)),
    "confirmed_contact_information": (("facility_name", "", None), ("contact_desk", "", None),
                                      ("contact_phone", "", None), ("contact_hours", "", None)),
    "confirmed_fluid_instructions": (("daily_limit_ml", "하루 제한량", "mL"), ("instructions", "", None)),
}


if __package__:
    from .education_guide_generator import _protected_education_content
else:
    from education_guide_generator import _protected_education_content


def _labelled(value, label="", unit=None):
    if value is None or value == "":
        return ""
    prefix = f"{label} · " if label else ""
    return f"{prefix}{value}{' ' + unit if unit else ''}"


def _row_fields(row, fields):
    return [text for key, label, unit in fields if (text := _labelled(row.get(key), label, unit))]


def _key(name):
    return name.strip().casefold() if isinstance(name, str) else ""


def _medication_line_text(text, heading):
    prefix = f"{heading} — "
    return text.removeprefix(prefix) if heading else text


def _add_line(block, text, *, module_id=None, evidence_ids=()):
    if not text:
        return
    if module_id is not None and module_id not in block["module_ids"]:
        block["module_ids"].append(module_id)
    for evidence_id in evidence_ids:
        if evidence_id not in block["evidence_ids"]:
            block["evidence_ids"].append(evidence_id)
    for index, line in enumerate(block["lines"]):
        if " ".join(line["text"].split()) == " ".join(text.split()):
            break
    else:
        index = len(block["lines"])
        line = {"text": text, "evidence_ids": [], "module_ids": []}
        block["lines"].append(line)
    for evidence_id in evidence_ids:
        if evidence_id not in line["evidence_ids"]:
            line["evidence_ids"].append(evidence_id)
    if module_id is not None and module_id not in line["module_ids"]:
        line["module_ids"].append(module_id)
    return index


def compose_education_guide(response: dict) -> dict:
    """Compose an already filtered clinician response, including a saved response."""
    return _compose(response)


def compose_education_guide_with_edit_map(response: dict, *, review=None, prior_edit_map=None) -> tuple[dict, dict]:
    """Compose the guide and map. Direct editability requires the trusted Reviewer result."""
    line_origins = {}
    guide = _compose(response, line_origins, _verified_direct_bodies(review), prior_edit_map)
    lines, shared_blocks = [], []
    block_categories = {block["block_id"]: category["category_id"]
                        for category in guide["categories"] for block in category["blocks"]}
    for category in guide["categories"]:
        category_id = category["category_id"]
        for block in category["blocks"]:
            block_id = block["block_id"]
            for index, _ in enumerate(block["lines"]):
                origins = line_origins[(block_id, index)]
                reason = "multiple_origins" if len(origins) > 1 else origins[0]["locked_reason"]
                lines.append({"category_id": category_id, "block_id": block_id, "line_index": index,
                              "editable": reason is None, "reason": reason, "origins": origins})
        for block_id in category["shared_block_ids"]:
            shared_blocks.append({"category_id": category_id, "block_id": block_id,
                                  "source_category_id": block_categories[block_id]})
    return guide, {"lines": lines, "shared_blocks": shared_blocks}


def add_edit_fields(response, draft, edit_map):
    """Add C's editor fields without changing the signed draft or map."""
    guide = response.get("composed_guide") or {}
    editable = {(row["category_id"], row["block_id"], row["line_index"]): row["origins"][0]
                for row in edit_map["lines"] if row["editable"] is True and len(row["origins"]) == 1
                and row["origins"][0]["kind"] == "education" and row["origins"][0]["locked_reason"] is None}
    sections = {section["module_id"]: section.get("components", []) for section in draft.get("sections", [])}
    plan = draft.get("confirmed_clinical_plan") or {}
    medication_labels = {_key(row["name"]): (row.get("display_name") or row["name"])
                         for row in plan.get("discharge_medications") or [] if _key(row.get("name"))}

    for category in guide.get("categories", []):
        for block in category["blocks"]:
            for index, line in enumerate(block["lines"]):
                origin = editable.get((category["category_id"], block["block_id"], index))
                if origin is None:
                    continue
                mid, kid, component_index = origin["module_id"], origin["knowledge_id"], origin["component_index"]
                components = sections.get(mid, [])
                if type(component_index) is not int or not 0 <= component_index < len(components):
                    continue
                part = components[component_index]
                if (part.get("knowledge_id"), part.get("method")) != (kid, origin["method"]):
                    continue
                body = part.get("body")
                if not isinstance(body, str) or not body.strip() or not isinstance(part.get("text"), str):
                    continue
                rendered = part["text"]
                if block["kind"] == "medication":
                    rendered = _medication_line_text(rendered, block["heading"])
                if (mid not in line["module_ids"] or kid not in line["evidence_ids"]
                        or rendered.split() != line["text"].split()):
                    continue
                labels = [medication_labels.get(_key(name), name) for name in part.get("confirmed_medications", [])]
                labels.extend(test["name"] for test in part.get("confirmed_tests", []))
                line["edit_fields"] = {"label": ", ".join(dict.fromkeys(labels)) or None, "editable_body": body}


def _verified_direct_bodies(review):
    if not review or review.get("rule_validation", {}).get("status") != "checks_passed":
        return {}
    draft = review.get("draft") or {}
    if draft.get("patient_release_enabled") is not False:
        return {}
    checks = {row["module_id"]: row for row in review["semantic_validation"].get("sections", [])}
    outcomes = {}
    for row in review.get("objective_validation", []):
        if row.get("outcome") != "not_applicable":
            key = (row.get("rendered_in"), row.get("knowledge_id"))
            outcomes.setdefault(key, []).append(row.get("outcome"))
    bodies = {}
    for section in draft["sections"]:
        mid = section["module_id"]
        check = checks.get(mid, {})
        for part in section.get("components", []):
            if part["method"] != "direct":
                continue
            kid, text = part["knowledge_id"], part["text"]
            supported = (check.get("revised_direct_assessments", {}).get(kid) == "supported"
                         if "body_origin" in part else check.get("verified_direct", {}).get(kid) == text)
            explicit = outcomes.get((mid, kid), ())
            source_based = kid in check.get("source_based_direct_ids", []) and (
                "body_origin" not in part or kid in check.get("source_preserved_direct_ids", []))
            if supported and (set(explicit) == {"supported_inclusion"} or (not explicit and source_based)):
                bodies[(mid, kid)] = text
    return bodies


def _compose(response, line_origins=None, verified_direct=None, prior_edit_map=None):
    # Rules-only revisions reuse the signed display and edit boundary of the baseline.
    prior_visibility = {}
    if prior_edit_map is not None:
        for row in prior_edit_map["lines"]:
            for origin in row["origins"]:
                if origin.get("kind") == "education":
                    key = (origin["module_id"], origin["knowledge_id"])
                    prior_visibility[key] = row["editable"], row["reason"]
    categories = {}
    for index, title in enumerate(_TITLES, 1):
        category_id = f"EDU_{index:02}"
        categories[category_id] = {"category_id": category_id, "title": title, "blocks": []}

    def block(category_id, key, kind, heading=None):
        result = {"block_id": f"{category_id}.{key}", "kind": kind, "heading": heading,
                  "module_ids": [], "evidence_ids": [], "clinical_refs": [], "lines": []}
        categories[category_id]["blocks"].append(result)
        return result

    def add_line(target, text, *, module_id=None, evidence_ids=(), origin=None, clinical_ref=None):
        index = _add_line(target, text, module_id=module_id, evidence_ids=evidence_ids)
        if line_origins is None or index is None:
            return
        if clinical_ref is not None:
            origin = {"kind": "clinical_plan", "clinical_ref": clinical_ref,
                      "locked_reason": "confirmed_clinical_information"}
        origins = line_origins.setdefault((target["block_id"], index), [])
        if origin not in origins:
            origins.append(origin)

    plan = response.get("confirmed_clinical_plan") or {}
    medications, tests, generic = {}, {}, {}
    validation = response.get("validation") or {}
    semantic = {row["module_id"]: row for row in validation.get("semantic_validation", {}).get("sections", [])}
    # Give education a stable destination before adding confirmed facts for display.
    if validation.get("rule_validation", {}).get("status") == "checks_passed":
        for category_id, category in response.get("education_categories", {}).items():
            if category_id not in categories:
                continue
            for section in category.get("sections", []):
                mid = section["module_id"]
                components = section.get("components")
                for index, part in enumerate(components or [section]):
                    meds, labs = part.get("confirmed_medications", []), part.get("confirmed_tests", [])
                    kid = part.get("knowledge_id")
                    ids = [kid] if kid is not None else section.get("evidence_ids", [])
                    check = semantic.get(mid, {})
                    if prior_edit_map is not None:
                        if (mid, kid) not in prior_visibility:
                            continue
                    elif kid is None:
                        if (check.get("verdict") != "supported" or not ids
                                or not set(ids) <= set(check.get("supported_evidence_ids", []))):
                            continue
                    elif part.get("method") == "rag":
                        if (kid not in check.get("supported_evidence_ids", [])
                                or check.get("rag_assessments", {}).get(kid, check.get("verdict")) != "supported"):
                            continue
                    origin = None
                    if line_origins is not None:
                        method = part.get("method")
                        identifiable = bool(components and isinstance(kid, str) and kid.strip()
                                            and method in {"direct", "rag"})
                        if not identifiable:
                            reason = "unidentified_component"
                        elif _protected_education_content(mid, part["text"]):
                            reason = "protected_education_content"
                        elif prior_edit_map is not None:
                            editable, locked_reason = prior_visibility[mid, kid]
                            reason = None if editable else locked_reason or "unverified_component"
                        elif method == "direct":
                            reason = (None if (verified_direct or {}).get((mid, kid)) == part["text"]
                                      else "direct_revision_not_verified")
                        elif check.get("rag_assessments", {}).get(kid) == "supported":
                            reason = None
                        else:
                            reason = "rag_support_not_verified"
                        origin = {"kind": "education", "module_id": mid, "knowledge_id": kid,
                                  "component_index": index if components else None, "method": method,
                                  "locked_reason": reason}
                    pending = (mid, ids, part["text"], origin)
                    if category_id == "EDU_02" and len(meds) == 1:
                        medications.setdefault(_key(meds[0]), []).append(pending)
                    elif category_id == "EDU_08" and len(labs) == 1:
                        tests.setdefault(labs[0]["code"], []).append(pending)
                    else:
                        group = (category_id, tuple(meds), tuple(test["code"] for test in labs),
                                 " ".join(part["text"].split()))
                        if group not in generic:
                            generic[group] = block(category_id, f"{mid}.{index}", "education")
                        add_line(generic[group], part["text"], module_id=mid, evidence_ids=ids, origin=origin)

    medication_blocks = {}
    for index, row in enumerate(plan.get("discharge_medications") or []):
        name = row.get("display_name") or row.get("name")
        key = _key(row.get("name")) or str(index)
        if key not in medication_blocks:
            medication_blocks[key] = block("EDU_02", f"medication.{index}", "medication", name)
        target = medication_blocks[key]
        clinical_ref = f"{_PLAN_REF}/discharge_medications/{index}"
        target["clinical_refs"].append(clinical_ref)
        dose = _labelled(row.get("dose_value"), "용량", row.get("dose_unit"))
        if not dose:
            dose = _labelled(row.get("dose"), "용량")
        frequency = row.get("frequency_text")
        if not frequency and row.get("frequency_per_day") is not None:
            frequency = f"하루 {row['frequency_per_day']}회"
        fields = [dose, frequency, row.get("route"), row.get("formulation"), row.get("administration_instructions")]
        add_line(target, " · ".join(str(field) for field in fields if field), clinical_ref=clinical_ref)
    for key, entries in medications.items():
        target = medication_blocks.get(key)
        if target is None:
            target = block("EDU_02", f"education.{len(categories['EDU_02']['blocks'])}", "education")
        for mid, ids, text, origin in entries:
            text = _medication_line_text(text, target["heading"])
            add_line(target, text, module_id=mid, evidence_ids=ids, origin=origin)

    for index, row in enumerate(plan.get("followup_appointments") or []):
        item = block("EDU_08", f"appointment.{index}", "appointment", "외래 예약")
        clinical_ref = f"{_PLAN_REF}/followup_appointments/{index}"
        item["clinical_refs"].append(clinical_ref)
        add_line(item, " · ".join(_row_fields(row, (
            ("date", "", None), ("appointment_time", "", None), ("department", "", None), ("facility_name", "", None),
        ))), clinical_ref=clinical_ref)
    for index, row in enumerate(plan.get("followup_tests") or []):
        name = row.get("test_name") or row.get("name") or row.get("code")
        item = block("EDU_08", f"test.{index}", "test", name)
        item["confirmed_test_code"] = row.get("code")
        clinical_ref = f"{_PLAN_REF}/followup_tests/{index}"
        item["clinical_refs"].append(clinical_ref)
        add_line(item, _labelled(row.get("scheduled_date"), "예정일"), clinical_ref=clinical_ref)
        for mid, ids, text, origin in tests.pop(row.get("code"), []):
            add_line(item, text, module_id=mid, evidence_ids=ids, origin=origin)
    for code, entries in tests.items():
        item = block("EDU_08", f"test_education.{code}", "education")
        for mid, ids, text, origin in entries:
            add_line(item, text, module_id=mid, evidence_ids=ids, origin=origin)

    for category_id, field, title in (("EDU_02", "discharge_medications", "퇴원 처방"),
                                      ("EDU_08", "followup_appointments", "외래 예약"),
                                      ("EDU_08", "followup_tests", "추적 검사")):
        if field in plan and (plan[field] is None or plan[field] == []):
            item = block(category_id, field, "plan_status", title)
            clinical_ref = f"{_PLAN_REF}/{field}"
            item["clinical_refs"].append(clinical_ref)
            item["confirmation_status"] = "unknown" if plan[field] is None else "confirmed_empty"
            add_line(item, "확인 필요" if plan[field] is None else "확정된 항목 없음",
                     clinical_ref=clinical_ref)

    other = plan.get("other_confirmed_instructions") or {}
    for category_id, field, title, unit in _OTHER_FIELDS:
        value = other.get(field)
        if value is None:
            continue
        item = block(category_id, field, "confirmed_instruction", title)
        clinical_ref = f"{_PLAN_REF}/other_confirmed_instructions/{field}"
        item["clinical_refs"].append(clinical_ref)
        for line in _row_fields(value, _FIELDS.get(field, ())) if isinstance(value, dict) else [_labelled(value, unit=unit)]:
            add_line(item, line, clinical_ref=clinical_ref)

    module_blocks = {}
    for category in categories.values():
        for item in category["blocks"]:
            for mid in item["module_ids"]:
                module_blocks.setdefault(mid, []).append(item["block_id"])
    for category_id, category in categories.items():
        shared = response.get("education_categories", {}).get(category_id, {}).get("shared_module_ids", [])
        category["shared_block_ids"] = list(dict.fromkeys(
            block_id for mid in shared for block_id in module_blocks.get(mid, [])
        ))
    priority = []
    blocks = [item for category in categories.values() for item in category["blocks"]]
    for row in response.get("priority_education", []):
        mid, kid, code = row["module_id"], row.get("knowledge_id"), row.get("confirmed_test_code")
        for item in blocks:
            if mid not in item["module_ids"]:
                continue
            if code is not None and item.get("confirmed_test_code") != code:
                continue
            if kid is not None and not any(
                    kid in line["evidence_ids"] and mid in line["module_ids"] for line in item["lines"]):
                continue
            priority.append({"block_id": item["block_id"], **{
                field: row[field] for field in ("module_id", "knowledge_id", "confirmed_test_code") if field in row
            }})
    return {"categories": list(categories.values()), "priority_references": priority,
            "priority_block_ids": list(dict.fromkeys(item["block_id"] for item in priority)),
            "requires_clinician_review": True, "patient_release_enabled": False}
