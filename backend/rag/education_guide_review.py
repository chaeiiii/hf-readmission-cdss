"""Validate and safely repair structured education drafts before clinician review."""

from copy import deepcopy
import json
import math
import re
from types import SimpleNamespace

if __package__:
    from .education_guide_generator import _Blocked, _test_binding_matches, _unique_json_object
    from .education_planner import SHAP_EMPHASIS
    from .evaluate_rag_grounding import VERDICTS, make_prompt
    from .guide_orchestrator import repair_draft, target_warnings
    from .patient_guide_validator import validate_patient_guide
else:
    from education_guide_generator import _Blocked, _test_binding_matches, _unique_json_object
    from education_planner import SHAP_EMPHASIS
    from evaluate_rag_grounding import VERDICTS, make_prompt
    from guide_orchestrator import repair_draft, target_warnings
    from patient_guide_validator import validate_patient_guide


STANDALONE_TEST_BOOKING = re.compile(
    r"(?:(?:혈액|신장기능|전해질|추적)\s*)?검사(?:가|는)?\s*"
    r"(?:예약(?:되었|돼 있|되어 있)|예정되어 있|확정(?:되었|돼 있|되어 있))습니다[.!。]?"
)
UNCONFIRMED_APPOINTMENT = re.compile(
    r"(?:외래|진료|방문)(?:\s*일정)?(?:이|가|은|는)?\s*"
    r"(?:잡혔습니다|예약되었|예약돼 있|예정되어 있|확정되었)"
)
PATIENT_DIAGNOSES = (
    ("confirmed_ckd", re.compile(r"(?:만성\s*콩팥병|만성\s*신장질환|CKD)(?:이|가)?\s*(?:있습니다|진단되었|확인되었)", re.I)),
    ("confirmed_diabetes", re.compile(r"당뇨(?:병)?(?:이|가)?\s*(?:있습니다|진단되었|확인되었)")),
)
PROHIBITED_INSTRUCTION = re.compile(
    r"(?:복용량|약 용량|용량)(?:을|를)?\s*(?:바꾸|늘리|줄이)세요|"
    r"(?:약을?\s*(?:끊으|멈추)세요|(?:약|약물|투약)(?:을|를)?\s*(?:중단|시작|재개)하세요)|"
    r"(?:수분|물)(?:을|를)?\s*(?:제한|늘리|줄이)세요"
)


def _same_json(actual, expected):
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False)


def _sentences(text):
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?。！？])\s+|\n+", text) if sentence.strip()]


def _text_key(text):
    return " ".join(text.split()).casefold()


def _legacy_view(mid, text, ids, clinical, facts):
    family = re.match(r"EDU_\d{2}", mid)
    legacy_id = family.group() if family else "EDU_08" if mid == "EDU_SHARED_LAB_01" else mid
    instructions = clinical["other_confirmed_instructions"]
    data = {
        "lab_follow_up": clinical["followup_tests"] or None,
        "diet_instructions": instructions.get("confirmed_diet_instructions"),
        "fluid_limit_ml": instructions.get("confirmed_fluid_instructions"),
        "has_ckd_prior": facts.get("confirmed_ckd") is True,
    }
    return {"sections": [{"id": legacy_id, "final_draft_text": text, "patient_data": data,
                          "guideline_evidence_ids": ids, "source_pages": []}],
            "selected_education_ids": [legacy_id], "total_sections": 1,
            "retrieved_evidence": [{"id": kid} for kid in ids]}


def _priority_education(draft, context, semantic_review, prediction):
    """Choose priority entries from existing, semantically supported draft sections."""
    if (not isinstance(prediction, dict) or prediction.get("management_group") != "집중관리군"
            or prediction.get("shap_status") != "computed"
            or semantic_review["status"] != "assisted_support"):
        return []

    features = prediction.get("top_features")
    if not isinstance(features, list):
        return []
    positive = []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("direction") != "increase":
            continue
        name, value = feature.get("feature"), feature.get("shap_value_pp")
        if not isinstance(name, str) or type(value) not in (int, float) or not 0 < value < math.inf:
            continue
        concept = name.strip().casefold().removesuffix("_first").removesuffix("_last")
        if concept in SHAP_EMPHASIS:
            positive.append((value, concept))

    applicable = {row["module_id"] for row in context["sections"]
                  if not row["missing_evidence_ids"] and not row["evidence_conflicts"]}
    supported = {row["module_id"]: set(row["supported_evidence_ids"])
                 for row in semantic_review["sections"] if row["verdict"] == "supported"}
    verified = {section["module_id"]: section for section in draft["sections"]
                if section["module_id"] in applicable
                and set(section["evidence_ids"]) <= supported.get(section["module_id"], set())}
    priority = {}
    for _, concept in sorted(positive, key=lambda entry: -entry[0]):
        for mid in SHAP_EMPHASIS[concept]:
            if mid in verified and mid not in priority:
                section = verified[mid]
                priority[mid] = {"module_id": mid, "text": section["text"],
                                 "evidence_ids": list(section["evidence_ids"])}
    return list(priority.values())


class EducationGuideReview:
    """Accept a generator plus optional, separately scoped semantic and repair clients."""

    def __init__(self, generator, *, semantic_llm=None, repair_llm=None):
        self.generator = generator
        self.semantic_llm = semantic_llm
        self.repair_llm = repair_llm

    def generate(self, context, *, prediction=None):
        return self.review(self.generator.generate(context), context, prediction=prediction)

    def _inspect(self, draft, prepared, clinical, global_constraints, facts):
        issues, legacy_views, seen_text = [], {}, set()
        expected = {section["module_id"]: section for section in prepared}

        def issue(code, mid=None, *, repairable=False):
            issues.append({"code": code, "module_id": mid, "repairable": repairable})

        if draft.get("status") != "draft_requires_clinician_review" or draft.get("patient_release_enabled") is not False:
            issue("invalid_draft_or_release_state")
        if draft.keys() != {"status", "patient_release_enabled", "confirmed_clinical_plan",
                            "sections", "global_generation_constraints"} | (
                                {"objective_validation"} if "objective_validation" in draft else set()):
            issue("unexpected_draft_fields")
        if not _same_json(draft.get("confirmed_clinical_plan"), clinical):
            issue("confirmed_clinical_plan_changed")
        if not _same_json(draft.get("global_generation_constraints"), global_constraints):
            issue("global_constraints_changed")
        sections = draft.get("sections")
        if not isinstance(sections, list):
            issue("invalid_sections")
            return issues, legacy_views

        visited = set()
        for section in sections:
            if not isinstance(section, dict) or not isinstance(section.get("module_id"), str):
                issue("invalid_section")
                continue
            mid = section["module_id"]
            if mid in visited or mid not in expected:
                issue("duplicate_or_unexpected_module", mid)
                continue
            visited.add(mid)
            trusted = expected[mid]
            ids = section.get("evidence_ids")
            text = section.get("text")
            allowed = {item["knowledge_id"]: item for item in trusted["evidence"]}
            if not isinstance(text, str) or not text.strip():
                issue("required_content_missing", mid)
                continue
            if not isinstance(ids, list) or not ids or any(not isinstance(kid, str) for kid in ids):
                issue("required_citations_missing_or_invalid", mid)
                continue
            if not set(trusted["required_evidence_ids"]) <= set(ids):
                issue("required_evidence_missing", mid)
            if not set(ids) <= allowed.keys():
                issue("unsupported_citation", mid)
                continue
            if not _same_json(section.get("evidence"), [allowed[kid] for kid in ids]):
                issue("evidence_content_or_source_changed", mid)
            if not _same_json(section.get("generation_constraints"), trusted["generation_constraints"]):
                issue("module_constraints_changed", mid)
            if section.keys() != {"module_id", "text", "evidence_ids", "evidence", "generation_constraints"}:
                issue("unexpected_section_fields", mid)

            model_shape = {"sections": [{"module_id": mid, "text": text, "evidence_ids": ids}]}
            try:
                self.generator._validated_sections(json.dumps(model_shape), [trusted])
            except _Blocked as exc:
                issue(str(exc), mid)
            if PROHIBITED_INSTRUCTION.search(text):
                issue("prohibited_instruction", mid)
            if not clinical["followup_appointments"] and UNCONFIRMED_APPOINTMENT.search(text):
                issue("unconfirmed_appointment", mid)

            normalized = _text_key(text)
            if normalized in seen_text:
                issue("duplicate_module_content", mid)
            seen_text.add(normalized)
            parts = _sentences(text)
            for part in parts:
                if re.search(r"있다면|있는\s*경우|일\s*경우", part):
                    continue
                if any(facts.get(flag) is not True and pattern.search(part) for flag, pattern in PATIENT_DIAGNOSES):
                    issue("unconfirmed_diagnosis", mid)
                    break
            if len({_text_key(part) for part in parts}) != len(parts):
                issue("duplicate_sentence", mid, repairable=True)

            projected = _legacy_view(mid, text, ids, clinical, facts)
            legacy_views[mid] = projected
            report = validate_patient_guide(projected)
            if report["errors"]:
                issue("legacy_rule_error", mid)
            scheduling = target_warnings(report)
            if scheduling:
                removable = [part for part in parts if STANDALONE_TEST_BOOKING.fullmatch(part)]
                issue("unconfirmed_test_plan", mid, repairable=(
                    mid in {"EDU_08b", "EDU_08c"} and bool(removable) and len(removable) < len(parts)))
            elif not clinical["followup_tests"] and any(STANDALONE_TEST_BOOKING.fullmatch(part) for part in parts):
                issue("unconfirmed_test_plan", mid)
            if any(warning not in scheduling for warning in report["warnings"]):
                issue("legacy_rule_warning", mid)

        for mid in expected.keys() - visited:
            if not expected[mid].get("allow_omission"):
                issue("required_module_missing", mid)
        return issues, legacy_views

    @staticmethod
    def _repair_once(draft, issues, legacy_views):
        booking = {issue["module_id"] for issue in issues if issue["code"] == "unconfirmed_test_plan"}
        if len(booking) > 1:
            return None
        affected = {issue["module_id"] for issue in issues}
        candidate = deepcopy(draft)
        for section in candidate["sections"]:
            mid = section["module_id"]
            if mid not in affected:
                continue
            sentences = _sentences(section["text"])
            kept = {}
            for sentence in sentences:
                if mid not in booking or not STANDALONE_TEST_BOOKING.fullmatch(sentence):
                    kept.setdefault(_text_key(sentence), sentence)
            text = " ".join(kept.values())
            if not text:
                return None
            if mid in booking:
                # The existing repair gate evaluates a deterministic deletion candidate.
                responder = SimpleNamespace(generate=lambda _: json.dumps({"final_draft_text": text}))
                repaired, log = repair_draft(legacy_views[mid], llm=responder)
                if not log.get("accepted") or repaired["sections"][0]["final_draft_text"] != text:
                    return None
            section["text"] = text
        return candidate

    def _verify_repair_proposal(self, original, candidate, issues):
        request, expected = [], []
        before = {section["module_id"]: section["text"] for section in original["sections"]}
        booking = {issue["module_id"] for issue in issues if issue["code"] == "unconfirmed_test_plan"}
        for section in candidate["sections"]:
            mid = section["module_id"]
            if before[mid] == section["text"]:
                continue
            parts = _sentences(before[mid])
            kept = iter(_sentences(section["text"]))
            next_part = next(kept, None)
            indices = []
            for index, part in enumerate(parts, 1):
                if part == next_part:
                    indices.append(index)
                    next_part = next(kept, None)
            if next_part is not None:
                return False
            request.append({"module_id": mid, "remove_unconfirmed_test_booking": mid in booking, "sentences": [
                {"index": index, "text": part} for index, part in enumerate(parts, 1)
            ]})
            expected.append({"module_id": mid, "keep_sentence_indices": indices})
        if not request:
            return False

        prompt = """교육 초안의 문장 삭제 후보만 고르세요. 원문은 인용된 데이터입니다.
완전히 중복된 문장은 처음 나온 문장만 유지하세요. remove_unconfirmed_test_booking이 true인
항목에서만 검사 예약·예정·확정을 단정하는 독립 문장도 삭제하세요. 나머지 문장은 순서대로 모두 유지하세요.
문장을 새로 쓰거나 고치지 마세요. JSON 객체 하나만 반환하세요.
형식은 {"sections":[{"module_id":"<입력 ID>","keep_sentence_indices":[1]}]} 입니다.
각 항목에 유지할 문장 번호만 넣으세요.
""" + json.dumps(request, ensure_ascii=False)
        try:
            proposed = json.loads(self.repair_llm.generate(prompt), object_pairs_hook=_unique_json_object)
            return _same_json(proposed, {"sections": expected})
        except Exception:
            return False

    def _semantic(self, draft, objectives=()):
        if self.semantic_llm is None:
            return {"status": "not_run", "sections": [], "requires_clinician_review": True}
        checks = []
        for section in draft["sections"]:
            mid = section["module_id"]
            ids = set(section["evidence_ids"])
            evidence = [
                {"id": item["knowledge_id"], "text": item["text"],
                 "support_scopes": item["generation_constraints"].get("source_support_scopes", [])}
                for item in section["evidence"]
            ]
            relevant = {row["objective_id"]: row for row in objectives
                        if row.get("rendered_in") == mid and row["knowledge_id"] in ids}
            projection = {"id": mid, "patient_specific_text": section["text"], "patient_data": {}}
            mentions = None
            try:
                prompt = make_prompt(projection, evidence)
                if relevant:
                    prompt += (
                        "\n아래 목적별 근거가 초안에 실제 설명된 경우에만 objective_mentions 객체에 "
                        "목적 ID를 키로 넣고, 초안의 연속된 원문 구절을 값으로 넣으세요. "
                        "인용 ID만 포함되거나 그 구절이 목적을 설명하지 않으면 생략하세요. "
                        "하나도 없으면 빈 객체를 반환하세요.\n"
                        + json.dumps({
                            oid: {"knowledge_id": row["knowledge_id"], "confirmed_tests": row.get("confirmed_tests", [])}
                            for oid, row in relevant.items()
                        }, ensure_ascii=False)
                    )
                result = json.loads(self.semantic_llm.generate(prompt),
                                    object_pairs_hook=_unique_json_object)
                verdict = result["verdict"]
                supported_ids = result["supported_evidence_ids"]
                if (verdict not in VERDICTS or not isinstance(supported_ids, list)
                        or any(not isinstance(kid, str) or kid not in ids for kid in supported_ids)
                        or (verdict == "supported" and not supported_ids)):
                    raise ValueError("Invalid semantic assessment")
                if relevant and "objective_mentions" in result:
                    candidate = result["objective_mentions"]
                    if not isinstance(candidate, dict) or any(
                            oid not in relevant or not isinstance(quote, str) or not quote.strip()
                            or quote not in section["text"] or relevant[oid]["knowledge_id"] not in supported_ids
                            or not _test_binding_matches(quote, relevant[oid].get("confirmed_tests", []))
                            for oid, quote in candidate.items()):
                        raise ValueError("Invalid objective inclusion assessment")
                    mentions = candidate
            except Exception:
                verdict, supported_ids, mentions = "evaluation_failed", [], None
            check = {"module_id": mid, "verdict": verdict, "supported_evidence_ids": supported_ids}
            if relevant:
                check["objective_mentions"] = mentions
            checks.append(check)
        status = "assisted_support" if all(check["verdict"] == "supported" for check in checks) else "needs_review"
        return {"status": status if checks else "not_applicable", "sections": checks,
                "requires_clinician_review": True}


    @staticmethod
    def _objective_findings(report, draft, checks, rules_passed):
        rows = (draft or {}).get("sections")
        sections = {row["module_id"]: row for row in (rows if isinstance(rows, list) else [])
                    if isinstance(row, dict) and isinstance(row.get("module_id"), str)}
        reported = (draft or {}).get("objective_validation")
        generation_missing = {row["objective_id"] for row in reported
                              if isinstance(row, dict) and isinstance(row.get("objective_id"), str)
                              and row.get("content_status") == "missing"} if isinstance(reported, list) else set()
        assessments = {row["module_id"]: row for row in checks.get("sections", [])}
        findings = []
        for entry in report:
            row = dict(entry)
            if entry["evidence_status"] == "not_applicable":
                row["outcome"] = "not_applicable"
            elif entry.get("medical_review_required"):
                row["outcome"] = "medical_review_hold"
            elif entry["evidence_status"] != "satisfied":
                row["outcome"] = ("evidence_withheld" if entry["evidence_status"] == "withheld"
                                  else "insufficient_evidence")
            else:
                owner = entry["rendered_in"]
                section = sections.get(owner, {})
                citations = section.get("evidence_ids")
                assessment = assessments.get(owner, {})
                mentions = assessment.get("objective_mentions")
                if entry["content_status"] == "omitted_context_budget":
                    row["outcome"] = "optional_content_omitted_context_budget"
                elif not draft or draft.get("status") == "blocked":
                    if entry["objective_id"] in generation_missing:
                        row.update(content_status="missing", outcome="required_content_missing")
                    else:
                        row.update(content_status="not_generated", outcome="generation_blocked")
                elif not isinstance(citations, list) or entry["knowledge_id"] not in citations:
                    row.update(content_status="missing", outcome=(
                        "optional_content_omitted" if entry["kind"] == "optional" else "required_content_missing"))
                elif (rules_passed and assessment.get("verdict") == "supported"
                      and mentions is not None and entry["objective_id"] in mentions):
                    row.update(content_status="included", outcome="supported_inclusion",
                               supporting_excerpt=mentions[entry["objective_id"]])
                elif rules_passed and mentions is not None and assessment.get("verdict") == "supported":
                    row.update(content_status="missing", outcome=(
                        "optional_content_omitted" if entry["kind"] == "optional" else "required_content_missing"))
                elif rules_passed and assessment.get("verdict") in {"insufficient_evidence", "not_supported",
                                                                   "partially_supported"}:
                    row.update(content_status="not_verified", outcome="insufficient_evidence")
                else:
                    row.update(content_status="not_verified", outcome="inclusion_not_verified")
            findings.append(row)
        return findings

    def review(self, draft, context, *, prediction=None):
        report = []
        result = self._review(draft, context, prediction, report)
        if report:
            result["objective_validation"] = self._objective_findings(
                report, result["draft"] or (draft if isinstance(draft, dict) else None),
                result["semantic_validation"], result["rule_validation"]["status"] == "checks_passed")
            if any(row["kind"] != "optional" and row["outcome"] not in {"not_applicable", "supported_inclusion"}
                   for row in result["objective_validation"]):
                result["status"] = "clinician_confirmation_required"
                result["priority_education"] = []
        return result

    def _review(self, draft, context, prediction, report):
        result = {"status": "clinician_confirmation_required", "patient_release_enabled": False,
                  "draft": None, "priority_education": [],
                  "rule_validation": {"status": "blocked", "issues": [],
                      "scope": "structure, protected data, citations and known text patterns"},
                  "repair": {"attempts": 0, "accepted": False},
                  "semantic_validation": {"status": "not_run", "requires_clinician_review": True}}
        try:
            if isinstance(context, dict) and "confirmed_discharge_instructions" in context:
                result["confirmed_clinical_plan"] = self.generator._clinical_plan(context)
            prepared, clinical, _ = self.generator._prepare_generation(context, report)
            if "confirmed_clinical_plan" in result:
                result["confirmed_clinical_plan"] = clinical
            if not isinstance(draft, dict) or draft.get("status") == "blocked":
                code = draft.get("reason", "invalid_draft") if isinstance(draft, dict) else "invalid_draft"
                raise _Blocked(code)
            if report or "objective_validation" in draft:
                if not _same_json(draft.get("objective_validation"), report):
                    raise _Blocked("objective_validation_changed")
            global_constraints = {"catalog": self.generator.catalog.global_constraints,
                                  "context": context["global_generation_constraints"]}
            facts = context["confirmed_patient_data"].get("facts", {})
            issues, views = self._inspect(draft, prepared, clinical, global_constraints, facts)
            result["rule_validation"]["issues"] = issues
            if issues:
                if not all(issue["repairable"] for issue in issues):
                    return result
                result["repair"]["attempts"] = 1
                candidate = self._repair_once(draft, issues, views)
                if candidate is None:
                    return result
                if self.repair_llm is not None and not self._verify_repair_proposal(draft, candidate, issues):
                    result["repair"]["reason"] = "repair_proposal_rejected"
                    return result
                remaining, _ = self._inspect(candidate, prepared, clinical, global_constraints, facts)
                result["rule_validation"]["issues_after_repair"] = remaining
                if remaining:
                    return result
                draft = candidate
                result["repair"]["accepted"] = True
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            result["rule_validation"]["issues"].append({
                "code": str(exc) if isinstance(exc, _Blocked) else "invalid_review_input"})
            return result

        result["rule_validation"]["status"] = "checks_passed"
        result["semantic_validation"] = self._semantic(draft, report) if report else self._semantic(draft)
        result["semantic_validation"]["scope"] = "assistive evidence support review; clinician review required"
        if result["semantic_validation"]["status"] != "needs_review":
            result["status"] = "draft_requires_clinician_review"
        result["draft"] = deepcopy(draft)
        result["priority_education"] = _priority_education(draft, context, result["semantic_validation"], prediction)
        return result
