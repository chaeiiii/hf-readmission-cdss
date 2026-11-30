"""Validate and safely repair structured education drafts before clinician review."""

from copy import deepcopy
import json
import math
import re
from types import SimpleNamespace

if __package__:
    from .education_guide_generator import _Blocked, _unique_json_object
    from .education_planner import SHAP_EMPHASIS
    from .evaluate_rag_grounding import VERDICTS, make_prompt
    from .guide_orchestrator import repair_draft, target_warnings
    from .patient_guide_validator import validate_patient_guide
else:
    from education_guide_generator import _Blocked, _unique_json_object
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
                            "sections", "global_generation_constraints"}:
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

    def _semantic(self, draft):
        if self.semantic_llm is None:
            return {"status": "not_run", "sections": [], "requires_clinician_review": True}
        checks = []
        for section in draft["sections"]:
            mid = section["module_id"]
            ids = set(section["evidence_ids"])
            evidence = [{"id": item["knowledge_id"], "text": item["text"]} for item in section["evidence"]]
            projection = {"id": mid, "patient_specific_text": section["text"], "patient_data": {}}
            try:
                result = json.loads(self.semantic_llm.generate(make_prompt(projection, evidence)),
                                    object_pairs_hook=_unique_json_object)
                verdict = result["verdict"]
                supported_ids = result["supported_evidence_ids"]
                if (verdict not in VERDICTS or not isinstance(supported_ids, list)
                        or any(not isinstance(kid, str) or kid not in ids for kid in supported_ids)
                        or (verdict == "supported" and not supported_ids)):
                    raise ValueError("Invalid semantic assessment")
            except Exception:
                verdict, supported_ids = "evaluation_failed", []
            checks.append({"module_id": mid, "verdict": verdict, "supported_evidence_ids": supported_ids})
        status = "assisted_support" if all(check["verdict"] == "supported" for check in checks) else "needs_review"
        return {"status": status if checks else "not_applicable", "sections": checks,
                "requires_clinician_review": True}

    def review(self, draft, context, *, prediction=None):
        result = {"status": "clinician_confirmation_required", "patient_release_enabled": False,
                  "draft": None, "priority_education": [],
                  "rule_validation": {"status": "blocked", "issues": [],
                      "scope": "structure, protected data, citations and known text patterns"},
                  "repair": {"attempts": 0, "accepted": False},
                  "semantic_validation": {"status": "not_run", "requires_clinician_review": True}}
        try:
            prepared, clinical = self.generator._prepare(context)
            if not isinstance(draft, dict) or draft.get("status") == "blocked":
                code = draft.get("reason", "invalid_draft") if isinstance(draft, dict) else "invalid_draft"
                raise _Blocked(code)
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
        result["semantic_validation"] = self._semantic(draft)
        result["semantic_validation"]["scope"] = "assistive evidence support review; clinician review required"
        if result["semantic_validation"]["status"] != "needs_review":
            result["status"] = "draft_requires_clinician_review"
        result["draft"] = deepcopy(draft)
        result["priority_education"] = _priority_education(draft, context, result["semantic_validation"], prediction)
        return result
