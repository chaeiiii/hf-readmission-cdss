"""Project the internal education report onto the clinician review response."""

from collections import Counter
from copy import deepcopy
import json

if __package__:
    from .education_guide_composition import compose_education_guide
else:
    from education_guide_composition import compose_education_guide


_COMPONENT = ("knowledge_id", "method", "text", "confirmed_medications", "confirmed_tests")
_OBJECTIVE = ("objective_id", "module_id", "kind", "knowledge_id", "rendered_in",
              "evidence_status", "content_status", "outcome", "reason", "medical_review_required",
              "confirmed_test_codes")
_ISSUE = ("code", "module_id", "repairable")
_SEMANTIC = ("module_id", "verdict", "supported_evidence_ids", "rag_assessments",
             "revised_direct_assessments", "invalid_objective_ids")
_SOURCE = ("source_id", "document", "official_url", "locator")
_PLAN = ("discharge_medications", "followup_appointments", "followup_tests", "other_confirmed_instructions")


def _project(record, fields):
    return {field: deepcopy(record[field]) for field in fields if field in record}


def _objective_metrics(objectives, rule_status):
    required = [row for row in objectives if row.get("kind") != "optional"]
    optional = [row for row in objectives if row.get("kind") == "optional"]
    accepted_required = {"supported_inclusion", "not_applicable"}
    rules_passed = rule_status == "checks_passed"
    metrics = {"summary": {}}
    for name, rows, kind, accepted in (
            ("required", required, "fixed_required", accepted_required),
            ("optional", optional, "optional", accepted_required | {"optional_content_omitted"})):
        counts = Counter(row["outcome"] if isinstance(row.get("outcome"), str) else "unknown" for row in rows)
        metrics["summary"][name] = {"total": len(rows), "by_outcome": dict(counts)}
        if not rows:
            status = "not_applicable" if rules_passed else "not_run"
        elif rules_passed and counts.keys() <= accepted and all(row.get("kind") == kind for row in rows):
            status = "checks_passed"
        else:
            status = "needs_review"
        metrics[f"{name}_status"] = status
    return metrics


def _validation(review):
    rules = review.get("rule_validation") or {}
    semantic = review.get("semantic_validation") or {}
    objectives = [_project(row, _OBJECTIVE) for row in review.get("objective_validation", [])]
    deleted = {(row["module_id"], row["knowledge_id"]) for row in review.get("deleted_components", [])}
    rule_status = rules.get("status", "not_run")
    if objectives:
        objective_status = ("checks_passed" if rule_status == "checks_passed" and
                            all(row.get("outcome") in {"supported_inclusion", "not_applicable"}
                                for row in objectives) else "needs_review")
    else:
        objective_status = "not_applicable" if rule_status == "checks_passed" else "not_run"
    return {
        "status": review.get("status", "not_run"),
        "intentional_deletion_objective_ids": [
            row["objective_id"] for row in objectives
            if (row.get("rendered_in"), row.get("knowledge_id")) in deleted
            and row.get("outcome") in {"required_content_missing", "optional_content_omitted"}
        ],
        **_project(review, ("validation_scope", "pending_manual_components")),
        "clinician_warnings": [_project(row, _ISSUE) for row in review.get("clinician_warnings", [])],
        "rule_validation": {
            "status": rule_status,
            "issues": [_project(row, _ISSUE) for row in rules.get("issues", [])],
            "issues_after_repair": [_project(row, _ISSUE) for row in rules.get("issues_after_repair", [])],
        },
        "semantic_validation": {
            "status": semantic.get("status", "not_run"),
            "sections": [_project(row, _SEMANTIC) for row in semantic.get("sections", [])],
        },
        "objective_validation": {"status": objective_status, "objectives": objectives,
                                 **_objective_metrics(objectives, rule_status)},
    }


def _withheld(report, draft):
    rows = {}
    for item in report.get("withheld_modules", []):
        mid = item["module_id"]
        rows[mid] = _project(item, ("module_id", "reason", "missing_evidence_ids", "uncovered_test_codes"))
    composition = draft.get("composition") or {}
    for item in composition.get("failed_evidence", []):
        mid = item["module_id"]
        row = rows.setdefault(mid, {"module_id": mid, "reason": "education_evidence_withheld"})
        row.setdefault("withheld_evidence", []).append(_project(item, ("knowledge_id", "reason")))
    return rows


def build_education_response(result: dict, *, subject_id: str, hadm_id: str) -> dict:
    """Format a run_inputs report using IDs from the same validated encounter input."""
    if not all(isinstance(value, str) and value.strip() for value in (subject_id, hadm_id)):
        raise ValueError("Expected subject_id and hadm_id")
    report_subject_id, report_hadm_id = result.get("subject_id"), result.get("hadm_id")
    if not all(isinstance(value, str) and value.strip() for value in (report_subject_id, report_hadm_id)):
        raise ValueError("The report requires subject_id and hadm_id")
    if report_subject_id != subject_id or ("case_id" in result and result["case_id"] != subject_id):
        raise ValueError("The report subject ID does not match the requested subject ID")
    if report_hadm_id != hadm_id:
        raise ValueError("The report admission ID does not match the requested admission ID")

    review = result.get("validation") or {}
    validation = _validation(review)
    candidate = review.get("draft") or {}
    draft = {}
    if (validation["rule_validation"]["status"] == "checks_passed"
            and candidate.get("status") == "draft_requires_clinician_review"
            and candidate.get("patient_release_enabled") is False):
        draft = candidate
    final_sections = {row["module_id"]: row for row in draft.get("sections", [])}
    displayed = {
        mid: {**_project(section, ("module_id", "text", "evidence_ids")),
              "components": [_project(row, _COMPONENT) for row in section.get("components", [])]}
        for mid, section in final_sections.items()
    }
    withheld = _withheld(result, draft)

    # The experiment provides category placement. The reviewed draft supplies all display text.
    categories = {}
    used = set()
    for category_id, category in result.get("education_categories", {}).items():
        section_ids = [item["module_id"] for item in category.get("sections", [])
                       if item["module_id"] in displayed]
        used.update(section_ids)
        categories[category_id] = {
            **_project(category, ("title",)),
            "sections": [displayed[mid] for mid in section_ids],
            "confirmed_plan_module_ids": deepcopy(category.get("confirmed_plan_module_ids", [])) if draft else [],
            "shared_module_ids": [mid for mid in category.get("shared_module_ids", []) if mid in displayed],
            "withheld_modules": [withheld[mid] for mid in dict.fromkeys(
                [item["module_id"] for item in category.get("withheld_modules", [])] + section_ids)
                if mid in withheld],
        }

    sources = {}
    for mid, section in final_sections.items():
        if mid not in used:
            continue
        for evidence in section.get("evidence", []):
            kid = evidence["knowledge_id"]
            if kid not in section.get("evidence_ids", []):
                continue
            for source in evidence.get("sources", []):
                row = {"knowledge_id": kid, **_project(source, _SOURCE)}
                key = json.dumps(row, sort_keys=True, ensure_ascii=False)
                sources.setdefault(key, row)

    priority = []
    for item in review.get("priority_education", []):
        mid, kid, code = item["module_id"], item.get("knowledge_id"), item.get("confirmed_test_code")
        if mid not in used:
            continue
        if kid is None:
            priority.append(_project(displayed[mid], ("module_id", "text", "evidence_ids")))
            continue
        for part in displayed[mid]["components"]:
            if (part["knowledge_id"] == kid and part["text"] == item["text"]
                    and (code is None or {row["code"] for row in part["confirmed_tests"]} == {code})):
                priority.append(_project(item, ("module_id", "knowledge_id", "confirmed_test_code",
                                                 "text", "evidence_ids")))
                break
    plan = review.get("confirmed_clinical_plan")
    if plan is None:
        plan = draft.get("confirmed_clinical_plan", result.get("confirmed_clinical_plan"))
    risk = ((result.get("plan") or {}).get("education_plan") or {}).get("risk_policy")
    response = {
        "subject_id": subject_id, "hadm_id": hadm_id, "status": result["status"],
        "risk_policy": _project(risk, ("status", "assigned_group", "additional_followup_required", "reason"))
                       if risk is not None else None,
        "education_categories": categories, "evidence_sources": list(sources.values()),
        "confirmed_clinical_plan": _project(plan, _PLAN) if plan is not None else None,
        "priority_education": priority, "withheld_modules": list(withheld.values()),
        "validation": validation, "requires_clinician_review": True, "patient_release_enabled": False,
    }
    response["composed_guide"] = compose_education_guide(
        dict(response, synthetic_test_only=result.get("synthetic_test_only") is True))
    return response
