"""Plan and revalidate education objectives without changing the original draft."""

from copy import deepcopy
import json
from typing import Any, Literal, TypedDict

if __package__:
    from .education_evidence_planner import TEST_PURPOSES
else:
    from education_evidence_planner import TEST_PURPOSES


Action = Literal["keep", "skip", "revalidate", "check_evidence_availability", "clinician_review"]
_KNOWN_TEST_CODES = frozenset(TEST_PURPOSES) | {"cmp"}
_CONFIRMATION_REASONS = {"confirmation_required", "confirmed_plan_missing", "confirmed_data_missing",
                         "missing_confirmed_data", "confirmed_test_binding_mismatch"}


class Decision(TypedDict):
    objective_id: str | None
    module_id: str | None
    action: Action
    reason: str
    attempt_count: int


class RevalidationEvent(TypedDict):
    event: Literal["revalidation"]
    status: Literal["accepted", "rejected", "unavailable"]
    reason: str
    objective_ids_by_module: dict[str, list[str]]


class EducationAgentState(TypedDict):
    validation: dict[str, Any]
    original_draft: dict[str, Any] | None
    validation_context: dict[str, Any] | None
    revalidation_result: dict[str, Any] | None
    withheld_modules: list[dict[str, Any]]
    objectives: list[dict[str, Any]]
    decisions: list[Decision]
    attempt_counts: dict[str, int]
    history: list[Decision | RevalidationEvent]
    requires_clinician_review: Literal[True]
    patient_release_enabled: Literal[False]


def route_objective(objective, *, rule_status, module_requires_confirmation=False) -> tuple[Action, str]:
    """Decide what to recommend for one objective without taking the action."""
    if rule_status != "checks_passed":
        return "clinician_review", "rule_validation_not_passed"
    reason = objective.get("reason")
    if (module_requires_confirmation or objective.get("missing_confirmations")
            or reason in _CONFIRMATION_REASONS):
        return "clinician_review", "confirmed_information_missing"
    codes = objective.get("confirmed_test_codes", [])
    if (not isinstance(codes, list)
            or any(not isinstance(code, str) or code not in _KNOWN_TEST_CODES for code in codes)
            or reason == "unknown_test_code"
            or (reason == "confirmed_test_purpose_evidence_missing" and not codes)):
        return "clinician_review", "unknown_test_code"
    kind = objective.get("kind")
    if kind not in ("fixed_required", "optional"):
        return "clinician_review", "unknown_objective_kind"
    outcome = objective.get("outcome")
    if objective.get("medical_review_required") is True or outcome == "medical_review_hold":
        return "clinician_review", "medical_review_hold"
    if outcome == "supported_inclusion":
        return "keep", outcome
    if outcome == "not_applicable" or (kind == "optional" and outcome == "optional_content_omitted"):
        return "skip", outcome
    if outcome == "inclusion_not_verified":
        return "revalidate", outcome
    if outcome == "insufficient_evidence":
        return "check_evidence_availability", outcome
    return "clinician_review", "unroutable_objective_outcome"


def create_agent_state(validation: dict, *, original_draft=None, validation_context=None,
                       withheld_modules=()) -> EducationAgentState:
    """Initialize from Reviewer output or the clinician response's validation field."""
    return {"validation": deepcopy(validation), "original_draft": deepcopy(original_draft),
            "validation_context": deepcopy(validation_context), "revalidation_result": None,
            "withheld_modules": deepcopy(list(withheld_modules)),
            "objectives": [], "decisions": [], "attempt_counts": {}, "history": [],
            "requires_clinician_review": True, "patient_release_enabled": False}


def _ledger(validation):
    ledger = validation.get("objective_validation", [])
    return ledger.get("objectives", []) if isinstance(ledger, dict) else ledger


def _active_validation(state: EducationAgentState):
    result = state["revalidation_result"] or {}
    return result["validation"] if result.get("status") == "accepted" else state["validation"]


def _rule_status(validation):
    return (validation.get("rule_validation") or {}).get("status", "not_run")


def _analyze(state: EducationAgentState):
    return {"objectives": deepcopy(_ledger(_active_validation(state)))}


def _decide(state: EducationAgentState):
    rule_status = _rule_status(_active_validation(state))
    pending_modules = dict.fromkeys(
        row["module_id"] for row in state["withheld_modules"]
        if row.get("reason") in _CONFIRMATION_REASONS and row.get("module_id") is not None
    )
    decisions = []
    for row in state["objectives"]:
        oid, mid = row.get("objective_id"), row.get("module_id")
        action, reason = route_objective(row, rule_status=rule_status, module_requires_confirmation=mid in pending_modules)
        if action == "revalidate" and (state["revalidation_result"] is not None
                                      or state["attempt_counts"].get(oid, 0) >= 1):
            action, reason = "clinician_review", "revalidation_not_resolved"
        decisions.append({"objective_id": oid, "module_id": mid, "action": action, "reason": reason,
                          "attempt_count": state["attempt_counts"].get(oid, 0)})
    if rule_status == "checks_passed":
        routed_modules = {row["module_id"] for row in decisions}
        for mid in pending_modules:
            if mid not in routed_modules:
                decisions.append({"objective_id": None, "module_id": mid, "action": "clinician_review",
                                  "reason": "confirmed_information_missing", "attempt_count": 0})
    if not decisions and rule_status != "checks_passed":
        decisions.append({"objective_id": None, "module_id": None, "action": "clinician_review",
                          "reason": "rule_validation_not_passed", "attempt_count": 0})
    return {"decisions": decisions, "history": [*state["history"], *deepcopy(decisions)],
            "requires_clinician_review": True, "patient_release_enabled": False}


def _revalidation_groups(state: EducationAgentState):
    groups = {}
    if state["revalidation_result"] is None and _rule_status(state["validation"]) == "checks_passed":
        for decision in state["decisions"]:
            mid, oid = decision["module_id"], decision["objective_id"]
            if (decision["action"] == "revalidate" and mid and oid
                    and state["attempt_counts"].get(oid, 0) < 1):
                ids = groups.setdefault(mid, [])
                if oid not in ids:
                    ids.append(oid)
    return groups


def _same_snapshot(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _check_revalidation(baseline, candidate, draft, targets):
    if (_rule_status(candidate) != "checks_passed" or candidate.get("patient_release_enabled") is not False
            or (candidate.get("repair") or {}).get("attempts", 0) != 0):
        return "safety_checks_regressed"
    if (not _same_snapshot(candidate.get("draft"), draft)
            or (baseline.get("draft") is not None and not _same_snapshot(candidate["draft"], baseline["draft"]))
            or ("confirmed_clinical_plan" in baseline and not _same_snapshot(
                candidate.get("confirmed_clinical_plan"), baseline["confirmed_clinical_plan"]))):
        return "draft_or_confirmed_plan_changed"

    previous = {row["objective_id"]: row for row in _ledger(baseline)}
    current = {row["objective_id"]: row for row in _ledger(candidate)}
    if (previous.keys() != current.keys() or not targets <= previous.keys()
            or len(previous) != len(_ledger(baseline)) or len(current) != len(_ledger(candidate))):
        return "objective_ledger_changed"
    for oid, before in previous.items():
        after = current[oid]
        if any(before.get(key) != after.get(key) for key in (
                "module_id", "kind", "knowledge_id", "rendered_in", "confirmed_test_codes", "medical_review_required")):
            return "objective_binding_changed"
        if oid in targets and after.get("outcome") != "supported_inclusion":
            return "target_inclusion_not_verified"
        if (before.get("kind") != "optional" and before.get("outcome") != after.get("outcome")
                and after.get("outcome") != "supported_inclusion"):
            return "required_objective_regressed"

    old_semantic = baseline.get("semantic_validation") or {}
    new_semantic = candidate.get("semantic_validation") or {}
    if old_semantic.get("status") == "assisted_support" and new_semantic.get("status") != "assisted_support":
        return "semantic_support_regressed"
    checks = {row["module_id"]: row for row in new_semantic.get("sections", [])}
    for before in old_semantic.get("sections", []):
        after = checks.get(before["module_id"], {})
        if (not set(before.get("supported_evidence_ids", [])) <= set(after.get("supported_evidence_ids", []))
                or (before.get("verdict") == "supported" and after.get("verdict") != "supported")):
            return "semantic_support_regressed"
    return None


def execute_revalidation(state: EducationAgentState, validator):
    """Invoke the existing Reviewer once for all module groups, as one transaction."""
    groups = _revalidation_groups(state)
    if not groups:
        return {}
    attempts = dict(state["attempt_counts"])
    event: RevalidationEvent = {"event": "revalidation", "status": "unavailable",
                                "reason": "revalidation_inputs_missing", "objective_ids_by_module": groups}
    accepted = None
    draft, context = state["original_draft"], state["validation_context"]
    if validator is not None and isinstance(draft, dict) and isinstance(context, dict):
        targets = {oid for ids in groups.values() for oid in ids}
        for oid in targets:
            attempts[oid] = attempts.get(oid, 0) + 1
        event.update(status="rejected", reason="revalidation_exception")
        try:
            candidate = validator(deepcopy(draft), deepcopy(context))
            reason = _check_revalidation(state["validation"], candidate, draft, targets)
            if reason:
                event["reason"] = reason
            else:
                event.update(status="accepted", reason="target_inclusion_verified")
                accepted = deepcopy(candidate)
        except Exception:
            # Keep the original validation and avoid putting tool error details in state.
            pass
    result = dict(event)
    if accepted is not None:
        result["validation"] = accepted
    return {"attempt_counts": attempts, "revalidation_result": result, "history": [*state["history"], event],
            "requires_clinician_review": True, "patient_release_enabled": False}


def build_education_agent(validator=None):
    """Compile a graph using an injected Reviewer.review-compatible callable."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(EducationAgentState)
    graph.add_node("analyze", _analyze)
    graph.add_node("decide", _decide)
    graph.add_node("revalidate", lambda state: execute_revalidation(state, validator))
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "decide")
    graph.add_conditional_edges("decide", lambda state: "revalidate" if _revalidation_groups(state) else "finish",
                                {"revalidate": "revalidate", "finish": END})
    graph.add_edge("revalidate", "analyze")
    return graph.compile()
