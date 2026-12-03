"""Read-only planning graph for clinician review of education objectives."""

from copy import deepcopy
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


class EducationAgentState(TypedDict):
    validation: dict[str, Any]
    withheld_modules: list[dict[str, Any]]
    objectives: list[dict[str, Any]]
    decisions: list[Decision]
    attempt_counts: dict[str, int]
    history: list[Decision]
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


def create_agent_state(validation: dict, *, withheld_modules=()) -> EducationAgentState:
    """Initialize from Reviewer output or the clinician response's validation field."""
    return {"validation": deepcopy(validation), "withheld_modules": deepcopy(list(withheld_modules)),
            "objectives": [], "decisions": [], "attempt_counts": {}, "history": [],
            "requires_clinician_review": True, "patient_release_enabled": False}


def _analyze(state: EducationAgentState):
    ledger = state["validation"].get("objective_validation", [])
    if isinstance(ledger, dict):
        ledger = ledger.get("objectives", [])
    return {"objectives": deepcopy(ledger)}


def _decide(state: EducationAgentState):
    rule_status = (state["validation"].get("rule_validation") or {}).get("status", "not_run")
    pending_modules = dict.fromkeys(
        row["module_id"] for row in state["withheld_modules"]
        if row.get("reason") in _CONFIRMATION_REASONS and row.get("module_id") is not None
    )
    decisions = []
    for row in state["objectives"]:
        oid, mid = row.get("objective_id"), row.get("module_id")
        action, reason = route_objective(row, rule_status=rule_status, module_requires_confirmation=mid in pending_modules)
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


def build_education_agent():
    """Compile the analysis and routing graph when LangGraph is available."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(EducationAgentState)
    graph.add_node("analyze", _analyze)
    graph.add_node("decide", _decide)
    graph.add_edge(START, "analyze")
    graph.add_edge("analyze", "decide")
    graph.add_edge("decide", END)
    return graph.compile()
