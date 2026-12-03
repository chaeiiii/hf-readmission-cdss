"""Verify education routing without importing or installing LangGraph."""

from copy import deepcopy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from education_agent import EducationAgentState, build_education_agent, create_agent_state, route_objective


def objective(outcome, *, kind="fixed_required", **extras):
    return {"objective_id": "EDU_08c.KN_SYN", "module_id": "EDU_08c", "kind": kind, "outcome": outcome, **extras}


class EducationAgentTests(unittest.TestCase):
    def test_routes_supported_skipped_and_recoverable_outcomes(self):
        cases = [
            (objective("supported_inclusion"), "keep"),
            (objective("not_applicable"), "skip"),
            (objective("optional_content_omitted", kind="optional"), "skip"),
            (objective("optional_content_omitted"), "clinician_review"),
            (objective("inclusion_not_verified"), "revalidate"),
            (objective("insufficient_evidence", confirmed_test_codes=["bun"]), "check_evidence_availability"),
            (objective("medical_review_hold"), "clinician_review"),
            (objective("unknown_outcome"), "clinician_review"),
        ]
        with patch.dict(sys.modules, {"langgraph": None, "langgraph.graph": None}):
            for row, expected in cases:
                with self.subTest(row=row):
                    action, _ = route_objective(row, rule_status="checks_passed")
                    self.assertEqual(action, expected)

    def test_rule_failure_missing_confirmation_and_unknown_test_override_actions(self):
        row = objective("supported_inclusion")
        for status in ("blocked", "not_run", None):
            self.assertEqual(route_objective(row, rule_status=status),
                             ("clinician_review", "rule_validation_not_passed"))
        self.assertEqual(route_objective(row, rule_status="checks_passed", module_requires_confirmation=True),
                         ("clinician_review", "confirmed_information_missing"))
        self.assertEqual(route_objective(dict(row, reason="confirmed_plan_missing"), rule_status="checks_passed"),
                         ("clinician_review", "confirmed_information_missing"))
        for codes in (["uncoded_confirmed_test"], ["unmapped:foo"], ["glucose"]):
            with self.subTest(codes=codes):
                result = route_objective(dict(row, confirmed_test_codes=codes), rule_status="checks_passed")
                self.assertEqual(result, ("clinician_review", "unknown_test_code"))

    def test_unknown_or_missing_objective_kind_requires_review(self):
        for row in (objective("not_applicable", kind="unsupported"),
                    {"outcome": "supported_inclusion"}):
            self.assertEqual(route_objective(row, rule_status="checks_passed"),
                             ("clinician_review", "unknown_objective_kind"))

    def test_mock_graph_preserves_review_and_records_decisions_without_attempts(self):
        graph_module = ModuleType("langgraph.graph")
        graph_module.START, graph_module.END = "start", "end"
        graph_module.StateGraph = Mock()
        graph = graph_module.StateGraph.return_value
        with patch.dict(sys.modules, {"langgraph": ModuleType("langgraph"), "langgraph.graph": graph_module}):
            self.assertIs(build_education_agent(), graph.compile.return_value)
        graph_module.StateGraph.assert_called_once_with(EducationAgentState)
        self.assertEqual([call.args for call in graph.add_edge.call_args_list],
                         [("start", "analyze"), ("analyze", "decide"), ("decide", "end")])
        nodes = dict(call.args for call in graph.add_node.call_args_list)

        rows = [objective("inclusion_not_verified"),
                {"objective_id": "EDU_02b.plan", "module_id": "EDU_02b", "kind": "fixed_required",
                 "outcome": "insufficient_evidence"}]
        held = [{"module_id": "EDU_02b", "reason": "confirmed_plan_missing"}]
        validation = {"rule_validation": {"status": "checks_passed"},
                      "objective_validation": {"objectives": rows}}
        original = deepcopy(validation)
        state = create_agent_state(validation, withheld_modules=held)
        state.update(nodes["analyze"](state))
        state.update(nodes["decide"](state))
        self.assertEqual([row["action"] for row in state["decisions"]], ["revalidate", "clinician_review"])
        self.assertEqual(state["decisions"], state["history"])
        self.assertEqual(state["attempt_counts"], {})
        self.assertEqual([row["attempt_count"] for row in state["decisions"]], [0, 0])
        self.assertTrue(state["requires_clinician_review"])
        self.assertFalse(state["patient_release_enabled"])
        self.assertEqual(validation, original)
        self.assertIsNot(state["objectives"][0], rows[0])

        raw = create_agent_state({"rule_validation": {"status": "checks_passed"}, "objective_validation": rows})
        self.assertEqual(nodes["analyze"](raw)["objectives"], rows)
        blocked = create_agent_state({"rule_validation": {"status": "blocked"}})
        blocked.update(nodes["analyze"](blocked))
        decision, = nodes["decide"](blocked)["decisions"]
        self.assertIsNone(decision["objective_id"])
        self.assertEqual(decision["action"], "clinician_review")
        no_ledger = create_agent_state({"rule_validation": {"status": "checks_passed"}}, withheld_modules=held)
        no_ledger.update(nodes["analyze"](no_ledger))
        decision, = nodes["decide"](no_ledger)["decisions"]
        self.assertEqual((decision["module_id"], decision["action"]), ("EDU_02b", "clinician_review"))
