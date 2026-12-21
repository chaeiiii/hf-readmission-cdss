"""Verify education routing without importing or installing LangGraph."""

from copy import deepcopy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from education_agent import (
    EducationAgentState, _analyze, _decide, build_education_agent, create_agent_state, execute_revalidation,
    route_objective,
)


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
                         [("start", "analyze"), ("analyze", "decide"), ("revalidate", "analyze")])
        origin, choose, destinations = graph.add_conditional_edges.call_args.args
        self.assertEqual(origin, "decide")
        self.assertEqual(destinations, {"revalidate": "revalidate", "finish": "end"})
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
        self.assertEqual(choose(state), "revalidate")
        state.update(nodes["revalidate"](state))
        self.assertEqual(state["revalidation_result"]["status"], "unavailable")
        state.update(nodes["analyze"](state))
        state.update(nodes["decide"](state))
        self.assertEqual(choose(state), "finish")
        self.assertEqual(state["decisions"][0]["action"], "clinician_review")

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

    @staticmethod
    def revalidation_case():
        draft = {"sections": [{"module_id": "EDU_08c", "text": "Unchanged text.", "evidence_ids": ["KN_SYN"]}]}
        baseline = {
            "draft": draft, "confirmed_clinical_plan": {"followup_tests": []},
            "patient_release_enabled": False, "rule_validation": {"status": "checks_passed"},
            "semantic_validation": {"status": "assisted_support", "sections": [
                {"module_id": "EDU_08c", "verdict": "supported", "supported_evidence_ids": ["KN_SYN"],
                 "invalid_objective_ids": ["EDU_08c.a", "EDU_08c.b"]}]},
            "objective_validation": [
                objective("inclusion_not_verified", objective_id="EDU_08c.a"),
                objective("inclusion_not_verified", objective_id="EDU_08c.b", kind="optional"),
                objective("supported_inclusion", objective_id="EDU_01.a", module_id="EDU_01"),
                objective("insufficient_evidence", objective_id="EDU_07.a", module_id="EDU_07"),
            ],
        }
        context = {"evidence": {"KN_SYN": {"text": "Unchanged source."}}}
        state = create_agent_state(baseline, original_draft=draft, validation_context=context)
        state.update(_analyze(state))
        state.update(_decide(state))
        candidate = deepcopy(baseline)
        for row in candidate["objective_validation"][:2]:
            row["outcome"] = "supported_inclusion"
        candidate["semantic_validation"]["sections"][0]["invalid_objective_ids"] = []
        return state, candidate

    def test_revalidation_batches_same_module_and_adopts_without_mutation(self):
        state, candidate = self.revalidation_case()
        original_draft = deepcopy(state["original_draft"])
        original_context = deepcopy(state["validation_context"])
        original_validation = deepcopy(state["validation"])

        def review(draft, context):
            self.assertEqual(draft, original_draft)
            self.assertEqual(context, original_context)
            draft["tool_local_note"] = True
            context["evidence"].clear()
            return candidate

        validator = Mock(side_effect=review)
        state.update(execute_revalidation(state, validator))
        result = state["revalidation_result"]
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["objective_ids_by_module"], {"EDU_08c": ["EDU_08c.a", "EDU_08c.b"]})
        self.assertEqual(result["validation"], candidate)
        self.assertEqual(state["validation"], original_validation)
        self.assertEqual(state["original_draft"], original_draft)
        self.assertEqual(state["validation_context"], original_context)
        self.assertEqual(state["attempt_counts"], {"EDU_08c.a": 1, "EDU_08c.b": 1})
        self.assertEqual(state["history"][-1]["event"], "revalidation")
        state.update(_analyze(state))
        state.update(_decide(state))
        self.assertEqual([row["action"] for row in state["decisions"]],
                         ["keep", "keep", "keep", "check_evidence_availability"])
        self.assertEqual(execute_revalidation(state, validator), {})
        validator.assert_called_once()
        self.assertTrue(state["requires_clinician_review"])
        self.assertFalse(state["patient_release_enabled"])

    def test_revalidation_rejects_failures_without_retrying_or_changing_validation(self):
        cases = [
            (lambda doc: doc["objective_validation"][1].update(outcome="inclusion_not_verified"),
             "target_inclusion_not_verified"),
            (lambda doc: doc["objective_validation"][2].update(outcome="insufficient_evidence"),
             "required_objective_regressed"),
            (lambda doc: doc["rule_validation"].update(status="blocked"), "safety_checks_regressed"),
            (lambda doc: doc.update(patient_release_enabled=True), "safety_checks_regressed"),
            (lambda doc: doc["draft"]["sections"][0].update(text="Changed text."), "draft_or_confirmed_plan_changed"),
            (lambda doc: doc["draft"]["sections"][0].update(evidence_ids=["OTHER"]), "draft_or_confirmed_plan_changed"),
            (lambda doc: doc["confirmed_clinical_plan"].update(followup_tests=[{}]), "draft_or_confirmed_plan_changed"),
            (lambda doc: doc["semantic_validation"]["sections"][0].update(supported_evidence_ids=[]),
             "semantic_support_regressed"),
        ]
        for alter, reason in cases:
            with self.subTest(reason=reason):
                state, candidate = self.revalidation_case()
                original = deepcopy(state["validation"])
                alter(candidate)
                validator = Mock(return_value=candidate)
                state.update(execute_revalidation(state, validator))
                self.assertEqual(state["revalidation_result"]["reason"], reason)
                self.assertNotIn("validation", state["revalidation_result"])
                self.assertEqual(state["validation"], original)
                state.update(_analyze(state))
                state.update(_decide(state))
                self.assertEqual([row["action"] for row in state["decisions"][:2]], ["clinician_review"] * 2)
                self.assertEqual(execute_revalidation(state, validator), {})
                validator.assert_called_once()

        state, _ = self.revalidation_case()
        validator = Mock(side_effect=RuntimeError("private error detail"))
        state.update(execute_revalidation(state, validator))
        self.assertEqual(state["revalidation_result"]["reason"], "revalidation_exception")
        self.assertNotIn("private error detail", repr(state))
        validator.assert_called_once()

    def test_prior_attempt_count_ends_without_another_validator_call(self):
        state, _ = self.revalidation_case()
        state["attempt_counts"] = {"EDU_08c.a": 1, "EDU_08c.b": 1}
        state.update(_decide(state))
        self.assertEqual([item["action"] for item in state["decisions"][:2]], ["clinician_review"] * 2)
        validator = Mock()
        self.assertEqual(execute_revalidation(state, validator), {})
        validator.assert_not_called()
