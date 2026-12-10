"""Goal routing regression tests; synthetic evidence and no model calls."""
from copy import deepcopy
import unittest

from education_planner import EducationPlanner, _goal_objectives
from education_evidence_planner import EducationEvidencePlanner, load_fixture_inputs
from education_context_builder import EducationContextBuilder
from education_guide_generator import EducationGuideGenerator
from prediction_contract import C2_MODEL_VERSION, C2_RISK_THRESHOLD
import test_education_guide_generator as fixtures
from test_education_guide_generator import selected


class GoalConnectionTests(unittest.TestCase):
    def test_optional_selection_retains_required_and_all_required_alternatives(self):
        objectives = [{"objective_id": kind, "kind": kind, "candidates": [
            {"knowledge_id": "KN_A"}, {"knowledge_id": "KN_B"}]}
            for kind in ("fixed_required", "required_one_of", "optional")]
        before = deepcopy(objectives)
        result = _goal_objectives(objectives, ["KN_B"])
        self.assertEqual([r["knowledge_id"] for r in result[0]["candidates"]], ["KN_B", "KN_A"])
        self.assertEqual(len(result[1]["candidates"]), 2)
        self.assertEqual(result[2]["candidates"], [{"knowledge_id": "KN_B"}])
        self.assertEqual(_goal_objectives(objectives, ["KN_C"]), objectives[:2])
        self.assertEqual(_goal_objectives(objectives, []), objectives)
        self.assertEqual(objectives, before)

    def test_clinical_focus_covers_medication_comorbidity_and_heart_function(self):
        patient, prediction, discharge = load_fixture_inputs(extended=True)
        patient.update(comorbidities={"has_ckd_prior": 1}, echo={"echo_lvef": 30},
            medications={"flags": {"rx_arni_pre48h_enteral": 1}})
        prediction = dict(prediction, model_version=C2_MODEL_VERSION,
            readmission_probability=0.1, threshold=C2_RISK_THRESHOLD)
        prediction.pop("management_group", None)
        discharge["confirmed_facts"].update(confirmed_renal_followup_plan=True, confirmed_prior_admission_history=True)
        planner = EducationEvidencePlanner()
        result = planner.plan(discharge["confirmed_facts"], discharge["confirmed_data"],
            patient=patient, prediction=prediction, shap_top_features=["prior_admission_count_90d"])
        focus = result["education_plan"]["goal_plan"]["focus_knowledge_ids"]
        for mid in ("EDU_02c", "EDU_09b", "EDU_01c"):
            self.assertTrue(focus[mid])
        self.assertEqual(result["education_plan"]["personalization"]["shap_candidates"], [])
        intensive = planner.plan(discharge["confirmed_facts"], discharge["confirmed_data"],
            patient=patient, prediction=dict(prediction, readmission_probability=C2_RISK_THRESHOLD),
            shap_top_features=["prior_admission_count_90d"])
        self.assertEqual(intensive["education_plan"]["emphasis_order"][0], "EDU_11a")
        self.assertTrue(intensive["education_plan"]["goal_plan"]["focus_knowledge_ids"]["EDU_11a"])

    def fixture(self):
        fixture = fixtures.EducationGuideGeneratorTests(methodName="runTest")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.configure_objectives(supplement_mode="direct_lookup")
        return fixture

    def test_optional_focus_changes_acquired_evidence_without_removing_required(self):
        fixture = self.fixture()
        # A confirmed mandatory owner and an optional supplement in the same module.
        owner = fixture.catalog["modules"][0]
        owner["v4_knowledge_linkage"]["evidence_objectives"].append({
            "objective_id": "extra", "kind": "optional", "candidates": [
                {"knowledge_id": "KN_002", "lookup_mode": "direct_lookup"}]})
        fixture.catalog["knowledge_items"][1]["related_module_ids"].append("EDU_01a")
        fixture.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True,
            "direct_lookup_enabled": True, "rag_search_enabled": False,
            "selected": [selected("EDU_01a")],
            "goal_plan": {"focus_knowledge_ids": {"EDU_01a": ["KN_001"]}}}
        builder = EducationContextBuilder(fixture.path)
        context = builder.build(plan, {"confirmed_heart_failure": True}, {})
        self.assertEqual({e["knowledge_id"] for e in context["evidence"].values()}, {"KN_001"})
        plan["goal_plan"]["focus_knowledge_ids"]["EDU_01a"] = ["KN_002"]
        focused = builder.build(plan, {"confirmed_heart_failure": True}, {})
        self.assertEqual({e["knowledge_id"] for e in focused["evidence"].values()}, {"KN_001", "KN_002"})
        generator = EducationGuideGenerator(fixture.path, llm=fixture.llm, hybrid=False)
        prepared, _ = generator._prepare(focused)
        self.assertEqual(prepared[0]["evidence"][0]["knowledge_id"], "KN_002")
        self.assertIn('"focus_evidence_ids":["KN_002"]', generator._prompt(prepared, {}))
        fixture.llm.generate.assert_not_called()

    def test_unapproved_goals_cannot_acquire_or_focus_evidence(self):
        planner = EducationEvidencePlanner()
        result = planner.plan({"confirmed_heart_failure": True}, {},
            patient={"echo": {"echo_lvef": 30}},
            prediction={"model_version": C2_MODEL_VERSION, "readmission_probability": 0.1})
        context = planner.build_context(result, {"confirmed_heart_failure": True}, {})
        self.assertEqual(context["evidence"], {})
        self.assertTrue(all(not section["focus_evidence_ids"] for section in context["sections"]))
        self.assertFalse(context["patient_release_enabled"])


if __name__ == "__main__":
    unittest.main()
