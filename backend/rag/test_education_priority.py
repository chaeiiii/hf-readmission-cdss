"""Compare management groups on the same DEMO-001 data with synthetic verified text."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from education_planner import S5_RISK_THRESHOLD
from education_context_builder import EducationContextBuilder
from education_evidence_planner import CASE_DIR, EducationEvidencePlanner, _shap_topics
from education_guide_generator import EducationGuideGenerator
from education_guide_review import EducationGuideReview, _priority_education
from education_response import build_education_response
import test_education_guide_generator as fixtures


TOPICS = {
    "EDU_01a": ("KN_SYN_HF", "퇴원 후에도 심부전 관리를 계속하세요."),
    "EDU_09a": ("KN_SYN_RENAL", "콩팥 기능 검사의 결과를 의료진과 함께 확인하세요."),
    "EDU_SHARED_LAB_01": ("KN_SYN_LAB", "신장기능과 전해질 검사 결과가 무엇을 뜻하는지 의료진에게 물어보세요."),
}


class EducationPriorityTests(unittest.TestCase):
    def setUp(self):
        self.planner = EducationEvidencePlanner()
        self.planning, self.facts, self.data = self.planner.plan_fixture(extended=True)
        self.standard = json.loads((CASE_DIR / "DEMO-001_prediction_response.json").read_text(encoding="utf-8-sig"))
        self.standard["threshold"] = S5_RISK_THRESHOLD
        self.intensive = dict(self.standard, management_group="\uc9d1\uc911\uad00\ub9ac\uad70", readmission_probability=S5_RISK_THRESHOLD)

    def build_synthetic_review(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "synthetic_catalog.json"
        modules = [fixtures.module(mid) for mid in TOPICS]
        modules.append(fixtures.module("EDU_08a", ["confirmed_followup_appointments", "confirmed_followup_tests"]))
        items = [dict(fixtures.knowledge("KN_001", mid), id=kid,
                      candidate_patient_education_text=text, deduplication={"canonical_render_key": kid})
                 for mid, (kid, text) in TOPICS.items()]
        document = dict(fixtures.APPROVED, version="v4", global_generation_constraints=[],
                        modules=modules, knowledge_items=items, source_registry=[
                            dict(fixtures.APPROVED, id="SYN", document="Synthetic test evidence")
                        ])
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        selected = []
        for row in self.planning["education_plan"]["selected"]:
            mid = row["module_id"]
            if mid in TOPICS:
                selected.append(dict(row, direct_candidate_ids=[TOPICS[mid][0]], rag_candidate_ids=[]))
            elif mid == "EDU_08a":
                selected.append(row)
        plan = dict(self.planning["education_plan"], selected=selected, status="synthetic_approved",
                    runtime_use_enabled=True, direct_lookup_enabled=True)
        context = EducationContextBuilder(path).build(
            plan, self.facts, self.data, required_evidence={mid: [kid] for mid, (kid, _) in TOPICS.items()})
        llm = Mock(spec=["generate"])
        llm.generate.return_value = json.dumps({"sections": [
            {"module_id": mid, "text": text, "evidence_ids": [kid]} for mid, (kid, text) in TOPICS.items()
        ]}, ensure_ascii=False)
        generator = EducationGuideGenerator(path, llm=llm)
        return context, generator, llm

    def test_same_demo_selection_and_unapproved_pipeline_stays_blocked(self):
        self.assertEqual(len(self.planner.planner.modules), 27)
        self.assertEqual({parent for module in self.planner.planner.modules for parent in module["parent_education_ids"]},
                         {f"EDU_{i:02d}" for i in range(1, 12)})
        standard = self.planner.plan(self.facts, self.data, shap_top_features=_shap_topics(self.standard),
                                     prediction=self.standard)
        intensive = self.planner.plan(self.facts, self.data, shap_top_features=_shap_topics(self.intensive),
                                      prediction=self.intensive)
        self.assertIs(standard["education_plan"].pop("risk_policy")["additional_followup_required"], False)
        self.assertIs(intensive["education_plan"].pop("risk_policy")["additional_followup_required"], True)
        standard_personalization = standard["education_plan"].pop("personalization")
        intensive_personalization = intensive["education_plan"].pop("personalization")
        self.assertEqual(standard_personalization["shap_candidates"], [])
        self.assertTrue(intensive_personalization["shap_candidates"])
        self.assertEqual(intensive["education_plan"].pop("emphasis_order")[0], "EDU_08c")
        standard["education_plan"].pop("emphasis_order")
        standard["education_plan"].pop("goal_plan")
        intensive["education_plan"].pop("goal_plan")
        standard.pop("goal_evidence")
        intensive.pop("goal_evidence")
        # Goals now choose optional evidence, while mandatory coverage and
        # confirmed module eligibility are preserved across management groups.
        self.assertEqual(standard["education_plan"], intensive["education_plan"])
        self.assertEqual(standard["required_evidence"], intensive["required_evidence"])
        self.assertNotEqual(standard["queries"], intensive["queries"])
        self.assertEqual(len(standard["education_plan"]["selected"]), 21)
        context = self.planner.build_context(self.planning, self.facts, self.data)
        llm = Mock(spec=["generate"])
        review = EducationGuideReview(EducationGuideGenerator(llm=llm))
        for prediction in (self.standard, self.intensive):
            result = review.generate(context, prediction=prediction)
            self.assertFalse(result["patient_release_enabled"])
            self.assertEqual(result["priority_education"], [])
            self.assertIsNone(result["draft"])
        llm.generate.assert_not_called()

    def test_general_lab_sections_are_not_used_as_priority_fallback(self):
        context, generator, llm = self.build_synthetic_review()
        semantic = Mock(spec=["generate"])
        def support(prompt):
            kid = next(kid for kid, _ in TOPICS.values() if kid in prompt)
            return json.dumps({"verdict": "supported", "supported_evidence_ids": [kid]})
        semantic.generate.side_effect = support
        workflow = EducationGuideReview(generator, semantic_llm=semantic)
        standard = workflow.generate(context, prediction=self.standard)
        self.assertEqual((llm.generate.call_count, semantic.generate.call_count), (1, 3))
        intensive = workflow.generate(context, prediction=self.intensive)
        self.assertEqual((llm.generate.call_count, semantic.generate.call_count), (2, 6))
        self.assertEqual(standard["priority_education"], [])
        self.assertEqual(intensive["priority_education"], [])
        self.assertEqual(standard["draft"], intensive["draft"])
        output = json.dumps(intensive, ensure_ascii=False)
        prompt = llm.generate.call_args.args[0]
        for text in ("readmission_probability", "shap_value_pp", "sodium_first", "bun_first",
                     str(self.standard["readmission_probability"]),
                     str(self.standard["top_features"][0]["shap_value_pp"])):
            self.assertNotIn(text, output)
            self.assertNotIn(text, prompt)
        self.assertFalse(intensive["patient_release_enabled"])

    def test_feature_mapping_withholds_unknown_and_missing_indicators_with_reasons(self):
        features = [f"{lab}_{position}" for lab in ("creatinine", "bun", "sodium", "potassium")
                    for position in ("first", "last")]
        ignored = ["egfr", "egfr_last", "creatinine_first_missing", "bun_last_missing",
                   "sodium_first_missing", "potassium_last_missing", "prior_admission_count_missing",
                   "prior_admissions", "wbc_last"]
        prediction = dict(self.intensive, top_features=[
            {"feature": name} for name in ignored + features + ["prior_admission_count"]
        ])
        self.assertEqual(_shap_topics(prediction), ignored + features + ["prior_admission_count"])
        result = self.planner.plan(self.facts, self.data, shap_top_features=_shap_topics(prediction),
                                   prediction=prediction)
        withheld = result["education_plan"]["personalization"]["withheld"]
        self.assertTrue(set(ignored) <= {row["feature"] for row in withheld
                                        if row["reason"] == "no_existing_education_mapping"})

    def test_priority_admission_count_reuses_only_selected_verified_text_once(self):
        mid = "EDU_11a"
        text = "Confirmed admission education."
        expected = {"module_id": mid, "knowledge_id": "KN_030", "text": text, "evidence_ids": ["KN_030"]}
        draft = {"sections": [{"module_id": mid, "text": text, "evidence_ids": ["KN_030"],
                               "components": [{"knowledge_id": "KN_030", "method": "direct", "text": text}]}]}
        eligible = {"module_id": mid, "missing_evidence_ids": [], "evidence_conflicts": []}
        check = {"module_id": mid, "verdict": "supported", "verified_direct": {"KN_030": text}}
        review = {"status": "needs_review", "sections": [check]}
        objectives = [{"rendered_in": mid, "knowledge_id": "KN_030", "outcome": "supported_inclusion"}]
        prediction = dict(self.intensive, top_features=[
            {"feature": "prior_admission_count", "direction": "increase", "shap_value_pp": weight}
            for weight in (2, 1)
        ])
        self.assertEqual(_priority_education(draft, {"sections": [eligible]}, review, prediction, objectives), [expected])
        for inconsistent in (dict(prediction, readmission_probability=0.20),
                             dict(prediction, threshold=0.30004737),
                             dict(prediction, readmission_probability=None)):
            self.assertEqual(_priority_education(draft, {"sections": [eligible]}, review, inconsistent, objectives), [])
        self.assertEqual(_priority_education(draft, {"sections": []}, review, prediction, objectives), [])
        self.assertEqual(_priority_education(draft, {"sections": [eligible]},
                                            dict(review, sections=[]), prediction, objectives), [])
        prediction["top_features"][0]["feature"] = "prior_admission_count_missing"
        prediction["top_features"][1]["feature"] = "prior_admissions"
        self.assertEqual(_priority_education(draft, {"sections": [eligible]}, review, prediction, objectives), [])

    def test_verified_potassium_component_survives_other_required_objective_gap(self):
        fixture = fixtures.EducationGuideGeneratorTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        mid = "EDU_08c"
        def lab_objective(kid, code):
            return {"objective_id": f"{mid}.{kid}", "kind": "fixed_required", "candidates": [
                {"knowledge_id": kid, "lookup_mode": "direct_lookup", "confirmed_test_codes_any_of": [code]},
            ]}
        module = fixtures.module(mid, ["confirmed_followup_tests"])
        module["v4_knowledge_linkage"] = {"evidence_objectives": [
            lab_objective("KN_063", "serum_potassium"), lab_objective("KN_059", "serum_creatinine"),
        ]}
        fixture.catalog["modules"] = [module]
        fixture.catalog["knowledge_items"] = [
            dict(fixtures.knowledge("KN_001", mid), id=kid, deduplication={"canonical_render_key": kid},
                 candidate_patient_education_text=text)
            for kid, text in (("KN_063", "Potassium education."), ("KN_059", "Creatinine education."))
        ]
        fixture.catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence", "data_keys": ["confirmed_followup_tests"],
        }}
        fixture.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True, "direct_lookup_enabled": True,
                "selected": [fixtures.selected(mid, slots=["confirmed_followup_tests"])]}
        context = EducationContextBuilder(fixture.path).build(
            plan, {"confirmed_heart_failure": True},
            {"confirmed_followup_tests": [{"code": code} for code in
                                          ("serum_potassium", "serum_creatinine", "uncoded_confirmed_test")]},
        )
        generator = EducationGuideGenerator(fixture.path, llm=fixture.llm)
        semantic = Mock()
        prediction = dict(self.intensive, top_features=[
            {"feature": "sodium_last", "direction": "increase", "shap_value_pp": 2},
            {"feature": "potassium_first", "direction": "increase", "shap_value_pp": 1},
        ])
        review = EducationGuideReview(generator, semantic_llm=semantic).generate(context, prediction=prediction)
        fixture.llm.generate.assert_not_called()
        semantic.generate.assert_not_called()
        self.assertEqual(review["rule_validation"]["status"], "checks_passed")
        self.assertEqual(review["status"], "clinician_confirmation_required")
        item, = review["priority_education"]
        self.assertEqual((item["knowledge_id"], item["confirmed_test_code"]), ("KN_063", "serum_potassium"))
        response = build_education_response(
            {"status": review["status"], "subject_id": "SYN", "hadm_id": "ADM",
             "validation": review, "education_categories": {"EDU_08": {"sections": review["draft"]["sections"]}}},
            subject_id="SYN", hadm_id="ADM")
        self.assertEqual(response["priority_education"], [item])
        guide = response["composed_guide"]
        reference, = guide["priority_references"]
        self.assertEqual(reference, {"block_id": "EDU_08.test.0", "confirmed_test_code": "serum_potassium",
                                     "knowledge_id": "KN_063", "module_id": mid})
        self.assertEqual(guide["priority_block_ids"], ["EDU_08.test.0"])
        self.assertFalse(response["patient_release_enabled"])

        revised = deepcopy(review["draft"])
        ledger = []
        prepared, clinical, _ = generator._prepare_generation(context, ledger)
        entries, _ = generator._hybrid_sections(prepared, clinical, context, ledger)
        potassium = next(entry for entry in entries[mid] if entry["record"]["knowledge_id"] == "KN_063")
        body = "\uCE7C\uB968 \uAC80\uC0AC\uC5D0 \uAD00\uD574 \uC124\uBA85\uD569\uB2C8\uB2E4."
        component = generator.build_direct_revision_component(prepared[0], potassium, body, mode="direct")
        section, = revised["sections"]
        section["components"] = [component if row["knowledge_id"] == "KN_063" else row
                                 for row in section["components"]]
        section["text"] = "\n".join(row["text"] for row in section["components"])
        origins = {(mid, "KN_063"): "manual_revision"}
        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["KN_063"],
            "objective_mentions": {row["objective_id"]: body for row in ledger if row.get("knowledge_id") == "KN_063"},
        })
        workflow = EducationGuideReview(generator, semantic_llm=semantic)
        validated = workflow.review(revised, context, prediction=prediction, direct_revision_origins=origins)
        self.assertEqual(validated["priority_education"], [dict(item, text=body)])
        semantic.generate.return_value = json.dumps({"verdict": "not_supported", "supported_evidence_ids": []})
        rejected = workflow.review(revised, context, prediction=prediction, direct_revision_origins=origins)
        self.assertIsNone(rejected["draft"])
        self.assertEqual(rejected["priority_education"], [])

    def test_unverified_or_nonpositive_features_receive_no_priority(self):
        context, generator, _ = self.build_synthetic_review()
        draft = generator.generate(context)
        self.assertEqual(EducationGuideReview(generator).review(draft, context, prediction=self.intensive)
                         ["priority_education"], [])
        semantic = Mock(spec=["generate"])
        semantic.generate.return_value = json.dumps({"verdict": "not_supported", "supported_evidence_ids": []})
        workflow = EducationGuideReview(generator, semantic_llm=semantic)
        self.assertEqual(workflow.review(draft, context, prediction=self.intensive)["priority_education"], [])
        negative = deepcopy(self.intensive)
        negative["top_features"] = [
            {"feature": "sodium_first", "direction": "decrease", "shap_value_pp": -1},
            {"feature": "bun_first", "direction": "increase", "shap_value_pp": 0},
            {"feature": "creatinine_last", "direction": "increase", "shap_value_pp": float("inf")},
            {"feature": "potassium_last", "direction": "increase", "shap_value_pp": True},
        ]
        def support(prompt):
            kid = next(kid for kid, _ in TOPICS.values() if kid in prompt)
            return json.dumps({"verdict": "supported", "supported_evidence_ids": [kid]})
        semantic.generate.side_effect = support
        result = workflow.review(draft, context, prediction=negative)
        self.assertEqual(result["semantic_validation"]["status"], "assisted_support")
        self.assertEqual(result["priority_education"], [])


if __name__ == "__main__":
    unittest.main()
