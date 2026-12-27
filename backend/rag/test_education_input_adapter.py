"""Test the C input contract without a model or live retrieval."""

from copy import deepcopy
import json
import unittest
from unittest.mock import Mock

from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
    CASE_DIR, run_inputs,
)
from education_guide_review import EducationGuideReview
from education_input_adapter import adapt_education_input
from education_planner import S5_RISK_THRESHOLD, _conditions, _objective_plan
from patient_education_retriever import _applicable
import test_education_guide_generator as fixtures


_NOW = "2026-12-11T16:00:00+09:00"
_CONFIRMED = "2026-12-11T15:00:00+09:00"
_DISPLAY = "\uce74\ub974\ubca0\ub518\ub864"


def _example():
    encounter = {"subject_id": "SYN-900", "hadm_id": "VISIT-900"}
    return {
        **encounter, "is_synthetic": True,
        "clinical_context": {"hf_type": "HFmrEF", "has_ckd_confirmed": None,
                             "comorbidities": {"has_ckd_prior": 1}, "prior_admissions": {"count": 0}},
        "model_result": {**encounter, "readmission_probability": 0.2, "threshold": S5_RISK_THRESHOLD},
        "discharge_plan": {
            "education_as_of": _NOW,
            "confirmations": {"medications_confirmed_at": _CONFIRMED,
                              "appointments_confirmed_at": _CONFIRMED, "followup_tests_confirmed_at": _CONFIRMED},
            "medications": [{"name": "carvedilol", "display_name": _DISPLAY, "drug_class": "beta_blocker",
                             "confirmed_at": _CONFIRMED}],
            "appointments": [], "followup_tests": None,
            "fluid": {"daily_limit_ml": None, "instructions": "Confirmed instruction.", "confirmed_at": _CONFIRMED},
        },
    }


class EducationInputAdapterTests(unittest.TestCase):
    def test_ckd_history_survives_context_for_required_direct_objective(self):
        fixture = fixtures.EducationGuideGeneratorTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        builder = fixtures.EducationContextBuilder(fixture.path)
        module = {"id": "EDU_08b", "applicability": {"all_of": ["confirmed_heart_failure"]},
                  "v4_knowledge_linkage": {"evidence_objectives": [{
                      "objective_id": "EDU_08b.KN_004", "kind": "fixed_required",
                      "candidates": [{"knowledge_id": "KN_004"}]}]}}
        knowledge = {"KN_004": {"id": "KN_004", "intended_use_after_approval": "direct_lookup",
                                "applicability": {"any_of": ["confirmed_ckd", "ckd_history_counseling"]}}}
        for confirmed, prior, expected in ((None, 1, True), (False, 1, False), (None, 0, False),
                                           (None, "1", False), (True, 0, True)):
            with self.subTest(confirmed=confirmed, prior=prior):
                payload = _example()
                payload["clinical_context"].update(has_ckd_confirmed=confirmed, comorbidities={"has_ckd_prior": prior})
                _, _, discharge = adapt_education_input(payload)
                facts = discharge["confirmed_facts"]
                context = builder.build({"selected": []}, dict(facts, ckd_other_flag=True), {})
                forwarded = context["confirmed_patient_data"]["facts"]
                self.assertNotIn("ckd_other_flag", forwarded)
                self.assertIs(forwarded.get("confirmed_ckd"), confirmed)
                self.assertIs(forwarded["ckd_history_counseling"], facts["ckd_history_counseling"])
                objective, = _objective_plan(module, knowledge, forwarded, {})
                self.assertIs(objective["candidates"][0]["applicable"], expected)

    def test_ckd_history_only_allows_explicitly_scoped_counseling(self):
        mid = "EDU_09b"
        history_scope = {"any_of": ["confirmed_ckd", "ckd_history_counseling"]}
        module = {"id": mid, "applicability": history_scope, "v4_knowledge_linkage": {
            "evidence_objectives": [{"objective_id": "counseling", "candidates": [
                {"knowledge_id": kid} for kid in ("GENERAL", "CONFIRMED", "UNSCOPED")]}]}}
        knowledge = {kid: {"id": kid, "applicability": scope, "intended_use_after_approval": "direct_lookup",
                           "module_ids": [mid], "module_applicability": {mid: history_scope}}
                     for kid, scope in (("GENERAL", history_scope), ("CONFIRMED", {"all_of": ["confirmed_ckd"]}),
                                        ("UNSCOPED", {}))}
        for confirmed, prior, expected in (
            (None, 1, {"GENERAL"}), (False, 1, set()), (None, 0, set()),
            (None, "1", set()), (None, None, set()), (True, 0, set(knowledge)),
        ):
            with self.subTest(confirmed=confirmed, prior=prior):
                payload = _example()
                payload["clinical_context"].update(has_ckd_confirmed=confirmed, comorbidities={"has_ckd_prior": prior},
                    labs={"items": [
                        {"lab_code": "serum_creatinine", "first_value": 2.8, "last_value": 2.5},
                        {"lab_code": "bun", "first_value": 65, "last_value": 58}]})
                payload["model_result"]["top_features"] = [{"feature": name, "direction": "increase", "shap_value_pp": 1}
                                                           for name in ("creatinine_last", "bun_last")]
                _, _, discharge = adapt_education_input(payload)
                facts = _conditions(discharge["confirmed_facts"], discharge["confirmed_data"], set())
                self.assertIs(facts["confirmed_ckd"], confirmed)
                self.assertIsNot(facts.get("confirmed_renal_followup_plan"), True)
                objective, = _objective_plan(module, knowledge, facts, discharge["confirmed_data"])
                self.assertEqual({row["knowledge_id"] for row in objective["candidates"] if row["applicable"]}, expected)
                self.assertEqual({kid for kid, item in knowledge.items() if _applicable(item, mid, facts)}, expected)
                if confirmed is None and prior == 1:
                    current_ckd_only = dict(module, applicability={"all_of": ["confirmed_ckd"]})
                    objective, = _objective_plan(current_ckd_only, knowledge, facts, {})
                    self.assertFalse(any(row["applicable"] for row in objective["candidates"]))
                    followup = _conditions(facts, {"confirmed_followup_tests": [{"code": "bun"}]},
                                           {"confirmed_followup_tests"})
                    self.assertIs(followup["confirmed_renal_followup_plan"], True)

    def test_confirmed_fields_preserve_null_empty_and_diagnostic_distinctions(self):
        payload = _example()
        snapshot = deepcopy(payload)
        patient, prediction, discharge = adapt_education_input(payload)
        data, facts = discharge["confirmed_data"], discharge["confirmed_facts"]
        self.assertEqual(patient["comorbidities"], {"has_ckd_prior": 1})
        self.assertIsNone(facts["confirmed_ckd"])
        self.assertIs(facts["confirmed_prior_admission_history"], False)
        self.assertEqual(data["confirmed_hf_type"], "HFmrEF")
        self.assertIsNone(data["confirmed_followup_tests"])
        self.assertEqual(data["confirmed_followup_appointments"], [])
        self.assertIsNone(data["confirmed_fluid_instructions"]["daily_limit_ml"])
        med, = data["confirmed_discharge_medications"]
        self.assertEqual((med["name"], med["display_name"]), ("carvedilol", _DISPLAY))
        self.assertNotIn("formulation", med)
        report = run_inputs(patient, prediction, discharge, prepare_only=True)
        self.assertEqual(report["confirmed_clinical_plan"]["followup_appointments"], [])
        self.assertEqual(snapshot, payload)

    def test_unconfirmed_fields_do_not_become_confirmed_empty_lists(self):
        payload = _example()
        plan = payload["discharge_plan"]
        plan["medications"][0]["confirmed_at"] = None
        plan["confirmations"]["appointments_confirmed_at"] = None
        plan["activity"] = {"instructions": "Not confirmed.", "confirmed_at": None}
        _, _, discharge = adapt_education_input(payload)
        for key in ("confirmed_discharge_medications", "confirmed_followup_appointments",
                    "confirmed_activity_instructions"):
            self.assertIsNone(discharge["confirmed_data"][key])

    def test_rejects_invalid_confirmation_times_and_cross_encounter_prediction(self):
        for timestamp in ("2026-12-11T15:00:00", "invalid", "2026-12-11T15:01:00+09:00"):
            with self.subTest(timestamp=timestamp):
                payload = _example()
                payload["discharge_plan"]["medications"][0]["confirmed_at"] = timestamp
                with self.assertRaisesRegex(ValueError, r"medications\.confirmed_at"):
                    adapt_education_input(payload)
        payload = _example()
        payload["discharge_plan"]["confirmations"]["appointments_confirmed_at"] = "2026-12-11T17:00:00+09:00"
        with self.assertRaisesRegex(ValueError, "appointments_confirmed_at"):
            adapt_education_input(payload)
        for key in ("subject_id", "hadm_id"):
            payload = _example()
            payload["model_result"][key] = "OTHER"
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                adapt_education_input(payload)

    def test_real_payload_shape_does_not_authorize_internal_execution(self):
        payload = _example()
        payload["is_synthetic"] = False
        args = adapt_education_input(payload)
        with self.assertRaisesRegex(ValueError, "synthetic discharge"):
            run_inputs(*args, prepare_only=True)

    def test_korean_label_is_code_rendered_and_english_identity_stays_bound(self):
        fixture = fixtures.EducationGuideGeneratorTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        generator = fixture.hybrid_medication_context()
        context = fixture.context
        medication, = context["confirmed_discharge_instructions"]["confirmed_discharge_medications"]
        medication["display_name"] = _DISPLAY

        def generate_candidate(prompt):
            self.assertNotIn(_DISPLAY, prompt)
            self.assertNotIn("carvedilol", prompt.casefold())
            row, = json.loads(prompt.splitlines()[-1])["sections"]
            return json.dumps({"sections": [{"module_id": row["module_id"], "evidence_ids": ["SUPPLEMENT"],
                                              "text": row["evidence"][0]["text"]}]})

        fixture.llm.generate.side_effect = generate_candidate
        draft = generator.generate(context)
        direct, supplement = draft["sections"][0]["components"]
        for part in (direct, supplement):
            self.assertTrue(part["text"].startswith(_DISPLAY + " "))
            self.assertEqual(part["confirmed_medications"], ["carvedilol"])
        semantic = Mock()
        semantic.generate.return_value = json.dumps({"verdict": "supported",
                                                     "supported_evidence_ids": ["SUPPLEMENT"]})
        review = EducationGuideReview(generator, semantic_llm=semantic).review(draft, context)
        self.assertEqual(review["draft"]["sections"], draft["sections"])
        self.assertIn(_DISPLAY, semantic.generate.call_args.args[0])
        self.assertIn("carvedilol", semantic.generate.call_args.args[0])
        fixture.llm.generate.side_effect = None
        fixture.llm.generate.return_value = json.dumps({"sections": [
            {"module_id": "EDU_02c.SUPPLEMENT", "evidence_ids": ["SUPPLEMENT"], "text": _DISPLAY + "."}]})
        unsafe = generator.generate(context)
        self.assertEqual(unsafe["composition"]["failed_evidence"][0]["reason"], "unbound_medication_mention")

    def test_ten_received_cases_convert_and_plan_through_one_runner(self):
        path = next(CASE_DIR.glob("*10*S5_Mock.json"), None)
        if path is None:
            self.skipTest("C's optional S5 mock artifact is unavailable")
        patients = json.loads(path.read_text(encoding="utf-8-sig"))
        shared = {"01a", "01b", "02a", "03a", "03b", "04a", "05a", "06a", "08a", "08b"}
        meds = {"01c", "02b", "02c"}
        lab = {"08c"}
        ckd_lab = lab | {"09a", "SHARED_LAB_01", "11a"}
        expected = [meds | lab, lab, meds | ckd_lab, meds | lab | {"11a"},
                    meds | {"11a"}, meds, meds | ckd_lab, meds | lab | {"11a"},
                    meds | lab | {"11a"}, meds | ckd_lab]
        self.assertEqual(len(patients), len(expected))
        factory = Mock()
        for row, selected in zip(patients, expected):
            with self.subTest(subject_id=row["subject_id"]):
                args = adapt_education_input(row)
                report = run_inputs(*args, prepare_only=True, llm_factory=factory)
                self.assertEqual(report["subject_id"], row["subject_id"])
                self.assertEqual(report["hadm_id"], row["hadm_id"])
                self.assertFalse(report["patient_release_enabled"])
                self.assertFalse(report["retrieval_trace"])
                plan = report["plan"]["education_plan"]
                self.assertEqual({item["module_id"].removeprefix("EDU_") for item in plan["selected"]},
                                 shared | selected)
                self.assertEqual(len(plan["selected"]) + len(plan["excluded"]), 27)
                self.assertTrue(all(item["reason"] for item in plan["excluded"]))
                self.assertEqual(plan["risk_policy"]["reason"], "threshold_mismatch")
                self.assertEqual(args[1], row["model_result"])
                data = args[2]["confirmed_data"]
                self.assertEqual(report["confirmed_clinical_plan"]["followup_tests"],
                                 data["confirmed_followup_tests"])
                other = report["confirmed_clinical_plan"]["other_confirmed_instructions"]
                self.assertEqual(other["confirmed_weight_contact_criteria"], data["confirmed_weight_contact_criteria"])
                self.assertEqual(other["confirmed_discharge_reference_weight"], data["confirmed_discharge_reference_weight"])
                for raw, mapped in zip(row["discharge_plan"]["followup_tests"] or (),
                                       data["confirmed_followup_tests"] or ()):
                    if raw["test_code"] is None:
                        self.assertEqual(mapped["test_name"], raw["test_name"])
                        module = next(item for item in report["plan"]["modules"] if item["module_id"] == "EDU_08c")
                        self.assertIn("uncoded_confirmed_test", module["uncovered_test_codes"])
        factory.assert_not_called()
