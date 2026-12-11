"""Validate the confirmed DEMO-001 input and clinical evidence routing."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from build_patient_education_chunks import write_chunks
from education_evidence_planner import CASE_DIR, EducationEvidencePlanner, _shap_topics, load_fixture_inputs
from education_planner import S5_RISK_THRESHOLD
from prediction_contract import C2_MODEL_VERSION, C2_RISK_THRESHOLD


class EducationEvidencePlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = EducationEvidencePlanner()

    def setUp(self):
        self.result, self.facts, self.data = self.planner.plan_fixture()

    def test_demo_modules_evidence_and_queries(self):
        routes = {row["module_id"]: row for row in self.result["modules"]}
        self.assertEqual(len(routes), 18)
        self.assertEqual(len(self.result["education_plan"]["excluded"]), 9)
        self.assertEqual(routes["EDU_02c"]["required_evidence_ids"], ["KN_008", "KN_009", "KN_010", "KN_012"])
        self.assertEqual(routes["EDU_02b"]["route"], "confirmed_data_only")
        self.assertEqual(routes["EDU_08a"]["route"], "confirmed_data_only")
        self.assertEqual(routes["EDU_01c"]["required_evidence_ids"], ["KN_056"])
        self.assertEqual(routes["EDU_01c"]["route"], "direct_sufficient_if_approved")
        # The grouped lab explanation supplements the four fixed test purposes.
        self.assertEqual(routes["EDU_08c"]["required_evidence_ids"],
                         ["KN_059", "KN_060", "KN_062", "KN_063"])
        self.assertEqual(routes["EDU_08c"]["route"], "objective_based")
        self.assertEqual(routes["EDU_04a"]["route"], "objective_based")
        self.assertEqual(routes["EDU_04a"]["required_evidence_ids"], ["KN_083", "KN_018"])
        self.assertEqual(routes["EDU_09a"]["required_evidence_ids"], ["KN_024"])
        self.assertEqual(routes["EDU_09a"]["shared_module_ids"], ["EDU_SHARED_LAB_01"])
        self.assertEqual(list(self.result["queries"]), ["EDU_02c", "EDU_03a", "EDU_04a", "EDU_05a", "EDU_09b"])
        # Patient lab goals select the individual explanations; required test
        # purposes remain, while the unfocused optional panel query is omitted.
        self.assertNotIn("EDU_08c", self.result["queries"])


    def test_prior_admission_direct_objective_keeps_trigger_evidence_optional(self):
        facts = {"confirmed_heart_failure": True, "confirmed_prior_admission_history": True}
        result = self.planner.plan(facts, {})
        self.assertEqual(result["required_evidence"]["EDU_11a"], ["KN_030"])
        self.assertNotIn("EDU_11a", result["queries"])
        with_trigger = self.planner.plan(dict(facts, patient_reported_trigger_available=True), {})
        self.assertEqual(with_trigger["required_evidence"]["EDU_11a"], ["KN_030"])
        self.assertEqual([row["objective_id"] for row in with_trigger["queries"]["EDU_11a"]], ["EDU_11a.KN_031"])
        context = self.planner.build_context(result, facts, {})
        admission = next(row for row in context["sections"] if row["module_id"] == "EDU_11a")
        self.assertEqual(admission["evidence_keys"], [])
        self.assertEqual(admission["objective_coverage"][0]["status"], "withheld")
        self.assertFalse(context["patient_release_enabled"])

    def test_pending_risk_keeps_clinical_candidates_without_shap(self):
        patient, prediction, discharge = load_fixture_inputs()
        prediction["top_features"] = []
        baseline, _, _ = self.planner.plan_inputs(patient, prediction, discharge)
        self.assertEqual(self.result, baseline)
        personalization = self.result["education_plan"]["personalization"]
        self.assertTrue(personalization["clinical_candidates"])
        self.assertEqual(personalization["shap_candidates"], [])
        self.assertEqual(self.result["education_plan"]["risk_policy"]["reason"], "threshold_mismatch")
        self.assertEqual(_shap_topics({"shap_status": "unavailable", "top_features": [{"feature": "bun_first"}]}), [])

    def test_patient_reaches_planner_and_groups_control_shap_candidates(self):
        patient, prediction, discharge = load_fixture_inputs()
        prediction["threshold"] = S5_RISK_THRESHOLD
        prediction.pop("management_group")
        prediction["top_features"] = [
            {"feature": "echo_lvef", "value": None},
            {"feature": "sodium_first", "value": 0},
            {"feature": "wbc_last"},
        ]
        self.assertEqual(_shap_topics(prediction), ["sodium_first", "wbc_last"])
        for probability in (0.2, 0.8):
            with self.subTest(probability=probability):
                prediction["readmission_probability"] = probability
                before = deepcopy((patient, prediction, discharge))
                with patch.object(self.planner.planner, "plan", wraps=self.planner.planner.plan) as planning:
                    result, facts, data = self.planner.plan_inputs(patient, prediction, discharge)
                self.assertIs(planning.call_args.kwargs["patient"], patient)
                personalization = result["education_plan"]["personalization"]
                clinical_only, _, _ = self.planner.plan_inputs(
                    patient, dict(prediction, top_features=[]), discharge)
                self.assertTrue(personalization["clinical_candidates"])
                self.assertEqual(personalization["clinical_candidates"],
                                 clinical_only["education_plan"]["personalization"]["clinical_candidates"])
                self.assertEqual(bool(personalization["shap_candidates"]), probability == 0.8)
                self.assertFalse(any(
                    row["feature"] == "echo_lvef" and row["source"] == "shap"
                    for key in ("shap_candidates", "withheld") for row in personalization[key]
                ))
                if probability == 0.8:
                    self.assertIn({"source": "shap", "feature": "wbc_last", "reason": "no_existing_education_mapping"},
                                  personalization["withheld"])
                    self.assertEqual(result["education_plan"]["emphasis_order"][0], "EDU_08c")
                context = self.planner.build_context(result, facts, data)
                self.assertFalse(context["patient_release_enabled"] or result["patient_release_enabled"])
                self.assertEqual(context["evidence"], {})
                self.assertEqual((patient, prediction, discharge), before)

    def test_unavailable_shap_uses_clinical_candidates_even_for_intensive_group(self):
        patient, prediction, discharge = load_fixture_inputs()
        prediction.update(threshold=S5_RISK_THRESHOLD, readmission_probability=0.8, shap_status="unavailable")
        prediction.pop("management_group")
        result, _, _ = self.planner.plan_inputs(patient, prediction, discharge)
        self.assertTrue(result["education_plan"]["personalization"]["clinical_candidates"])
        self.assertEqual(result["education_plan"]["personalization"]["shap_candidates"], [])

    def test_c2_boundary_preserves_patient_shap_input_and_evidence_holds(self):
        patient, prediction, discharge = load_fixture_inputs()
        prediction.update(model_version=C2_MODEL_VERSION, threshold=C2_RISK_THRESHOLD,
                          shap_status="computed", top_features=[
                              {"feature": "sodium_first", "shap_value": 0.01},
                              {"feature": "bun_last_missing", "shap_value": -0.02}])
        prediction.pop("management_group", None)
        for probability, intensive in (((S5_RISK_THRESHOLD + C2_RISK_THRESHOLD) / 2, False),
                                       (C2_RISK_THRESHOLD, True)):
            with self.subTest(probability=probability):
                prediction["readmission_probability"] = probability
                before = deepcopy((patient, prediction, discharge))
                with patch.object(self.planner.planner, "plan", wraps=self.planner.planner.plan) as planning:
                    result, facts, data = self.planner.plan_inputs(patient, prediction, discharge)
                self.assertIs(planning.call_args.kwargs["patient"], patient)
                self.assertEqual(planning.call_args.kwargs["shap_top_features"],
                                 ["sodium_first", "bun_last_missing"])
                plan = result["education_plan"]
                self.assertEqual(plan["risk_policy"]["threshold"], C2_RISK_THRESHOLD)
                self.assertIs(plan["risk_policy"]["intensive"]["active"], intensive)
                self.assertEqual(bool(plan["personalization"]["shap_candidates"]), intensive)
                self.assertEqual(result["goal_evidence"],
                                 {row["goal_id"]: row["evidence_links"] for row in plan["goal_plan"]["goals"]})
                for links in result["goal_evidence"].values():
                    for link in links:
                        self.assertEqual(link["status"], "withheld")
                        self.assertFalse(link["runtime_use_enabled"] or link["patient_release_enabled"])
                context = self.planner.build_context(result, facts, data)
                self.assertEqual(context["evidence"], {})
                self.assertFalse(context["patient_release_enabled"] or result["patient_release_enabled"])
                self.assertEqual((patient, prediction, discharge), before)

        prediction["threshold"] = S5_RISK_THRESHOLD
        result, _, _ = self.planner.plan_inputs(patient, prediction, discharge)
        self.assertEqual(result["education_plan"]["risk_policy"]["reason"], "threshold_mismatch")
        self.assertEqual(result["education_plan"]["personalization"]["shap_candidates"], [])

    def test_extended_medication_objectives_separate_required_direct_and_optional_rag(self):
        result, facts, data = self.planner.plan_fixture(extended=True)
        mid = "EDU_02c"
        required = ["KN_008", "KN_009", "KN_010", "KN_012"]
        self.assertEqual(result["required_evidence"][mid], required)
        queries = result["queries"][mid]
        self.assertEqual([row["objective_id"] for row in queries], [
            f"{mid}.{kid}" for kid in ("KN_047", "KN_048", "KN_049", "KN_051")
        ])
        self.assertTrue(all(not token in row["query"] for row in queries
                            for token in ("KN_", "DEMO-001", "디곡신", "엠파글리플로진")))
        context = self.planner.build_context(result, facts, data)
        section = next(row for row in context["sections"] if row["module_id"] == mid)
        self.assertEqual(section["missing_evidence_ids"], required)
        self.assertEqual(section["rag_status"], "approval_or_runtime_blocked")
        states = {row["objective_id"]: row["status"] for row in section["objective_coverage"]}
        self.assertEqual(states[f"{mid}.KN_007"], "not_applicable")
        self.assertEqual(states[f"{mid}.KN_008"], "withheld")
        self.assertFalse(context["patient_release_enabled"])

    def test_medication_objectives_do_not_require_any_formulation(self):
        baseline, facts, data = self.planner.plan_fixture(extended=True)
        patient, prediction, _ = load_fixture_inputs(extended=True)
        mid = "EDU_02c"
        for remove_count in (1, len(data["confirmed_discharge_medications"])):
            with self.subTest(remove_count=remove_count):
                without_forms = deepcopy(data)
                for med in without_forms["confirmed_discharge_medications"][:remove_count]:
                    med.pop("formulation")
                result = self.planner.plan(facts, without_forms, patient=patient,
                                           prediction=prediction, shap_top_features=_shap_topics(prediction))
                self.assertEqual(result["required_evidence"][mid], baseline["required_evidence"][mid])
                self.assertEqual(result["queries"][mid], baseline["queries"][mid])
                context = self.planner.build_context(result, facts, without_forms)
                self.assertEqual(context["confirmed_discharge_instructions"]["confirmed_discharge_medications"],
                                 without_forms["confirmed_discharge_medications"])
                self.assertFalse(context["patient_release_enabled"])

    def test_medication_education_cannot_be_enabled_by_an_unsupported_confirmation_flag(self):
        _, facts, data = self.planner.plan_fixture(extended=True)
        for confirmed, medications in ((False, data["confirmed_discharge_medications"]),
                                       (True, None), (True, []),
                                       (True, [{"name": "unmatched medication"}])):
            with self.subTest(confirmed=confirmed, medications=medications):
                plan = self.planner.plan(
                    dict(facts, confirmed_discharge_medications=confirmed, confirmed_prescription_education_context=True),
                    dict(data, confirmed_discharge_medications=medications))
                self.assertNotIn("EDU_02c", {row["module_id"] for row in plan["modules"]})

    def test_digoxin_objectives_require_confirmed_medication_and_lab(self):
        def check(catalog_plan, expected):
            for mid in ("EDU_02c", "EDU_08c"):
                module = next(row for row in catalog_plan["modules"] if row["module_id"] == mid)
                objective = next(row for row in module["evidence_objectives"]
                                 if row["objective_id"] == f"{mid}.KN_013")
                link, = objective["candidates"]
                self.assertEqual(link["applicable"], expected)
                self.assertEqual(link["confirmed_test_codes"], ["digoxin_level"] if expected else [])

        _, facts, data = self.planner.plan_fixture(extended=True)
        digoxin = {"name": "digoxin"}
        tests = data["confirmed_followup_tests"] + [{"code": "digoxin_level"}]
        meds = data["confirmed_discharge_medications"] + [digoxin]
        check(self.planner.plan(facts, dict(data, confirmed_discharge_medications=meds)), False)
        # The affirmative fact alone cannot replace the documented medication.
        result = self.planner.plan(dict(facts, confirmed_discharge_medication_is_digoxin=True),
                                   dict(data, confirmed_followup_tests=tests))
        section = next(row for row in result["modules"] if row["module_id"] == "EDU_08c")
        self.assertIn("digoxin_level", section["uncovered_test_codes"])
        for mid in ("EDU_02c", "EDU_08c"):
            selected = next(row for row in result["modules"] if row["module_id"] == mid)
            link = next(row["candidates"][0] for row in selected["evidence_objectives"]
                        if row["objective_id"] == f"{mid}.KN_013")
            self.assertFalse(link["applicable"])
        check(self.planner.plan(facts, dict(data, confirmed_followup_tests=tests,
                                            confirmed_discharge_medications=meds)), True)

    def test_extended_diet_instructions_survive_and_emergency_remains_withheld(self):
        result, facts, data = self.planner.plan_fixture(extended=True)
        context = self.planner.build_context(result, facts, data)
        instructions = context["confirmed_discharge_instructions"]
        self.assertEqual(instructions["confirmed_diet_instructions"], data["confirmed_diet_instructions"])
        self.assertEqual(instructions["confirmed_activity_instructions"], data["confirmed_activity_instructions"])
        self.assertEqual(instructions["confirmed_contact_information"], data["confirmed_contact_information"])
        self.assertIsNone(instructions["confirmed_fluid_instructions"])
        self.assertFalse(context["evidence"])
        sections = {row["module_id"]: row for row in context["sections"]}
        self.assertFalse(sections["EDU_05b"]["missing_evidence_ids"])
        state, = sections["EDU_04c"]["objective_coverage"]
        self.assertEqual((state["status"], state["reason"]),
                         ("withheld", "emergency_wording_requires_clinician_review"))

    def test_null_and_false_remain_distinct(self):
        self.assertIsNone(self.facts["confirmed_prior_admission_history"])
        self.assertIsNone(self.data["confirmed_fluid_instructions"])
        known_false = self.planner.plan(dict(self.facts, confirmed_prior_admission_history=False), self.data)
        def reason(result):
            return next(row["reason"] for row in result["education_plan"]["excluded"] if row["module_id"] == "EDU_11a")
        self.assertEqual(reason(self.result), "confirmation_required")
        self.assertEqual(reason(known_false), "applicability_not_met")

    def test_individual_lab_purpose_is_direct_and_unknown_test_is_reported(self):
        data = deepcopy(self.data)
        data["confirmed_followup_tests"] = [{"code": "bun"}]
        result = self.planner.plan(self.facts, data)
        self.assertEqual(result["required_evidence"]["EDU_08c"], ["KN_060"])
        self.assertNotIn("EDU_08c", result["queries"])
        data["confirmed_followup_tests"].append({"code": "ecg"})
        result = self.planner.plan(self.facts, data)
        row = next(row for row in result["modules"] if row["module_id"] == "EDU_08c")
        self.assertEqual(row["route"], "review_required")
        self.assertEqual(row["uncovered_test_codes"], ["ecg"])

    def test_confirmed_egfr_enables_only_the_matching_optional_direct_explanation(self):
        data = deepcopy(self.data)
        data["confirmed_followup_tests"].append({"code": "egfr"})
        result = self.planner.plan(self.facts, data)
        self.assertEqual(result["required_evidence"]["EDU_09a"], ["KN_024"])
        self.assertNotIn("EDU_09a", result["queries"])
        row = next(row for row in result["modules"] if row["module_id"] == "EDU_09a")
        objective = next(row for row in row["evidence_objectives"]
                         if row["objective_id"] == "EDU_09a.KN_025")
        link, = objective["candidates"]
        self.assertEqual(objective["kind"], "optional")
        self.assertEqual(link["lookup_mode"], "direct_lookup")
        self.assertEqual(link["confirmed_test_codes"], ["egfr"])

    def test_context_preserves_confirmed_slots_and_blocks_unapproved_evidence(self):
        result = self.planner.build_context(self.result, self.facts, self.data)
        self.assertFalse(result["patient_release_enabled"])
        self.assertFalse(self.result["education_plan"]["rag_search_enabled"])
        self.assertEqual(result["evidence"], {})
        self.assertEqual(result["confirmed_patient_data"]["slots"]["confirmed_followup_tests"],
                         self.data["confirmed_followup_tests"])
        self.assertNotIn("confirmed_fluid_instructions", result["confirmed_patient_data"]["slots"])
        row = next(row for row in result["sections"] if row["module_id"] == "EDU_08c")
        self.assertEqual(row["rag_status"], "approval_or_runtime_blocked")
        symptoms = next(row for row in result["sections"] if row["module_id"] == "EDU_04a")
        self.assertEqual(symptoms["missing_evidence_ids"], ["KN_083", "KN_018"])
        self.assertEqual(symptoms["evidence_keys"], [])

    def test_symptom_direct_lookup_reuses_draft_and_preserves_indexed_chunk_content(self):
        knowledge = self.planner.planner.knowledge
        module = next(row for row in self.planner.planner.modules if row["id"] == "EDU_04a")
        direct = knowledge["KN_083"]
        self.assertEqual(direct["candidate_patient_education_text"], module["draft_education_text"])
        self.assertEqual(direct["evidence_refs"][0]["source_id"], "SRC_HFSA_SELF_CARE")
        self.assertEqual(direct["medical_review_status"], "not_reviewed")
        self.assertFalse(direct["patient_release_enabled"])
        self.assertEqual(knowledge["KN_018"]["intended_use_after_approval"], "rag_detail")
        self.assertEqual([row["objective_id"] for row in self.result["queries"]["EDU_04a"]], ["EDU_04a.KN_018"])
        published = self.planner.modules_path.with_name("patient_education_chunks_v3.json")
        existing = json.loads(published.read_text(encoding="utf-8"))
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "chunks.json"
            exported = write_chunks(self.planner.modules_path, output, version="v3")
        # Only the two versioned rows rebuilt from v4 receive the new display label.
        # Legacy rows keep their v3 metadata, and retrieval does not evaluate the label.
        for chunk in existing["chunks"]:
            if chunk["knowledge_id"] in {"KN_069", "KN_070"}:
                labels = chunk["module_applicability"]["EDU_02c"]["required_confirmations"]
                labels[0] = "\ud655\uc815 \ud1f4\uc6d0 \ucc98\ubc29\uc758 \uc57d\uba85"
        # Applicability display labels changed for observed-test education and
        # general CKD counseling. Existing indexed text and all other metadata stay intact.
        # v3 legacy rows retain their labels; rebuilt v4 rows use the current
        # catalog labels. Compare content and non-display metadata on both paths.
        for chunk in existing["chunks"] + exported["chunks"]:
            for mid in ("EDU_08c", "EDU_09b"):
                if mid in chunk.get("module_applicability", {}):
                    chunk["module_applicability"][mid].pop("required_confirmations", None)
        self.assertEqual(exported["chunks"], existing["chunks"])
        self.assertEqual(exported["counts"]["direct_lookup_excluded"], 40)
        self.assertIn({"knowledge_id": "KN_083", "reason": "direct_lookup"}, exported["excluded_items"])

    def test_object_inputs_match_file_planning_without_loading_files(self):
        for extended in (False, True):
            with self.subTest(extended=extended):
                inputs = load_fixture_inputs(extended=extended)
                original = deepcopy(inputs)
                expected = self.planner.plan_fixture(extended=extended)
                with patch("education_evidence_planner._load_object", side_effect=AssertionError("unexpected file load")):
                    self.assertEqual(self.planner.plan_inputs(*inputs), expected)
                self.assertEqual(inputs, original)

    def test_object_inputs_validate_encounter_and_synthetic_status(self):
        documents = load_fixture_inputs(extended=True)
        for position, key, value, error in (
            (0, "subject_id", None, "IDs do not match"),
            (1, "subject_id", "DEMO-002", "IDs do not match"),
            (1, "hadm_id", "other-admission", "IDs do not match"),
            (2, "hadm_id", None, "IDs do not match"),
            (2, "synthetic_test_only", False, "internal synthetic discharge fixture"),
            (2, "patient_release_enabled", True, "internal synthetic discharge fixture"),
        ):
            with self.subTest(position=position, key=key):
                inputs = deepcopy(documents)
                inputs[position][key] = value
                with self.assertRaisesRegex(ValueError, error):
                    self.planner.plan_inputs(*inputs)
        with self.assertRaisesRegex(ValueError, "Expected patient, prediction and discharge objects"):
            self.planner.plan_inputs(documents[0], [], documents[2])

    def test_fixture_rejects_mismatched_encounters(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in CASE_DIR.glob("DEMO-001*.json"):
                content = json.loads(path.read_text(encoding="utf-8-sig"))
                if path.name.endswith("prediction_response.json"):
                    content["hadm_id"] = "DIFFERENT"
                (root / path.name).write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                self.planner.plan_fixture(root)


if __name__ == "__main__":
    unittest.main()
