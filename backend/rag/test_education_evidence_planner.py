"""Validate the confirmed DEMO-001 input and clinical evidence routing."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from build_patient_education_chunks import write_chunks
from education_evidence_planner import CASE_DIR, EducationEvidencePlanner, _shap_topics, load_fixture_inputs


class EducationEvidencePlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = EducationEvidencePlanner()

    def setUp(self):
        self.result, self.facts, self.data = self.planner.plan_fixture()

    def test_demo_modules_evidence_and_queries(self):
        routes = {row["module_id"]: row for row in self.result["modules"]}
        self.assertEqual(len(routes), 17)
        self.assertEqual(len(self.result["education_plan"]["excluded"]), 10)
        self.assertEqual(routes["EDU_02c"]["required_evidence_ids"], ["KN_008", "KN_009", "KN_010", "KN_012"])
        self.assertEqual(routes["EDU_02b"]["route"], "confirmed_data_only")
        self.assertEqual(routes["EDU_08a"]["route"], "confirmed_data_only")
        self.assertEqual(routes["EDU_01c"]["required_evidence_ids"], ["KN_056"])
        self.assertEqual(routes["EDU_01c"]["route"], "direct_sufficient_if_approved")
        # The grouped lab explanation supplements the four fixed test purposes.
        self.assertEqual(routes["EDU_08c"]["required_evidence_ids"],
                         ["KN_059", "KN_060", "KN_062", "KN_063"])
        self.assertEqual(routes["EDU_08c"]["route"], "objective_based")
        self.assertEqual(routes["EDU_04a"]["route"], "direct_sufficient_if_approved")
        self.assertEqual(routes["EDU_04a"]["required_evidence_ids"], ["KN_083"])
        self.assertEqual(routes["EDU_09a"]["required_evidence_ids"], ["KN_024"])
        self.assertEqual(routes["EDU_09a"]["shared_module_ids"], ["EDU_SHARED_LAB_01"])
        self.assertEqual(list(self.result["queries"]), ["EDU_02c", "EDU_08c"])
        query, = self.result["queries"]["EDU_08c"]
        self.assertEqual(query["objective_id"], "EDU_08c.KN_065")
        for term in ("크레아티닌", "BUN", "나트륨", "칼륨"):
            self.assertIn(term, query["query"])
        for token in ("DEMO-001", "ADM-001", "2026-12-04", "SHAP"):
            self.assertNotIn(token, query["query"])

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

    def test_shap_changes_order_only(self):
        baseline = self.planner.plan(self.facts, self.data)
        self.assertEqual(self.result["education_plan"]["emphasis_order"][0], "EDU_08c")
        for key in ("selected", "excluded"):
            self.assertEqual(self.result["education_plan"][key], baseline["education_plan"][key])
        for key in ("queries", "required_evidence", "modules"):
            self.assertEqual(self.result[key], baseline[key])
        self.assertEqual(_shap_topics({"shap_status": "unavailable", "top_features": [{"feature": "bun_first"}]}), [])

    def test_extended_medication_objectives_separate_required_direct_and_optional_rag(self):
        result, facts, data = self.planner.plan_fixture(extended=True)
        mid = "EDU_02c"
        required = ["KN_008", "KN_009", "KN_010", "KN_012"]
        self.assertEqual(result["required_evidence"][mid], required)
        queries = result["queries"][mid]
        self.assertEqual([row["objective_id"] for row in queries], [
            f"{mid}.{kid}" for kid in ("KN_006", "KN_047", "KN_048", "KN_049", "KN_051")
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
        mid = "EDU_02c"
        for remove_count in (1, len(data["confirmed_discharge_medications"])):
            with self.subTest(remove_count=remove_count):
                without_forms = deepcopy(data)
                for med in without_forms["confirmed_discharge_medications"][:remove_count]:
                    med.pop("formulation")
                result = self.planner.plan(facts, without_forms)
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
        self.assertEqual(symptoms["missing_evidence_ids"], ["KN_083"])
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
        self.assertNotIn("EDU_04a", self.result["queries"])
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
