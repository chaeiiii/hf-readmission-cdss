"""Test the clinician-facing projection with synthetic reports only."""

from copy import deepcopy
import json
import unittest

from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
    load_fixture_inputs, run_inputs,
)
from education_planner import S5_RISK_THRESHOLD
from education_response import build_education_response
from education_guide_composition import compose_education_guide, compose_education_guide_with_edit_map


class EducationResponseTests(unittest.TestCase):
    @staticmethod
    def objective_metrics(objectives, rule_status="checks_passed"):
        report = {"status": "clinician_confirmation_required", "subject_id": "SYN", "hadm_id": "ADM",
                  "validation": {"rule_validation": {"status": rule_status},
                                 "objective_validation": objectives}}
        response = build_education_response(report, subject_id="SYN", hadm_id="ADM")
        return response["validation"]["objective_validation"]

    def test_objective_metrics_separate_required_and_optional_and_allow_optional_omission(self):
        rows = [
            {"kind": "fixed_required", "outcome": "supported_inclusion"},
            {"kind": "fixed_required", "outcome": "not_applicable"},
            {"kind": "optional", "outcome": "optional_content_omitted"},
            {"kind": "optional", "outcome": "supported_inclusion"},
            {"kind": "optional", "outcome": "supported_inclusion"},
        ]
        result = self.objective_metrics(rows)
        self.assertEqual(result["status"], "needs_review")  # Legacy aggregation still flags omission.
        self.assertEqual(result["objectives"], rows)
        self.assertEqual(result["required_status"], "checks_passed")
        self.assertEqual(result["optional_status"], "checks_passed")
        self.assertEqual(result["summary"], {
            "required": {"total": 2, "by_outcome": {"supported_inclusion": 1, "not_applicable": 1}},
            "optional": {"total": 3, "by_outcome": {"optional_content_omitted": 1, "supported_inclusion": 2}},
        })

    def test_objective_metrics_isolate_unverified_optional_and_insufficient_required_evidence(self):
        for kind, outcome in (("optional", "inclusion_not_verified"), ("fixed_required", "insufficient_evidence"),
                              ("fixed_required", "optional_content_omitted")):
            with self.subTest(kind=kind, outcome=outcome):
                rows = [{"kind": key, "outcome": outcome if key == kind else "supported_inclusion"}
                        for key in ("fixed_required", "optional")]
                result = self.objective_metrics(rows)
                self.assertEqual(result["required_status"], "needs_review" if kind == "fixed_required" else "checks_passed")
                self.assertEqual(result["optional_status"], "needs_review" if kind == "optional" else "checks_passed")

    def test_objective_metrics_cannot_pass_when_rule_validation_is_blocked(self):
        rows = [{"kind": kind, "outcome": "supported_inclusion"} for kind in ("fixed_required", "optional")]
        result = self.objective_metrics(rows, rule_status="blocked")
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["required_status"], "needs_review")
        self.assertEqual(result["optional_status"], "needs_review")
        self.assertEqual(result["summary"]["required"]["total"], 1)
        self.assertEqual(result["summary"]["optional"]["total"], 1)

    def test_objective_metrics_without_objectives_distinguish_applicability_from_not_run(self):
        for rule_status, expected in (("checks_passed", "not_applicable"), ("not_run", "not_run"),
                                      ("blocked", "not_run")):
            with self.subTest(rule_status=rule_status):
                result = self.objective_metrics([], rule_status=rule_status)
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["required_status"], expected)
                self.assertEqual(result["optional_status"], expected)
                self.assertEqual(result["summary"], {
                    name: {"total": 0, "by_outcome": {}} for name in ("required", "optional")
                })

    def test_objective_metrics_treat_missing_and_unsupported_kinds_conservatively(self):
        rows = [{"outcome": "supported_inclusion"}, {"kind": "unrecognized", "outcome": "not_applicable"}]
        result = self.objective_metrics(rows)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["objectives"], rows)
        self.assertEqual(result["required_status"], "needs_review")
        self.assertEqual(result["optional_status"], "not_applicable")
        self.assertEqual(result["summary"]["required"],
                         {"total": 2, "by_outcome": {"supported_inclusion": 1, "not_applicable": 1}})

    def test_reviewed_only_projection_preserves_partial_draft_and_exposes_validation_gaps(self):
        mid = "EDU_02c"
        plan = {"discharge_medications": [{"name": "carvedilol"}], "followup_tests": [],
                "followup_appointments": None, "other_confirmed_instructions": {}}
        source = {"source_id": "SRC_DEMO", "document": "Synthetic source",
                  "official_url": "https://example.test/education", "locator": {"page": 3},
                  "source_analysis": "INTERNAL_ONLY"}
        section = {
            "module_id": mid, "text": "Reviewed direct text.", "evidence_ids": ["KN_001"],
            "components": [{"knowledge_id": "KN_001", "method": "direct", "text": "Reviewed direct text.",
                            "confirmed_medications": ["carvedilol"], "body": "INTERNAL_ONLY"}],
            "evidence": [
                {"knowledge_id": "KN_001", "sources": [source, deepcopy(source)], "text": "INTERNAL_ONLY"},
                {"knowledge_id": "KN_WITHHELD", "sources": [source], "text": "INTERNAL_ONLY"},
            ],
        }
        composition = {"failed_evidence": [{"module_id": mid, "knowledge_id": "KN_WITHHELD",
                                            "reason": "semantic_evaluation_failed",
                                            "generated_text": "REJECTED_TEXT"}]}
        report = {
            "case_id": "DEMO-001", "subject_id": "DEMO-001", "hadm_id": "ADM-001",
            "status": "clinician_confirmation_required",
            "patient_release_enabled": True, "requires_clinician_review": False,
            "generated_draft": {"sections": [{"module_id": mid, "text": "REJECTED_TEXT"}]},
            "internal_diagnostics": {"generated_text": "REJECTED_TEXT"},
            "confirmed_clinical_plan": {"followup_tests": ["STALE_PLAN"]},
            "withheld_modules": [{"module_id": "EDU_04c", "reason": "required_objectives_need_review",
                                  "missing_evidence_ids": ["KN_020"], "objectives": ["INTERNAL_ONLY"]}],
            "education_categories": {
                "EDU_02": {"sections": [{"module_id": mid, "text": "STALE_CATEGORY_TEXT"},
                                        {"module_id": "EDU_02x", "text": "REJECTED_TEXT"}]},
                "EDU_04": {"withheld_modules": [{"module_id": "EDU_04c"}]},
                "EDU_08": {"confirmed_plan_module_ids": ["EDU_08a"]},
            },
            "validation": {
                "status": "clinician_confirmation_required",
                "draft": {"status": "draft_requires_clinician_review", "patient_release_enabled": False,
                          "sections": [section], "confirmed_clinical_plan": plan, "composition": composition},
                "rule_validation": {"status": "checks_passed", "issues": []},
                "semantic_validation": {"status": "needs_review", "sections": [
                    {"module_id": mid, "verdict": "partially_supported",
                     "rag_assessments": {"KN_WITHHELD": "evaluation_failed"},
                     "objective_mentions": {"invalid": "REJECTED_TEXT"}},
                ]},
                "objective_validation": [
                    {"module_id": mid, "objective_id": "EDU_02c.required", "outcome": "supported_inclusion"},
                    {"module_id": mid, "objective_id": "EDU_02c.optional", "outcome": "inclusion_not_verified",
                     "evidence_status": "satisfied", "content_status": "not_verified",
                     "supporting_excerpt": "INTERNAL_ONLY"},
                ],
                "priority_education": [{"module_id": mid, "text": "STALE_PRIORITY_TEXT"},
                                       {"module_id": "EDU_02x", "text": "REJECTED_TEXT"}],
            },
        }
        original = deepcopy(report)
        response = build_education_response(report, subject_id="DEMO-001", hadm_id="ADM-001")
        self.assertEqual(report, original)
        self.assertEqual((response["subject_id"], response["hadm_id"]), ("DEMO-001", "ADM-001"))
        self.assertEqual(response["status"], "clinician_confirmation_required")
        self.assertTrue(response["requires_clinician_review"])
        self.assertFalse(response["patient_release_enabled"])
        self.assertEqual(response["confirmed_clinical_plan"], plan)
        self.assertEqual(response["composed_guide"]["categories"][1]["blocks"][0]["evidence_ids"], ["KN_001"])
        shown, = response["education_categories"]["EDU_02"]["sections"]
        self.assertEqual(shown["text"], "Reviewed direct text.")
        self.assertEqual(shown["components"][0]["confirmed_medications"], ["carvedilol"])
        self.assertEqual(response["education_categories"]["EDU_08"]["confirmed_plan_module_ids"], ["EDU_08a"])
        self.assertEqual(response["priority_education"], [
            {"module_id": mid, "text": "Reviewed direct text.", "evidence_ids": ["KN_001"]},
        ])
        self.assertEqual(response["evidence_sources"], [
            {"knowledge_id": "KN_001", "source_id": "SRC_DEMO", "document": "Synthetic source",
             "official_url": "https://example.test/education", "locator": {"page": 3}},
        ])
        by_module = {row["module_id"]: row for row in response["withheld_modules"]}
        self.assertEqual(by_module["EDU_04c"]["missing_evidence_ids"], ["KN_020"])
        self.assertEqual(by_module[mid]["withheld_evidence"], [
            {"knowledge_id": "KN_WITHHELD", "reason": "semantic_evaluation_failed"},
        ])
        self.assertEqual(response["validation"]["semantic_validation"]["status"], "needs_review")
        self.assertEqual(response["validation"]["objective_validation"]["status"], "needs_review")
        self.assertEqual(response["validation"]["objective_validation"]["objectives"][1]["content_status"],
                         "not_verified")
        serialized = json.dumps(response)
        for marker in ("REJECTED_TEXT", "INTERNAL_ONLY", "STALE_", "generated_draft", "internal_diagnostics"):
            self.assertNotIn(marker, serialized)

    def test_composed_guide_groups_verified_medication_text_and_preserves_references(self):
        def component(kid, text, *, method="direct", name="carvedilol"):
            return {"knowledge_id": kid, "method": method, "text": text, "confirmed_medications": [name]}
        medications = [
            {"name": "carvedilol", "display_name": "Korean label", "dose_value": 3.125,
             "dose_unit": "mg", "frequency_text": "twice daily"},
            {"name": "furosemide", "dose_value": 20, "dose_unit": "mg"},
        ]
        response = {
            "validation": {"rule_validation": {"status": "checks_passed"}, "semantic_validation": {
                "sections": [{"module_id": "EDU_02c", "verdict": "partially_supported",
                              "supported_evidence_ids": ["KN_1", "KN_2", "KN_3"],
                              "rag_assessments": {"KN_2": "supported", "KN_BAD": "not_supported"}}],
            }},
            "education_categories": {"EDU_02": {"sections": [{
                "module_id": "EDU_02c", "components": [
                    component("KN_1", "Korean label \u2014 Verified text."),
                    component("KN_2", "Korean label \u2014 Verified text.", method="rag"),
                    component("KN_3", "Verified text.", name="furosemide"),
                    component("KN_BAD", "REJECTED_TEXT", method="rag"),
                ],
            }]}, "EDU_11": {"shared_module_ids": ["EDU_02c"]}},
            "confirmed_clinical_plan": {"discharge_medications": medications, "followup_appointments": None,
                                        "followup_tests": []},
            "priority_education": [{"module_id": "EDU_02c"}],
        }
        original = deepcopy(response)
        guide = compose_education_guide(response)
        self.assertEqual(response, original)
        categories = {row["category_id"]: row for row in guide["categories"]}
        first, second = categories["EDU_02"]["blocks"]
        self.assertEqual(first["heading"], "Korean label")
        self.assertIn("3.125 mg", first["lines"][0]["text"])
        self.assertEqual(first["lines"][1]["text"], "Verified text.")
        self.assertEqual(first["lines"][1]["evidence_ids"], ["KN_1", "KN_2"])
        self.assertEqual(first["clinical_refs"], ["/confirmed_clinical_plan/discharge_medications/0"])
        self.assertEqual(second["evidence_ids"], ["KN_3"])
        self.assertEqual(guide["priority_block_ids"], [first["block_id"], second["block_id"]])
        self.assertEqual(categories["EDU_11"]["shared_block_ids"], guide["priority_block_ids"])
        self.assertEqual([row["confirmation_status"] for row in categories["EDU_08"]["blocks"]],
                         ["unknown", "confirmed_empty"])
        self.assertNotIn("REJECTED_TEXT", json.dumps(guide))
        self.assertFalse(guide["patient_release_enabled"])

        mapped_guide, edit_map = compose_education_guide_with_edit_map(response)
        self.assertEqual(mapped_guide, guide)
        self.assertEqual(response, original)
        lines = {(row["block_id"], row["line_index"]): row for row in edit_map["lines"]}
        merged = lines[first["block_id"], 1]
        self.assertFalse(merged["editable"])
        self.assertEqual(merged["reason"], "multiple_origins")
        self.assertEqual([(row["module_id"], row["knowledge_id"], row["component_index"], row["method"])
                          for row in merged["origins"]],
                         [("EDU_02c", "KN_1", 0, "direct"), ("EDU_02c", "KN_2", 1, "rag")])
        self.assertEqual(lines[first["block_id"], 0]["reason"], "confirmed_clinical_information")
        self.assertEqual(lines[second["block_id"], 1]["reason"], "direct_revision_not_verified")
        self.assertEqual(edit_map["shared_blocks"], [
            {"category_id": "EDU_11", "block_id": block_id, "source_category_id": "EDU_02"}
            for block_id in categories["EDU_11"]["shared_block_ids"]
        ])
        self.assertNotIn("KN_BAD", json.dumps(edit_map))

    def test_edit_map_distinguishes_labeled_rag_from_legacy_and_clinical_lines(self):
        response = {
            "validation": {"rule_validation": {"status": "checks_passed"}, "semantic_validation": {
                "sections": [
                    {"module_id": "EDU_01a", "verdict": "supported", "supported_evidence_ids": ["KN_LEGACY"]},
                    {"module_id": "EDU_08c", "verdict": "supported",
                     "supported_evidence_ids": ["KN_TEST", "KN_UNCHECKED"],
                     "rag_assessments": {"KN_TEST": "supported"}},
                ],
            }},
            "education_categories": {
                "EDU_01": {"sections": [
                    {"module_id": "EDU_01a", "text": "General education.", "evidence_ids": ["KN_LEGACY"]},
                ]},
                "EDU_08": {"sections": [{"module_id": "EDU_08c", "components": [
                    {"knowledge_id": "KN_TEST", "method": "rag", "text": "Test label — Test explanation.",
                     "confirmed_tests": [{"code": "test", "name": "Test label"}]},
                    {"knowledge_id": "KN_UNCHECKED", "method": "rag", "text": "Missing item verification."},
                ]}]},
            },
            "confirmed_clinical_plan": {"followup_tests": [{"code": "test", "scheduled_date": "2026-12-16"}]},
        }
        guide, edit_map = compose_education_guide_with_edit_map(response)
        self.assertEqual(guide, compose_education_guide(response))
        lines = {(row["category_id"], row["block_id"], row["line_index"]): row for row in edit_map["lines"]}
        self.assertEqual(lines.keys(), {
            (category["category_id"], block["block_id"], index)
            for category in guide["categories"] for block in category["blocks"] for index, _ in enumerate(block["lines"])
        })
        legacy = lines["EDU_01", "EDU_01.EDU_01a.0", 0]
        self.assertEqual(legacy["reason"], "unidentified_component")
        self.assertIsNone(legacy["origins"][0]["component_index"])
        plan = lines["EDU_08", "EDU_08.test.0", 0]
        self.assertFalse(plan["editable"])
        self.assertEqual(plan["origins"][0]["clinical_ref"], "/confirmed_clinical_plan/followup_tests/0")
        rag = lines["EDU_08", "EDU_08.test.0", 1]
        self.assertTrue(rag["editable"])
        self.assertIsNone(rag["reason"])
        self.assertEqual(rag["origins"], [{"kind": "education", "module_id": "EDU_08c", "knowledge_id": "KN_TEST",
                                           "component_index": 0, "method": "rag", "locked_reason": None}])
        unchecked = lines["EDU_08", "EDU_08.EDU_08c.1", 0]
        self.assertFalse(unchecked["editable"])
        self.assertEqual(unchecked["reason"], "rag_support_not_verified")

    def test_composed_plan_survives_without_verified_text(self):
        guide = compose_education_guide({
            "confirmed_clinical_plan": {
                "followup_appointments": [{"date": "2026-12-18", "appointment_time": "10:00"}],
                "followup_tests": [{"test_name": "Confirmed test", "scheduled_date": "2026-12-16", "code": "unknown"}],
                "other_confirmed_instructions": {
                    "confirmed_fluid_instructions": {"daily_limit_ml": 1800},
                    "confirmed_weight_contact_criteria": {"gain_kg": 2, "within_hours": 72},
                },
            },
            "validation": {"rule_validation": {"status": "blocked"}},
            "education_categories": {"EDU_01": {"sections": [
                {"module_id": "EDU_01a", "text": "REJECTED_TEXT", "evidence_ids": ["KN_1"]},
            ]}},
        })
        categories = {row["category_id"]: row for row in guide["categories"]}
        self.assertFalse(categories["EDU_01"]["blocks"])
        self.assertIn("1800 mL", categories["EDU_06"]["blocks"][0]["lines"][0]["text"])
        self.assertIn("72", categories["EDU_03"]["blocks"][0]["lines"][1]["text"])
        appointment, test = categories["EDU_08"]["blocks"]
        self.assertEqual(appointment["lines"][0]["text"], "2026-12-18 \u00b7 10:00")
        self.assertEqual(test["heading"], "Confirmed test")
        self.assertIn("2026-12-16", test["lines"][0]["text"])
        self.assertFalse(test["evidence_ids"])

    def test_blocked_rules_suppress_even_misplaced_draft_and_keep_issue_codes(self):
        result = {"status": "clinician_confirmation_required", "case_id": "DEMO-001",
                  "subject_id": "DEMO-001", "hadm_id": "ADM-001",
                  "education_categories": {"EDU_08": {"sections": [{"module_id": "EDU_08c"}]}},
                  "validation": {
                      "draft": {"status": "draft_requires_clinician_review", "patient_release_enabled": False,
                                "sections": [{"module_id": "EDU_08c", "text": "REJECTED_TEXT"}]},
                      "rule_validation": {"status": "blocked", "issues": [
                          {"code": "prohibited_instruction", "module_id": "EDU_08c", "text": "REJECTED_TEXT"}]},
                  }}
        response = build_education_response(result, subject_id="DEMO-001", hadm_id="ADM-001")
        self.assertEqual(response["education_categories"]["EDU_08"]["sections"], [])
        self.assertEqual(response["evidence_sources"], [])
        self.assertEqual(response["validation"]["rule_validation"]["issues"],
                         [{"code": "prohibited_instruction", "module_id": "EDU_08c"}])
        self.assertNotIn("REJECTED_TEXT", json.dumps(response))
        with self.assertRaisesRegex(ValueError, "report subject ID"):
            build_education_response(result, subject_id="DEMO-002", hadm_id="ADM-001")
        with self.assertRaisesRegex(ValueError, "report admission ID"):
            build_education_response(result, subject_id="DEMO-001", hadm_id="ADM-002")
        for field in ("subject_id", "hadm_id"):
            with self.subTest(missing=field):
                incomplete = dict(result)
                del incomplete[field]
                with self.assertRaisesRegex(ValueError, "report requires subject_id and hadm_id"):
                    build_education_response(incomplete, subject_id="DEMO-001", hadm_id="ADM-001")
        with self.assertRaisesRegex(ValueError, "subject_id and hadm_id"):
            build_education_response(result, subject_id="DEMO-001", hadm_id="")

    def test_prepare_only_report_preserves_confirmed_plan_and_not_run_status(self):
        inputs = load_fixture_inputs(extended=True)
        result = run_inputs(*inputs, prepare_only=True)
        response = build_education_response(result, subject_id=inputs[0]["subject_id"], hadm_id=inputs[0]["hadm_id"])
        self.assertEqual(response["status"], "prepared_only")
        self.assertEqual(len(response["education_categories"]), 11)
        self.assertFalse(any(row["sections"] for row in response["education_categories"].values()))
        self.assertEqual(response["confirmed_clinical_plan"], result["confirmed_clinical_plan"])
        self.assertTrue(response["confirmed_clinical_plan"]["followup_tests"])
        self.assertFalse(response["patient_release_enabled"])
        self.assertEqual(response["risk_policy"], {"status": "pending_confirmation",
                                                   "assigned_group": None, "additional_followup_required": None,
                                                   "reason": "threshold_mismatch"})
        patient, prediction, discharge = inputs
        s5_prediction = dict(prediction, readmission_probability=S5_RISK_THRESHOLD, threshold=S5_RISK_THRESHOLD)
        del s5_prediction["management_group"]
        s5_result = run_inputs(patient, s5_prediction, discharge, prepare_only=True)
        s5_response = build_education_response(s5_result, subject_id=patient["subject_id"],
                                               hadm_id=patient["hadm_id"])
        self.assertEqual(s5_response["risk_policy"], {"status": "assigned", "assigned_group": "\uc9d1\uc911\uad00\ub9ac\uad70",
                                                      "additional_followup_required": True})
        self.assertNotIn("readmission_probability", json.dumps(s5_response))
        self.assertEqual(s5_response["education_categories"], response["education_categories"])
        for name in ("rule_validation", "semantic_validation", "objective_validation"):
            self.assertEqual(response["validation"][name]["status"], "not_run")
