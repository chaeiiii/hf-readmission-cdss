"""Test the clinician-facing projection with synthetic reports only."""

from copy import deepcopy
import json
import unittest

from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
    load_fixture_inputs, run_inputs,
)
from education_planner import S5_RISK_THRESHOLD
from education_response import build_education_response


class EducationResponseTests(unittest.TestCase):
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
