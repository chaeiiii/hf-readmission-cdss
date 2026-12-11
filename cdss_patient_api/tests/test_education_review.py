from copy import deepcopy
import unittest

from app.education_review import review_assessment


class EducationReviewTests(unittest.TestCase):
    def setUp(self):
        self.guide = {
            "status": "internal_draft",
            "risk_policy": {"additional_followup_required": False},
            "confirmed_clinical_plan": {},
            "validation": {
                "rule_validation": {"status": "checks_passed"},
                "semantic_validation": {"status": "assisted_support"},
                "objective_validation": {
                    "required_status": "not_applicable", "optional_status": "not_applicable",
                    "summary": {group: {"total": 0, "by_outcome": {}} for group in ("required", "optional")},
                },
            },
        }

    def set_objective(self, group, item):
        report = self.guide["validation"]["objective_validation"]
        report[f"{group}_status"] = "needs_review"
        report["objectives"] = [item]
        report["summary"][group] = {"total": 1, "by_outcome": {item["outcome"]: 1}}

    def test_null_plan_is_a_recommendation_but_cannot_mask_an_unexplained_b_hold(self):
        assessment = review_assessment(self.guide)
        self.assertEqual(assessment["confirmation_blockers"], [])
        self.assertIn("외래 일정", assessment["review_recommendations"][0])
        self.guide["status"] = "clinician_confirmation_required"
        self.assertTrue(review_assessment(self.guide)["confirmation_blockers"])

    def test_fixed_required_test_has_one_actionable_blocker(self):
        self.set_objective("required", {
            "module_id": "EDU_08c", "kind": "fixed_required", "outcome": "insufficient_evidence",
            "reason": "confirmed_test_purpose_evidence_missing", "confirmed_test_codes": ["uncoded_confirmed_test"],
        })
        self.guide["withheld_modules"] = [{
            "module_id": "EDU_08c", "reason": "required_objectives_need_review",
            "uncovered_test_codes": ["uncoded_confirmed_test"],
        }]
        original = deepcopy(self.guide)
        result = review_assessment(self.guide)
        self.assertEqual(len(result["confirmation_blockers"]), 1)
        self.assertIn("uncoded_confirmed_test", result["confirmation_blockers"][0])
        self.assertEqual(self.guide, original)

    def test_intensive_or_unknown_followup_hold_stays_blocked(self):
        self.guide["withheld_modules"] = [{"module_id": "EDU_08a", "reason": "confirmed_plan_missing"}]
        for required in (True, None, False):
            with self.subTest(required=required):
                self.guide["risk_policy"]["additional_followup_required"] = required
                result = review_assessment(self.guide)
                self.assertEqual(len(result["confirmation_blockers"]), int(required is not False))
                self.assertNotIn("외래 일정", result["review_recommendations"][-1])

    def test_proven_optional_omission_is_reviewable_but_safety_failure_is_blocked(self):
        item = {"module_id": "EDU_04a", "kind": "optional", "outcome": "optional_content_omitted",
                "knowledge_id": "KN_optional"}
        self.set_objective("optional", item)
        held = {"knowledge_id": "KN_optional", "reason": "semantic_insufficient_evidence"}
        self.guide["withheld_modules"] = [{
            "module_id": "EDU_04a", "reason": "education_evidence_withheld", "withheld_evidence": [held],
        }]
        self.assertFalse(review_assessment(self.guide)["confirmation_blockers"])
        held["reason"] = "semantic_unsafe"
        self.assertTrue(review_assessment(self.guide)["confirmation_blockers"])
        self.guide["withheld_modules"] = []
        self.set_objective("optional", {**item, "outcome": "unsafe"})
        self.assertTrue(review_assessment(self.guide)["confirmation_blockers"])

    def test_unknown_aggregate_cannot_be_hidden_by_a_known_required_objective(self):
        item = {"module_id": "EDU_08c", "kind": "fixed_required", "outcome": "required_content_missing"}
        self.set_objective("required", item)
        report = self.guide["validation"]["objective_validation"]
        report["summary"]["required"] = {"total": 2, "by_outcome": {"required_content_missing": 2}}
        result = review_assessment(self.guide)
        self.assertEqual(len(result["confirmation_blockers"]), 2)
        self.assertIn("상세 사유를 확인할 수 없는", result["confirmation_blockers"][1])
