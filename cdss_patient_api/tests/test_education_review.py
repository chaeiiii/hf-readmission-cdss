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

    def test_missing_discharge_plan_is_recommended_even_for_required_followup(self):
        self.guide["withheld_modules"] = [
            {"module_id": module, "reason": "confirmed_plan_missing", "required": True}
            for module in ("EDU_02b", "EDU_08a")
        ]
        for required in (True, None, False):
            with self.subTest(required=required):
                self.guide["risk_policy"]["additional_followup_required"] = required
                result = review_assessment(self.guide)
                self.assertEqual(result["confirmation_blockers"], [])
                self.assertIn("외래·추적검사 계획 미확정으로 관련 안내 보류", result["review_recommendations"])
                self.assertIn("퇴원 처방 미확정으로 관련 안내 보류", result["review_recommendations"])
        self.guide["withheld_modules"][1]["uncovered_test_codes"] = ["confirmed_test"]
        self.assertTrue(review_assessment(self.guide, clinician_reviewed=True)["confirmation_blockers"])

    def test_shared_required_content_review_is_resolved_by_clinician_attestation(self):
        objective = {
            "module_id": "EDU_08b", "rendered_in": "EDU_03a", "knowledge_id": "KN_017",
            "kind": "fixed_required", "outcome": "inclusion_not_verified", "reason": "manual_review_pending",
            "content_status": "not_verified", "evidence_status": "satisfied",
        }
        self.set_objective("required", objective)
        line = {"module_ids": ["EDU_03a"], "evidence_ids": ["KN_017"], "text": "교육 문구"}
        self.guide["composed_guide"] = {"categories": [{"blocks": [{"lines": [line]}]}]}
        self.guide["status"] = "clinician_confirmation_required"
        for change_type in ("generated", "manual_edit", "ai_edit"):
            with self.subTest(change_type=change_type):
                draft = review_assessment(self.guide, change_type=change_type)
                self.assertFalse(draft["confirmation_blockers"])
                self.assertIn("필수 교육 확인 · EDU_08b · manual_review_pending", draft["clinician_review_pending"])
                reviewed = review_assessment(self.guide, change_type=change_type, clinician_reviewed=True)
                self.assertFalse(reviewed["confirmation_blockers"])
                self.assertFalse(reviewed["clinician_review_pending"])

        line["text"] = " "
        self.assertTrue(review_assessment(self.guide, clinician_reviewed=True)["confirmation_blockers"])
        line["text"] = "교육 문구"
        for outcome in ("required_content_missing", "unsafe"):
            with self.subTest(outcome=outcome):
                self.set_objective("required", {**objective, "outcome": outcome})
                self.assertTrue(review_assessment(self.guide, clinician_reviewed=True)["confirmation_blockers"])

    def test_b_additional_review_recommendation_does_not_block_confirmation(self):
        self.guide["status"] = "clinician_confirmation_required"
        self.guide["validation"]["clinician_warnings"] = [{"code": "medical_content_review", "message": "추가 검토 권장"}]
        result = review_assessment(self.guide, clinician_reviewed=True)
        self.assertFalse(result["confirmation_blockers"])
        self.assertIn("B 의료진 검토 · 추가 검토 권장", result["review_recommendations"])
        self.guide["validation"]["clinician_warnings"][0]["code"] = "safety_issue"
        self.assertTrue(review_assessment(self.guide, clinician_reviewed=True)["confirmation_blockers"])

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

    def test_signed_deletion_allows_only_the_named_omission(self):
        self.guide["status"] = "clinician_confirmation_required"
        self.set_objective("required", {
            "objective_id": "EDU_03a.KN_015", "module_id": "EDU_03a",
            "kind": "required", "outcome": "required_content_missing",
        })
        validation = self.guide["validation"]
        validation.update(
            validation_scope="rules_signed_objectives",
            semantic_validation={"status": "not_run"},
            intentional_deletion_objective_ids=["EDU_03a.KN_015"],
        )
        for change in ("manual_edit", "confirmed"):
            with self.subTest(change=change):
                self.assertFalse(review_assessment(self.guide, change_type=change)["confirmation_blockers"])
        self.assertTrue(review_assessment(self.guide, change_type="ai_edit")["confirmation_blockers"])
        item = validation["objective_validation"]["objectives"][0]
        item["objective_id"] = "EDU_03a.KN_016"
        self.assertTrue(review_assessment(self.guide, change_type="manual_edit")["confirmation_blockers"])
        item.update(objective_id="EDU_03a.KN_015", reason="evidence_conflict")
        self.assertTrue(review_assessment(self.guide, change_type="manual_edit")["confirmation_blockers"])

    def test_manual_review_requires_the_same_component_and_surfaces_b_warning(self):
        self.guide["status"] = "clinician_confirmation_required"
        self.set_objective("required", {
            "module_id": "EDU_01a", "knowledge_id": "KN_037",
            "kind": "required", "outcome": "inclusion_not_verified",
        })
        validation = self.guide["validation"]
        validation.update(
            validation_scope="rules_only",
            semantic_validation={"status": "not_run", "sections": [{"module_id": "EDU_01a", "verdict": "not_run"}]},
            pending_manual_components=[{
                "module_id": "EDU_01a", "knowledge_id": "KN_037", "semantic_status": "not_run",
                "objective_status": "inclusion_not_verified", "requires_clinician_review": True,
            }],
            clinician_warnings=[{"code": "medical_content_review", "message": "수정한 의료 내용을 확인해 주세요."}],
        )
        result = review_assessment(self.guide, change_type="manual_edit")
        self.assertFalse(result["confirmation_blockers"])
        self.assertIn("B 의료진 검토 · 수정한 의료 내용을 확인해 주세요.", result["review_recommendations"])
        validation["pending_manual_components"][0]["knowledge_id"] = "KN_038"
        self.assertTrue(review_assessment(self.guide, change_type="manual_edit")["confirmation_blockers"])
