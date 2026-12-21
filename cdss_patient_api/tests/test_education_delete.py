from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from app.discharge_guides import check_revision_target
from app.education_review import review_assessment
from app.patient_education import RevisionRequest, call_b_revision, validate_revision_candidate


class EducationDeleteTests(unittest.TestCase):
    def setUp(self):
        self.target = {"category_id": "EDU_03", "block_id": "weight", "line_index": 0}
        self.request = RevisionRequest.model_validate({
            "expected_version_no": 1, "target": self.target, "edit": {"mode": "delete"},
        })
        self.validation = {
            "validation_scope": "rules_signed_objectives",
            "rule_validation": {"status": "checks_passed"},
            "semantic_validation": {"status": "assisted_support"},
            "objective_validation": {
                "required_status": "not_applicable", "optional_status": "not_applicable",
                "summary": {kind: {"total": 0, "by_outcome": {}} for kind in ("required", "optional")},
            },
        }
        self.review_policy = {"requires_clinician_review": True, "patient_release_enabled": False}
        self.guide = {
            **self.review_policy,
            "subject_id": "D011", "hadm_id": "A011", "status": "clinician_confirmation_required",
            "risk_policy": {"assigned_group": "집중관리군", "additional_followup_required": True},
            "confirmed_clinical_plan": {
                "discharge_medications": [{"medication_id": "synthetic-1"}],
                "followup_appointments": [{"appointment_time": "2026-12-18T09:00:00+09:00"}],
                "followup_tests": [{"test_id": "synthetic-2"}], "other_confirmed_instructions": {},
            },
            "evidence_sources": [],
            "withheld_modules": [],
            "validation": self.validation,
            "composed_guide": {
                **self.review_policy, "priority_block_ids": [],
                "categories": [{"category_id": "EDU_03", "title": "체중 관리", "blocks": [
                    {"block_id": "weight", "heading": None, "lines": [
                        {"text": "중복 안내.", "evidence_ids": [], "delete_target": self.target},
                        {"text": "유지할 교육 문장.", "evidence_ids": []},
                    ]},
                    {"block_id": "appointment", "heading": "외래 일정", "kind": "appointment",
                     "lines": [{"text": "보호된 외래 일정", "evidence_ids": [], "clinical_refs": ["appointment"]}]},
                ]}],
            },
        }
        self.base = {
            "guide_content": self.guide, "generation_request": {}, "b_version_no": 1,
            "revision_state": {"payload": {"base_version": 1, "state_id": "fixture-initial-state"},
                               "signature": "fixture-initial-signature"},
        }

    def accepted(self):
        candidate = deepcopy(self.guide)
        candidate["composed_guide"]["categories"][0]["blocks"][0]["lines"].pop(0)
        return {
            **self.review_policy, "status": "accepted", "base_version": 1, "version": 2,
            "guide_content": candidate, "validation": candidate["validation"],
            "revision_state": {"payload": {"guide_id": "9", "base_version": 2},
                               "signature": "fixture-revised-signature"},
        }

    def test_delete_sends_only_advertised_coordinates_and_latest_state(self):
        upstream = self.accepted()
        with patch("app.patient_education.post_to_b") as post:
            reply = post.return_value.__enter__.return_value
            reply.status = 200
            reply.read.return_value = json.dumps(upstream).encode()
            response = call_b_revision(9, self.base, self.request)
        path, payload = post.call_args.args
        self.assertEqual(path, "/patient-education/9/revisions")
        self.assertEqual(payload["target"], self.target)
        self.assertEqual(payload["edit"], {"mode": "delete"})
        self.assertEqual(payload["revision_state"], self.base["revision_state"])
        self.assertEqual(response["b_version_no"], 2)

        for field in ("instruction", "replacement_body"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                RevisionRequest.model_validate({
                    "expected_version_no": 1, "target": self.target,
                    "edit": {"mode": "delete", field: "불필요한 입력"},
                })

    def test_protected_target_and_changed_non_target_text_are_rejected(self):
        blocks = self.guide["composed_guide"]["categories"][0]["blocks"]
        for kind in ("appointment", "medication", "test", "plan_status"):
            with self.subTest(kind=kind):
                protected = {**self.target, "block_id": kind}
                block = {"block_id": kind, "heading": kind, "kind": kind, "lines": [
                    {"text": "확정된 정보", "evidence_ids": [],
                     "clinical_refs": [] if kind == "plan_status" else [kind], "delete_target": protected},
                ]}
                blocks[1:] = [block]
                request = RevisionRequest.model_validate({
                    "expected_version_no": 1, "target": protected, "edit": {"mode": "delete"},
                })
                with self.assertRaises(HTTPException) as rejected:
                    check_revision_target(self.base, request.target, delete=True)
                self.assertEqual(rejected.exception.status_code, 409)

        result = self.accepted()
        result["guide_content"]["composed_guide"]["categories"][0]["blocks"][1]["lines"][0]["text"] = "변경된 일정"
        with self.assertRaises(HTTPException) as rejected:
            validate_revision_candidate(9, self.base, "delete", result, self.request.target)
        self.assertEqual(rejected.exception.status_code, 502)
        result["validation"]["validation_scope"] = "rules_only"
        with self.assertRaises(HTTPException) as rejected:
            validate_revision_candidate(9, self.base, "direct", result, self.request.target)
        self.assertEqual(rejected.exception.status_code, 502)

    def test_delete_rejects_a_changed_confirmed_clinical_plan(self):
        for field in ("discharge_medications", "followup_appointments", "followup_tests"):
            with self.subTest(field=field):
                result = self.accepted()
                result["guide_content"]["confirmed_clinical_plan"][field] = []
                with self.assertRaises(HTTPException) as rejected:
                    validate_revision_candidate(9, self.base, "delete", result, self.request.target)
                self.assertEqual(rejected.exception.status_code, 502)

    def test_delete_review_uses_existing_required_and_safety_blockers(self):
        draft = self.accepted()["guide_content"]
        review = review_assessment(draft, change_type="manual_edit")
        self.assertEqual(review["confirmation_blockers"], [])
        self.assertIn("문장 삭제 후 남은 교육 내용을 의료진이 최종 검토해 주세요.", review["clinician_review_pending"])
        draft["validation"]["rule_validation"]["status"] = "needs_review"
        self.assertIn("규칙 검증 결과 확인 필요", review_assessment(draft, change_type="manual_edit")["confirmation_blockers"])
