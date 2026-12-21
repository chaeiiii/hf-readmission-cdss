
import unittest

from validator import PlanValidator


class TestPlanValidator(unittest.TestCase):

    def setUp(self):
        self.validator = PlanValidator()

        self.evidence = [
            {"id": "KSHF2025_004", "source": "KSHF 2025"},
            {"id": "KSHF2025_007", "source": "KSHF 2025"},
            {"id": "ACC2024_F12", "source": "ACC 2024"},
        ]

    def make_item(
        self,
        category,
        action,
        evidence_id="[1]",
        patient_context="환자정보 확인 필요"
    ):
        return {
            "category": category,
            "item": category,
            "patient_context": patient_context,
            "action": action,
            "evidence_id": evidence_id,
            "review_required": True,
        }

    def validate_items(self, items):
        return self.validator.validate({
            "status": "draft_review_required",
            "retrieved_evidence": self.evidence,
            "management_items": items,
        })

    def test_valid_item(self):
        plan = self.validate_items([
            self.make_item(
                "약물 관리",
                "현재 약물 처방 여부와 금기사항을 확인합니다.",
                "[1]"
            )
        ])

        item = plan["management_items"][0]
        self.assertEqual(item["validation_issues"], [])
        self.assertTrue(item["review_required"])

    def test_clinical_interpretation(self):
        plan = self.validate_items([
            self.make_item(
                "검사 및 모니터링",
                "신기능 검사 결과를 확인합니다.",
                "[2]",
                "크레아티닌 1.8 mg/dL은 정상 범위입니다."
            )
        ])

        self.assertIn(
            "clinical_interpretation_requires_review",
            plan["management_items"][0]["validation_issues"]
        )

    def test_evidence_mismatch(self):
        plan = self.validate_items([
            self.make_item(
                "심리사회적 지원",
                "심리사회적 상태를 확인합니다.",
                "[2]"
            )
        ])

        self.assertIn(
            "evidence_category_mismatch",
            plan["management_items"][0]["validation_issues"]
        )

    def test_duplicate_category(self):
        plan = self.validate_items([
            self.make_item(
                "약물 관리",
                "기존 약물을 확인합니다.",
                "[1]"
            ),
            self.make_item(
                "약물 관리",
                "추가 약물 처방 여부를 검토합니다.",
                "[1]"
            ),
        ])

        self.assertIn(
            "duplicate_category",
            plan["management_items"][1]["validation_issues"]
        )

    def test_unsupported_timing(self):
        plan = self.validate_items([
            self.make_item(
                "외래 추적 진료",
                "퇴원 후 1주일 이내 외래 방문을 진행합니다.",
                "[2]"
            )
        ])

        self.assertIn(
            "specific_timing_requires_review",
            plan["management_items"][0]["validation_issues"]
        )

    def test_treatment_change(self):
        plan = self.validate_items([
            self.make_item(
                "약물 관리",
                "이뇨제를 조정하여 치료합니다.",
                "[1]"
            )
        ])

        self.assertIn(
            "treatment_change_requires_review",
            plan["management_items"][0]["validation_issues"]
        )

    def test_invalid_evidence(self):
        plan = self.validate_items([
            self.make_item(
                "약물 관리",
                "약물 처방 여부를 확인합니다.",
                "[99]"
            )
        ])

        issues = plan["management_items"][0]["validation_issues"]

        self.assertIn("invalid_evidence_id", issues)
        self.assertIn("missing_evidence", issues)


if __name__ == "__main__":
    unittest.main()
