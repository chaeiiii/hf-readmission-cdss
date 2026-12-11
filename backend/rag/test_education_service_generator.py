import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from education_context_builder import EducationContextBuilder
from education_guide_generator import EducationGuideGenerator

from test_education_guide_generator import (
    APPROVED, module, knowledge, selected
)


class ServiceGeneratorTests(unittest.TestCase):

    def test_general_medication_counseling(self):
        mid = "EDU_02a"
        kid = "KN_003"
        text = "약을 복용한 뒤 불편한 증상이 생기면 의료진에게 알려 주세요."

        target = module(mid)
        target["v4_knowledge_linkage"] = {
            "evidence_objectives": [{
                "objective_id": f"{mid}.{kid}",
                "kind": "fixed_required",
                "candidates": [{
                    "knowledge_id": kid,
                    "lookup_mode": "direct_lookup",
                }],
            }]
        }

        item = dict(
            knowledge("KN_001", mid),
            id=kid,
            medication_education_topic="general_side_effect_counseling",
            candidate_patient_education_text=text,
            candidate_knowledge_summary_ko=text,
            deduplication={"canonical_render_key": kid},
        )

        catalog = dict(
            APPROVED,
            version="v4",
            global_generation_constraints=[],
            retrieval_policy={"runtime_enabled": True},
            modules=[target],
            knowledge_items=[item],
            source_registry=[
                dict(
                    APPROVED,
                    id="SYN",
                    document="Synthetic source",
                    official_url="https://example.test",
                )
            ],
            education_objective_policy={
                "confirmed_instructions": {
                    "assembly": "independent_of_evidence",
                    "data_keys": ["confirmed_discharge_medications"],
                }
            },
        )

        meds = [{
            "name": "carvedilol",
            "drug_class": "beta_blocker",
            "formulation": "tablet",
            "dose": "3.125 mg",
        }]

        plan = {
            "status": "synthetic_approved",
            "runtime_use_enabled": True,
            "direct_lookup_enabled": True,
            "rag_search_enabled": False,
            "selected": [selected(mid)],
        }

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(
                json.dumps(catalog, ensure_ascii=False),
                encoding="utf-8",
            )

            context = EducationContextBuilder(path).build(
                plan,
                {"confirmed_heart_failure": True},
                {"confirmed_discharge_medications": meds},
            )

            llm = Mock(spec=["generate"])
            generator = EducationGuideGenerator(path, llm=llm)
            draft = generator.generate(context)

            sections = draft["sections"]

            print("Sections:", json.dumps(
                sections, ensure_ascii=False
            ))

            print("Confirmed plan:", json.dumps(
                draft.get("confirmed_clinical_plan"),
                ensure_ascii=False
            ))

            section, = [
                row for row in sections
                if row["module_id"] == mid
            ]

            self.assertIn(text, section["text"])
            self.assertNotIn(
                "carvedilol", section["text"].casefold()
            )

            confirmed = json.dumps(
                draft["confirmed_clinical_plan"],
                ensure_ascii=False,
            )

            self.assertIn("carvedilol", confirmed)
            self.assertIn("3.125 mg", confirmed)
            llm.generate.assert_not_called()

            from copy import deepcopy
            from education_guide_review import EducationGuideReview

            workflow = EducationGuideReview(generator)

            # 1. 정상 안내문 검증
            result = workflow.review(deepcopy(draft), context)

            print("Normal review:", result["rule_validation"]["status"])

            self.assertEqual(
                result["rule_validation"]["status"],
                "checks_passed",
            )

            # 2. 교육 본문에 개별 약물명이 포함된 경우
            invalid = deepcopy(draft)
            section = invalid["sections"][0]
            unsafe_text = "carvedilol — " + text

            section["text"] = unsafe_text
            section["components"][0]["text"] = unsafe_text
            section["components"][0]["body"] = unsafe_text

            result = workflow.review(invalid, context)

            codes = {
                row["code"]
                for row in result["rule_validation"]["issues"]
            }

            print("Invalid review codes:", sorted(codes))

            self.assertIn(
                "individual_medication_education_violation",
                codes,
            )
            self.assertIsNone(result["draft"])
            self.assertFalse(result["patient_release_enabled"])

            llm.generate.assert_not_called()



if __name__ == "__main__":
    unittest.main()
