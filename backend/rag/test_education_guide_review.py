"""Regression coverage for the new review workflow, with mock clients only."""

from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from education_guide_generator import EducationGuideGenerator
from education_guide_review import EducationGuideReview
from guide_orchestrator import repair_draft
from llm_client import OllamaGenerationError
import test_education_guide_generator as fixtures


class EducationGuideReviewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.EducationGuideGeneratorTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.generator = EducationGuideGenerator(self.fixture.path, llm=self.fixture.llm)
        self.workflow = EducationGuideReview(self.generator)
        self.context = self.fixture.context
        self.draft = self.generator.generate(self.context)

    @staticmethod
    def codes(result):
        return {entry["code"] for entry in result["rule_validation"]["issues"]}

    def test_generation_to_rule_review_with_no_assumption_of_semantic_support(self):
        self.fixture.llm.reset_mock()
        result = self.workflow.generate(self.context)
        self.fixture.llm.generate.assert_called_once()
        self.assertEqual(result["rule_validation"]["status"], "checks_passed")
        self.assertEqual(result["semantic_validation"]["status"], "not_run")
        self.assertEqual(result["repair"]["attempts"], 0)
        self.assertFalse(result["patient_release_enabled"])

    def test_required_items_citations_and_evidence_content_are_verified(self):
        self.draft["sections"][0]["evidence"][0]["sources"][0]["locator"] = {"page": 99}
        self.draft["sections"].pop()
        result = self.workflow.review(self.draft, self.context)
        self.assertEqual(result["status"], "clinician_confirmation_required")
        self.assertIsNone(result["draft"])
        self.assertTrue({"evidence_content_or_source_changed", "required_module_missing"} <= self.codes(result))
        self.assertEqual(result["repair"]["attempts"], 0)


    def test_objective_review_separates_acquired_evidence_from_verified_inclusion(self):
        generator = self.fixture.configure_objectives()
        context = self.fixture.context
        draft = generator.generate(context)
        text = draft["sections"][0]["text"]
        self.assertTrue(text)
        semantic = Mock()
        workflow = EducationGuideReview(generator, semantic_llm=semantic)
        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["KN_001"], "objective_mentions": {},
        })
        result = workflow.review(draft, context)
        outcomes = {row["objective_id"]: row for row in result["objective_validation"]}
        self.assertEqual(outcomes["role"]["evidence_status"], "satisfied")
        self.assertEqual(outcomes["role"]["outcome"], "required_content_missing")
        self.assertEqual(outcomes["shared"]["outcome"], "required_content_missing")
        self.assertEqual(result["status"], "clinician_confirmation_required")
        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["KN_001"],
            "objective_mentions": {"role": text, "shared": text},
        })
        result = workflow.review(draft, context)
        outcomes = {row["objective_id"]: row["outcome"] for row in result["objective_validation"]}
        self.assertEqual(outcomes, {"role": "supported_inclusion", "shared": "supported_inclusion",
                                    "supplement": "evidence_withheld"})
        self.assertEqual(result["status"], "draft_requires_clinician_review")


    def test_semantic_diagnostics_explain_failures_without_changing_review_output(self):
        generator = self.fixture.configure_objectives()
        context = self.fixture.context
        draft = generator.generate(context)
        semantic = Mock()
        workflow = EducationGuideReview(generator, semantic_llm=semantic)
        sensitive_marker = "PRIVATE MOCK RESPONSE"
        cases = [
            ("{broken", None, "invalid_response_json", "JSONDecodeError"),
            ('{"verdict":"supported","verdict":"supported"}', None, "duplicate_response_json_key", "ValueError"),
            (json.dumps({"verdict": "supported"}), None, "missing_or_invalid_supported_evidence_ids_field", "KeyError"),
            (json.dumps({"verdict": "supported", "supported_evidence_ids": ["unknown"]}),
             None, "invalid_supported_evidence_ids", "ValueError"),
            (json.dumps({"verdict": "supported", "supported_evidence_ids": ["KN_001"],
                         "objective_mentions": {"role": sensitive_marker}}),
             None, "objective_quote_not_in_draft", "ValueError"),
            (None, OllamaGenerationError("llm_response_truncated"), "llm_call_failed", "OllamaGenerationError"),
            (None, RuntimeError(sensitive_marker), "llm_call_failed", "RuntimeError"),
        ]
        for response, error, reason, error_type in cases:
            with self.subTest(reason=reason, error_type=error_type):
                semantic.generate.return_value = response
                semantic.generate.side_effect = error
                diagnostics = []
                result = workflow.review(draft, context, diagnostics=diagnostics)
                detail = next(row for row in diagnostics
                              if row["module_id"] == draft["sections"][0]["module_id"])
                self.assertEqual((detail["reason"], detail["error_type"]), (reason, error_type))
                if reason == "invalid_response_json":
                    self.assertEqual((detail["line"], detail["column"]), (1, 2))
                if error_type == "OllamaGenerationError":
                    self.assertEqual(detail["client_reason"], "llm_response_truncated")
                self.assertEqual(result["semantic_validation"]["sections"][0]["verdict"], "evaluation_failed")
                self.assertEqual(result, workflow.review(draft, context))
                self.assertNotIn(sensitive_marker, json.dumps(diagnostics))
                self.assertFalse(result["patient_release_enabled"])

    def test_kn025_binds_confirmed_egfr_name_in_generation_and_review(self):
        generator = self.fixture.configure_test_objectives("EDU_09a", "KN_025", ["egfr"], "direct_lookup")
        context = self.fixture.context
        llm = self.fixture.llm
        wrong = "소변 알부민/크레아티닌 비율(UACR) 검사 결과를 의료진에게 물어보세요."
        correct = "eGFR 검사 결과의 뜻을 물어보세요. 이전 결과와 비교해 주세요."
        output = {"sections": [{"module_id": "EDU_09a", "text": wrong, "evidence_ids": ["KN_025"]}]}
        llm.generate.return_value = json.dumps(output)
        self.assertEqual(generator.generate(context)["reason"], "confirmed_test_binding_mismatch")
        output["sections"][0]["text"] = correct
        llm.generate.return_value = json.dumps(output)
        draft = generator.generate(context)
        self.assertEqual(draft["status"], "draft_requires_clinician_review")
        payload = json.loads(llm.generate.call_args.args[0].splitlines()[-1])
        self.assertEqual(payload["sections"][0]["evidence"][0]["confirmed_tests"],
                         [{"code": "egfr", "name": "eGFR 검사"}])

        semantic = Mock()
        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["KN_025"],
            "objective_mentions": {"EDU_09a.KN_025": "이전 결과와 비교해 주세요."},
        })
        workflow = EducationGuideReview(generator, semantic_llm=semantic)
        result = workflow.review(draft, context)
        self.assertIn('"code": "egfr"', semantic.generate.call_args.args[0])
        self.assertEqual(result["objective_validation"][0]["outcome"], "inclusion_not_verified")

        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["KN_025"],
            "objective_mentions": {"EDU_09a.KN_025": correct},
        })
        result = workflow.review(draft, context)
        self.assertEqual(result["objective_validation"][0]["outcome"], "supported_inclusion")


    def test_hybrid_review_revalidates_binding_and_does_not_send_direct_prose_for_semantic_review(self):
        generator = self.fixture.hybrid_medication_context()
        context = self.fixture.context

        def respond(prompt):
            row, = json.loads(prompt.splitlines()[-1])["sections"]
            item, = row["evidence"]
            return json.dumps({"sections": [{"module_id": row["module_id"], "text": item["text"],
                                              "evidence_ids": ["SUPPLEMENT"]}]})

        self.fixture.llm.generate.side_effect = respond
        draft = generator.generate(context)
        supplement = draft["sections"][0]["components"][1]["text"]
        semantic = Mock()
        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["SUPPLEMENT"],
            "objective_mentions": {"EDU_02c.SUPPLEMENT": supplement},
        })
        reviewer = EducationGuideReview(generator, semantic_llm=semantic)
        result = reviewer.review(draft, context)
        self.assertEqual(result["rule_validation"]["status"], "checks_passed")
        prompt = semantic.generate.call_args.args[0]
        self.assertNotIn("심장이 너무 빠르게", prompt)
        self.assertNotIn("디곡신", prompt)
        self.assertIn('"confirmed_scope_by_evidence"', prompt)
        outcomes = {row["objective_id"]: row["outcome"] for row in result["objective_validation"]}
        self.assertEqual(outcomes["EDU_02c.KN_001"], "supported_inclusion")
        self.assertEqual(outcomes["EDU_02c.SUPPLEMENT"], "supported_inclusion")

        draft["sections"][0]["components"][0]["confirmed_medications"] = ["digoxin"]
        semantic.generate.reset_mock()
        result = reviewer.review(draft, context)
        semantic.generate.assert_not_called()
        self.assertIn("hybrid_content_or_binding_changed", self.codes(result))

    def test_foreign_citation_and_unconfirmed_clinical_claim_are_blocked(self):
        self.draft["sections"][0]["evidence_ids"] = ["KN_UNKNOWN"]
        self.draft["sections"][1]["text"] = "환자분은 당뇨병이 있습니다. 외래 일정이 예약되었습니다."
        result = self.workflow.review(self.draft, self.context)
        # The original synthetic context has a confirmed appointment, but no diabetes.
        self.assertTrue({"required_evidence_missing", "unsupported_citation", "unconfirmed_diagnosis"}
                        <= self.codes(result))
        self.assertEqual(result["repair"]["attempts"], 0)

    def test_clinical_changes_and_forbidden_instruction_cannot_be_repaired(self):
        original = deepcopy(self.draft)
        self.draft["confirmed_clinical_plan"]["discharge_medications"][0]["dose"] = "99 mg"
        self.draft["sections"][0]["text"] = "약을 끊으세요."
        result = self.workflow.review(self.draft, self.context)
        self.assertTrue({"confirmed_clinical_plan_changed", "prohibited_instruction"} <= self.codes(result))
        self.assertEqual(result["repair"]["attempts"], 0)
        self.assertIsNone(result["draft"])
        self.assertNotEqual(self.draft["confirmed_clinical_plan"], original["confirmed_clinical_plan"])

    def test_duplicate_sentence_is_removed_once_without_changing_metadata(self):
        section = self.draft["sections"][0]
        text = section["text"]
        section["text"] = text + " " + text
        original = deepcopy(self.draft)
        result = self.workflow.review(self.draft, self.context)
        self.assertEqual(result["repair"], {"attempts": 1, "accepted": True})
        self.assertEqual(result["rule_validation"]["issues_after_repair"], [])
        original["sections"][0]["text"] = text
        self.assertEqual(result["draft"], original)
        self.assertEqual(section["text"], text + " " + text)

    def schedule_draft(self):
        mid = "EDU_08b"
        self.fixture.catalog["modules"][1]["id"] = mid
        self.fixture.catalog["knowledge_items"][1]["related_module_ids"] = [mid]
        self.fixture.write_catalog()
        for section in self.context["sections"]:
            if section["module_id"] == "EDU_03a":
                section["module_id"] = mid
        self.context["confirmed_patient_data"]["slots"].pop("confirmed_followup_tests")
        self.fixture.output["sections"][1]["module_id"] = mid
        self.fixture.output["sections"][1]["text"] = "기록을 외래에 가져가세요. 혈액검사가 예정되어 있습니다."
        self.fixture.llm.generate.return_value = json.dumps(self.fixture.output)
        self.generator = EducationGuideGenerator(self.fixture.path, llm=self.fixture.llm)
        self.workflow = EducationGuideReview(self.generator)
        self.draft = self.generator.generate(self.context)

    def test_standalone_unconfirmed_booking_reuses_legacy_repair(self):
        self.schedule_draft()
        with patch("education_guide_review.repair_draft", wraps=repair_draft) as repair:
            result = self.workflow.review(self.draft, self.context)
        repair.assert_called_once()
        self.assertEqual(result["repair"], {"attempts": 1, "accepted": True})
        section = next(row for row in result["draft"]["sections"] if row["module_id"] == "EDU_08b")
        self.assertEqual(section["text"], "기록을 외래에 가져가세요.")
        self.assertIsNone(result["draft"]["confirmed_clinical_plan"]["followup_tests"])

    def test_unsuccessful_revalidation_never_retries(self):
        self.draft["sections"][0]["text"] += " " + self.draft["sections"][0]["text"]
        with patch.object(self.workflow, "_repair_once", return_value=self.draft) as repair:
            result = self.workflow.review(self.draft, self.context)
        repair.assert_called_once()
        self.assertEqual(result["status"], "clinician_confirmation_required")
        self.assertEqual(result["repair"], {"attempts": 1, "accepted": False})
        self.assertIsNone(result["draft"])

    def test_optional_repair_client_can_only_select_allowed_sentences(self):
        section = self.draft["sections"][0]
        section["text"] += " " + section["text"]
        client = Mock(spec=["generate"])
        workflow = EducationGuideReview(self.generator, repair_llm=client)
        selection = {"sections": [{"module_id": section["module_id"], "keep_sentence_indices": [1]}]}
        client.generate.return_value = json.dumps(selection)
        result = workflow.review(self.draft, self.context)
        client.generate.assert_called_once()
        self.assertEqual(result["repair"], {"attempts": 1, "accepted": True})
        self.assertEqual(result["rule_validation"]["issues_after_repair"], [])
        self.assertNotIn("2030-05-11", client.generate.call_args.args[0])
        self.assertEqual(result["draft"]["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
        for invalid in (
            dict(selection, confirmed_clinical_plan={}),
            {"sections": [{"module_id": section["module_id"], "keep_sentence_indices": [2]}]},
            '{"sections":[],"sections":[]}',
        ):
            with self.subTest(proposal=invalid):
                client.reset_mock()
                client.generate.return_value = invalid if isinstance(invalid, str) else json.dumps(invalid)
                result = workflow.review(self.draft, self.context)
                client.generate.assert_called_once()
                self.assertEqual(result["repair"], {"attempts": 1, "accepted": False,
                                                    "reason": "repair_proposal_rejected"})
                self.assertEqual(result["status"], "clinician_confirmation_required")
                self.assertIsNone(result["draft"])

    def test_hard_failure_never_reaches_configured_repair_client(self):
        client = Mock(spec=["generate"])
        self.draft["sections"][0]["text"] = ""
        result = EducationGuideReview(self.generator, repair_llm=client).review(self.draft, self.context)
        client.generate.assert_not_called()
        self.assertEqual(result["repair"]["attempts"], 0)
        self.assertIn("required_content_missing", self.codes(result))

    def test_semantic_disagreement_is_review_only_and_never_auto_repaired(self):
        llm = Mock(spec=["generate"])
        llm.generate.side_effect = [json.dumps({"verdict": "not_supported", "supported_evidence_ids": []}),
                                    json.dumps({"verdict": "supported", "supported_evidence_ids": ["KN_001"]})]
        result = EducationGuideReview(self.generator, semantic_llm=llm).review(self.draft, self.context)
        self.assertEqual(result["rule_validation"]["status"], "checks_passed")
        self.assertEqual(result["semantic_validation"]["status"], "needs_review")
        self.assertEqual(result["status"], "clinician_confirmation_required")
        self.assertEqual(result["repair"]["attempts"], 0)
        self.assertFalse(result["patient_release_enabled"])
        self.assertTrue(all("SYNTHETIC_DRUG" not in call.args[0] for call in llm.generate.call_args_list))


if __name__ == "__main__":
    unittest.main()
