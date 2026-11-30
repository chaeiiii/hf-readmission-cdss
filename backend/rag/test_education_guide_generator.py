"""Exercise the guide generator with a mock Ollama client and synthetic evidence."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from education_context_builder import EducationContextBuilder
from education_guide_generator import EducationGuideGenerator


APPROVED = {"runtime_use_enabled": True, "source_licensing_status": "approved_for_AI_ingestion",
            "medical_review_status": "approved", "review_status": "approved"}
CLINICAL = {"confirmed_discharge_medications": [{"name": "SYNTHETIC_DRUG", "dose": "1.25 mg"}],
            "confirmed_followup_appointments": [{"date": "2030-05-07"}],
            "confirmed_followup_tests": [{"code": "synthetic_test", "date": "2030-05-11"}]}
TXT = {"KN_001": "합성 교육 문장입니다.", "KN_002": "합성 기록 안내입니다."}


def module(mid, slots=()):
    return dict(APPROVED, id=mid, confirmed_data_slots=list(slots),
                applicability={"all_of": ["confirmed_heart_failure"]},
                generation_constraints={"module_specific": ["SYNTHETIC_MODULE_RESTRICTION"]},
                retrieval={"runtime_enabled": True, "rag_allowed_after_approval": True})


def knowledge(kid, mid):
    return dict(APPROVED, id=kid, related_module_ids=[mid], intended_use_after_approval="direct_lookup",
                candidate_patient_education_text=TXT[kid], applicability={"all_of": ["confirmed_heart_failure"]},
                limitations=["SYNTHETIC_LIMIT"], deduplication={"canonical_render_key": kid},
                evidence_refs=[{"source_id": "SYN", "locator": {"page": 2}}])


def selected(mid, kids=(), slots=()):
    return {"module_id": mid, "reason": "baseline_applicable", "available_slots": list(slots),
            "direct_candidate_ids": list(kids), "rag_candidate_ids": []}


class EducationGuideGeneratorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "catalog.json"
        self.catalog = dict(APPROVED, version="v4", global_generation_constraints=["SYNTHETIC_GLOBAL"],
            retrieval_policy={"runtime_enabled": True},
            modules=[module("EDU_01a"), module("EDU_03a"),
                     module("EDU_02b", ["confirmed_discharge_medications"]),
                     module("EDU_08a", ["confirmed_followup_appointments", "confirmed_followup_tests"])],
            knowledge_items=[knowledge("KN_001", "EDU_01a"), knowledge("KN_002", "EDU_03a")],
            source_registry=[dict(APPROVED, id="SYN", document="Synthetic source", official_url="https://example.test")])
        self.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True, "direct_lookup_enabled": True,
                "selected": [selected("EDU_01a", ["KN_001"]), selected("EDU_03a", ["KN_002"]),
                             selected("EDU_02b", slots=["confirmed_discharge_medications"]),
                             selected("EDU_08a", slots=["confirmed_followup_appointments", "confirmed_followup_tests"])],
                "emphasis_order": ["EDU_03a", "EDU_01a"]}
        self.context = EducationContextBuilder(self.path).build(
            plan, {"confirmed_heart_failure": True}, CLINICAL,
            required_evidence={"EDU_01a": ["KN_001"], "EDU_03a": ["KN_002"]})
        self.output = {"sections": [
            {"module_id": "EDU_01a", "text": TXT["KN_001"], "evidence_ids": ["KN_001"]},
            {"module_id": "EDU_03a", "text": TXT["KN_002"], "evidence_ids": ["KN_002"]}]}
        self.llm = Mock(spec=["generate"])
        self.llm.generate.return_value = json.dumps(self.output)

    def write_catalog(self):
        self.path.write_text(json.dumps(self.catalog, ensure_ascii=False), encoding="utf-8")

    def generate(self):
        return EducationGuideGenerator(self.path, llm=self.llm).generate(self.context)

    def test_one_call_preserves_order_ids_sources_and_code_owned_clinical_fields(self):
        result = self.generate()
        self.llm.generate.assert_called_once()
        prompt = self.llm.generate.call_args.args[0]
        for token in ("SYNTHETIC_DRUG", "1.25 mg", "2030-05-07", "2030-05-11", "synthetic_test"):
            self.assertNotIn(token, prompt)
        self.assertEqual(result["status"], "draft_requires_clinician_review")
        self.assertFalse(result["patient_release_enabled"])
        self.assertEqual(result["confirmed_clinical_plan"]["discharge_medications"], CLINICAL["confirmed_discharge_medications"])
        self.assertEqual(result["confirmed_clinical_plan"]["followup_appointments"], CLINICAL["confirmed_followup_appointments"])
        self.assertEqual(result["confirmed_clinical_plan"]["followup_tests"], CLINICAL["confirmed_followup_tests"])
        self.assertEqual([row["module_id"] for row in result["sections"]], ["EDU_03a", "EDU_01a"])
        self.assertEqual(result["sections"][0]["evidence_ids"], ["KN_002"])
        self.assertEqual(result["sections"][0]["evidence"][0]["sources"][0]["locator"], {"page": 2})

    def test_missing_required_evidence_and_conflict_block_without_call(self):
        self.context["sections"][0]["missing_evidence_ids"] = ["KN_001"]
        self.assertEqual(self.generate()["reason"], "missing_or_conflicting_required_evidence")
        self.context["sections"][0]["missing_evidence_ids"] = []
        self.context["sections"][0]["evidence_conflicts"] = ["KN_001"]
        self.assertEqual(self.generate()["reason"], "missing_or_conflicting_required_evidence")
        self.llm.generate.assert_not_called()

    def test_approval_and_current_source_are_rechecked(self):
        self.catalog["source_registry"][0]["medical_review_status"] = "not_reviewed"
        self.write_catalog()
        self.assertEqual(self.generate()["reason"], "unapproved_source")
        self.catalog["runtime_use_enabled"] = False
        self.write_catalog()
        self.assertEqual(self.generate()["reason"], "knowledge_catalog_not_approved")
        self.llm.generate.assert_not_called()

    def test_uses_catalog_wording_for_retrieved_evidence(self):
        item = self.catalog["knowledge_items"][0]
        item.update(intended_use_after_approval="rag_detail", candidate_knowledge_summary_ko=TXT["KN_001"])
        self.context["evidence"]["KN_001"].update(method="rag", chunk_id="SYN_CHUNK",
                                                 text="UNVERIFIED_INDEX_WORDING")
        self.write_catalog()
        self.assertEqual(self.generate()["status"], "draft_requires_clinician_review")
        self.assertNotIn("UNVERIFIED_INDEX_WORDING", self.llm.generate.call_args.args[0])

    def test_invalid_model_output_is_blocked_without_retry(self):
        options = [
            ("not json", "invalid_model_output"),
            (dict(self.output, followup_tests=[]), "invalid_model_output"),
            ({"sections": self.output["sections"][:1]}, "missing_model_section"),
            ({"sections": [dict(self.output["sections"][0], evidence_ids=["KN_002"])]}, "invalid_model_evidence"),
            ({"sections": [dict(self.output["sections"][0], text="5mg을 드세요.")]}, "model_supplied_numeric_instruction"),
            ({"sections": [dict(self.output["sections"][0], text="약을 줄이세요.")]}, "model_supplied_medication_change"),
        ]
        for output, reason in options:
            with self.subTest(reason=reason):
                self.llm.reset_mock()
                self.llm.generate.return_value = output if isinstance(output, str) else json.dumps(output)
                self.assertEqual(self.generate(), {"status": "blocked", "reason": reason,
                                                  "patient_release_enabled": False})
                self.llm.generate.assert_called_once()

    def test_ollama_failure_returns_no_partial_draft(self):
        self.llm.generate.side_effect = RuntimeError("synthetic failure")
        self.assertEqual(self.generate()["reason"], "llm_call_failed")
        self.llm.generate.assert_called_once()

    def test_code_only_sections_require_no_llm(self):
        self.context["sections"] = [section for section in self.context["sections"]
                                    if section["module_id"] in {"EDU_02b", "EDU_08a"}]
        result = self.generate()
        self.llm.generate.assert_not_called()
        self.assertEqual(result["sections"], [])
        self.assertEqual(result["confirmed_clinical_plan"]["discharge_medications"],
                         CLINICAL["confirmed_discharge_medications"])


if __name__ == "__main__":
    unittest.main()
