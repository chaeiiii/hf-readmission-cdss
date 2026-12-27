"""Offline tests for the revised internal education bundle."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from build_patient_education_index import build_index
from prepare_knowledge_v5 import SAFE_015
from prepare_knowledge_v5_index import verify_bundle
from run_demo001_education_experiment import (
    EducationEvidencePlanner, ExperimentContext, ExperimentRetriever, SourcePermissions,
    _internal_chunks, plan_internal_education,
)
from patient_education_retriever import _citations


BUNDLE = Path(os.environ.get("HEARTLINK_V5_BUNDLE") or Path(__file__).resolve().parent / "knowledge_v5")


class KnowledgeV5Tests(unittest.TestCase):
    def setUp(self):
        self.permissions = SourcePermissions(BUNDLE / "permissions.json", BUNDLE / "catalog.json", BUNDLE / "chunks.json")
        self.planner = EducationEvidencePlanner(BUNDLE / "catalog.json")
        self.chunks = _internal_chunks(json.loads((BUNDLE / "chunks.json").read_bytes()))

    def plan(self, diet=None, fluid=None, probability=0.6):
        patient = {"subject_id": "SYN", "hadm_id": "SYN-A"}
        prediction = dict(patient, readmission_probability=probability)
        discharge = dict(patient, synthetic_test_only=True, patient_release_enabled=False,
                         confirmed_facts={"confirmed_heart_failure": True, "confirmed_positive_fluid_limit": True},
                         confirmed_data={"confirmed_diet_instructions": diet, "confirmed_fluid_instructions": fluid})
        return plan_internal_education(self.planner, self.permissions, patient, prediction, discharge)

    def test_artifacts_and_safe_015(self):
        path, count = verify_bundle(BUNDLE)
        self.assertEqual(path, BUNDLE / "chunks.json")
        self.assertEqual(count, len(self.chunks))
        ids = {row["knowledge_id"] for row in self.chunks}
        self.assertFalse(SAFE_015 & ids)
        self.assertFalse(self.planner.planner.knowledge["KN_026"]["patient_generation_allowed_after_review"])

    def test_index_checks_permissions_and_output_before_loading_encoder(self):
        with TemporaryDirectory() as existing:
            with self.assertRaisesRegex(ValueError, "verify source permissions"):
                build_index(BUNDLE / "chunks.json", existing, internal_education_approved=True)
            with self.assertRaises(FileExistsError):
                build_index(BUNDLE / "chunks.json", existing, internal_education_approved=True,
                            verified_internal_v5=True)

    def test_confirmed_fluid_and_required_objectives(self):
        for probability in (0.1, 0.6):
            absent, facts, _ = self.plan(probability=probability)
            self.assertFalse(facts["confirmed_positive_fluid_limit"])
            self.assertNotIn("EDU_06b", absent["queries"])
            present, facts, _ = self.plan(fluid={"daily_limit_ml": 1200, "instructions": "섭취량 기록"},
                                         probability=probability)
            self.assertTrue(facts["confirmed_positive_fluid_limit"])
            self.assertEqual(set(present["required_evidence"]["EDU_06b"]), {"KN_071", "KN_072"})
            self.assertEqual(present["queries"]["EDU_06b"][0]["objective_id"], "EDU_06b.KN_089")
            self.assertIn("KN_040", present["required_evidence"]["EDU_05a"])

    def test_meal_query_selects_one_optional_evidence_without_changing_required(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "metadata.json").write_text(json.dumps(self.chunks), encoding="utf-8")
            retriever = ExperimentRetriever(root, self.chunks, self.permissions, device="cpu")
            retriever.metadata = self.chunks
            context = ExperimentContext(BUNDLE / "catalog.json", self.permissions, retriever)
            compared = []

            def fake_search(query, metadata, eligible, top_k):
                wanted = "KN_087" if "국물" in query else "KN_086"
                ranked = sorted(eligible, key=lambda i: metadata[i]["knowledge_id"] != wanted)
                return [{"knowledge_id": metadata[i]["knowledge_id"], "similarity": 0.8,
                         "sources": _citations(metadata[i])} for i in ranked[:top_k]]

            for diet, wanted in (("국물 섭취를 줄이기", "KN_087"),
                                 ("포장식품 영양표시 확인", "KN_086")):
                plan, facts, data = self.plan(diet=diet)
                compared.append(plan["required_evidence"]["EDU_05a"])
                with patch.object(retriever, "_search_index", side_effect=fake_search) as search:
                    result = self.planner.build_context(plan, facts, data, builder=context)
                self.assertEqual(set(result["evidence"]) & {"KN_086", "KN_087"}, {wanted})
                self.assertTrue(any({self.chunks[i]["knowledge_id"] for i in call.args[2]}
                                    == {"KN_086", "KN_087"} for call in search.call_args_list))
            self.assertEqual(compared[0], compared[1])


if __name__ == "__main__":
    unittest.main()
