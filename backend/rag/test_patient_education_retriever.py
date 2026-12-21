"""Exercise the retriever with synthetic metadata and an isolated FAISS index."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import faiss
import numpy as np

from build_patient_education_index import BGE_CONFIG, build_index
from patient_education_retriever import PatientEducationRetriever


MODULE = "EDU_09b"
FACTS = {"confirmed_heart_failure": True, "confirmed_ckd": True, "confirmed_ckd_education_need": True}
APPROVED = {"source_licensing_status": "approved_for_AI_ingestion", "medical_review_status": "approved",
            "ingestion_enabled": True, "runtime_use_enabled": True}


def candidate(kid, copy_number=1):
    evidence = {"source_id": "TEST", "locator": {"section": f"Demo {copy_number}"}}
    return dict(APPROVED, knowledge_id=kid, chunk_id=f"{kid}_test_{copy_number}", embedding_enabled=True,
                review_status="approved", module_ids=[MODULE],
                applicability={"all_of": ["confirmed_heart_failure"]},
                module_applicability={MODULE: {"all_of": ["confirmed_ckd"]}},
                evidence_refs=[evidence, deepcopy(evidence)],
                source_records=[dict(APPROVED, id="TEST", document="Synthetic document",
                                     official_url="https://example.test/source")])


class PatientEducationRetrieverTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.retriever = PatientEducationRetriever(self.path, encoder="e5")
        self.plan = {"rag_search_enabled": True, "runtime_use_enabled": True,
                     "selected": [{"module_id": MODULE, "rag_allowed_by_module_policy": True,
                                   "direct_candidate_ids": ["KN_006"],
                                   "rag_candidate_ids": ["KN_001", "KN_002", "KN_003", "KN_004",
                                                         "KN_006", "KN_007", "KN_042", "KN_001"]}]}

    def search(self, **options):
        return self.retriever.search(self.plan, MODULE, "synthetic topic", **options)

    def write_index(self):
        other_module = dict(candidate("KN_007"), module_ids=["EDU_05a"])
        unapproved_source = candidate("KN_004")
        unapproved_source["source_records"][0]["runtime_use_enabled"] = False
        requires_dialysis = dict(candidate("KN_003"),
                                 applicability={"all_of": ["confirmed_heart_failure", "confirmed_dialysis_status"]})
        rows = [candidate("KN_005"), candidate("KN_001"), candidate("KN_001", 2), candidate("KN_002"),
                requires_dialysis, unapproved_source, candidate("KN_006"), other_module, candidate("KN_042")]
        (self.path / "metadata.json").write_text(json.dumps(rows), encoding="utf-8")
        vectors = np.array([[1, 0], [.8, .6], [.6, .8], [0, 1]] + [[1, 0]] * 5, dtype="float32")
        index = faiss.IndexFlatIP(2)
        index.add(vectors)
        faiss.write_index(index, str(self.path / "documents.faiss"))

    def test_direct_lookup_and_offline_plan_skip_before_index_access(self):
        self.assertEqual(self.search(direct_sufficient=True)["reason"], "direct_lookup_sufficient")
        self.assertEqual(self.search()["reason"], "direct_lookup_sufficiency_unconfirmed")
        self.plan["status"] = "offline_candidates_only"
        self.assertEqual(self.search(direct_sufficient=False)["reason"], "plan_search_disabled")

    def test_only_eligible_row_ids_are_sent_to_faiss_and_hits_are_unique(self):
        self.write_index()
        with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]) as encode:
            with patch.object(self.retriever, "_search_index", wraps=self.retriever._search_index) as search_index:
                result = self.search(confirmed_facts=FACTS, direct_sufficient=False, top_k=2)
        self.assertEqual(search_index.call_args.args[2], [1, 2, 3])
        encode.assert_called_once_with("synthetic topic")
        self.assertEqual(result["status"], "ok")
        self.assertEqual([hit["knowledge_id"] for hit in result["hits"]], ["KN_001", "KN_002"])
        self.assertAlmostEqual(result["hits"][0]["similarity"], .8)
        self.assertEqual(result["hits"][0]["sources"], [{"source_id": "TEST", "document": "Synthetic document",
            "official_url": "https://example.test/source", "locator": {"section": "Demo 1"}}])

    def test_missing_confirmations_prevent_vector_search(self):
        self.write_index()
        with patch.object(self.retriever, "_search_index") as search_index:
            for facts in ({}, dict(FACTS, confirmed_ckd=False), dict(FACTS, confirmed_ckd_education_need=False)):
                self.assertEqual(self.search(confirmed_facts=facts, direct_sufficient=False)["reason"],
                                 "no_approved_applicable_candidates")
        search_index.assert_not_called()

    def test_missing_index_and_encoding_failure_return_empty_results(self):
        self.assertEqual(self.search(direct_sufficient=False)["reason"], "index_not_found")
        self.write_index()
        with patch.object(self.retriever, "_encode_query", side_effect=RuntimeError("synthetic failure")):
            result = self.search(confirmed_facts=FACTS, direct_sufficient=False)
        self.assertEqual(result, {"status": "failed", "reason": "search_failed", "hits": []})

    def test_module_policy_and_empty_candidates_skip(self):
        row = self.plan["selected"][0]
        row["rag_allowed_by_module_policy"] = False
        self.assertEqual(self.search(direct_sufficient=False)["reason"], "module_search_disabled")
        row["rag_allowed_by_module_policy"] = True
        row["rag_candidate_ids"] = ["KN_042", "KN_006"]
        self.assertEqual(self.search(direct_sufficient=False)["reason"], "no_rag_candidates")

    def test_bge_builder_and_query_use_same_model_flags_normalization_and_manifest(self):
        self.write_index()
        legacy = (self.path / "documents.faiss").read_bytes()
        rows = [dict(candidate(kid), embedding_text="document " + kid, generation_constraints={}, limitations=[])
                for kid in ("KN_001", "KN_002")]
        input_file = self.path / "approved.json"
        input_file.write_text(json.dumps(dict(APPROVED, artifact_type="patient_education_review_chunks",
                                             version="v3", embedding_enabled=True, chunks=rows)), encoding="utf-8")
        bge_dir = self.path / "bge"
        docs = np.zeros((2, BGE_CONFIG["dimension"]), dtype=np.float32)
        docs[0, 0], docs[1, 1] = 5, 3
        model = Mock()
        model.encode.side_effect = [{"dense_vecs": docs}, {"dense_vecs": docs[:1]}]
        factory = Mock(return_value=model)
        snapshot = Mock(return_value="/synthetic/model")
        with patch.dict(sys.modules, {
            "FlagEmbedding": SimpleNamespace(BGEM3FlagModel=factory),
            "huggingface_hub": SimpleNamespace(snapshot_download=snapshot),
        }):
            self.assertEqual(build_index(input_file, bge_dir, device="cuda:0"), 2)
            retriever = PatientEducationRetriever(bge_dir, device="cuda:0")
            result = retriever.search(self.plan, MODULE, "synthetic topic",
                                      confirmed_facts=FACTS, direct_sufficient=False)
        self.assertEqual([hit["knowledge_id"] for hit in result["hits"]], ["KN_001"])
        self.assertAlmostEqual(result["hits"][0]["similarity"], 1.0)
        flags = dict(max_length=512, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        model.encode.assert_any_call(["document KN_001", "document KN_002"], **flags)
        model.encode.assert_any_call(["synthetic topic"], **flags)
        self.assertEqual(snapshot.call_count, 2)
        self.assertTrue(all(call.kwargs["revision"] == BGE_CONFIG["revision"] for call in snapshot.call_args_list))
        self.assertEqual((self.path / "documents.faiss").read_bytes(), legacy)
        manifest_path = bge_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["encoder"], BGE_CONFIG)
        manifest["encoder"]["revision"] = "different"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(retriever, "_encode_query") as encode:
            result = retriever.search(self.plan, MODULE, "synthetic topic", confirmed_facts=FACTS, direct_sufficient=False)
        encode.assert_not_called()
        self.assertEqual(result["reason"], "incompatible_index_manifest")

    def test_internal_bge_index_is_separate_and_blocked_in_runtime(self):
        rows = [{"chunk_id": f"SYN_{i}", "knowledge_id": f"SYN_{i}", "embedding_text": "synthetic only",
                 "patient_release_enabled": False} for i in range(42)]
        doc = {"artifact_type": "patient_education_review_chunks", "version": "v3",
               "patient_release_enabled": False, "runtime_use_enabled": False,
               "source_licensing_status": "unverified_for_AI_ingestion", "medical_review_status": "not_reviewed",
               "chunks": rows}
        input_file, output = self.path / "internal.json", self.path / "internal_index"
        input_file.write_text(json.dumps(doc), encoding="utf-8")
        with patch("build_patient_education_index.DenseEncoder") as encoder:
            with self.assertRaisesRegex(ValueError, "No approved"):
                build_index(input_file, output)
            encoder.assert_not_called()
            vectors = np.zeros((42, BGE_CONFIG["dimension"]), dtype=np.float32)
            vectors[:, 0] = 1
            encoder.return_value.encode.return_value = vectors
            self.assertEqual(build_index(input_file, output, internal_education_approved=True), 42)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["purpose"], "internal_education_only")
        self.assertFalse(manifest["patient_release_enabled"])
        self.assertEqual(manifest["medical_review_status"], "not_reviewed")
        for kind in ("bge-m3", "e5"):
            retriever = PatientEducationRetriever(output, encoder=kind)
            with patch.object(retriever, "_encode_query") as encode:
                result = retriever.search(self.plan, MODULE, "synthetic topic", confirmed_facts=FACTS,
                                          direct_sufficient=False)
            encode.assert_not_called()
            self.assertEqual(result["reason"], "index_internal_only")

    def test_legacy_e5_index_preserves_prefixes(self):
        row = dict(candidate("KN_001"), embedding_text="legacy document", generation_constraints={}, limitations=[])
        source, output = self.path / "e5.json", self.path / "legacy_index"
        source.write_text(json.dumps(dict(APPROVED, artifact_type="patient_education_review_chunks",
                                         version="v2", embedding_enabled=True, chunks=[row])), encoding="utf-8")
        model = Mock()
        model.encode.return_value = [[2, 0]]
        with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(
            SentenceTransformer=Mock(return_value=model),
        )}):
            self.assertEqual(build_index(source, output, encoder="e5"), 1)
            result = PatientEducationRetriever(output, encoder="e5").search(
                self.plan, MODULE, "legacy query", confirmed_facts=FACTS, direct_sufficient=False)
        self.assertEqual(result["status"], "ok")
        model.encode.assert_any_call(["passage: legacy document"], normalize_embeddings=True)
        model.encode.assert_any_call(["query: legacy query"], normalize_embeddings=True)
        self.assertFalse((output / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
