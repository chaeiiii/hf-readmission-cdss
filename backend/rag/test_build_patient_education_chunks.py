"""Synthetic-only tests; no clinical source or project data is loaded."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_patient_education_chunks import OFFLINE_FLAGS, V3_EDUCATION, build_chunks, write_chunks


def fixture():
    items = []
    for n in range(1, 55):
        items.append({
            "id": f"KN_{n:03d}", "title": "합성 지식",
            "intended_use_after_approval": "direct_lookup" if n <= 22 else "rag_detail",
            "candidate_knowledge_summary_ko": f"합성 설명 {n}",
            "canonical_owner_module_id": "TEST_MODULE", "related_module_ids": ["TEST_MODULE"],
            "applicability": {"all_of": ["synthetic_confirmed_condition"], "inherits_module_conditions": True},
            "limitations": ["합성 제한을 보존한다."],
            "evidence_refs": [{"source_id": "TEST_SOURCE", "locator": {"pdf_pages": [3]}}],
            "source_licensing_status": "unverified_for_AI_ingestion", "medical_review_status": "not_reviewed",
        })
    return {"version": "synthetic", "knowledge_items": items,
            "modules": [{"id": "TEST_MODULE", "applicability": {"any_of": ["confirmed_test_plan"]}}],
            "source_registry": [{"id": "TEST_SOURCE", "source_licensing_status": "unverified_for_AI_ingestion"}]}


def v4_fixture():
    data = fixture()
    data["version"] = "v3"
    with patch.dict("build_patient_education_chunks.V2_EDUCATION_REVISIONS", {}, clear=True):
        baseline = build_chunks(data, version="v2")
    data["version"] = "v4"
    data["v4_source_conflicts"] = [{"id": "CONFLICT_SYNTHETIC", "body": "review only"}]
    for number in range(55, 83):
        kid = f"KN_{number:03d}"
        item = deepcopy(data["knowledge_items"][0])
        item.update(id=kid, introduced_in_version="v4",
                    intended_use_after_approval="rag_detail" if kid in V3_EDUCATION else "direct_lookup")
        data["knowledge_items"].append(item)
    return data, baseline


class ChunkTests(unittest.TestCase):
    def test_counts_and_explicit_conflict_exclusion(self):
        result = build_chunks(fixture())
        self.assertEqual(result["counts"], {"input_knowledge": 54, "rag_candidates": 32,
                         "direct_lookup_excluded": 22, "chunks": 31, "review_only_excluded": 1})
        self.assertNotIn("KN_042", {c["knowledge_id"] for c in result["chunks"]})

    def test_id_stability_and_input_immutability(self):
        data = fixture()
        before = deepcopy(data)
        result = build_chunks(data)
        self.assertEqual(data, before)
        data["knowledge_items"].reverse()
        self.assertEqual(result, build_chunks(data))
        self.assertEqual(result["chunks"][0]["chunk_id"], "PE_KN_023_v1")

    def test_conditions_locators_and_limits_are_preserved(self):
        data = fixture()
        chunk = build_chunks(data)["chunks"][0]
        self.assertEqual(chunk["applicability"]["all_of"], ["synthetic_confirmed_condition"])
        self.assertEqual(chunk["module_applicability"]["TEST_MODULE"]["any_of"], ["confirmed_test_plan"])
        self.assertEqual(chunk["evidence_refs"][0]["locator"]["pdf_pages"], [3])
        self.assertIn("합성 제한을 보존한다.", chunk["body"])
        chunk["evidence_refs"][0]["locator"]["pdf_pages"].append(4)
        self.assertEqual(data["knowledge_items"][22]["evidence_refs"][0]["locator"]["pdf_pages"], [3])

    def test_export_never_enables_embedding_or_runtime(self):
        data = fixture()
        for item in data["knowledge_items"]:
            item.update(runtime_use_enabled=True, ingestion_enabled=True, embedding_enabled=True)
        result = build_chunks(data)
        for record in [result] + result["chunks"]:
            for key in ["runtime_use_enabled", "ingestion_enabled", "embedding_enabled", "embedding_created", "patient_release_enabled"]:
                self.assertIs(record[key], False)

    def test_additional_review_only_items_are_excluded(self):
        for flag, value in [("review_only_conflict_record", True),
                            ("patient_generation_allowed_after_review", False),
                            ("intended_retrieval_audience", "clinician_review_only")]:
            with self.subTest(flag=flag):
                data = fixture()
                data["knowledge_items"][22][flag] = value
                self.assertEqual(build_chunks(data)["counts"]["chunks"], 30)

    def test_invalid_candidate_fails_closed(self):
        for field, value in [("candidate_knowledge_summary_ko", " "), ("evidence_refs", []),
                             ("related_module_ids", ["UNKNOWN"]), ("applicability", None),
                             ("intended_use_after_approval", "unknown")]:
            with self.subTest(field=field):
                data = fixture()
                data["knowledge_items"][22][field] = value
                with self.assertRaises(ValueError):
                    build_chunks(data)

    def test_duplicate_and_missing_source_rejected(self):
        data = fixture()
        data["knowledge_items"].append(deepcopy(data["knowledge_items"][0]))
        with self.assertRaises(ValueError):
            build_chunks(data)
        data = fixture()
        data["source_registry"] = []
        with self.assertRaises(ValueError):
            build_chunks(data)

    def test_file_output_preserves_inputs_and_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "input.json", Path(tmp) / "output.json"
            src.write_text(json.dumps(fixture(), ensure_ascii=False), encoding="utf-8")
            before = src.read_bytes()
            result = write_chunks(src, dst)
            self.assertEqual(json.loads(dst.read_text(encoding="utf-8")), result)
            self.assertEqual(src.read_bytes(), before)
            previous = dst.read_bytes()
            with self.assertRaises(FileExistsError):
                write_chunks(src, dst)
            self.assertEqual(dst.read_bytes(), previous)
            with self.assertRaises(ValueError):
                write_chunks(src, src)
            self.assertEqual(src.read_bytes(), before)

    def test_count_mismatch_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "input.json", Path(tmp) / "output.json"
            data = fixture()
            data["knowledge_items"].pop()
            src.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                write_chunks(src, dst)
            self.assertFalse(dst.exists())

    def test_v2_separates_embedding_text_and_preserves_unedited_chunk(self):
        data = fixture()
        data["version"] = "v3"
        original = build_chunks(data)
        with patch.dict("build_patient_education_chunks.V2_EDUCATION_REVISIONS",
                        {"KN_024": ("합성 제목 보완", "합성 본문 보완.")}, clear=True):
            revised = build_chunks(data, version="v2")
        unchanged, edited = revised["chunks"][:2]
        self.assertEqual(revised["embedding_text_field"], "embedding_text")
        self.assertEqual(unchanged.pop("embedding_text"), "합성 지식\n\n합성 설명 23")
        self.assertEqual(unchanged, original["chunks"][0])
        self.assertEqual(edited["embedding_text"], "합성 제목 보완\n\n합성 본문 보완.")
        for key in ("chunk_id", "applicability", "limitations", "generation_constraints",
                    "evidence_refs", "source_records", "medical_review_status", "review_status"):
            self.assertEqual(edited[key], original["chunks"][1][key])

    def test_v2_stays_offline_and_excludes_review_only_records(self):
        data = fixture()
        data["version"] = "v3"
        with patch.dict("build_patient_education_chunks.V2_EDUCATION_REVISIONS", {}, clear=True):
            result = build_chunks(data, version="v2")
        self.assertEqual(result["counts"]["chunks"], 31)
        self.assertNotIn("KN_042", {chunk["knowledge_id"] for chunk in result["chunks"]})
        for record in [result] + result["chunks"]:
            for flag in ("embedding_enabled", "embedding_created", "ingestion_enabled",
                         "runtime_use_enabled", "patient_release_enabled"):
                self.assertIs(record[flag], False)

    def test_v2_rejects_other_input_versions(self):
        with self.assertRaises(ValueError):
            build_chunks(fixture(), version="v2")

    def test_v3_preserves_baseline_and_adds_every_eligible_knowledge_item(self):
        data, baseline = v4_fixture()
        existing_chunk = deepcopy(baseline["chunks"][0])
        data["knowledge_items"][22]["evidence_refs"].append(
            {"source_id": "TEST_SOURCE", "locator": {"pdf_pages": [4]}})
        result = build_chunks(data, version="v3", baseline=baseline)
        self.assertEqual(result["chunks"][:31], baseline["chunks"])
        self.assertEqual(result["chunks"][0], existing_chunk)
        self.assertEqual(result["counts"], dict(input_knowledge=82, rag_candidates=43,
            direct_lookup_excluded=39, chunks=42, review_only_excluded=1, retained_chunks=31,
            new_chunks=11, separate_review_records_excluded=1))
        new_chunks = result["chunks"][31:]
        self.assertEqual({row["knowledge_id"] for row in new_chunks}, set(V3_EDUCATION))
        self.assertEqual(len({row["chunk_id"] for row in result["chunks"]}), 42)
        self.assertEqual(result["excluded_review_record_ids"], ["CONFLICT_SYNTHETIC"])
        self.assertIn({"knowledge_id": "KN_042", "reason": "review_only_not_for_generation"},
                      result["excluded_items"])
        for row in new_chunks:
            self.assertTrue(row["embedding_text"].endswith(V3_EDUCATION[row["knowledge_id"]]))
            self.assertNotIn(row["limitations"][0], row["embedding_text"])
        for row in [result, *result["chunks"]]:
            self.assertTrue(all(row[flag] is False for flag in OFFLINE_FLAGS))

    def test_v3_blocks_duplicate_ids_missing_chunks_and_invalid_sources(self):
        def duplicate(data, baseline):
            baseline["chunks"].append(deepcopy(baseline["chunks"][0]))

        def missing_baseline(data, baseline):
            baseline["chunks"].pop()

        def missing_new(data, baseline):
            data["knowledge_items"] = [row for row in data["knowledge_items"] if row["id"] != "KN_065"]

        def unknown_source(data, baseline):
            item = next(row for row in data["knowledge_items"] if row["id"] == "KN_065")
            item["evidence_refs"][0]["source_id"] = "UNKNOWN"

        def invalid_baseline_source(data, baseline):
            baseline["chunks"][0]["source_records"][0]["id"] = "UNKNOWN"

        def enabled_baseline(data, baseline):
            baseline["chunks"][0]["embedding_enabled"] = True

        for mutation, message in [
            (duplicate, "duplicate baseline"),
            (missing_baseline, "Missing baseline"),
            (missing_new, "missing a baseline or reviewed"),
            (unknown_source, "Unknown source"),
            (invalid_baseline_source, "Invalid baseline source"),
            (enabled_baseline, "unapproved and offline"),
        ]:
            with self.subTest(mutation=mutation.__name__):
                data, baseline = v4_fixture()
                mutation(data, baseline)
                with self.assertRaisesRegex(ValueError, message):
                    build_chunks(data, version="v3", baseline=baseline)

    def test_v3_export_rejects_unexpected_count_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, previous, dst = (Path(tmp) / n for n in ("input.json", "baseline.json", "output.json"))
            data, baseline = v4_fixture()
            previous.write_text(json.dumps(baseline), encoding="utf-8")
            removed = data["knowledge_items"].pop(0)
            src.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected candidate counts"):
                write_chunks(src, dst, version="v3", baseline_path=previous)
            self.assertFalse(dst.exists())
            data["knowledge_items"].append(removed)
            src.write_text(json.dumps(data), encoding="utf-8")
            result = write_chunks(src, dst, version="v3", baseline_path=previous)
            self.assertEqual(result, json.loads(dst.read_text(encoding="utf-8")))
            before = dst.read_bytes()
            with self.assertRaises(FileExistsError):
                write_chunks(src, dst, version="v3", baseline_path=previous)
            self.assertEqual(dst.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
