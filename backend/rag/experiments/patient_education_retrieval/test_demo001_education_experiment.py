"""Exercise the experiment using mocked inference and immutable input fixtures."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from run_demo001_education_experiment import (
    BGE_CONFIG, BGE_INPUT, CASE_DIR, DEFAULT_MODULES, SCOPE, ExperimentContext, ExperimentGenerator,
    ExperimentRetriever, TimedReview, SYNTHETIC_RESTRICTIONS, SYNTHETIC_SCOPE,
    SourcePermissions, load_fixture_inputs, read, run, run_inputs,
)
from education_planner import EducationPlanner
from prepare_synthetic_source_permissions import derive_permissions
from test_education_context_builder import DATA, FACTS, MID, MODULE_RULES, TEST_SOURCE, knowledge, module


class DemoExperimentTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.temp = Path(workspace.name)

    def permissions(self, modules, sources, *, scope=SCOPE):
        path = self.temp / "grants.json"
        hashes = SourcePermissions(None, modules, BGE_INPUT).artifacts
        flags = SYNTHETIC_RESTRICTIONS if scope == SYNTHETIC_SCOPE else {}
        path.write_text(json.dumps({"scope": scope, **hashes, **flags, "sources": sources}), encoding="utf-8")
        return path

    def test_no_permission_blocks_all_live_search_and_generation(self):
        factory = Mock()
        report = run(CASE_DIR, DEFAULT_MODULES, BGE_INPUT, self.temp, llm_factory=factory)
        factory.assert_not_called()
        self.assertEqual(report["status"], "blocked_no_permitted_complete_education")
        inventory = report["evidence_inventory"]
        self.assertEqual(sum(row["method"] == "direct_lookup" for row in inventory), 40)
        self.assertEqual(sum(row["method"] == "rag_detail" for row in inventory), 42)
        self.assertTrue(all(row["withheld_reasons"] for row in inventory))
        reasons = {reason["reason"] for row in inventory for reason in row["withheld_reasons"]}
        self.assertEqual(reasons, {"internal_use_permission_unverified"})
        self.assertEqual(len(report["education_categories"]), 11)
        self.assertTrue(report["withheld_modules"])
        self.assertFalse(report["retrieval_trace"])
        self.assertFalse(report["patient_release_enabled"])
        self.assertIsNone(report["generated_draft"])
        self.assertEqual(report["internal_diagnostics"], {"generation_failures": [], "semantic_evaluation_failures": []})
        self.assertTrue(report["confirmed_clinical_plan"]["discharge_medications"])
        self.assertTrue(any(row["outcome"] == "medical_review_hold" for row in report["objective_validation"]))

    def test_object_run_matches_prepare_only_file_wrapper(self):
        inputs = load_fixture_inputs(extended=True)
        original = deepcopy(inputs)
        expected = run(CASE_DIR, DEFAULT_MODULES, BGE_INPUT, self.temp, prepare_only=True)
        factory = Mock()
        with patch("run_demo001_education_experiment.load_fixture_inputs",
                   side_effect=AssertionError("unexpected fixture load")), \
                patch("run_demo001_education_experiment.read", wraps=read) as artifact_read:
            result = run_inputs(*inputs, index=self.temp, prepare_only=True, llm_factory=factory)
        factory.assert_not_called()
        artifact_read.assert_called_once_with(BGE_INPUT)
        self.assertEqual(inputs, original)
        self.assertEqual(result.keys(), expected.keys())
        self.assertEqual(result["timings_ms"].keys(), expected["timings_ms"].keys())
        self.assertEqual({key: value for key, value in result.items() if key != "timings_ms"},
                         {key: value for key, value in expected.items() if key != "timings_ms"})
        self.assertTrue(result["synthetic_test_only"])
        self.assertFalse(result["runtime_use_enabled"])
        self.assertFalse(result["patient_release_enabled"])

    def test_object_run_accepts_another_matching_synthetic_encounter(self):
        inputs = load_fixture_inputs(extended=True)
        for document in inputs:
            document.update(subject_id="CASE-SYN-27", hadm_id="VISIT-SYN-42")
        factory = Mock()
        report = run_inputs(*inputs, index=self.temp, prepare_only=True, llm_factory=factory)
        self.assertEqual((report["case_id"], report["subject_id"], report["hadm_id"]),
                         ("CASE-SYN-27", "CASE-SYN-27", "VISIT-SYN-42"))
        self.assertTrue(report["synthetic_test_only"])
        self.assertFalse(report["runtime_use_enabled"])
        self.assertFalse(report["patient_release_enabled"])
        factory.assert_not_called()

    def test_object_run_rejects_unmatched_ids_before_search_or_generation(self):
        for field in ("subject_id", "hadm_id"):
            with self.subTest(field=field):
                inputs = load_fixture_inputs(extended=True)
                inputs[1][field] = "OTHER"
                factory = Mock()
                with patch.object(ExperimentRetriever, "search") as search, \
                        self.assertRaisesRegex(ValueError, "IDs do not match"):
                    run_inputs(*inputs, index=self.temp, llm_factory=factory)
                search.assert_not_called()
                factory.assert_not_called()

    def test_existing_grants_do_not_extend_to_another_subject(self):
        inputs = load_fixture_inputs(extended=True)
        for document in inputs:
            document["subject_id"] = "CASE-SYN-27"
        source_id = read(DEFAULT_MODULES)["source_registry"][0]["id"]
        permissions = self.permissions(DEFAULT_MODULES, [{
            "source_id": source_id, "permission_reference": "Synthetic unit test only",
            "permissions": ["direct_lookup", "local_llm_generation"],
        }])
        factory = Mock()
        with patch.object(ExperimentRetriever, "search") as search, \
                self.assertRaisesRegex(ValueError, "limited to the DEMO-001 experiment"):
            run_inputs(*inputs, index=self.temp, permission_path=permissions, llm_factory=factory)
        search.assert_not_called()
        factory.assert_not_called()

    def test_synthetic_scope_permits_other_subjects_with_protected_flags(self):
        inputs = load_fixture_inputs(extended=True)
        for document in inputs:
            document.update(subject_id="TEST-S5-02", hadm_id="TEST-VISIT-02")
        source_id = read(DEFAULT_MODULES)["source_registry"][0]["id"]
        permissions = self.permissions(DEFAULT_MODULES, [{
            "source_id": source_id, "permission_reference": "Synthetic unit test only",
            "permissions": ["direct_lookup", "local_llm_generation"],
        }], scope=SYNTHETIC_SCOPE)
        factory = Mock()
        report = run_inputs(*inputs, index=self.temp, permission_path=permissions, prepare_only=True, llm_factory=factory)
        self.assertEqual(report["scope"], SYNTHETIC_SCOPE)
        self.assertTrue(report["synthetic_test_only"])
        self.assertFalse(report["runtime_use_enabled"])
        self.assertFalse(report["patient_release_enabled"])
        inputs[2]["synthetic_test_only"] = False
        with self.assertRaisesRegex(ValueError, "internal synthetic"):
            run_inputs(*inputs, index=self.temp, permission_path=permissions, llm_factory=factory)
        inputs[2]["synthetic_test_only"] = True
        inputs[2]["patient_release_enabled"] = True
        with self.assertRaisesRegex(ValueError, "internal synthetic"):
            run_inputs(*inputs, index=self.temp, permission_path=permissions, llm_factory=factory)
        factory.assert_not_called()

    def test_synthetic_permission_requires_explicit_flags_and_both_hashes(self):
        permissions = self.permissions(DEFAULT_MODULES, [], scope=SYNTHETIC_SCOPE)
        baseline = read(permissions)
        for key, invalid in (
                ("scope", "unknown_scope"),
                ("chunks_sha256", "stale"),
                ("catalog_sha256", "stale"),
                ("synthetic_test_only", False),
                ("runtime_use_enabled", True),
                ("patient_release_enabled", True),
                ("external_distribution_enabled", True),
                ("external_distribution_enabled", None)):
            with self.subTest(key=key, invalid=invalid):
                record = dict(baseline)
                if invalid is None:
                    del record[key]
                else:
                    record[key] = invalid
                permissions.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaises(ValueError):
                    SourcePermissions(permissions, DEFAULT_MODULES, BGE_INPUT)

    def test_derivation_preserves_the_21_grants_and_legacy_file(self):
        registry = read(DEFAULT_MODULES)["source_registry"]
        grants = [
            {"source_id": row["id"], "permission_reference": f"Mock documented grant {index}",
             "permissions": ["direct_lookup" if index % 2 else "rag_search", "local_llm_generation"]}
            for index, row in enumerate(registry)
        ]
        legacy = self.permissions(DEFAULT_MODULES, grants)
        legacy_record = read(legacy)
        legacy_record["catalog_sha256"] = "prior-artifact"
        legacy.write_text(json.dumps(legacy_record), encoding="utf-8")
        original = legacy.read_bytes()
        output = self.temp / "new_permissions.json"
        hashes = derive_permissions(legacy, DEFAULT_MODULES, BGE_INPUT, output)
        self.assertEqual(hashes, SourcePermissions(None, DEFAULT_MODULES, BGE_INPUT).artifacts)
        self.assertEqual(read(output), {"scope": SYNTHETIC_SCOPE, **SYNTHETIC_RESTRICTIONS,
                                        **hashes, "sources": grants})
        self.assertEqual(len(SourcePermissions(output, DEFAULT_MODULES, BGE_INPUT).grants), 21)
        with self.assertRaises(FileExistsError):
            derive_permissions(legacy, DEFAULT_MODULES, BGE_INPUT, output)
        self.assertEqual(legacy.read_bytes(), original)
        legacy.write_text(json.dumps(dict(legacy_record, sources=grants[:-1])), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "21 existing source grants"):
            derive_permissions(legacy, DEFAULT_MODULES, BGE_INPUT, self.temp / "incomplete.json")
        self.assertFalse((self.temp / "incomplete.json").exists())

    def test_mock_generation_and_review_use_only_synthetic_permitted_evidence(self):
        modules = self.temp / "modules.json"
        catalog = read(DEFAULT_MODULES)
        source_id = "SRC_SYNTHETIC_APPROVED_FOR_TEST"
        citation = {"source_id": source_id, "locator": {"section": "Synthetic example"}}
        text = "궁금한 점은 의료진에게 물어보세요."
        item = next(row for row in catalog["knowledge_items"] if row["id"] == "KN_037")
        item.update(evidence_refs=[citation], candidate_patient_education_text=text)
        catalog["source_registry"].append({"id": source_id, "document": "Synthetic example",
                                           "runtime_use_enabled": False})
        modules.write_text(json.dumps(catalog), encoding="utf-8")
        permissions = self.permissions(modules, [{
            "source_id": source_id, "permission_reference": "Synthetic unit test only",
            "permissions": ["direct_lookup", "local_llm_generation"],
        }], scope=SYNTHETIC_SCOPE)
        llm = Mock()
        llm.generate.side_effect = [
            json.dumps({"sections": [{"module_id": "EDU_01a", "text": f"{text} {text}",
                                      "evidence_ids": ["KN_037"]}]}),
            json.dumps({"sections": [{"module_id": "EDU_01a", "keep_sentence_indices": [1]}]}),
            json.dumps({"verdict": "supported", "supported_evidence_ids": ["KN_037"]}),
        ]
        generate = ExperimentGenerator.generate
        review = TimedReview.review
        inputs = load_fixture_inputs(extended=True)
        for document in inputs:
            document.update(subject_id="TEST-S5-03", hadm_id="TEST-VISIT-03")

        def diagnostic_generation(generator, context, *, diagnostics):
            diagnostics.append({"generated_text": "mock rejected text", "scoped_evidence_text": "mock source",
                                "reason": "medication_text_outside_scoped_evidence"})
            return generate(generator, context, diagnostics=diagnostics)

        def diagnostic_review(workflow, draft, context, *, prediction, diagnostics):
            self.assertIs(prediction, inputs[1])
            diagnostics.append({"reason": "mock semantic failure"})
            return review(workflow, draft, context, prediction=prediction, diagnostics=diagnostics)

        with patch.object(ExperimentGenerator, "generate", diagnostic_generation), \
                patch.object(TimedReview, "review", diagnostic_review):
            report = run_inputs(*inputs, modules=modules, index=self.temp, permission_path=permissions,
                                llm_factory=lambda: llm)
        diagnostics = report.pop("internal_diagnostics")
        self.assertEqual(diagnostics["generation_failures"][0]["generated_text"], "mock rejected text")
        self.assertEqual(diagnostics["semantic_evaluation_failures"][0]["reason"], "mock semantic failure")
        self.assertNotIn("mock rejected text", json.dumps(report))
        self.assertNotIn("mock semantic failure", json.dumps(report))
        self.assertEqual(report["status"], "clinician_confirmation_required")
        self.assertTrue(any(row["outcome"] == "medical_review_hold" for row in report["objective_validation"]))
        self.assertTrue(report["confirmed_clinical_plan"]["followup_tests"])
        llm.generate.assert_not_called()
        self.assertEqual(report["validation"]["rule_validation"]["status"], "checks_passed")
        self.assertEqual(report["validation"]["semantic_validation"]["status"], "assisted_support")
        self.assertEqual(report["validation"]["repair"]["attempts"], 0)
        self.assertFalse(report["validation"]["repair"]["accepted"])
        sections = report["education_categories"]["EDU_01"]["sections"]
        self.assertEqual([row["text"] for row in sections], [text])
        self.assertEqual(sections[0]["evidence"][0]["sources"][0]["source_id"], source_id)
        self.assertFalse(report["priority_education"])
        self.assertFalse(report["patient_release_enabled"])
        self.assertFalse(read(modules)["runtime_use_enabled"])
        self.assertNotIn("readmission_probability", json.dumps(report))
        self.assertNotIn("shap_value", json.dumps(report))

    def test_opt_in_agent_reuses_reviewer_and_preserves_first_result(self):
        modules = self.temp / "agent_modules.json"
        catalog = read(DEFAULT_MODULES)
        source_id = "SRC_AGENT_TEST"
        item = next(row for row in catalog["knowledge_items"] if row["id"] == "KN_037")
        item.update(evidence_refs=[{"source_id": source_id, "locator": {"section": "Test"}}],
                    candidate_patient_education_text="Synthetic education.")
        catalog["source_registry"].append({"id": source_id, "document": "Synthetic source",
                                           "runtime_use_enabled": False})
        modules.write_text(json.dumps(catalog), encoding="utf-8")
        permissions = self.permissions(modules, [{"source_id": source_id, "permission_reference": "Test only",
                                                "permissions": ["direct_lookup", "local_llm_generation"]}])
        inputs = load_fixture_inputs(extended=True)
        llm = Mock()
        first_draft = {"sections": [], "marker": "initial_generation"}
        checked_draft = {"sections": [], "marker": "initial_review"}
        first_review = {"status": "clinician_confirmation_required", "draft": checked_draft,
                        "priority_education": [], "objective_validation": [{"outcome": "inclusion_not_verified"}]}
        second_review = dict(first_review, objective_validation=[{"outcome": "supported_inclusion"}])
        args = {"modules": modules, "index": self.temp, "permission_path": permissions, "llm_factory": lambda: llm}

        for mode in ("default", "accepted", "failure"):
            with (
                self.subTest(mode=mode),
                patch.object(ExperimentGenerator, "generate", return_value=first_draft) as gen,
                patch.object(TimedReview, "review", autospec=True) as reviewer,
                patch("education_agent.build_education_agent") as builder,
            ):
                def review_call(workflow, draft, context, *, prediction, diagnostics=None):
                    self.assertIs(prediction, inputs[1])
                    if draft == first_draft:
                        workflow.timings["rule_validation_ms"] = 5
                        return first_review
                    self.assertEqual(draft, checked_draft)
                    self.assertEqual(context, reviewer.call_args_list[0].args[2])
                    self.assertIs(workflow, reviewer.call_args_list[0].args[0])
                    workflow.timings["rule_validation_ms"] = 20
                    return second_review

                def invoke(state):
                    self.assertEqual(state["validation"], first_review)
                    self.assertIsNot(state["validation"], first_review)
                    self.assertEqual(state["original_draft"], checked_draft)
                    self.assertTrue(state["withheld_modules"])
                    self.assertFalse(state["patient_release_enabled"])
                    validator, = builder.call_args.args
                    candidate = validator(state["original_draft"], state["validation_context"])
                    if mode == "failure":
                        raise RuntimeError("private diagnostic")
                    return {"revalidation_result": {"status": "accepted", "validation": candidate},
                            "decisions": [{"action": "keep"}], "attempt_counts": {"EDU_01a.KN_037": 1},
                            "history": [{"event": "revalidation"}]}

                builder.return_value.invoke.side_effect = invoke
                reviewer.side_effect = review_call
                report = run_inputs(*inputs, **args, **({"enable_agent": True} if mode != "default" else {}))
                gen.assert_called_once()
                self.assertEqual(report["generated_draft"], first_draft)
                self.assertEqual(report["validation"], first_review)
                self.assertEqual(report["status"], first_review["status"])
                self.assertEqual(report["objective_validation"], first_review["objective_validation"])
                self.assertEqual(report["timings_ms"]["rule_validation_ms"], 5)
                self.assertFalse(report["patient_release_enabled"])
                if mode == "default":
                    builder.assert_not_called()
                    reviewer.assert_called_once()
                    self.assertNotIn("agent_result", report)
                else:
                    builder.assert_called_once()
                    self.assertEqual(reviewer.call_count, 2)
                    agent = report["agent_result"]
                    self.assertGreaterEqual(agent["elapsed_ms"], 0)
                    self.assertEqual(agent["revalidation_accepted"], mode == "accepted")
                    if mode == "accepted":
                        self.assertEqual(agent["revalidation_result"]["validation"], second_review)
                        self.assertEqual(agent["attempt_counts"], {"EDU_01a.KN_037": 1})
                        self.assertEqual(agent["history"], [{"event": "revalidation"}])
                    else:
                        self.assertEqual(agent["status"], "failed")
                        self.assertNotIn("private diagnostic", json.dumps(report))
        llm.generate.assert_not_called()

    def test_existing_draft_is_revalidated_without_generation_and_mismatches_stop(self):
        modules = self.temp / "replay_modules.json"
        catalog = read(DEFAULT_MODULES)
        source_id = "SRC_REPLAY_TEST"
        item = next(row for row in catalog["knowledge_items"] if row["id"] == "KN_037")
        item.update(evidence_refs=[{"source_id": source_id, "locator": {"section": "Test"}}],
                    candidate_patient_education_text="Ask the care team if you have questions.")
        catalog["source_registry"].append({"id": source_id, "document": "Synthetic source",
                                           "runtime_use_enabled": False})
        modules.write_text(json.dumps(catalog), encoding="utf-8")
        permissions = self.permissions(modules, [{"source_id": source_id, "permission_reference": "Test only",
                                                "permissions": ["direct_lookup", "local_llm_generation"]}])
        inputs = load_fixture_inputs(extended=True)
        factory = Mock()
        args = {"modules": modules, "index": self.temp, "permission_path": permissions, "llm_factory": factory}
        prior = run_inputs(*inputs, **args)
        original = prior["validation"]["draft"]
        self.assertTrue(original["objective_validation"])
        original_snapshot = deepcopy(original)
        factory.reset_mock()

        with (
            patch.object(ExperimentGenerator, "generate") as generate,
            patch.object(TimedReview, "_semantic", autospec=True, side_effect=TimedReview._semantic) as semantic,
            patch("run_demo001_education_experiment._run_review_agent", return_value={"status": "mock"}) as agent,
        ):
            report = run_inputs(*inputs, **args, existing_draft=original, enable_agent=True)
            generate.assert_not_called()
            semantic.assert_called_once()
            self.assertEqual(semantic.call_args.args[1], original)
            agent.assert_called_once()
            self.assertEqual(agent.call_args.args[0], report["validation"])
        factory.assert_called_once()
        self.assertEqual(original, original_snapshot)
        self.assertEqual(report["validation"], prior["validation"])
        self.assertEqual(report["agent_result"], {"status": "mock"})
        self.assertIsNone(report["timings_ms"]["generator_ms"])
        self.assertFalse(report["patient_release_enabled"])

        clinical, evidence, objective = (deepcopy(original) for _ in range(3))
        clinical["confirmed_clinical_plan"]["followup_tests"] = None
        evidence["sections"][0]["evidence"][0]["sources"][0]["locator"] = {"section": "Different"}
        objective["objective_validation"][0]["objective_id"] = "OTHER"
        factory.reset_mock()
        for candidate, reason in ((clinical, "confirmed_clinical_plan_changed"),
                                  (evidence, "evidence_content_or_source_changed"),
                                  (objective, "objective_validation_changed")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                run_inputs(*inputs, **args, existing_draft=candidate)
        with self.assertRaisesRegex(ValueError, "without permitted education evidence"):
            run_inputs(*inputs, **dict(args, permission_path=None), existing_draft=original)
        with self.assertRaisesRegex(ValueError, "requires a full review"):
            run_inputs(*inputs, **args, existing_draft=original, prepare_only=True)
        factory.assert_not_called()
        factory.return_value.generate.assert_not_called()

    def test_enabled_agent_skips_without_reviewed_draft(self):
        inputs = load_fixture_inputs(extended=True)
        factory = Mock()
        for prepare_only in (False, True):
            with self.subTest(prepare_only=prepare_only), patch("education_agent.build_education_agent") as builder:
                report = run_inputs(*inputs, index=self.temp, llm_factory=factory,
                                    prepare_only=prepare_only, enable_agent=True)
                builder.assert_not_called()
                self.assertIsNone(report["generated_draft"])
                self.assertEqual(report["agent_result"]["status"], "skipped")
                self.assertFalse(report["agent_result"]["revalidation_accepted"])
        factory.assert_not_called()

    def test_bound_permissions_and_rag_filter(self):
        permissions = self.permissions(DEFAULT_MODULES, [{
            "source_id": "SYN_ALLOWED", "permission_reference": "Synthetic unit test only",
            "permissions": ["rag_search", "local_llm_generation"],
        }, {
            "source_id": "SYN_RETRIEVAL_ONLY", "permission_reference": "Synthetic unit test only",
            "permissions": ["rag_search"],
        }])
        scope = SourcePermissions(permissions, DEFAULT_MODULES, BGE_INPUT)
        reference = {"source_id": "SYN_ALLOWED", "locator": {"section": "Synthetic example"}}
        row = {"knowledge_id": "KN_SYN", "chunk_id": "PE_SYN", "module_ids": ["EDU_01a"],
               "module_applicability": {"EDU_01a": {}}, "applicability": {},
               "patient_release_enabled": False, "runtime_use_enabled": False, "evidence_refs": [reference]}
        blocked = dict(row, knowledge_id="KN_BLOCKED", evidence_refs=[
            reference, dict(reference, source_id="SYN_RETRIEVAL_ONLY")])
        not_applicable = dict(row, knowledge_id="KN_INAPPLICABLE", applicability={"all_of": ["missing_fact"]})
        unplanned = dict(row, knowledge_id="KN_UNPLANNED")
        retriever = ExperimentRetriever(self.temp, [row, blocked, not_applicable, unplanned], scope)
        retriever.metadata = deepcopy(retriever.chunks)
        plan = {"status": "offline_candidates_only", "runtime_use_enabled": False,
                "patient_release_enabled": False, "selected": [{
                    "module_id": "EDU_01a", "direct_candidate_ids": [],
                    "rag_candidate_ids": ["KN_SYN", "KN_BLOCKED", "KN_INAPPLICABLE"],
                    "rag_allowed_by_module_policy": True,
                }]}
        with patch.object(retriever, "_search_index", return_value=[{"knowledge_id": "KN_SYN"}]) as rank:
            result = retriever.search(plan, "EDU_01a", "test question", direct_sufficient=False)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(rank.call_args.args[2:], ([0], 1))
            retriever.search(plan, "EDU_01a", "test question", direct_sufficient=True, top_k=2)
            rank.assert_called_once()
        different = self.temp / "different.json"
        different.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            SourcePermissions(permissions, different, BGE_INPUT)

    def test_internal_faiss_expands_only_when_required_evidence_is_missing(self):
        import faiss
        import numpy as np

        def offline(row):
            return dict(row, runtime_use_enabled=False, patient_release_enabled=False,
                        source_licensing_status="unverified_for_AI_ingestion", medical_review_status="not_reviewed",
                        review_status="draft_requires_clinician_review", ingestion_enabled=False)

        ids = ["KN_SYN_FIRST", "KN_SYN_SECOND"]
        source = offline(TEST_SOURCE)
        items = [offline(knowledge(kid, "rag_detail")) for kid in ids]
        section = offline(module(MID, [], ids, rules=MODULE_RULES, slots=["confirmed_followup_tests"]))
        catalog = offline({"version": "v4", "global_generation_constraints": [], "modules": [section],
                           "knowledge_items": items, "source_registry": [source]})
        modules = self.temp / "modules.json"
        modules.write_text(json.dumps(catalog), encoding="utf-8")
        permissions_path = self.permissions(modules, [{
            "source_id": "SYN", "permission_reference": "Synthetic unit test only",
            "permissions": ["rag_search", "local_llm_generation"],
        }])
        permissions = SourcePermissions(permissions_path, modules, BGE_INPUT)
        chunks = [dict(item, knowledge_id=item["id"], chunk_id="CHUNK_" + item["id"],
                       module_ids=[MID], module_applicability={MID: section["applicability"]},
                       embedding_text="Synthetic example", source_records=[source], generation_constraints={})
                  for item in items]
        (self.temp / "metadata.json").write_text(json.dumps(chunks), encoding="utf-8")
        manifest = {"encoder": BGE_CONFIG, "chunk_count": 2, "format_version": 1, "input_version": "v3",
                    "purpose": "internal_education_only", "internal_education_approved": True,
                    "patient_release_enabled": False}
        (self.temp / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        vectors = np.eye(2, BGE_CONFIG["dimension"], dtype="float32")
        index = faiss.IndexFlatIP(BGE_CONFIG["dimension"])
        index.add(vectors)
        faiss.write_index(index, str(self.temp / "documents.faiss"))
        plan = EducationPlanner(modules).plan(FACTS, DATA)
        retriever = ExperimentRetriever(self.temp, chunks, permissions)
        builder = ExperimentContext(modules, permissions, retriever)
        for required, top_ks in ((ids, [1, 2]), (ids[:1], [1]), (["KN_MISSING"], [1])):
            with self.subTest(required=required), patch.object(retriever, "_encode_query", return_value=vectors[:1]):
                retriever.trace.clear()
                context = builder.build(plan, FACTS, DATA, queries={MID: "Synthetic test question"},
                                        required_evidence={MID: required})
                self.assertEqual([entry["top_k"] for entry in retriever.trace], top_ks)
                self.assertEqual(context["sections"][0]["missing_evidence_ids"],
                                 ["KN_MISSING"] if "KN_MISSING" in required else [])
                hits = retriever.trace[-1]["hits"]
                self.assertEqual([entry["knowledge_id"] for entry in hits], ids[:top_ks[-1]])
                self.assertEqual(hits[0]["chunk_id"], "CHUNK_KN_SYN_FIRST")
                self.assertEqual(hits[0]["similarity"], 1)


if __name__ == "__main__":
    unittest.main()
