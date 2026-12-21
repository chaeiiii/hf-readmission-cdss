"""Offline revision optimization regressions; all generation and review are mocks."""

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest
from unittest.mock import Mock, patch

from education_guide_composition import compose_education_guide_with_edit_map
from education_guide_review import EducationGuideReview
from education_revision import apply_education_revision
from education_revision_diagnostics import RevisionDiagnostics
from education_revision_reuse import ModelIdentityGuard, attach_metadata, fingerprint, reusable
from education_revision_state import SECRET_ENV, issue_revision_state, revision_validation_snapshot
import test_education_revision as helpers


class RevisionOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("llm_client.requests.post", side_effect=AssertionError("No real LLM calls")))
        self.enterContext(patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "1"}))
        self.f = helpers.EducationRevisionTests()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.generator, self.context, self.binding = self.f.generator, self.f.context, self.f.binding
        self.writer, self.semantic = Mock(), Mock()
        self.writer.model = self.semantic.model = "synthetic:revision"
        self.writer.get_model_digest.return_value = self.semantic.get_model_digest.return_value = "sha256:" + "c" * 64
        self.data = json.loads(Path(__file__).with_name("fixtures").joinpath(
            "d001_revision_minimal.json").read_text(encoding="utf-8"))
        self.configure(self.data["original"])

    def configure(self, original, *, extra_module=False, cached=True):
        # Use synthetic evidence IDs, not the source patient's module/knowledge coordinates.
        self.generator.catalog.knowledge["SUPPLEMENT"]["candidate_knowledge_summary_ko"] = original
        for item in self.context["evidence"].values():
            if item["knowledge_id"] == "SUPPLEMENT":
                item["text"] = original
        if extra_module:
            replacements = {"EDU_02c": "EDU_01b", "KN_001": "KN_002", "SUPPLEMENT": "OTHER_DETAIL",
                            "OVERVIEW": "OTHER_OVERVIEW", original: "Keep a record of how you feel."}

            def clone(value):
                if isinstance(value, dict):
                    return {clone(k): clone(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [clone(v) for v in value]
                if isinstance(value, str):
                    for old, new in replacements.items():
                        value = value.replace(old, new)
                return value

            self.generator.catalog.modules["EDU_01b"] = clone(self.generator.catalog.modules["EDU_02c"])
            for key, value in list(self.generator.catalog.knowledge.items()):
                self.generator.catalog.knowledge[clone(key)] = clone(value)
            for key, value in list(self.context["evidence"].items()):
                self.context["evidence"][clone(key)] = clone(value)
            self.context["sections"].append(clone(self.context["sections"][0]))

        def generate(prompt):
            rows = json.loads(prompt.splitlines()[-1])["sections"]
            return json.dumps({"sections": [{"module_id": row["module_id"],
                "evidence_ids": [item["knowledge_id"] for item in row["evidence"]],
                "text": " ".join(item["text"] for item in row["evidence"])} for row in rows]})

        self.generator._llm.generate.side_effect = generate
        draft = self.generator.generate(self.context)
        reviewer = Mock()
        reviewer.generate.side_effect = self.respond
        review = EducationGuideReview(self.generator, semantic_llm=reviewer).review(draft, self.context)
        self.assertEqual(review["rule_validation"]["status"], "checks_passed", review)
        self.draft = review["draft"]
        self.assertIsNotNone(self.draft, review)
        self.original_review = review
        if cached:
            attach_metadata(review, fingerprint(self.generator, self.context, ModelIdentityGuard(self.semantic)))
        self.issue(review)

    def respond(self, prompt, quality=None):
        # Return the known synthetic passages as objective quotes. This is a mock
        # review oracle, not a readability detector or a clinical model evaluation.
        request = json.loads(prompt.splitlines()[-1]) if "revision_quality as an" in prompt else None
        # During initial review, obtain the actual generated draft from the prompt.
        ids = set(re.findall(r'"(?:knowledge_id|id)":\s*"([A-Z_0-9]+)"', prompt))
        supported = sorted(ids & {"SUPPLEMENT", "OTHER_DETAIL"})
        if not supported:
            supported = ["OTHER_DETAIL" if '"id": "EDU_01b"' in prompt else "SUPPLEMENT"]
        mentions = {}
        for kid in supported:
            mid = "EDU_01b" if kid == "OTHER_DETAIL" else "EDU_02c"
            text = ("Keep a record of how you feel." if kid == "OTHER_DETAIL" else
                    self.generator.catalog.knowledge["SUPPLEMENT"]["candidate_knowledge_summary_ko"])
            if request and kid == request["knowledge_id"]:
                text = request["candidate_body"]
            mentions[mid + "." + kid] = text
        return json.dumps({"verdict": "supported", "supported_evidence_ids": supported,
                           "objective_mentions": mentions,
                           "revision_quality": helpers.QUALITY_PASS if quality is None else quality})

    def issue(self, review):
        _, edit_map = compose_education_guide_with_edit_map({"validation": review,
            "confirmed_clinical_plan": self.draft["confirmed_clinical_plan"],
            "education_categories": {"EDU_02": {"sections": self.draft["sections"]}}}, review=review)
        self.target = self.f.coordinates(next(row for row in edit_map["lines"] if row["editable"]
            and row["origins"][0]["knowledge_id"] == "SUPPLEMENT"))
        self.state = issue_revision_state(self.draft, edit_map, **self.binding,
                                         validation_snapshot=revision_validation_snapshot(review))

    def apply(self, body=None, instruction="Make the wording easier to understand.", quality=None):
        self.writer.generate.return_value = json.dumps({"body": body or self.data["restructured_candidate"]})
        self.semantic.generate.side_effect = lambda prompt: self.respond(prompt, quality)
        self.semantic.generate.reset_mock()
        self.writer.generate.reset_mock()
        self.trace = RevisionDiagnostics()
        return apply_education_revision(self.state, self.target, binding=self.binding,
            generator=self.generator, context=self.context, mode="ai", instruction=instruction,
            llm=self.writer, semantic_llm=self.semantic, trace=self.trace)

    def test_d001_three_cases_keep_original_and_use_no_extra_quality_call(self):
        before = deepcopy(self.state)
        for case in self.data["cases"]:
            with self.subTest(case=case["name"]):
                quality = dict(helpers.QUALITY_PASS)
                if case.get("quality_failure"):
                    quality[case["quality_failure"]] = False
                result = self.apply(case["candidate"] or self.data["original"], case["instruction"], quality)
                self.assertEqual(result["reason"], "revision_candidate_failed" if case["candidate"] else "revision_unchanged", result)
                self.writer.generate.assert_called_once()
                self.assertEqual(self.semantic.generate.call_count, 1 if case["candidate"] else 0)
                self.assertEqual(self.state, before)
                self.assertNotIn("revision_state", result)

    def test_valid_restructure_two_calls_and_public_contract(self):
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.trace.event(200)["llm_calls"], 2)
        self.assertEqual(self.trace.steps["rule_validation"]["calls"], 2)
        self.assertEqual(result["guide_content"]["validation"]["validation_scope"], "rules_semantic_objectives")
        self.assertNotIn("revision_quality", json.dumps(result["guide_content"]))
        self.assertEqual(result["version"], 2)
        prompt = self.semantic.generate.call_args.args[0]
        self.assertIn("BOTH RAG and Direct", prompt)
        self.assertIn("original_body", prompt)
        self.assertIn("adjacent_passages", prompt)

    def test_incomplete_signed_snapshot_full_review(self):
        snapshot = deepcopy(self.original_review)
        snapshot["pending_manual_components"] = [{"module_id": "EDU_02c", "knowledge_id": "SUPPLEMENT"}]
        self.issue(snapshot)
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertFalse(self.trace.metadata["semantic_reuse"])
        self.assertEqual(self.semantic.generate.call_count, 2)

    def test_full_five_calls_become_two_with_unrelated_section_reuse(self):
        self.configure(self.data["original"], extra_module=True)
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.trace.event(200)["llm_calls"], 2)
        after = result["revision_state"]["payload"]["draft"]["sections"]
        self.assertEqual(after[1], self.draft["sections"][1])
        merged = result["revision_state"]["payload"]["validation_snapshot"]
        self.assertEqual(merged["semantic_validation"]["sections"][1],
                         self.original_review["semantic_validation"]["sections"][1])
        target_goal = next(row for row in merged["objective_validation"]
                           if row.get("knowledge_id") == "SUPPLEMENT")
        self.assertEqual(target_goal["outcome"], "supported_inclusion")
        self.assertIn(self.data["restructured_candidate"], target_goal["supporting_excerpt"])
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "0"}):
            result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.trace.event(200)["llm_calls"], 5)

    def test_missing_false_or_non_boolean_quality_is_not_accepted(self):
        for quality in ({}, {**helpers.QUALITY_PASS, "readable": "true"},
                        {**helpers.QUALITY_PASS, "meaning_preserved": False}):
            with self.subTest(quality=quality):
                result = self.apply(quality=quality)
                self.assertEqual(result["status"], "rejected", result)
                self.assertNotIn("revision_state", result)

    def test_malformed_reviewer_response_rolls_back_without_retry(self):
        self.semantic.generate.side_effect = None
        self.semantic.generate.return_value = "invalid JSON"
        before = deepcopy(self.state)
        self.writer.generate.return_value = json.dumps({"body": self.data["restructured_candidate"]})
        result = apply_education_revision(self.state, self.target, binding=self.binding,
            generator=self.generator, context=self.context, mode="ai", instruction="Rewrite simply.",
            llm=self.writer, semantic_llm=self.semantic)
        self.assertEqual(result["status"], "rejected", result)
        self.assertEqual(self.state, before)
        self.semantic.generate.assert_called_once()
        self.writer.generate.assert_called_once()

    def test_changed_caution_and_new_medication_instruction_are_rejected(self):
        result = self.apply(quality={**helpers.QUALITY_PASS, "meaning_preserved": False})
        self.assertEqual(result["reason"], "revision_semantic_validation_failed", result)
        result = self.apply(body="약 용량을 늘리세요.")
        self.assertEqual(result["status"], "rejected", result)
        self.semantic.generate.assert_not_called()

    def test_reuse_keeps_original_validation_age(self):
        before = self.state["payload"]["validation_snapshot"]["reuse_metadata"]["verified_at"]
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        after = result["revision_state"]["payload"]["validation_snapshot"]["reuse_metadata"]
        self.assertEqual(after["verified_at"], before)

    def test_other_drug_term_and_request_use_same_pipeline(self):
        for container in (self.context["confirmed_patient_data"]["slots"],
                          self.context["confirmed_discharge_instructions"]):
            if "confirmed_discharge_medications" in container:
                container["confirmed_discharge_medications"][0]["name"] = "SYNTHETIC_BETA"
        self.configure("An unfamiliar term needs an explanation. Keep the existing caution.")
        result = self.apply(body="Explain the unfamiliar idea in everyday words. Keep the existing caution.",
                            instruction="Please restructure the passage naturally.")
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.trace.event(200)["llm_calls"], 2)

    def test_missing_metadata_and_unverified_signed_result_fall_back(self):
        for variant in ("missing", "not_run", "objective"):
            with self.subTest(variant=variant):
                snapshot = deepcopy(self.original_review)
                if variant == "missing":
                    snapshot.pop("reuse_metadata", None)
                elif variant == "not_run":
                    snapshot["semantic_validation"]["sections"][0]["rag_assessments"]["SUPPLEMENT"] = "not_run"
                else:
                    snapshot["objective_validation"][0]["outcome"] = "inclusion_not_verified"
                self.state = issue_revision_state(self.draft, self.state["payload"]["edit_map"],
                    **self.binding, validation_snapshot=revision_validation_snapshot(snapshot))
                result = self.apply()
                self.assertEqual(result["status"], "accepted", result)
                self.assertFalse(self.trace.metadata["semantic_reuse"])
                self.assertEqual(self.semantic.generate.call_count, 2)

    def test_changed_shared_objective_owner_uses_full_review(self):
        snapshot = deepcopy(self.original_review)
        row = next(row for row in snapshot["objective_validation"] if row.get("knowledge_id") == "SUPPLEMENT")
        row["rendered_in"] = "EDU_01b"
        self.state = issue_revision_state(self.draft, self.state["payload"]["edit_map"],
            **self.binding, validation_snapshot=revision_validation_snapshot(snapshot))
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.trace.metadata["reuse_reason"], "objective_coverage_changed")
        self.assertEqual(self.semantic.generate.call_count, 2)

    def test_permission_revocation_blocks_before_models(self):
        with patch.object(self.generator.catalog, "_source_allowed", return_value=False):
            result = self.apply()
        self.assertEqual(result["reason"], "revision_baseline_rules_or_evidence_failed", result)
        self.semantic.generate.assert_not_called()
        self.writer.generate.assert_not_called()

    def test_tamper_rejected_before_models(self):
        self.state["payload"]["draft"]["sections"][0]["text"] += " tampered"
        result = self.apply()
        self.assertEqual(result["reason"], "invalid_revision_signature")
        self.semantic.generate.assert_not_called()
        self.writer.generate.assert_not_called()

    def test_expiry_model_and_context_change_disable_reuse(self):
        for variant in ("expired", "model", "lookup_failure", "context"):
            with self.subTest(variant=variant):
                expired_at = self.state["payload"]["validation_snapshot"]["reuse_metadata"]["verified_at"] + 3601
                with patch("education_revision_reuse.time", return_value=expired_at) if variant == "expired" else patch.dict("os.environ", {}):
                    if variant == "model": self.semantic.get_model_digest.return_value = "sha256:" + "d" * 64
                    if variant == "lookup_failure": self.semantic.get_model_digest.return_value = None
                    if variant == "context": self.context = dict(self.context, emphasis_order=["EDU_02c"])
                    result = self.apply()
                self.assertEqual(result["status"], "accepted", result)
                self.assertFalse(self.trace.metadata["semantic_reuse"])
                self.assertEqual(self.semantic.generate.call_count, 2)
                self.semantic.get_model_digest.return_value = "sha256:" + "c" * 64

    def test_digest_lookup_failure_uses_full_review_without_reuse_metadata(self):
        self.semantic.get_model_digest.return_value = None
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertFalse(self.trace.metadata["semantic_reuse"])
        self.assertEqual(self.semantic.generate.call_count, 2)
        self.assertNotIn("reuse_metadata", result["revision_state"]["payload"]["validation_snapshot"])

    def test_writer_lookup_failure_also_disables_reuse_and_metadata(self):
        self.writer.get_model_digest.return_value = None
        result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertFalse(self.trace.metadata["semantic_reuse"])
        self.assertNotIn("reuse_metadata", result["revision_state"]["payload"]["validation_snapshot"])

    def test_transient_lookup_failure_does_not_mint_metadata_after_recovery(self):
        digest = "sha256:" + "c" * 64
        self.semantic.get_model_digest.side_effect = [digest, digest, None, digest, digest, digest]
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "0"}):
            result = self.apply()
        self.assertEqual(result["status"], "accepted", result)
        self.assertNotIn("reuse_metadata", result["revision_state"]["payload"]["validation_snapshot"])

    def test_digest_change_and_late_lookup_failure_never_adopt_reused_result(self):
        original = deepcopy(self.state)
        digest, changed = "sha256:" + "c" * 64, "sha256:" + "d" * 64
        for sequence in ([digest, digest, changed], [digest, digest, digest, changed],
                         [digest, digest, None], [digest, digest, digest, None]):
            with self.subTest(sequence=sequence):
                self.semantic.get_model_digest.side_effect = sequence
                result = self.apply()
                self.assertEqual(result["status"], "rejected", result)
                self.assertNotIn("revision_state", result)
                self.assertEqual(self.state, original)

    def test_changed_model_is_rejected_on_full_review_path_too(self):
        digest, changed = "sha256:" + "c" * 64, "sha256:" + "d" * 64
        # The final check discovers a change after both full semantic reviews.
        self.semantic.get_model_digest.side_effect = [digest, digest, digest, digest, digest, changed]
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "0"}):
            result = self.apply()
        self.assertEqual(result["status"], "rejected", result)
        self.assertEqual(self.trace.failure_stage, "model_identity")
        self.assertNotIn("revision_state", result)

    def test_generator_digest_change_never_adopts_candidate(self):
        digest = "sha256:" + "c" * 64
        self.writer.get_model_digest.side_effect = [digest, digest, "sha256:" + "d" * 64]
        result = self.apply()
        self.assertEqual(result["status"], "rejected", result)
        self.assertNotIn("revision_state", result)
        self.semantic.generate.assert_not_called()


class SharedObjectiveRevisionTests(unittest.TestCase):
    def test_reuses_verified_baseline_and_rechecks_shared_candidate(self):
        self.enterContext(patch.dict("os.environ", {SECRET_ENV: "synthetic shared revision key",
                                                   "HEARTLINK_REVISION_REUSE_ENABLED": "1"}))
        fixture = helpers.fixtures.EducationGuideGeneratorTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        generator = fixture.configure_objectives()
        generator._hybrid = True
        owner, consumer = (generator.catalog.modules[mid] for mid in ("EDU_01a", "EDU_03a"))
        owner["parent_education_ids"] = ["EDU_01"]
        owner_objectives = owner["v4_knowledge_linkage"]["evidence_objectives"]
        consumer_objectives = consumer["v4_knowledge_linkage"]["evidence_objectives"]
        owner_objectives.append(consumer_objectives.pop())
        consumer_objectives.append({"objective_id": "shared_supplement", "kind": "fixed_required", "candidates": [
            {"knowledge_id": "KN_002", "lookup_mode": "rag_detail", "render_mode": "shared_ref",
             "shared_from": "EDU_01a"}]})
        supplement = "합성 기록 안내입니다."
        generator.catalog.knowledge["KN_002"].update(intended_use_after_approval="rag_detail",
            related_module_ids=["EDU_01a", "EDU_03a"], candidate_knowledge_summary_ko=supplement)
        context = fixture.context
        evidence = deepcopy(context["evidence"]["KN_001"])
        evidence.update(knowledge_id="KN_002", method="rag", text=supplement, chunk_id="SYNTHETIC")
        evidence["generation_constraints"].pop("source_support_scope")
        context["evidence"]["KN_002"] = evidence
        owner_section, consumer_section = context["sections"]
        owner_section["evidence_keys"].append("KN_002")
        consumer_section["objective_coverage"].pop()
        for section, oid, render_mode in ((owner_section, "supplement", "inline"),
                                          (consumer_section, "shared_supplement", "shared_ref")):
            section["objective_coverage"].append(dict(objective_id=oid, status="satisfied", knowledge_id="KN_002",
                evidence_key="KN_002", render_mode=render_mode, shared_from="EDU_01a"))
        fixture.llm.generate.return_value = json.dumps({"sections": [
            {"module_id": "EDU_01a.KN_002", "evidence_ids": ["KN_002"], "text": supplement}]})
        supported_supplement = {"verdict": "supported", "supported_evidence_ids": ["KN_002"],
                                "objective_mentions": {"supplement": supplement, "shared_supplement": supplement}}
        initial_reviewer = Mock()
        initial_reviewer.generate.return_value = json.dumps(supported_supplement)
        review = EducationGuideReview(generator, semantic_llm=initial_reviewer).review(generator.generate(context), context)
        draft = review["draft"]
        _, edit_map = compose_education_guide_with_edit_map({
            "validation": review, "confirmed_clinical_plan": draft["confirmed_clinical_plan"],
            "education_categories": {"EDU_01": {"sections": draft["sections"]}},
        }, review=review)
        target = helpers.EducationRevisionTests.coordinates(next(line for line in edit_map["lines"] if line["editable"]))
        encounter = {"subject_id": "SYN", "hadm_id": "ADM"}
        binding = {**encounter, "guide_id": "GUIDE", "base_version": 1,
                   "artifact_hashes": {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64},
                   "normalized_inputs": {key: encounter for key in ("patient", "prediction", "discharge")}}
        writer, reviewer = Mock(), Mock()
        for client in (writer, reviewer):
            client.model = "synthetic:revision"
            client.get_model_digest.return_value = "sha256:" + "c" * 64
        key = fingerprint(generator, context, ModelIdentityGuard(reviewer))
        attach_metadata(review, key)
        snapshot = revision_validation_snapshot(review)
        changed = deepcopy(snapshot)
        changed["objective_validation"][1]["evidence_key"] = "OTHER"
        self.assertEqual(reusable(changed, draft, key), (False, "objective_coverage_changed"))
        self.assertEqual(reusable(snapshot, draft, "changed fingerprint"), (False, "identity_or_context_changed"))
        state = issue_revision_state(draft, edit_map, **binding, validation_snapshot=snapshot)

        def apply(state, body, *, shared=True, allow_baseline=False):
            def assess(prompt):
                if "revision_quality as an" not in prompt:
                    if allow_baseline:
                        return json.dumps(supported_supplement)
                    return json.dumps({"verdict": "not_supported", "supported_evidence_ids": []})
                mentions = {"role": body}
                if shared:
                    mentions["shared"] = body
                if prompt.startswith("Evaluate patient education support for each item independently."):
                    return json.dumps({"evidence_assessments": {"KN_001": "supported", "KN_002": "not_supported"},
                                       "objective_mentions": mentions, "revision_quality": helpers.QUALITY_PASS})
                return json.dumps({"verdict": "supported", "supported_evidence_ids": ["KN_001"],
                                   "objective_mentions": mentions, "revision_quality": helpers.QUALITY_PASS})

            reviewer.generate.side_effect = assess
            writer.generate.return_value = json.dumps({"body": body})
            return apply_education_revision(state, target, binding=binding, generator=generator, context=context,
                mode="ai", instruction="Use simpler wording.", llm=writer, semantic_llm=reviewer, trace=trace)

        trace = RevisionDiagnostics()
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "0"}):
            withheld = apply(state, "교육 문장 예시입니다.", allow_baseline=True)
        self.assertEqual(withheld["reason"], "revision_non_target_content_withheld", withheld)
        self.assertNotIn("revision_state", withheld)
        trace = RevisionDiagnostics()
        first = apply(state, "교육 문장 예시입니다.")
        self.assertEqual(first["status"], "accepted", (first, trace.failure_stage))
        state = first["revision_state"]
        revised_draft = state["payload"]["draft"]
        self.assertEqual(revised_draft["sections"][0]["components"][1], draft["sections"][0]["components"][1])
        self.assertEqual(revised_draft["sections"][0]["evidence"], draft["sections"][0]["evidence"])
        self.assertEqual(revised_draft["confirmed_clinical_plan"], draft["confirmed_clinical_plan"])
        self.assertEqual(state["payload"]["validation_snapshot"]["semantic_validation"]["sections"][0]
                         ["objective_mentions"]["shared_supplement"], supplement)
        binding["base_version"] = 2
        trace = RevisionDiagnostics()
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "0"}):
            failed = apply(state, "교육에 쓰는 예시 문장입니다.")
        self.assertEqual(failed["reason"], "revision_baseline_semantic_validation_failed")
        trace = RevisionDiagnostics()
        reviewer.generate.reset_mock()
        second = apply(state, "교육에 쓰는 예시 문장입니다.")
        self.assertEqual(second["status"], "accepted", second)
        self.assertEqual(trace.metadata["reuse_reason"], "eligible")
        reviewer.generate.assert_called_once()
        missing = apply(state, "교육에 쓰는 예시 문장입니다.", shared=False)
        self.assertEqual(missing["reason"], "revision_objective_inclusion_not_verified")
        self.assertNotIn("revision_state", missing)


if __name__ == "__main__":
    unittest.main()
