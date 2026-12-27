"""Exercise revision candidates with the existing Hybrid fixtures and mock models."""

from copy import deepcopy
import json
import os
import unittest
from unittest.mock import Mock, patch

from education_guide_composition import compose_education_guide_with_edit_map
from education_guide_review import EducationGuideReview
from education_revision import apply_education_revision, build_revision_candidate
from education_revision_diagnostics import RevisionDiagnostics
from education_revision_state import SECRET_ENV, issue_revision_state, revision_validation_snapshot, verify_revision_state
import test_education_guide_generator as fixtures


QUALITY_PASS = {"request_fulfilled": True, "readable": True,
                "no_semantic_duplicates": True, "meaning_preserved": True}


class EducationRevisionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {SECRET_ENV: "synthetic revision test key"}))
        encounter = {"subject_id": "SYN", "hadm_id": "ADM"}
        self.binding = {**encounter, "guide_id": "GUIDE", "base_version": 1,
                        "normalized_inputs": {key: encounter for key in ("patient", "prediction", "discharge")},
                        "artifact_hashes": {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64}}
        self.llm = Mock()
        self.configure_hybrid()

    def configure_hybrid(self, names=("carvedilol",), *, direct_role=None):
        fixture = fixtures.EducationGuideGeneratorTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.generator = fixture.hybrid_medication_context(names, direct_role=direct_role)
        self.generator.catalog.modules["EDU_02c"]["parent_education_ids"] = ["EDU_02", "EDU_11"]
        self.context = fixture.context
        fixture.llm.generate.return_value = json.dumps({"sections": [{
            "module_id": "EDU_02c.SUPPLEMENT", "evidence_ids": ["SUPPLEMENT"],
            "text": "This medicine can make you feel dizzy.",
        }]})
        draft = self.generator.generate(self.context)
        supplement = draft["sections"][0]["components"][1]
        semantic = Mock()
        semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": ["SUPPLEMENT"],
            "objective_mentions": {"EDU_02c.SUPPLEMENT": supplement["text"]},
        })
        review = EducationGuideReview(self.generator, semantic_llm=semantic).review(draft, self.context)
        self.assertEqual(review["rule_validation"]["status"], "checks_passed")
        self.draft = review["draft"]
        _, edit_map = compose_education_guide_with_edit_map({
            "validation": review, "confirmed_clinical_plan": self.draft["confirmed_clinical_plan"],
            "education_categories": {"EDU_02": {"sections": self.draft["sections"]},
                                     "EDU_11": {"shared_module_ids": ["EDU_02c"]}},
        }, review=review)
        self.state = issue_revision_state(self.draft, edit_map, **self.binding,
                                          validation_snapshot=revision_validation_snapshot(review))
        self.target = self.coordinates(next(row for row in edit_map["lines"]
                                            if row["editable"] and row["origins"][0]["method"] == "rag"))
        direct = next(row for row in edit_map["lines"] if row["editable"] and row["origins"][0]["method"] == "direct")
        self.direct_target = self.coordinates(direct)
        direct.update(editable=False, reason="direct_lookup")
        direct["origins"][0]["locked_reason"] = "direct_lookup"
        self.legacy_state = issue_revision_state(self.draft, edit_map, **self.binding)

    @staticmethod
    def coordinates(line):
        return {key: line[key] for key in ("category_id", "block_id", "line_index")}

    def revise(self, *, mode="direct", target=None, state=None, context=None, **kwargs):
        return build_revision_candidate(
            self.state if state is None else state, self.target if target is None else target,
            binding=self.binding, generator=self.generator, context=self.context if context is None else context,
            mode=mode, llm=self.llm, **kwargs,
        )

    def test_direct_candidate_changes_only_the_target_body_and_rendered_text(self):
        state_before, context_before = deepcopy(self.state), deepcopy(self.context)
        body = "You might feel dizzy while taking this medicine."
        result = self.revise(replacement_body=body)
        self.assertEqual(result["status"], "pending_review")
        self.assertFalse(result["patient_release_enabled"])
        expected = deepcopy(self.draft)
        section, = expected["sections"]
        edited = section["components"][1]
        edited.update(body=body, text=f"carvedilol \u2014 {body}")
        section["text"] = "\n".join(row["text"] for row in section["components"])
        self.assertEqual(result["draft"], expected)
        self.assertEqual(self.state, state_before)
        self.assertEqual(self.context, context_before)
        self.llm.generate.assert_not_called()

    def test_ai_receives_only_target_body_and_scoped_evidence(self):
        body = "This medicine may make you feel dizzy."
        self.llm.generate.return_value = json.dumps({"body": body})
        shared = dict(self.target, category_id="EDU_11")
        result = self.revise(mode="ai", target=shared, instruction="Make it easier to read.")
        self.assertEqual(result["draft"]["sections"][0]["components"][1]["body"], body)
        self.llm.generate.assert_called_once()
        prompt = self.llm.generate.call_args.args[0]
        data = json.loads(prompt.splitlines()[-1])
        self.assertEqual(data["instruction"], "Make it easier to read.")
        self.assertEqual(data["existing_body"], self.draft["sections"][0]["components"][1]["body"])
        self.assertTrue(data["scoped_evidence"])
        self.assertNotIn("carvedilol", prompt)
        self.assertNotIn(self.draft["sections"][0]["components"][0]["body"], prompt)
        self.assertNotIn("confirmed_clinical_plan", data)

    def test_revision_prompt_adds_short_request_guidance_and_preserves_original_request(self):
        body = "You may feel dizzy while taking this medicine."
        self.llm.generate.return_value = json.dumps({"body": body})
        requests = (
            ("환자 눈높이에서 풀어 써 주세요.", ("이미 쉬운 말은 유지",)),
            ("핵심만 짧게 정리해 주세요.", ("반복과 군더더기를 줄이고",)),
            ("왜 그런지 구체적으로 알려 주세요.", ("근거에 이미 있는 역할과 이유",)),
            ("짧고 부드러우면서 좀 더 상세하게 설명해 주세요.",
             ("반복과 군더더기를 줄이고", "부드러운 말투", "근거에 이미 있는 역할과 이유")),
        )
        for instruction, criteria in requests:
            with self.subTest(instruction=instruction):
                self.llm.reset_mock()
                self.revise(mode="ai", instruction=instruction)
                self.llm.generate.assert_called_once()
                prompt = self.llm.generate.call_args.args[0]
                for criterion in criteria:
                    self.assertIn(criterion, prompt)
                self.assertIn("유의어만 바꾸기보다", prompt)
                self.assertIn("원문을 그대로 반환", prompt)
                self.assertIn("필수 교육 목적", prompt)
                self.assertEqual(json.loads(prompt.splitlines()[-1])["instruction"], instruction)

        instruction = requests[0][0]
        self.revise(mode="ai", instruction=instruction)
        enhanced = self.llm.generate.call_args.args[0]
        self.revise(mode="ai", instruction=instruction, prompt_variant="legacy")
        legacy = self.llm.generate.call_args.args[0]
        self.assertNotIn("작성 기준", legacy)
        self.assertEqual(enhanced.splitlines()[-1], legacy.splitlines()[-1])
        self.assertEqual(enhanced.split("\n\n작성 기준")[0] + "\n" + enhanced.splitlines()[-1], legacy)

    def test_revision_unchanged_has_no_forced_rewrite(self):
        original = self.draft["sections"][0]["components"][1]["body"]
        self.llm.generate.return_value = json.dumps({"body": original})
        with self.assertRaisesRegex(ValueError, "revision_unchanged"):
            self.revise(mode="ai", instruction="더 쉽게 설명해 주세요.")
        self.llm.generate.assert_called_once()

    def test_invalid_coordinates_locked_target_and_tampered_state_stop_before_ai(self):
        for target, reason in (
            (dict(self.target, line_index=100), "invalid_revision_target"),
            (dict(self.target, line_index=True), "invalid_revision_target"),
            (dict(self.target, category_id="EDU_03"), "invalid_revision_target"),
        ):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, reason):
                self.revise(mode="ai", target=target, instruction="Rewrite.")
        with self.assertRaisesRegex(ValueError, "revision_target_locked"):
            self.revise(state=self.legacy_state, target=self.direct_target, mode="ai", instruction="Rewrite.")
        tampered = deepcopy(self.legacy_state)
        tampered["payload"]["edit_map"]["lines"][0]["editable"] = True
        with self.assertRaisesRegex(ValueError, "invalid_revision_signature"):
            self.revise(state=tampered, mode="ai", instruction="Rewrite.")
        self.llm.generate.assert_not_called()

    def test_unverified_context_and_blocked_body_cannot_produce_a_candidate(self):
        unapproved = dict(self.context, patient_release_enabled=True)
        with self.assertRaisesRegex(ValueError, "revision_context_mismatch"):
            self.revise(context=unapproved, mode="ai", instruction="Rewrite.")
        stale = deepcopy(self.state["payload"]["draft"])
        stale["sections"][0]["evidence"][1]["text"] = "Stale evidence text."
        state = issue_revision_state(stale, self.state["payload"]["edit_map"], **self.binding)
        with self.assertRaisesRegex(ValueError, "revision_context_mismatch"):
            self.revise(state=state, mode="ai", instruction="Rewrite.")
        for body, reason in (
            ("", "empty_revision_body"),
            (" This medicine   can make you feel dizzy. ", "revision_unchanged"),
            ("Take 10 mg tonight.", "model_supplied_numeric_instruction"),
            ("Carvedilol can make you feel dizzy.", "unbound_medication_mention"),
            ("\uc57d\uc744 \ub04a\uc73c\uc138\uc694.", "prohibited_instruction"),
        ):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, reason):
                self.revise(replacement_body=body)
        self.llm.generate.assert_not_called()

    def test_ai_distinguishes_invalid_response_empty_body_and_no_change(self):
        for output, reason in (
            ("not json", "invalid_revision_llm_response"),
            ('{"body":"text","knowledge_id":"OTHER"}', "invalid_revision_llm_response"),
            ('{"body":"first","body":"second"}', "invalid_revision_llm_response"),
            ('{"body":null}', "invalid_revision_llm_response"),
            ('{"body":" "}', "empty_revision_body"),
            ('{"body":"This medicine can make you feel dizzy."}', "revision_unchanged"),
        ):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, reason):
                self.llm.generate.return_value = output
                self.revise(mode="ai", instruction="Rewrite.")


    def apply(self, *, ai=False, semantic=None, trace=None):
        candidate_body = "You might feel dizzy while taking this medicine."
        if semantic is None:
            semantic = Mock()
            semantic.generate.side_effect = [
                json.dumps({"verdict": "supported", "supported_evidence_ids": ["SUPPLEMENT"],
                            "revision_quality": QUALITY_PASS,
                            "objective_mentions": {"EDU_02c.SUPPLEMENT": text}})
                for text in (self.draft["sections"][0]["components"][1]["text"], candidate_body)
            ]
        if ai:
            self.llm.generate.return_value = json.dumps({"body": candidate_body})
        edit = {"mode": "ai", "instruction": "Make it easier to read."} if ai else {
            "mode": "direct", "replacement_body": candidate_body,
        }
        return apply_education_revision(self.state, self.target, binding=self.binding, generator=self.generator,
                                        context=self.context, semantic_llm=semantic, llm=self.llm, trace=trace, **edit)

    def test_apply_rebuilds_response_and_signs_next_version(self):
        before = deepcopy(self.state)
        result = self.apply(ai=True)
        self.assertEqual(result["status"], "accepted", result)
        self.llm.generate.assert_called_once()
        self.assertTrue(result["requires_clinician_review"])
        self.assertFalse(result["patient_release_enabled"])
        self.assertEqual((result["base_version"], result["version"]), (1, 2))
        self.assertEqual(self.state, before)
        response = result["guide_content"]
        self.assertEqual(response["subject_id"], self.binding["subject_id"])
        self.assertFalse(response["composed_guide"]["patient_release_enabled"])
        self.assertEqual(response["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
        self.assertTrue(response["evidence_sources"])
        state = verify_revision_state(result["revision_state"], **dict(self.binding, base_version=2))
        self.assertTrue(any(row["editable"] for row in state["edit_map"]["lines"]))
        self.assertEqual(state["draft"]["sections"][0]["components"][1]["body"],
                         "You might feel dizzy while taking this medicine.")
        self.assertEqual(state["draft"]["sections"][0]["components"][0], self.draft["sections"][0]["components"][0])

    def test_diagnostics_counts_real_model_calls_and_skipped_stages(self):
        trace = RevisionDiagnostics()
        result = self.apply(ai=True, trace=trace)
        self.assertEqual(result["status"], "accepted", result)
        event = trace.event(200)
        self.assertEqual((event["generator_llm_calls"], event["reviewer_llm_calls"], event["llm_calls"]), (1, 2, 3))
        for stage in ("baseline_reviewer", "candidate_reviewer", "rule_validation", "objective_validation"):
            self.assertGreaterEqual(event["stages"][stage]["elapsed_ms"], 0)
            self.assertGreater(event["stages"][stage]["calls"], 0)

        trace = RevisionDiagnostics()
        existing = self.draft["sections"][0]["components"][1]["body"]
        self.llm.generate.return_value = json.dumps({"body": existing})
        semantic = self.direct_semantic()
        result = apply_education_revision(
            self.state, self.target, binding=self.binding, generator=self.generator, context=self.context,
            mode="ai", instruction="Rewrite.", llm=self.llm, semantic_llm=semantic, trace=trace,
        )
        self.assertEqual(result["reason"], "revision_unchanged")
        event = trace.event(409)
        self.assertEqual(event["failure_stage"], "candidate_build")
        self.assertEqual((event["generator_llm_calls"], event["reviewer_llm_calls"]), (1, 1))
        self.assertNotIn("candidate_reviewer", event["stages"])

        trace = RevisionDiagnostics()
        self.assertEqual(self.apply(trace=trace)["status"], "accepted")
        event = trace.event(200)
        self.assertEqual(event["llm_calls"], 0)
        self.assertNotIn("semantic_validation", event["stages"])
        self.assertEqual(event["stages"]["rule_validation"]["calls"], 2)

    def test_objective_quote_diagnostic_logs_code_without_returned_value(self):
        trace = RevisionDiagnostics()
        revised = "This medicine helps slow a fast heartbeat."
        self.llm.generate.return_value = json.dumps({"body": revised})
        semantic = self.direct_semantic(revised=revised)
        baseline, candidate = list(semantic.generate.side_effect)
        invalid = json.loads(candidate)
        invalid["objective_mentions"]["EDU_02c.KN_001"] = {"private": "PRIVATE_RETURNED_VALUE"}
        semantic.generate.side_effect = [baseline, json.dumps(invalid)]
        result = apply_education_revision(
            self.state, self.direct_target, binding=self.binding, generator=self.generator, context=self.context,
            mode="ai", instruction="Rewrite.", llm=self.llm, semantic_llm=semantic, trace=trace,
        )
        self.assertEqual(result["reason"], "revision_objective_inclusion_not_verified")
        event = trace.event(409)
        self.assertEqual(event["failure_stage"], "candidate_objectives")
        self.assertEqual(event["review_details"]["candidate_reviewer"]["diagnostic_codes"],
                         ["invalid_objective_quote"])
        self.assertNotIn("PRIVATE_RETURNED_VALUE", json.dumps(event))

    def test_apply_checks_current_permission_before_any_llm(self):
        semantic = Mock()
        with patch.object(self.generator.catalog, "_source_allowed", return_value=False):
            result = self.apply(ai=True, semantic=semantic)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["reason"], "revision_baseline_rules_or_evidence_failed")
        self.assertNotIn("revision_state", result)
        self.llm.generate.assert_not_called()
        semantic.generate.assert_not_called()

    def test_apply_rejects_failures_and_preserves_base_state(self):
        before = deepcopy(self.state)
        original_review = EducationGuideReview.review
        for case, reason in (
            ("rule", "revision_rule_validation_failed"),
            ("meaning", "revision_semantic_validation_failed"),
            ("required", "revision_required_objective_regressed"),
            ("optional", "revision_objective_inclusion_not_verified"),
            ("removed", "revision_target_removed"),
            ("outside", "revision_review_changed_draft"),
            ("clinical", "revision_review_changed_draft"),
            ("exception", "revision_review_or_response_failed"),
        ):
            calls = []

            def review_call(reviewer, draft, context, **kwargs):
                calls.append(draft)
                reviewed = original_review(reviewer, draft, context, **kwargs)
                if len(calls) == 1:
                    return reviewed
                if case == "rule":
                    reviewed["rule_validation"]["status"] = "blocked"
                elif case == "meaning":
                    reviewed["semantic_validation"]["sections"][0]["rag_assessments"]["SUPPLEMENT"] = "not_supported"
                elif case in {"required", "optional"}:
                    kind = "optional" if case == "optional" else "fixed_required"
                    row = next(item for item in reviewed["objective_validation"]
                               if item["kind"] == kind and item["outcome"] == "supported_inclusion")
                    row["outcome"] = "inclusion_not_verified"
                elif case == "removed":
                    reviewed["draft"]["sections"][0]["components"].pop()
                elif case == "outside":
                    reviewed["draft"]["sections"][0]["components"][0]["body"] = "Changed outside the target."
                elif case == "clinical":
                    reviewed["confirmed_clinical_plan"]["discharge_medications"] = []
                else:
                    raise RuntimeError("PRIVATE FAILURE")
                return reviewed

            with self.subTest(case=case), patch.object(EducationGuideReview, "review", autospec=True,
                                                      side_effect=review_call):
                trace = RevisionDiagnostics()
                result = self.apply(ai=True, trace=trace)
                self.assertEqual(len(calls), 2)
                expected_stage = {"meaning": "candidate_semantic", "required": "candidate_objectives",
                                  "optional": "candidate_objectives"}.get(case)
                if expected_stage:
                    self.assertEqual(trace.event(409)["failure_stage"], expected_stage)
                    self.assertEqual(trace.event(409)["reason"], reason)
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(result["reason"], reason)
                self.assertNotIn("revision_state", result)
                self.assertNotIn("guide_content", result)
                self.assertFalse(result["patient_release_enabled"])
                self.assertEqual(self.state, before)


    def direct_semantic(self, *, prior=None, revised=None, supported=True, quote=True):
        direct, supplement = self.draft["sections"][0]["components"]
        kid, rag_body = direct["knowledge_id"], supplement["body"]
        replies = []
        for body in (prior, revised):
            if body is None:
                replies.append({"verdict": "supported", "supported_evidence_ids": ["SUPPLEMENT"],
                                "objective_mentions": {"EDU_02c.SUPPLEMENT": rag_body}})
                continue
            mentions = {"EDU_02c.SUPPLEMENT": rag_body}
            if quote:
                mentions[f"EDU_02c.{kid}"] = body
            replies.append({"evidence_assessments": {kid: "supported" if supported else "not_supported",
                                                     "SUPPLEMENT": "supported"}, "objective_mentions": mentions,
                            "revision_quality": QUALITY_PASS})
        semantic = Mock()
        semantic.generate.side_effect = [json.dumps(reply) for reply in replies]
        return semantic

    def apply_direct_target(self, edit, *, state=None, version=1, semantic=None):
        return apply_education_revision(
            self.state if state is None else state, self.direct_target,
            binding=dict(self.binding, base_version=version), generator=self.generator, context=self.context,
            semantic_llm=semantic, llm=self.llm, **edit,
        )

    def test_direct_lookup_manual_and_ai_sequential_revisions(self):
        original = deepcopy(self.state)
        manual = "This medicine helps slow a fast heartbeat."
        semantic = Mock()
        result = self.apply_direct_target({"mode": "direct", "replacement_body": manual}, semantic=semantic)
        self.assertEqual(result["status"], "accepted", result)
        self.llm.generate.assert_not_called()
        semantic.generate.assert_not_called()
        validation = result["guide_content"]["validation"]
        self.assertEqual(validation["validation_scope"], "rules_only")
        self.assertEqual(validation["semantic_validation"]["status"], "not_run")
        outcomes = {row["knowledge_id"]: row["outcome"] for row in validation["objective_validation"]["objectives"]}
        self.assertEqual(outcomes["KN_001"], "inclusion_not_verified")
        self.assertEqual(outcomes["SUPPLEMENT"], "supported_inclusion")
        version_two = verify_revision_state(result["revision_state"], **dict(self.binding, base_version=2))
        self.assertEqual(version_two["draft"]["sections"][0]["components"][0]["body_origin"], "manual_revision")
        self.assertEqual(version_two["validation_snapshot"]["pending_manual_components"],
                         [{"module_id": "EDU_02c", "knowledge_id": "KN_001", "semantic_status": "not_run",
                           "objective_status": "inclusion_not_verified", "requires_clinician_review": True}])
        failure = self.apply_direct_target({"mode": "ai", "instruction": "Use simpler wording."},
                                           state=result["revision_state"], version=2,
                                           semantic=self.direct_semantic(prior=manual, quote=False))
        self.assertEqual(failure["reason"], "revision_baseline_semantic_validation_failed")
        self.assertNotIn("revision_state", failure)
        self.llm.generate.assert_not_called()
        self.assertTrue(next(row for row in version_two["edit_map"]["lines"]
                             if self.coordinates(row) == self.direct_target)["editable"])

        ai = "This medicine helps keep a fast heartbeat slower."
        self.llm.generate.return_value = json.dumps({"body": ai})
        result = self.apply_direct_target({"mode": "ai", "instruction": "Use simpler wording."},
                                          state=result["revision_state"], version=2,
                                          semantic=self.direct_semantic(prior=manual, revised=ai))
        self.assertEqual(result["status"], "accepted", result)
        self.llm.generate.assert_called_once()
        data = json.loads(self.llm.generate.call_args.args[0].splitlines()[-1])
        self.assertEqual(data["existing_body"], manual)
        version_three = verify_revision_state(result["revision_state"], **dict(self.binding, base_version=3))
        self.assertNotIn("pending_manual_components", version_three["validation_snapshot"])
        self.assertEqual(result["guide_content"]["validation"]["validation_scope"], "rules_semantic_objectives")
        section = version_three["draft"]["sections"][0]
        self.assertEqual(section["components"][0]["body_origin"], "ai_revision")
        self.assertEqual(section["components"][0]["body"], ai)
        self.assertEqual(section["components"][1], self.draft["sections"][0]["components"][1])
        self.assertEqual(section["evidence"], self.draft["sections"][0]["evidence"])
        self.assertEqual(version_three["draft"]["objective_validation"], self.draft["objective_validation"])
        self.assertEqual(version_three["draft"]["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
        self.assertFalse(result["guide_content"]["patient_release_enabled"])
        self.assertEqual(self.state, original)

        tampered = deepcopy(result["revision_state"])
        tampered["payload"]["draft"]["sections"][0]["components"][0]["body_origin"] = "manual_revision"
        rejection = self.apply_direct_target({"mode": "ai", "instruction": "Rewrite."},
                                             state=tampered, version=3, semantic=Mock())
        self.assertEqual(rejection["reason"], "invalid_revision_signature")
        self.llm.generate.assert_called_once()

    def test_direct_lookup_rejects_unverified_purpose_claim_or_clinical_change(self):
        body = "This medicine helps slow a fast heartbeat."
        snapshot = deepcopy(self.state)
        for replacement, semantic, reason in (
            (body, self.direct_semantic(revised=body, quote=False), "revision_objective_inclusion_not_verified"),
            (body, self.direct_semantic(revised=body, supported=False), "revision_semantic_validation_failed"),
            ("Take 10 mg every night.", self.direct_semantic(), "model_supplied_numeric_instruction"),
        ):
            with self.subTest(reason=reason):
                edit = {"mode": "direct", "replacement_body": replacement}
                if replacement == body:
                    self.llm.generate.return_value = json.dumps({"body": replacement})
                    edit = {"mode": "ai", "instruction": "Rewrite."}
                result = self.apply_direct_target(edit, semantic=semantic)
                self.assertEqual((result["status"], result["reason"]), ("rejected", reason))
                self.assertNotIn("revision_state", result)
                self.assertEqual(self.state, snapshot)
        self.assertEqual(self.llm.generate.call_count, 2)

    def test_manual_rag_revision_remains_visible_and_editable_without_semantic_model(self):
        semantic = Mock()
        before = deepcopy(self.legacy_state)
        for version, body in enumerate(("This medicine may cause dizziness.", "You may feel dizzy."), start=1):
            result = apply_education_revision(
                before, self.target, binding=dict(self.binding, base_version=version),
                generator=self.generator, context=self.context, mode="direct",
                replacement_body=body, semantic_llm=semantic, llm=self.llm,
            )
            self.assertEqual(result["status"], "accepted", result)
            response = result["guide_content"]
            self.assertTrue(response["requires_clinician_review"])
            self.assertFalse(response["patient_release_enabled"])
            self.assertIn(body, json.dumps(response["composed_guide"]))
            checks = response["validation"]["semantic_validation"]["sections"]
            self.assertEqual(checks[0]["rag_assessments"]["SUPPLEMENT"], "not_run")
            snapshot = result["revision_state"]["payload"]["validation_snapshot"]
            self.assertEqual(len(snapshot["pending_manual_components"]), 1)
            before = result["revision_state"]
        tampered = deepcopy(before)
        tampered["payload"]["validation_snapshot"]["pending_manual_components"].clear()
        rejected = apply_education_revision(
            tampered, self.target, binding=dict(self.binding, base_version=3),
            generator=self.generator, context=self.context, mode="direct",
            replacement_body="You may feel dizzy while taking this medicine.", semantic_llm=semantic,
        )
        self.assertEqual(rejected["reason"], "invalid_revision_signature")
        semantic.generate.assert_not_called()
        self.llm.generate.assert_not_called()

    def test_manual_revision_still_rechecks_signatures_and_permissions(self):
        semantic = Mock()
        with patch.object(self.generator.catalog, "_source_allowed", return_value=False):
            result = self.apply(semantic=semantic)
        self.assertEqual(result["reason"], "revision_baseline_rules_or_evidence_failed")
        self.assertNotIn("revision_state", result)
        semantic.generate.assert_not_called()
        self.llm.generate.assert_not_called()


    def configure_diuretic(self, *names):
        self.configure_hybrid(names or ("carvedilol", "furosemide"), direct_role=(
            "KN_012", "direct_lookup", "diuretic_purpose", "confirmed_discharge_medication_matches_diuretic",
            "이뇨제는 몸에 쌓인 여분의 물과 소금이 소변으로 빠져나가도록 돕습니다.",
        ))

    def test_kn012_ai_then_manual_revision_preserves_other_content(self):
        self.configure_diuretic()
        base = deepcopy(self.state)
        ai_body = "이 약은 몸에 쌓인 과도한 수분과 소금을 소변으로 배출하도록 도와줍니다."
        self.llm.generate.return_value = json.dumps({"body": ai_body})
        first = self.apply_direct_target({"mode": "ai", "instruction": "Use simpler wording."},
                                         semantic=self.direct_semantic(revised=ai_body))
        self.assertEqual(first["status"], "accepted", first)
        scoped = json.loads(self.llm.generate.call_args.args[0].splitlines()[-1])["scoped_evidence"]
        self.assertTrue(scoped.startswith("이 약은 "))

        body = "이뇨제는 몸에 쌓인 불필요한 물과 소금을 소변으로 내보내는 데 도움을 줍니다."
        normalized = "이 약은" + body.removeprefix("이뇨제는")
        second = self.apply_direct_target({"mode": "direct", "replacement_body": body},
                                          state=first["revision_state"], version=2,
                                          semantic=self.direct_semantic(prior=ai_body, revised=normalized))
        self.assertEqual(second["status"], "accepted", second)
        signed = verify_revision_state(second["revision_state"], **dict(self.binding, base_version=3))
        result = signed["draft"]
        section = result["sections"][0]
        self.assertEqual(section["components"][0]["body"], normalized)
        self.assertEqual(section["components"][0]["confirmed_medications"], ["furosemide"])
        self.assertEqual(section["components"][1], self.draft["sections"][0]["components"][1])
        self.assertEqual(section["evidence"], self.draft["sections"][0]["evidence"])
        self.assertEqual(result["objective_validation"], self.draft["objective_validation"])
        self.assertEqual(result["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
        self.assertEqual(self.state, base)
        self.llm.generate.assert_called_once()

        unchanged = self.apply_direct_target(
            {"mode": "direct", "replacement_body": body}, state=second["revision_state"], version=3,
            semantic=self.direct_semantic(prior=normalized))
        self.assertEqual(unchanged["reason"], "revision_unchanged")

    def test_manual_medication_education_changes_preserve_prescriptions_and_history(self):
        self.configure_diuretic()
        original = deepcopy(self.state)
        body = "이 약에 대해 궁금한 점을 적어 진료 때 질문하세요."
        semantic = Mock()
        first = self.apply_direct_target({"mode": "direct", "replacement_body": body}, semantic=semantic)
        self.assertEqual(first["status"], "accepted", first)
        signed = verify_revision_state(first["revision_state"], **dict(self.binding, base_version=2))
        part = signed["draft"]["sections"][0]["components"][0]
        self.assertEqual(part["body"], body)
        self.assertEqual(part["body_origin"], "manual_revision")
        self.assertEqual(part["confirmed_medications"], ["furosemide"])
        self.assertEqual(signed["draft"]["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
        self.assertEqual(signed["draft"]["sections"][0]["evidence"], self.draft["sections"][0]["evidence"])
        second = self.apply_direct_target({"mode": "direct", "replacement_body": body + " 질문을 기록해 두세요."},
                                          state=first["revision_state"], version=2, semantic=semantic)
        self.assertEqual(second["status"], "accepted", second)
        self.assertEqual(second["version"], 3)
        self.assertEqual(self.state, original)
        semantic.generate.assert_not_called()
        self.llm.generate.assert_not_called()

    def test_kn012_manual_blocks_new_medication_directions_without_issuing_state(self):
        self.configure_diuretic()
        base = issue_revision_state(self.draft, self.state["payload"]["edit_map"], **dict(self.binding, base_version=4))
        snapshot = deepcopy(base)
        original = self.draft["sections"][0]["components"][0]["body"]
        semantic = Mock()
        cases = (
            ("아스피린을 추가로 복용하세요.", "manual_medication_instruction_blocked"),
            ("가상의약품을 새로 복용하세요.", "manual_medication_instruction_blocked"),
            ("가상의약품을 추가하세요.", "manual_medication_instruction_blocked"),
            ("복용량을 절반으로 조절하세요.", "manual_medication_instruction_blocked"),
            ("복용 횟수를 두 번 더 늘려 주세요.", "manual_medication_instruction_blocked"),
            ("복용을 중단하시기 바랍니다.", "manual_medication_instruction_blocked"),
            ("복용을 시작하세요.", "manual_medication_instruction_blocked"),
            ("복용을 다시 시작하세요.", "manual_medication_instruction_blocked"),
            ("다시 복용하세요.", "manual_medication_instruction_blocked"),
            ("변경하지 말고 아스피린을 추가로 복용하세요.", "manual_medication_instruction_blocked"),
            ("가상의약품을 추가로 복용할 수도 있습니다.", "manual_medication_instruction_needs_review"),
            ("아스피린을 추가로 복용한 뒤 의료진에게 문의하세요.", "manual_medication_instruction_needs_review"),
        )
        with patch("education_revision.issue_revision_state") as issue:
            for sentence, reason in cases:
                with self.subTest(sentence=sentence):
                    result = self.apply_direct_target({"mode": "direct", "replacement_body": f"{original} {sentence}"},
                                                      version=4, state=base, semantic=semantic)
                    self.assertEqual((result["status"], result.get("reason")), ("rejected", reason))
                    self.assertTrue(result["requires_clinician_review"])
                    self.assertFalse(result["patient_release_enabled"])
                    self.assertNotIn("version", result)
                    self.assertNotIn("revision_state", result)
            issue.assert_not_called()
        self.assertEqual(base, snapshot)
        self.llm.generate.assert_not_called()
        semantic.generate.assert_not_called()

    def test_kn012_manual_allows_cautions_consultation_and_education_without_llm(self):
        self.configure_diuretic()
        semantic = Mock()
        for sentence in (
            "임의로 복용량을 변경하지 마세요.",
            "복용을 중단할지 의료진과 상의하세요.",
            "복용량을 바꾸기 전에, 담당의와 상의하세요.",
            "복용해야 하는지 의료진에게 문의하세요.",
            "이 약은 소변량을 늘려 여분의 수분이 나가도록 돕습니다.",
            "몸 상태가 나빠지면 운동을 중단하고 쉬세요.",
        ):
            with self.subTest(sentence=sentence):
                result = self.apply_direct_target(
                    {"mode": "direct", "replacement_body": sentence}, semantic=semantic)
                self.assertEqual(result["status"], "accepted", result)
                self.assertEqual(result["guide_content"]["validation"]["validation_scope"], "rules_only")
                self.assertTrue(result["requires_clinician_review"])
                self.assertFalse(result["patient_release_enabled"])
        semantic.generate.assert_not_called()
        self.llm.generate.assert_not_called()

    def test_kn012_normalizes_particles_and_blocks_unbound_terms_in_both_modes(self):
        for names, subject, direction in (
            (("carvedilol", "furosemide"), "이 약이", "이 약으로"),
            (("carvedilol", "furosemide", "torsemide"), "이 약들이", "이 약들로"),
        ):
            self.configure_diuretic(*names)
            for mode in ("direct", "ai"):
                for body, expected in (
                    ("이뇨제가 수분 배출을 돕습니다.", f"{subject} 수분 배출을 돕습니다."),
                    ("이뇨제로 수분을 배출합니다.", f"{direction} 수분을 배출합니다."),
                ):
                    edit = {"replacement_body": body}
                    if mode == "ai":
                        self.llm.generate.return_value = json.dumps({"body": body})
                        edit = {"instruction": "Rewrite."}
                    with self.subTest(names=names, mode=mode, body=body):
                        result = self.revise(mode=mode, target=self.direct_target, **edit)
                        self.assertEqual(result["draft"]["sections"][0]["components"][0]["body"], expected)
            for body, reason in (
                ("이뇨제와 베타차단제는 수분 배출을 돕습니다.", "unbound_medication_mention"),
                ("이뇨제와 디곡신은 수분 배출을 돕습니다.", "unbound_medication_mention"),
                ("Diuretics can help remove excess fluid.", "unbound_medication_mention"),
                ("이뇨제는 늘리세요.", "model_supplied_medication_change"),
                ("이뇨제는 끊으세요.", "prohibited_instruction"),
            ):
                with self.subTest(names=names, body=body), self.assertRaisesRegex(ValueError, reason):
                    self.revise(target=self.direct_target, replacement_body=body)


class DirectTestRevisionTests(unittest.TestCase):
    original = ("혈액 속 크레아티닌은 근육에서 생기는 노폐물입니다. "
                "이 수치는 콩팥이 노폐물을 걸러내는 기능을 살피는 데 도움이 됩니다.")
    candidate = ("혈액 속 크레아티닌은 근육에서 생기는 노폐물입니다. "
                 "이 수치를 통해 콩팥이 노폐물을 걸러내는 기능을 제대로 수행하고 있는지 확인하는 데 도움이 됩니다.")
    label = "혈청 크레아티닌 검사"
    mid = "EDU_08c"
    kid = "KN_059"

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {SECRET_ENV: "synthetic test key"}))
        fixture = fixtures.EducationGuideGeneratorTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        module = fixtures.module(self.mid, ["confirmed_followup_tests"])
        module["parent_education_ids"] = ["EDU_08"]
        module["v4_knowledge_linkage"] = {"evidence_objectives": [{
            "objective_id": f"{self.mid}.{self.kid}", "kind": "fixed_required",
            "candidates": [{"knowledge_id": self.kid, "lookup_mode": "direct_lookup",
                            "confirmed_test_codes_any_of": ["serum_creatinine"]}],
        }]}
        fixture.catalog["modules"] = [module]
        fixture.catalog["knowledge_items"] = [
            dict(fixtures.knowledge("KN_001", self.mid), id=self.kid, candidate_patient_education_text=self.original)
        ]
        fixture.catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence", "data_keys": ["confirmed_followup_tests"],
        }}
        fixture.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True,
                "direct_lookup_enabled": True, "rag_search_enabled": False,
                "selected": [fixtures.selected(self.mid, slots=["confirmed_followup_tests"])]}
        self.context = fixtures.EducationContextBuilder(fixture.path).build(
            plan, {"confirmed_heart_failure": True},
            {"confirmed_followup_tests": [{"code": "serum_creatinine", "scheduled_date": "2030-05-11"}]},
        )
        self.generator = fixtures.EducationGuideGenerator(fixture.path, llm=fixture.llm)
        review = EducationGuideReview(self.generator).generate(self.context)
        fixture.llm.generate.assert_not_called()
        self.assertEqual(review["rule_validation"]["status"], "checks_passed")
        self.draft = review["draft"]
        initial = self.draft["sections"][0]["components"][0]
        self.assertEqual(initial["body"], self.original)
        self.assertEqual(initial["text"], f"{self.label} \u2014 {self.original}")
        _, edit_map = compose_education_guide_with_edit_map({
            "validation": review, "confirmed_clinical_plan": self.draft["confirmed_clinical_plan"],
            "education_categories": {"EDU_08": {"sections": self.draft["sections"]}},
        }, review=review)
        self.target = EducationRevisionTests.coordinates(next(row for row in edit_map["lines"] if row["editable"]))
        encounter = {"subject_id": "SYN", "hadm_id": "ADM"}
        self.binding = {**encounter, "guide_id": "GUIDE", "base_version": 1,
                        "normalized_inputs": {key: encounter for key in ("patient", "prediction", "discharge")},
                        "artifact_hashes": {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64}}
        self.state = issue_revision_state(self.draft, edit_map, **self.binding)
        self.writer, self.semantic = Mock(), Mock()

    def apply(self, **edit):
        return apply_education_revision(self.state, self.target, binding=self.binding, generator=self.generator,
                                        context=self.context, llm=self.writer, semantic_llm=self.semantic, **edit)

    def test_existing_d001_candidate_uses_server_label_in_both_modes(self):
        displayed = f"{self.label} \u2014 {self.candidate}"
        self.writer.generate.return_value = json.dumps({"body": self.candidate})
        self.semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": [self.kid],
            "revision_quality": QUALITY_PASS,
            "objective_mentions": {f"{self.mid}.{self.kid}": displayed},
        })
        for edit in ({"mode": "direct", "replacement_body": self.candidate},
                     {"mode": "ai", "instruction": "Explain the test purpose in more detail."}):
            with self.subTest(mode=edit["mode"]):
                result = self.apply(**edit)
                self.assertEqual(result["status"], "accepted", result)
                draft = result["revision_state"]["payload"]["draft"]
                section, = draft["sections"]
                part, = section["components"]
                self.assertEqual(part["body"], self.candidate)
                self.assertEqual(part["text"], displayed)
                self.assertEqual(part["confirmed_tests"], [{"code": "serum_creatinine", "name": self.label}])
                self.assertEqual(section["evidence"], self.draft["sections"][0]["evidence"])
                self.assertEqual(draft["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
                if edit["mode"] == "direct":
                    self.assertEqual(result["guide_content"]["validation"]["validation_scope"], "rules_only")
                    self.writer.generate.assert_not_called()
                    self.semantic.generate.assert_not_called()
        self.writer.generate.assert_called_once()
        self.semantic.generate.assert_called_once()

    def test_rag_component_still_requires_a_matching_test_name_in_raw_body(self):
        ledger = []
        prepared, clinical, _ = self.generator._prepare_generation(self.context, ledger)
        blueprints, _ = self.generator._hybrid_sections(prepared, clinical, self.context, ledger)
        entry, = blueprints[self.mid]
        rag = dict(entry, record=dict(entry["record"], method="rag"))
        with self.assertRaisesRegex(ValueError, "confirmed_test_binding_mismatch"):
            self.generator._supplement_component(prepared[0], rag, self.candidate)

    def test_full_label_is_not_duplicated_and_contextual_wording_is_allowed(self):
        for body in (f"{self.label}는 콩팥 기능을 살피는 데 도움이 됩니다.",
                     "이 검사는 콩팥 기능을 살피는 데 도움이 됩니다.",
                     "이번 검사 결과로 콩팥 기능을 살펴볼 수 있습니다."):
            with self.subTest(body=body):
                result = self.apply(mode="direct", replacement_body=body)
                self.assertEqual(result["status"], "accepted", result)
                part, = result["revision_state"]["payload"]["draft"]["sections"][0]["components"]
                self.assertEqual(part["text"].count(self.label), 1)

    def test_manual_test_schedule_mismatch_never_signs(self):
        for text in ("2030-06-01", "2030. 5. 12.", "5월 12일", "2030년 5월 11일 오후 3시",
                     "09:30", "오전 열 시", "12일", "20300512", "2030-05-11 또는 2030-06-01",
                     "2030-05-11T09", "이틀 뒤", "퇴원 이틀 후", "퇴원 후 2주", "며칠 뒤", "다음주", "금요일", "토요일",
                     "(토)", "2030-05-11 일요일", "5월 11일(금)", "2030-05-11 Sunday",
                     "2030-05-11이 아니라 그 다음 날", "2030-05-11 토요일 또는 일요일"):
            with self.subTest(text=text), patch("education_revision.issue_revision_state") as sign:
                result = self.apply(mode="direct", replacement_body=f"{self.candidate} 검사는 {text}입니다.")
                self.assertEqual(result["status"], "rejected")
                self.assertNotIn("revision_state", result)
                sign.assert_not_called()

    def test_manual_test_date_requires_confirmed_schedule(self):
        with patch("education_guide_generator._bound_test_date", return_value=None), \
                patch("education_revision.issue_revision_state") as sign:
            result = self.apply(mode="direct", replacement_body=self.candidate + " 검사는 2030-05-11 토요일입니다.")
        self.assertEqual(result["status"], "rejected")
        self.assertNotIn("revision_state", result)
        sign.assert_not_called()

    def test_manual_matching_test_date_preserves_signed_plan(self):
        for text in ("2030년 5월 11일", "2030-05-11 토요일", "5월 11일(토)", "2030-05-11, Saturday"):
            with self.subTest(text=text):
                result = self.apply(mode="direct", replacement_body=f"{self.candidate} 검사는 {text}입니다.")
                self.assertEqual(result["status"], "accepted", result)
                signed = verify_revision_state(result["revision_state"], **dict(self.binding, base_version=2))
                self.assertEqual(signed["draft"]["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])

    def test_new_tests_schedules_unrelated_text_and_tampered_binding_are_blocked(self):
        for tail, reason in (
            ("칼륨 검사 결과도 확인합니다.", "confirmed_test_binding_mismatch"),
            ("갑상샘 검사 결과를 확인합니다.", "confirmed_test_binding_mismatch"),
            ("소변 크레아티닌 검사 결과도 확인합니다.", "confirmed_test_binding_mismatch"),
            ("추가로 알 수 없는 검사를 받으세요.", "unconfirmed_test_plan"),
            ("다음 주에 검사가 예약되어 있습니다.", "unconfirmed_test_plan"),
            ("검사는 2030년 6월 1일입니다.", "model_supplied_numeric_instruction"),
        ):
            with self.subTest(tail=tail):
                result = self.apply(mode="direct", replacement_body=f"{self.candidate} {tail}")
                self.assertEqual(result.get("reason"), reason)
                self.assertNotIn("revision_state", result)
        unrelated = self.apply(mode="direct", replacement_body="매일 식사를 잘 챙기세요.")
        self.assertEqual(unrelated.get("reason"), "confirmed_test_binding_mismatch")
        approved = self.apply(mode="direct", replacement_body=self.candidate)
        self.assertEqual(approved["status"], "accepted", approved)
        candidate = approved["revision_state"]["payload"]["draft"]
        candidate["sections"][0]["components"][0]["confirmed_tests"][0]["code"] = "bun"
        reviewed = EducationGuideReview(self.generator).review_rules(
            candidate, self.context, direct_revision_origins={(self.mid, self.kid): "manual_revision"})
        self.assertIsNone(reviewed["draft"])
        self.assertIn("hybrid_content_or_binding_changed",
                      {row["code"] for row in reviewed["rule_validation"]["issues"]})
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()


class SourceBasedDirectRevisionTests(unittest.TestCase):
    sources = {
        "EDU_01a": ("KN_001", "심부전은 심장 기능과 관련된 상태입니다."),
        "EDU_03a": ("KN_015", "같은 조건에서 체중을 확인하세요."),
        "EDU_04a": ("KN_022", "증상이 새로 나타나거나 악화되면 담당 의료진에게 연락하세요."),
        "EDU_05a": ("KN_039", "짜게 먹으면 몸에 수분이 쌓일 수 있습니다."),
        "EDU_09b": ("KN_023", "콩팥 상태를 고려해 식사 지침을 확인하세요."),
        "EDU_04b": ("KN_021", "가슴 통증이 지속되면 즉시 응급실로 가세요."),
    }

    def setUp(self):
        self.enterContext(patch.dict(os.environ, {SECRET_ENV: "source revision test key"}))
        fixture = fixtures.EducationGuideGeneratorTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.catalog["modules"] = []
        fixture.catalog["knowledge_items"] = []
        for mid, (kid, text) in self.sources.items():
            module = fixtures.module(mid)
            module["parent_education_ids"] = [mid[:6]]
            row = dict(fixtures.knowledge("KN_001", mid), id=kid,
                       candidate_patient_education_text=text, deduplication={"canonical_render_key": kid})
            if mid == "EDU_09b":
                row["applicability"]["all_of"].append("confirmed_ckd")
            fixture.catalog["modules"].append(module)
            fixture.catalog["knowledge_items"].append(row)
        fixture.catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence", "data_keys": [],
        }}
        fixture.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True,
                "direct_lookup_enabled": True, "rag_search_enabled": False,
                "selected": [fixtures.selected(mid, [kid]) for mid, (kid, _) in self.sources.items()]}
        self.context = fixtures.EducationContextBuilder(fixture.path).build(
            plan, {"confirmed_heart_failure": True, "confirmed_ckd": True,
                   "confirmed_ckd_education_need": True, "confirmed_worsening_response_plan": True}, {},
        )
        self.generator = fixtures.EducationGuideGenerator(fixture.path, llm=fixture.llm)
        self.review = EducationGuideReview(self.generator).generate(self.context)
        fixture.llm.generate.assert_not_called()
        self.draft = self.review["draft"]
        self.assertEqual(self.review["rule_validation"]["status"], "checks_passed", self.review["rule_validation"])
        categories = {}
        for section in self.draft["sections"]:
            category = categories.setdefault(section["module_id"][:6], {"sections": []})
            category["sections"].append(section)
        self.response = {
            "validation": self.review, "confirmed_clinical_plan": {"followup_tests": [{"code": "bun", "scheduled_date": "2030-01-05"}]},
            "education_categories": categories,
        }
        _, self.map = compose_education_guide_with_edit_map(self.response, review=self.review)
        encounter = {"subject_id": "SYN", "hadm_id": "ADM"}
        self.binding = {**encounter, "guide_id": "GUIDE", "base_version": 1,
                        "normalized_inputs": {key: encounter for key in ("patient", "prediction", "discharge")},
                        "artifact_hashes": {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64}}
        self.state = issue_revision_state(self.draft, self.map, **self.binding)
        self.writer, self.semantic = Mock(), Mock()

    def line(self, mid, edit_map=None):
        return next(row for row in (self.map if edit_map is None else edit_map)["lines"]
                    if any(origin.get("module_id") == mid for origin in row["origins"]))

    def apply(self, mid, **edit):
        target = EducationRevisionTests.coordinates(self.line(mid))
        return apply_education_revision(self.state, target, binding=self.binding, generator=self.generator,
                                        context=self.context, llm=self.writer, semantic_llm=self.semantic, **edit)

    def test_new_map_opens_verified_legacy_education_and_keeps_protected_lines_locked(self):
        legacy = deepcopy(self.review)
        for row in legacy["semantic_validation"]["sections"]:
            row.pop("source_based_direct_ids", None)
        _, old = compose_education_guide_with_edit_map(self.response, review=legacy)
        for mid in ("EDU_01a", "EDU_03a", "EDU_05a", "EDU_09b"):
            with self.subTest(module=mid):
                self.assertEqual(self.line(mid, old)["reason"], "direct_revision_not_verified")
                self.assertTrue(self.line(mid)["editable"])
        self.assertEqual(self.line("EDU_04b")["reason"], "protected_education_content")
        self.assertTrue(any(row["reason"] == "confirmed_clinical_information" for row in self.map["lines"]))
        denied = self.apply("EDU_04b", mode="ai", instruction="Simplify.")
        self.assertEqual(denied["reason"], "revision_target_locked")
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()

    def test_manual_legacy_rephrasing_does_not_claim_preservation(self):
        result = self.apply("EDU_03a", mode="direct", replacement_body="같은 조건에서 체중을 확인해 주세요.")
        self.assertEqual(result["status"], "accepted", result)
        validation = result["guide_content"]["validation"]
        self.assertEqual(validation["validation_scope"], "rules_only")
        self.assertEqual(validation["pending_manual_components"][0]["objective_status"], "inclusion_not_verified")
        self.assertEqual(result["revision_state"]["payload"]["draft"]["objective_validation"], [])
        for mid, wording in (("EDU_01a", "심부전은 심장 기능과 관련된 상태예요."),
                             ("EDU_09b", "콩팥 상태를 고려해 식사 지침을 확인해 주세요.")):
            edited = self.apply(mid, mode="direct", replacement_body=wording)
            self.assertEqual(edited["status"], "accepted", edited)
        for replacement in ("체중을 확인해 주세요.",
                            "같은 조건에서 체중을 확인하세요. 상담할 질문을 적어 두세요.",
                            "진료 때 생활 속 어려움을 의료진에게 알려 주세요."):
            with self.subTest(replacement=replacement):
                edited = self.apply("EDU_03a", mode="direct", replacement_body=replacement)
                self.assertEqual(edited["status"], "accepted", edited)
                draft = edited["revision_state"]["payload"]["draft"]
                section = next(row for row in draft["sections"] if row["module_id"] == "EDU_03a")
                self.assertEqual(section["components"][0]["body"], replacement)
                self.assertEqual(draft["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
                validation = edited["guide_content"]["validation"]
                self.assertEqual(validation["validation_scope"], "rules_only")
                self.assertEqual(validation["semantic_validation"]["status"], "not_run")
                self.assertEqual(validation["pending_manual_components"][0]["objective_status"], "inclusion_not_verified")
                self.assertFalse(edited["patient_release_enabled"])
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()

    def test_ai_rephrasing_blocks_added_contact_urgency_and_keeps_neutral_contact(self):
        mid, kid = "EDU_04a", "KN_022"
        before = deepcopy(self.state)
        for urgency in ("즉시", "바로"):
            with self.subTest(urgency=urgency):
                self.writer.generate.reset_mock()
                self.writer.generate.return_value = json.dumps({
                    "body": f"새 증상이 생기거나 더 심해지면 {urgency} 담당 의료진에게 연락하세요."})
                result = self.apply(mid, mode="ai", instruction="이해하기 쉽게 써 주세요.")
                self.assertEqual(result["reason"], "revision_protected_education_content")
                self.writer.generate.assert_called_once()
                self.semantic.generate.assert_not_called()
                self.assertNotIn("revision_state", result)
                self.assertEqual(self.state, before)
                self.assertIn("Do not add urgency words", self.writer.generate.call_args.args[0])
        self.writer.generate.return_value = json.dumps({
            "body": "새 증상이 생기거나 지금보다 더 심해지면 담당 의료진에게 연락하세요."})
        self.semantic.generate.return_value = json.dumps({
            "verdict": "supported", "supported_evidence_ids": [kid], "revision_quality": QUALITY_PASS,
            "direct_source_preservation": {kid: "preserved"}})
        result = self.apply(mid, mode="ai", instruction="이해하기 쉽게 써 주세요.")
        self.assertEqual(result["status"], "accepted", result)
        self.semantic.generate.assert_called_once()

    def test_ai_rephrasing_requires_source_preservation_as_well_as_support(self):
        mid, kid = "EDU_05a", "KN_039"
        candidate = "짜게 먹으면 몸에 물이 쌓일 수 있습니다."
        for body, verdict, preservation, expected in (
            (candidate, "supported", {kid: "preserved"}, "accepted"),
            ("짜게 먹는 습관을 살펴보세요.", "supported", {kid: "not_preserved"}, "revision_source_preservation_not_verified"),
            (candidate, "supported", None, "revision_source_preservation_not_verified"),
            (candidate, "supported", "preserved", "revision_source_preservation_not_verified"),
            (candidate, "supported", True, "revision_source_preservation_not_verified"),
            (candidate, "supported", ["preserved"], "revision_source_preservation_not_verified"),
            (candidate, "supported", {}, "revision_source_preservation_not_verified"),
            (candidate, "supported", {kid: True}, "revision_source_preservation_not_verified"),
            (candidate + " 새로운 치료가 필요합니다.", "not_supported", {kid: "preserved"},
             "revision_semantic_validation_failed"),
        ):
            with self.subTest(verdict=verdict, preservation=preservation):
                self.writer.generate.return_value = json.dumps({"body": body})
                self.semantic.generate.reset_mock()
                payload = {"verdict": verdict, "supported_evidence_ids": [kid] if verdict == "supported" else []}
                payload["revision_quality"] = QUALITY_PASS
                if preservation is not None:
                    payload["direct_source_preservation"] = preservation
                self.semantic.generate.return_value = json.dumps(payload)
                result = self.apply(mid, mode="ai", instruction="Explain more simply.")
                self.semantic.generate.assert_called_once()
                prompt = self.semantic.generate.call_args.args[0]
                self.assertIn("original_education", prompt)
                self.assertIn("as a JSON object, even for a single ID", prompt)
                self.assertIn("Do not copy the example verdicts", prompt)
                self.assertIn(json.dumps({"direct_source_preservation": {kid: "preserved"}}), prompt)
                if expected == "accepted":
                    self.assertEqual(result["status"], expected, result)
                    self.assertEqual(result["revision_state"]["payload"]["draft"]["objective_validation"], [])
                else:
                    self.assertEqual(result["reason"], expected)
                    self.assertNotIn("revision_state", result)
