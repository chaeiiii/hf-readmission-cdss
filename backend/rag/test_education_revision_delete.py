"""Exercise signed clinician deletions and follow-up revisions without a live model."""

from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from education_guide_composition import compose_education_guide_with_edit_map
from education_guide_review import EducationGuideReview
from education_revision import apply_education_revision
from education_revision_reuse import ModelIdentityGuard, attach_metadata, fingerprint, reusable
from education_revision_state import SECRET_ENV, issue_revision_state, revision_validation_snapshot
from test_education_revision import QUALITY_PASS
import test_education_guide_generator as fixtures


class EducationDeletionTests(unittest.TestCase):
    def prepare(self, shared_kind="optional", rag=False):
        self.enterContext(patch.dict("os.environ", {SECRET_ENV: "deletion test key"}))
        fixture = fixtures.EducationGuideGeneratorTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        repeated = "기록한 내용을 살펴보세요."
        contents = {"EDU_01a": {"REQUIRED": "안내받은 생활 습관을 지키세요.", "DUP_A": repeated,
                               "SINGLE": "기록을 한곳에 보관하세요."},
                    "EDU_03a": {"DUP_B": repeated, "KEEP": "기록을 진료 때 보여 주세요.",
                                "PROTECTED": "가슴 통증이 지속되면 즉시 응급실로 가세요."}}
        catalog = fixture.catalog
        catalog["modules"] = [module for module in catalog["modules"] if module["id"] not in contents]
        catalog["knowledge_items"] = []
        for mid, texts in contents.items():
            objectives = []
            for kid, text in texts.items():
                objectives.append(dict(objective_id=kid, kind="fixed_required" if kid == "REQUIRED" else "optional",
                                       candidates=[{"knowledge_id": kid}]))
                item = dict(fixtures.knowledge("KN_001", mid), id=kid, candidate_patient_education_text=text,
                            deduplication={"canonical_render_key": kid})
                if rag and kid == "SINGLE":
                    item.update(intended_use_after_approval="rag_detail", candidate_knowledge_summary_ko=text)
                if kid == "DUP_A":
                    item["related_module_ids"].append("EDU_03a")
                catalog["knowledge_items"].append(item)
            if mid == "EDU_03a":
                objectives.append(dict(objective_id="SHARED", kind=shared_kind, candidates=[
                    {"knowledge_id": "DUP_A", "render_mode": "shared_ref", "shared_from": "EDU_01a"}]))
            catalog["modules"].append(dict(fixtures.module(mid), parent_education_ids=["EDU_01"],
                                          v4_knowledge_linkage={"evidence_objectives": objectives}))
        catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence", "data_keys": list(fixtures.CLINICAL)}}
        fixture.write_catalog()
        builder = fixtures.EducationContextBuilder(fixture.path)
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True, "direct_lookup_enabled": True,
                "rag_search_enabled": rag, "selected": [dict(fixtures.selected(mid), rag_allowed_by_module_policy=rag)
                                                         for mid in contents]}

        def acquire(_plan, _selected, _mid, _facts, _needs, _query, found, _rejected, rows):
            row, = rows.values()
            evidence = builder._evidence(row, contents["EDU_01a"]["SINGLE"], "rag")
            found.append(dict(evidence, chunk_id="SYNTHETIC"))
            return "matched"

        with patch.object(builder, "_search_rag", side_effect=acquire):
            self.context = builder.build(plan, {"confirmed_heart_failure": True}, fixtures.CLINICAL,
                queries={"EDU_01a": [{"objective_id": "SINGLE", "query": "Synthetic question"}]} if rag else {})
        self.generator = fixtures.EducationGuideGenerator(fixture.path, llm=fixture.llm)
        initial_semantic = None
        if rag:
            text = contents["EDU_01a"]["SINGLE"]
            fixture.llm.generate.return_value = json.dumps({"sections": [
                {"module_id": "EDU_01a.SINGLE", "evidence_ids": ["SINGLE"], "text": text}]})
            initial_semantic = Mock()
            initial_semantic.generate.return_value = json.dumps({"verdict": "supported",
                "supported_evidence_ids": ["SINGLE"], "objective_mentions": {"SINGLE": text}})
        review = EducationGuideReview(self.generator, semantic_llm=initial_semantic).generate(self.context)
        self.draft = review["draft"]
        self.assertIsNotNone(self.draft, review)
        _, edit_map = compose_education_guide_with_edit_map({"validation": review,
            "confirmed_clinical_plan": self.draft["confirmed_clinical_plan"],
            "education_categories": {"EDU_01": {"sections": self.draft["sections"]}}}, review=review)
        encounter = {"subject_id": "SYN", "hadm_id": "ADM"}
        self.binding = {**encounter, "guide_id": "GUIDE", "base_version": 1,
                        "normalized_inputs": dict.fromkeys(("patient", "prediction", "discharge"), encounter),
                        "artifact_hashes": {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64}}
        self.writer, self.semantic = Mock(), Mock()
        self.semantic.model = "synthetic:deletion"
        self.semantic.get_model_digest.return_value = "sha256:" + "c" * 64
        self.key = fingerprint(self.generator, self.context, ModelIdentityGuard(self.semantic))
        attach_metadata(review, self.key)
        self.state = issue_revision_state(self.draft, edit_map, **self.binding,
                                          validation_snapshot=revision_validation_snapshot(review))
        self.semantic.reset_mock()

    def target(self, kid):
        row = next(line for line in self.state["payload"]["edit_map"]["lines"]
                   if any(origin.get("knowledge_id") == kid for origin in line["origins"]))
        return {key: row[key] for key in ("category_id", "block_id", "line_index")}

    def apply(self, target, **edit):
        return apply_education_revision(self.state, target, binding=self.binding, generator=self.generator,
                                        context=self.context, llm=self.writer, semantic_llm=self.semantic, **edit)

    def test_delete_selected_line_then_edit_without_restoring_it(self):
        self.prepare()
        before = deepcopy(self.state)
        result = self.apply(self.target("SINGLE"), mode="delete")
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.state, before)
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()
        self.state = result["revision_state"]
        self.binding["base_version"] = 2
        deleted = self.state["payload"]["draft"]
        self.assertEqual(deleted["confirmed_clinical_plan"], self.draft["confirmed_clinical_plan"])
        self.assertEqual(deleted["sections"][1], self.draft["sections"][1])
        self.assertEqual(deleted["sections"][0]["evidence_ids"], ["REQUIRED", "DUP_A"])
        self.assertNotIn("SINGLE", [item["knowledge_id"] for item in deleted["sections"][0]["evidence"]])
        outcomes = {row["objective_id"]: row["outcome"]
                    for row in self.state["payload"]["validation_snapshot"]["objective_validation"]}
        self.assertEqual(outcomes["SINGLE"], "optional_content_omitted")
        self.assertEqual(outcomes["REQUIRED"], "supported_inclusion")
        body = "진료 때 기록을 보여 주세요."
        self.writer.generate.return_value = json.dumps({"body": body})
        self.semantic.generate.return_value = json.dumps({"verdict": "supported", "supported_evidence_ids": ["KEEP"],
            "objective_mentions": {"KEEP": body}, "revision_quality": QUALITY_PASS})
        ai = self.apply(self.target("KEEP"), mode="ai", instruction="쉽게 써 주세요.")
        self.assertEqual(ai["status"], "accepted", ai)
        self.state = ai["revision_state"]
        self.binding["base_version"] = 3
        direct = self.apply(self.target("KEEP"), mode="direct", replacement_body="진료를 받을 때 기록을 보여 주세요.")
        self.assertEqual(direct["status"], "accepted", direct)
        self.assertEqual(direct["version"], 4)
        self.assertEqual(direct["revision_state"]["payload"]["draft"]["sections"][0], deleted["sections"][0])
        self.writer.generate.assert_called_once()
        self.semantic.generate.assert_called_once()

    def test_delete_then_direct_then_ai_rechecks_only_pending_text(self):
        self.prepare(rag=True)
        result = self.apply(self.target("DUP_A"), mode="delete")
        self.assertEqual(result["status"], "accepted", result)
        self.state = result["revision_state"]
        self.binding["base_version"] = 2
        manual_body = "Record the information for your visit."
        manual = self.apply(self.target("REQUIRED"), mode="direct", replacement_body=manual_body)
        self.assertEqual(manual["status"], "accepted", manual)
        self.state = manual["revision_state"]
        self.binding["base_version"] = 3
        snapshot = self.state["payload"]["validation_snapshot"]
        self.assertEqual(snapshot["semantic_validation"]["status"], "not_run")
        self.assertIn("reuse_metadata", snapshot)
        self.assertTrue(snapshot["pending_manual_components"])
        self.semantic.generate.assert_not_called()
        self.writer.model = self.semantic.model
        self.writer.get_model_digest.return_value = self.semantic.get_model_digest.return_value
        candidate = "Bring your record to your visit."
        self.writer.generate.return_value = json.dumps({"body": candidate})

        def assess(prompt):
            self.assertNotIn('"id": "SINGLE"', prompt)
            body = candidate if "revision_quality as an" in prompt else manual_body
            return json.dumps({"verdict": "supported", "supported_evidence_ids": ["REQUIRED"],
                               "objective_mentions": {"REQUIRED": body}, "revision_quality": QUALITY_PASS})

        self.semantic.generate.side_effect = assess
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "1"}):
            result = self.apply(self.target("REQUIRED"), mode="ai", instruction="Make this clearer.")
        self.assertEqual(result["status"], "accepted", result)
        self.assertEqual(self.semantic.generate.call_count, 2)
        final = result["revision_state"]["payload"]["validation_snapshot"]
        self.assertNotIn("pending_manual_components", final)
        self.assertEqual(final["deleted_components"], snapshot["deleted_components"])

    def test_duplicate_line_removes_both_origins_and_optional_shared_goal(self):
        self.prepare()
        single = self.apply(self.target("SINGLE"), mode="delete")
        self.assertEqual(single["status"], "accepted", single)
        self.state = single["revision_state"]
        self.binding["base_version"] = 2
        result = self.apply(self.target("DUP_A"), mode="delete")
        self.assertEqual(result["status"], "accepted", result)
        payload = result["revision_state"]["payload"]
        self.assertEqual(payload["base_version"], 3)
        snapshot = payload["validation_snapshot"]
        self.assertEqual({row["knowledge_id"] for row in snapshot["deleted_components"]}, {"SINGLE", "DUP_A", "DUP_B"})
        self.assertEqual({row["objective_id"] for row in snapshot["objective_validation"]
                          if row["outcome"] == "optional_content_omitted"}, {"SINGLE", "DUP_A", "DUP_B", "SHARED"})
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()

    def test_delete_rag_prunes_review_and_keeps_original_reuse_age(self):
        self.prepare(rag=True)
        prior = self.state["payload"]["validation_snapshot"]
        result = self.apply(self.target("SINGLE"), mode="delete")
        self.assertEqual(result["status"], "accepted", result)
        payload = result["revision_state"]["payload"]
        snapshot = payload["validation_snapshot"]
        self.assertEqual(snapshot["reuse_metadata"]["verified_at"], prior["reuse_metadata"]["verified_at"])
        check = next(row for row in snapshot["semantic_validation"]["sections"] if row["module_id"] == "EDU_01a")
        self.assertNotIn("SINGLE", check["rag_assessments"])
        self.assertNotIn("SINGLE", check["objective_mentions"])
        with patch.dict("os.environ", {"HEARTLINK_REVISION_REUSE_ENABLED": "1"}):
            self.assertEqual(reusable(snapshot, payload["draft"], self.key), (True, "eligible"))
        self.writer.assert_not_called()
        self.semantic.generate.assert_not_called()
        self.semantic.get_model_digest.assert_not_called()

    def test_delete_rejects_required_shared_protected_and_clinical_lines(self):
        self.prepare(shared_kind="fixed_required")
        before = deepcopy(self.state)
        for kid, reason in (("REQUIRED", "revision_delete_required_objective"),
                            ("DUP_A", "revision_delete_required_objective"),
                            ("PROTECTED", "revision_target_locked")):
            with self.subTest(kid=kid):
                self.assertEqual(self.apply(self.target(kid), mode="delete")["reason"], reason)
        line = next(row for row in self.state["payload"]["edit_map"]["lines"]
                    if any(origin["kind"] == "clinical_plan" for origin in row["origins"]))
        target = {key: line[key] for key in ("category_id", "block_id", "line_index")}
        self.assertEqual(self.apply(target, mode="delete")["reason"], "revision_target_locked")
        self.assertEqual(self.state, before)
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()

    def test_delete_rejects_invalid_signature_version_and_missing_verification(self):
        self.prepare()
        target = self.target("SINGLE")
        original = self.state
        self.state = dict(original, signature="bad")
        self.assertEqual(self.apply(target, mode="delete")["reason"], "invalid_revision_signature")
        self.state = original
        self.binding["base_version"] = 2
        self.assertEqual(self.apply(target, mode="delete")["reason"], "revision_base_version_mismatch")
        self.binding["base_version"] = 1
        self.state = issue_revision_state(self.draft, original["payload"]["edit_map"], **self.binding)
        self.assertEqual(self.apply(target, mode="delete")["reason"], "revision_delete_unverified")
        self.writer.generate.assert_not_called()
        self.semantic.generate.assert_not_called()
