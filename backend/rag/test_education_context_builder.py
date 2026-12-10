"""Planner, context and FAISS connection tests with synthetic materials only."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import faiss
import numpy as np

from education_context_builder import EducationContextBuilder
from education_planner import EducationPlanner
from patient_education_retriever import PatientEducationRetriever


MID = "EDU_08c"
FACTS = {"confirmed_heart_failure": True}
DATA = {"confirmed_followup_tests": [{"code": "serum_creatinine", "scheduled_date": "2030-01-02"}]}
APPROVED = {"runtime_use_enabled": True, "source_licensing_status": "approved_for_AI_ingestion",
            "medical_review_status": "approved", "review_status": "approved", "ingestion_enabled": True}
TEST_SOURCE = dict(APPROVED, id="SYN", document="Synthetic evidence", official_url="https://example.test",
                   additional_restrictions=["source restriction"])
MODULE_RULES = {"all_of": ["confirmed_heart_failure"], "any_of": [], "required_confirmations": ["test plan"]}


def module(mid, direct, rag, *, rules=None, slots=()):
    return dict(APPROVED, id=mid, title=mid, applicability=rules or {"all_of": ["confirmed_heart_failure"],
        "any_of": [], "required_confirmations": []}, confirmed_data_slots=list(slots),
        required_in_baseline_plan=True, shared_module_ids=[],
        generation_constraints={"module_specific": ["module restriction"]},
        retrieval={"planned_mode": "direct_lookup_then_rag_if_gap", "rag_allowed_after_approval": True,
                   "runtime_enabled": True},
        v4_knowledge_linkage={"direct_lookup_candidate_knowledge_ids": direct, "rag_detail_candidate_knowledge_ids": rag})


def knowledge(kid, mode):
    return dict(APPROVED, id=kid, canonical_owner_module_id=MID, related_module_ids=[MID],
                intended_use_after_approval=mode, applicability={"all_of": ["confirmed_serum_creatinine_test"]},
                deduplication={"canonical_render_key": kid}, candidate_patient_education_text="Synthetic direct text",
                limitations=["knowledge restriction"], evidence_refs=[{"source_id": "SYN", "locator": {"page": 1}}])


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog_path = self.root / "catalog.json"
        self.catalog = dict(APPROVED, version="v4", global_generation_constraints=["global restriction"],
            retrieval_policy={"runtime_enabled": True},
            source_registry=[TEST_SOURCE], v4_source_conflicts=[{"id": "CONFLICT_SYN"}],
            modules=[module("EDU_08a", [], [], slots=["confirmed_followup_tests"]),
                     module(MID, ["KN_001"], ["KN_002"], rules=MODULE_RULES)],
            knowledge_items=[knowledge("KN_001", "direct_lookup"), knowledge("KN_002", "rag_detail")])

    def components(self, *, active=True):
        self.catalog_path.write_text(json.dumps(self.catalog), encoding="utf-8")
        plan = EducationPlanner(self.catalog_path).plan(FACTS, DATA)
        if active:
            plan.update(status="synthetic_approved", runtime_use_enabled=True,
                        direct_lookup_enabled=True, rag_search_enabled=True)
        self.retriever = PatientEducationRetriever(self.root, encoder="e5")
        return plan, EducationContextBuilder(self.catalog_path, retriever=self.retriever)

    def write_index(self):
        chunks = [
            dict(item, knowledge_id=item["id"], chunk_id="SYN_" + item["id"], embedding_enabled=True,
                 module_ids=[MID], module_applicability={MID: MODULE_RULES}, source_records=[TEST_SOURCE],
                 embedding_text="Synthetic indexed education", limitations=["indexed restriction"],
                 generation_constraints={"global": ["index global restriction"]})
            for item in self.catalog["knowledge_items"] if item["intended_use_after_approval"] == "rag_detail"
        ]
        (self.root / "metadata.json").write_text(json.dumps(chunks), encoding="utf-8")
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0], [.8, .6], [.6, .8]][:len(chunks)], dtype="float32"))
        faiss.write_index(index, str(self.root / "documents.faiss"))

    def add_candidates(self):
        self.catalog["knowledge_items"].extend(knowledge(kid, "rag_detail") for kid in ("KN_003", "KN_004"))
        linkage = self.catalog["modules"][1]["v4_knowledge_linkage"]
        linkage["rag_detail_candidate_knowledge_ids"].extend(["KN_003", "KN_004"])
        self.write_index()

    @staticmethod
    def section(result):
        return next(row for row in result["sections"] if row["module_id"] == MID)



    def test_required_direct_owns_same_knowledge_even_if_optional_rag_runs_first_in_plan(self):
        supplement = "EDU_01a"
        self.catalog["modules"].insert(0, module(supplement, [], ["KN_002"]))
        self.catalog["knowledge_items"][1]["related_module_ids"].append(supplement)
        for row in self.catalog["modules"]:
            if row["id"] not in {MID, supplement}:
                continue
            required = row["id"] == MID
            row["v4_knowledge_linkage"]["evidence_objectives"] = [{
                "objective_id": f"{row['id']}.KN_002",
                "kind": "fixed_required" if required else "optional",
                "candidates": [{"knowledge_id": "KN_002",
                                "lookup_mode": "direct_lookup" if required else "rag_detail"}],
            }]
        plan, builder = self.components()

        def acquire(_plan, _selected, mid, _facts, _needs, _query, found, _rejected, rows):
            self.assertEqual(mid, supplement)
            found.append(builder._evidence(rows["KN_002"], "Indexed synthetic supplement", "rag"))
            return "matched"

        queries = {supplement: [{"objective_id": f"{supplement}.KN_002", "query": "Supplement"}]}
        for order in (plan["selected"], list(reversed(plan["selected"]))):
            with self.subTest(order=[row["module_id"] for row in order]), patch.object(
                    builder, "_search_rag", side_effect=acquire) as search:
                result = builder.build(dict(plan, selected=order), FACTS, DATA, queries=queries)
            search.assert_called_once()
            sections = {row["module_id"]: row for row in result["sections"]}
            self.assertEqual(sections[MID]["evidence_keys"], ["KN_002"])
            self.assertEqual(sections[MID]["objective_coverage"][0]["render_mode"], "inline")
            self.assertEqual(sections[supplement]["evidence_keys"], [])
            self.assertEqual(sections[supplement]["objective_coverage"][0]["reason"], "covered_by_required_direct")
            self.assertEqual(result["evidence"]["KN_002"]["method"], "direct")

    def test_objective_optional_search_failure_keeps_required_direct_and_source_scope(self):
        linkage = self.catalog["modules"][1]["v4_knowledge_linkage"]
        linkage["evidence_objectives"] = [
            {"objective_id": "required", "kind": "fixed_required",
             "candidates": [{"knowledge_id": "KN_001", "lookup_mode": "direct_lookup"}]},
            {"objective_id": "supplement", "kind": "optional",
             "candidates": [{"knowledge_id": "KN_002", "lookup_mode": "rag_detail"}]},
        ]
        self.catalog["knowledge_items"][0]["direct_lookup_support_scope"] = {"SYN": "Confirmed test only"}
        plan, builder = self.components()
        query = {MID: [{"objective_id": "supplement", "query": "Synthetic detail"}]}
        with patch.object(self.retriever, "search", return_value={
            "status": "unavailable", "reason": "no_search_hits", "hits": [],
        }) as search:
            result = builder.build(plan, FACTS, DATA, queries=query)
        search.assert_called_once()
        self.assertEqual(search.call_args.args[0]["selected"][0]["rag_candidate_ids"], ["KN_002"])
        section = self.section(result)
        self.assertEqual(section["missing_evidence_ids"], [])
        self.assertEqual(section["required_evidence_ids"], ["KN_001"])
        self.assertEqual([row["status"] for row in section["objective_coverage"]], ["satisfied", "unmet"])
        self.assertEqual(result["evidence"]["KN_001"]["generation_constraints"]["source_support_scope"],
                         {"SYN": "Confirmed test only"})

    def test_objective_alternative_reuses_scoped_faiss_search_and_requires_one_match(self):
        self.add_candidates()
        linkage = self.catalog["modules"][1]["v4_knowledge_linkage"]
        linkage["evidence_objectives"] = [
            {"objective_id": "alternative", "kind": "alternative_required",
             "candidates": [{"knowledge_id": kid, "lookup_mode": "rag_detail"} for kid in ("KN_003", "KN_004")]},
        ]
        plan, builder = self.components()
        with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]) as encode:
            result = builder.build(plan, FACTS, DATA,
                                   queries={MID: [{"objective_id": "alternative", "query": "Synthetic choice"}]})
        encode.assert_called_once()
        section = self.section(result)
        state, = section["objective_coverage"]
        self.assertEqual((state["status"], state["knowledge_id"]), ("satisfied", "KN_003"))
        self.assertEqual(section["required_evidence_ids"], ["KN_003"])
        self.assertEqual(section["missing_evidence_ids"], [])

    def test_objective_shared_reference_requires_actual_owner_evidence_and_displays_once(self):
        owner = "EDU_01a"
        self.catalog["modules"].append(module(owner, ["KN_001"], []))
        item = self.catalog["knowledge_items"][0]
        item.update(canonical_owner_module_id=owner, related_module_ids=[MID, owner])
        self.catalog["modules"][1]["v4_knowledge_linkage"]["evidence_objectives"] = [
            {"objective_id": "shared", "kind": "fixed_required",
             "candidates": [{"knowledge_id": "KN_001", "lookup_mode": "direct_lookup",
                             "render_mode": "shared_ref", "shared_from": owner}]},
        ]
        plan, builder = self.components()
        result = builder.build(plan, FACTS, DATA)
        consumer = self.section(result)
        state, = consumer["objective_coverage"]
        self.assertEqual((state["status"], state["shared_from"], state["evidence_key"]),
                         ("satisfied", owner, "KN_001"))
        self.assertEqual(consumer["evidence_keys"], [])
        self.assertEqual(consumer["missing_evidence_ids"], [])
        self.assertEqual(sum(len(row["evidence_keys"]) for row in result["sections"]), 1)

        # Keep the approved link selected but remove the evidence from its emitting module.
        emitting = next(row for row in plan["selected"] if row["module_id"] == owner)
        emitting["direct_candidate_ids"] = []
        result = builder.build(plan, FACTS, DATA)
        state, = self.section(result)["objective_coverage"]
        self.assertEqual((state["status"], state["reason"]), ("unmet", "shared_evidence_not_acquired"))
        self.assertEqual(self.section(result)["missing_evidence_ids"], ["KN_001"])

    def test_explicit_lookup_override_cannot_bypass_source_permission(self):
        self.catalog["modules"][1]["v4_knowledge_linkage"]["evidence_objectives"] = [
            {"objective_id": "override", "kind": "fixed_required",
             "candidates": [{"knowledge_id": "KN_002", "lookup_mode": "direct_lookup"}]},
        ]
        plan, builder = self.components()
        with patch.object(builder, "_source_allowed", side_effect=lambda _, mode: mode == "rag_detail") as allowed:
            result = builder.build(plan, FACTS, DATA)
        allowed.assert_called_once_with(TEST_SOURCE, "direct_lookup")
        state, = self.section(result)["objective_coverage"]
        self.assertEqual((state["status"], state["reason"]), ("withheld", "source_not_approved"))
        self.assertNotIn("KN_002", result["evidence"])
        self.assertFalse(result["patient_release_enabled"])

        result = builder.build(plan, FACTS, DATA)
        self.assertEqual(result["evidence"]["KN_002"]["method"], "direct")
        self.assertEqual(self.section(result)["missing_evidence_ids"], [])

    def test_direct_coverage_skips_search_and_keeps_confirmed_schedule_separate(self):
        plan, builder = self.components()
        with patch.object(self.retriever, "search") as search:
            result = builder.build(plan, FACTS, dict(DATA, unconfirmed_lab=100),
                                   required_evidence={MID: ["KN_001", "KN_001"]})
        search.assert_not_called()
        self.assertEqual(self.section(result)["rag_status"], "direct_lookup_sufficient")
        self.assertEqual(list(result["evidence"]), ["KN_001"])
        self.assertEqual(result["confirmed_patient_data"]["slots"], DATA)
        self.assertEqual(result["evidence"]["KN_001"]["sources"][0]["locator"], {"page": 1})
        self.assertFalse(result["patient_release_enabled"])

    def test_planner_to_faiss_to_verified_context(self):
        plan, builder = self.components()
        self.write_index()
        with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]) as encode:
            result = builder.build(plan, FACTS, DATA, queries={MID: "Synthetic topic"},
                                   required_evidence={MID: ["KN_001", "KN_002"]})
        encode.assert_called_once_with("Synthetic topic")
        self.assertEqual(self.section(result)["rag_status"], "matched")
        self.assertEqual(self.section(result)["missing_evidence_ids"], [])
        rag = result["evidence"]["KN_002"]
        self.assertEqual(rag["text"], "Synthetic indexed education")
        self.assertEqual(rag["similarity"], 1)
        self.assertEqual(rag["generation_constraints"]["knowledge"], ["knowledge restriction"])
        self.assertEqual(rag["generation_constraints"]["indexed"]["limitations"], ["indexed restriction"])
        self.assertEqual(rag["generation_constraints"]["sources"]["SYN"], ["source restriction"])

    def test_offline_plan_or_source_revocation_blocks_evidence_and_search(self):
        plan, builder = self.components(active=False)
        with patch.object(self.retriever, "search") as search:
            self.assertEqual(builder.build(plan, FACTS, DATA)["evidence"], {})
        search.assert_not_called()
        self.catalog["source_registry"] = [dict(TEST_SOURCE, medical_review_status="not_reviewed")]
        plan, builder = self.components()
        with patch.object(self.retriever, "search") as search:
            result = builder.build(plan, FACTS, DATA, queries={MID: "Synthetic topic"})
        search.assert_not_called()
        self.assertEqual(result["evidence"], {})
        self.assertEqual(self.section(result)["withheld_evidence"][0]["reason"], "source_not_approved")

    def test_catalog_search_switch_cannot_be_overridden_by_plan(self):
        self.catalog["retrieval_policy"]["runtime_enabled"] = False
        plan, builder = self.components()
        with patch.object(self.retriever, "search") as search:
            result = builder.build(plan, FACTS, DATA, queries={MID: "topic"}, required_evidence={MID: ["KN_002"]})
        search.assert_not_called()
        self.assertEqual(self.section(result)["rag_status"], "approval_or_runtime_blocked")
        self.assertEqual(self.section(result)["missing_evidence_ids"], ["KN_002"])

    def test_conflicts_missing_context_and_missing_index_are_withheld(self):
        plan, builder = self.components()
        result = builder.build(plan, FACTS, DATA, queries={MID: "topic"},
                               required_evidence={MID: ["KN_001", "KN_002"]})
        self.assertEqual(self.section(result)["rag_status"], "index_not_found")
        self.assertEqual(self.section(result)["missing_evidence_ids"], ["KN_002"])
        with patch.object(self.retriever, "search") as search:
            result = builder.build(plan, FACTS, DATA, queries={MID: "topic"},
                                   required_evidence={MID: ["KN_001", "KN_002"]},
                                   conflicted_knowledge_ids=["KN_002"], conflicted_slots=["confirmed_followup_tests"])
        search.assert_not_called()
        self.assertEqual(result["confirmed_patient_data"]["slots"], {})
        self.assertEqual(self.section(result)["missing_evidence_ids"], ["KN_001", "KN_002"])
        self.assertIn({"knowledge_id": "KN_002", "reason": "conflict_or_review_only"},
                      self.section(result)["withheld_evidence"])

    def test_search_hit_is_verified(self):
        plan, builder = self.components()
        self.write_index()
        good = {"knowledge_id": "KN_002", "similarity": .9,
                "sources": [{"source_id": "SYN", "document": "Synthetic evidence",
                             "official_url": "https://example.test", "locator": {"page": 1}}]}
        bad = deepcopy(good)
        bad["sources"][0]["locator"] = {"page": 2}
        with patch.object(self.retriever, "search", return_value={"status": "ok", "hits": [bad]}):
            result = builder.build(plan, FACTS, DATA, queries={MID: "Synthetic topic"},
                                   required_evidence={MID: ["KN_002"]})
        self.assertNotIn("KN_002", result["evidence"])
        self.assertIn({"knowledge_id": "KN_002", "reason": "stale_or_ambiguous_search_hit"},
                      self.section(result)["withheld_evidence"])

    def test_second_candidate_only_searches_when_required_coverage_remains(self):
        self.add_candidates()
        plan, builder = self.components()
        with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]):
            with patch.object(self.retriever, "search", wraps=self.retriever.search) as search:
                result = builder.build(plan, FACTS, DATA, queries={MID: "topic"},
                                       required_evidence={MID: ["KN_001", "KN_002", "KN_003"]})
        self.assertEqual([call.kwargs["top_k"] for call in search.call_args_list], [1, 2])
        self.assertTrue(all(call.args[0]["selected"][0]["rag_candidate_ids"] == ["KN_002", "KN_003", "KN_004"]
                            for call in search.call_args_list))
        self.assertEqual(self.section(result)["missing_evidence_ids"], [])
        self.assertEqual(list(result["evidence"]), ["KN_001", "KN_002", "KN_003"])

    def test_top_one_suffices_and_irrelevant_second_candidate_is_not_added(self):
        self.add_candidates()
        plan, builder = self.components()
        for needed, calls, missing in [("KN_002", [1], []), ("KN_004", [1, 2], ["KN_004"])]:
            with self.subTest(required=needed):
                with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]):
                    with patch.object(self.retriever, "search", wraps=self.retriever.search) as search:
                        result = builder.build(plan, FACTS, DATA, queries={MID: "topic"}, required_evidence={MID: [needed]})
                self.assertEqual([call.kwargs["top_k"] for call in search.call_args_list], calls)
                self.assertEqual(self.section(result)["missing_evidence_ids"], missing)
                self.assertEqual(list(result["evidence"]), ["KN_001", "KN_002"])

    def test_no_declared_requirements_returns_only_top_one_when_direct_is_unavailable(self):
        self.catalog["knowledge_items"][0]["runtime_use_enabled"] = False
        self.add_candidates()
        plan, builder = self.components()
        with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]):
            with patch.object(self.retriever, "search", wraps=self.retriever.search) as search:
                result = builder.build(plan, FACTS, DATA, queries={MID: "topic"})
        self.assertEqual([call.kwargs["top_k"] for call in search.call_args_list], [1])
        self.assertEqual(list(result["evidence"]), ["KN_002"])

    def test_topical_search_merges_hits_without_leaking_required_ids_to_search(self):
        self.add_candidates()
        plan, builder = self.components()
        queries = {MID: [
            {"topic": "direct", "query": "no search", "required_evidence_ids": ["KN_001"]},
            {"topic": "purpose", "query": "first", "required_evidence_ids": ["KN_002"]},
            {"topic": "safety", "query": "second", "required_evidence_ids": ["KN_003"]},
            {"topic": "reuse", "query": "no duplicate search", "required_evidence_ids": ["KN_003"]},
            {"topic": "missing", "query": "not in top two", "required_evidence_ids": ["KN_004"]},
        ]}
        with patch.object(self.retriever, "_encode_query", return_value=[[1, 0]]):
            with patch.object(self.retriever, "search", wraps=self.retriever.search) as search:
                result = builder.build(plan, FACTS, DATA, queries=queries,
                                       required_evidence={MID: ["KN_001", "KN_002", "KN_003", "KN_004"]})
        self.assertEqual([(call.args[2], call.kwargs["top_k"]) for call in search.call_args_list],
                         [("first", 1), ("second", 1), ("second", 2), ("not in top two", 1), ("not in top two", 2)])
        for call in search.call_args_list:
            self.assertEqual(call.args[0]["selected"][0]["rag_candidate_ids"], ["KN_002", "KN_003", "KN_004"])
            self.assertNotIn("required_evidence_ids", call.kwargs)
        section = self.section(result)
        self.assertEqual(section["rag_status"], "required_evidence_unmet")
        self.assertEqual(section["evidence_keys"], ["KN_001", "KN_002", "KN_003"])
        self.assertEqual(section["missing_evidence_ids"], ["KN_004"])
        self.assertEqual([topic["status"] for topic in section["topic_searches"]],
                         ["direct_lookup_sufficient", "matched", "matched", "already_covered", "no_verified_search_hits"])

    def test_unapproved_topic_is_withheld_without_searching_other_approved_candidates(self):
        self.add_candidates()
        self.catalog["knowledge_items"][-1]["runtime_use_enabled"] = False
        plan, builder = self.components()
        queries = {MID: [{"topic": "withheld", "query": "unused", "required_evidence_ids": ["KN_004"]}]}
        with patch.object(self.retriever, "search") as search:
            result = builder.build(plan, FACTS, DATA, queries=queries, required_evidence={MID: ["KN_004"]})
        search.assert_not_called()
        self.assertEqual(self.section(result)["topic_searches"][0]["status"], "no_approved_required_evidence")
        self.assertEqual(self.section(result)["missing_evidence_ids"], ["KN_004"])


if __name__ == "__main__":
    unittest.main()
