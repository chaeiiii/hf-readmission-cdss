"""Mock-only tests for the independent v6 knowledge expansion workflow."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from import_approved_rules import (
    ARTIFACT_NAMES, ROOT, V6_CONTEXT_BUDGET, Expansion, FileAuthority, budgeted_proposal, plan_synthetic,
)
from knowledge_candidate_retriever import KnowledgeCandidateRetriever, authorized_sources
from knowledge_v6_store import ExpansionStore
from llm_client import DEFAULT_CONTEXT_BUDGET, ContextBudget, OllamaClient, OllamaGenerationError
from prepare_knowledge_v5 import BASE, digest, write_new
from rule_classifier import classify_rule
from rule_validator import RuleValidator, revision_digest
from run_demo001_education_experiment import SYNTHETIC_RESTRICTIONS, SYNTHETIC_SCOPE, SourcePermissions, read


RULE = "TEST2::R0083"
OTHER = "NEWGUIDE::R9051"
SOURCE = "SRC_SYNTHETIC_V6_TEST"
AT = "2026-12-11T09:00:00+09:00"


def fixture_rule(rule_id, topic):
    guideline = rule_id.split("::")[0]
    section = f"prefix fixture {topic}".encode()
    return {
        "rule_id": rule_id, "guideline_id": guideline,
        "source_span": {
            "section_id": f"{guideline}::fixture", "section_sha256": sha256(section).hexdigest(),
            "start": 7, "end": len(section), "text": section[7:].decode(),
        },
        "action": f"explain {topic}", "action_object": topic, "method": None,
        "action_object_concept_id": None, "constraints": [], "purpose": None, "penalties": None,
        "deontic": "CONSENSUS", "cor": "NONE", "loe": "NONE", "enforcement": "SOFT",
        "phase": "POST_DISCHARGE", "guide_category": "EDUCATION",
        "scope": {
            "atom_id": rule_id + "::s1", "concept_id": "hf:HeartFailure",
            "source_phrase": "심부전 환자", "operator": "IN", "value": [True],
            "unit": None, "temporal": None, "tolerance": None, "hard": False,
        },
        "conditions": None, "exceptions": [], "exception_of": None, "is_contraindication": False,
        "status": "APPROVED",
        "provenance": {"run_id": "fixture", "prompt_version": "fixture", "model": "fixture", "attempt": 1},
        "review": {"reviewed_by": "fixture instructor", "reviewed_at": AT, "decision": "APPROVE"},
    }


def proposal(*, source=SOURCE, mode="direct_lookup", existing_id="EDU_01b", text="Synthetic review sentence."):
    return {
        "disease": "heart_failure", "duplicate_kn_id": None,
        "module": {"existing_id": existing_id, "new_title": None if existing_id else "Fixture education"},
        "goal": "Fixture goal", "required_facts": ["confirmed_heart_failure"], "lookup_mode": mode,
        "lookup_reason": "Fixture retrieval rationale", "title": "Fixture topic", "education_text": text,
        "source_id": source, "review_items": ["Fixture limitation"],
    }


def model_decision(value, *, single_mode=False):
    excluded = {"disease", "source_id", "education_text", "required_facts"}
    if single_mode:
        excluded.add("lookup_mode")
    return {key: field for key, field in value.items() if key not in excluded}


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        bundle = self.root / "knowledge_v5"
        bundle.mkdir()
        self.paths = [bundle / name for name in ARTIFACT_NAMES]
        source_file = self.root / "fixture.pdf"
        source_file.write_bytes(b"synthetic source fixture")
        self.sections = {}
        rules = [fixture_rule(RULE, "alpha"), fixture_rule(OTHER, "beta")]
        validator = RuleValidator({
            "version": "fixture", "sha256": "a" * 64, "rules": rules,
            "priority_graph": {"unresolved_conflicts": []},
        }, {
            "release_id": "fixture", "status": "RELEASED", "version": "fixture",
            "rulebase_sha256": "a" * 64,
            "rules": [{"rule_id": rule["rule_id"], "revision_sha256": revision_digest(rule)} for rule in rules],
            "regression": {"blocking_reasons": []}, "required_approvals": 1,
            "approvals": [{"approver": {"username": "fixture", "role": "CLINICIAN"}, "approved_at": AT}],
        })
        catalog = {
            "version": "v4", "internal_synthetic_revision": {"revision": 5},
            "global_generation_constraints": {}, "knowledge_items": [],
            "modules": [{
                "id": "EDU_01b", "title": "Baseline fixture", "required_in_baseline_plan": True,
                "confirmed_data_slots": [], "shared_module_ids": [], "generation_constraints": {},
                "runtime_use_enabled": False, "patient_release_enabled": False,
                "retrieval": {"planned_mode": "direct_lookup_then_rag_if_gap", "rag_allowed_after_approval": True},
                "v4_knowledge_linkage": {"direct_lookup_candidate_knowledge_ids": [],
                                         "rag_detail_candidate_knowledge_ids": []},
                "applicability": {"all_of": ["confirmed_heart_failure"], "required_confirmations": []},
            }],
            "source_registry": [{"id": SOURCE, "source_sha256": digest(source_file),
                                 "local_path": source_file.name, "pdf_page_count": 1}],
        }
        write_new(self.paths[0], catalog)
        write_new(self.paths[1], {"version": "v4", "chunks": []})
        write_new(self.paths[2], {
            "scope": SYNTHETIC_SCOPE, "catalog_sha256": digest(self.paths[0]), "chunks_sha256": digest(self.paths[1]),
            "sources": [{"source_id": SOURCE, "permission_reference": "fixture v5 authorization",
                         "permissions": ["direct_lookup", "rag_search", "local_llm_generation"]}],
            **SYNTHETIC_RESTRICTIONS,
        })
        self.grants = {}
        self.approvals = {}
        for rule in rules:
            rule_id = rule["rule_id"]
            span = rule["source_span"]
            section = self.root / f"section-{len(self.sections)}.txt"
            section.write_bytes(b"prefix " + span["text"].encode())
            self.sections[rule_id] = section
            self.grants[rule_id] = {
                "rule_id": rule_id, "rule_revision_sha256": revision_digest(rule), "scope": SYNTHETIC_SCOPE,
                "knowledge_revision": 6, "source_id": SOURCE, "source_sha256": digest(source_file),
                "permission_reference": "mock source authorization", "verified_by": "fixture verifier",
                "verified_at": AT, "operations": ["direct_lookup", "rag_search", "local_llm_generation"],
                "section_path": section.name,
                "locator": {"kind": "pdf_page_and_section", "section": span["section_id"], "pdf_pages": [1]},
            }
        permissions = SourcePermissions(self.paths[2], self.paths[0], self.paths[1])
        self.candidate_permissions = {
            "scope": SYNTHETIC_SCOPE, "knowledge_revision": 6, "baseline_sha256": digest(self.paths[0]),
            "sources": [{"source_id": SOURCE, "source_sha256": digest(source_file),
                         "operations": ["rag_search", "local_llm_generation"], "permission_reference": "fixture"}],
        }
        self.authority = Mock(side_effect=lambda rule_id: (self.grants.get(rule_id), self.approvals.get(rule_id)))
        self.authority.search_permissions.return_value = self.candidate_permissions
        self.encoder = Mock()
        self.encoder.encode.side_effect = lambda values, *, documents: [[1, 0] for _ in values]
        self.expansion = Expansion(
            catalog, digest(self.paths[0]), permissions, validator,
            self.authority, source_root=self.root, section_root=self.root,
            candidate_retriever=KnowledgeCandidateRetriever(encoder=self.encoder),
        )
        self.store = ExpansionStore(self.root / "test.sqlite", self.expansion)

    def add_module_search_content(self):
        module = self.expansion.catalog["modules"][0]
        module.update(draft_education_text="Baseline fixture content", sources=[{
            "source_id": SOURCE, "locator": {"kind": "fixture"},
        }], content_ownership={"scope": "Fixture topic range"})
        return module

    def fixture_proposal(self, rule_id=RULE, *, existing_id="EDU_01b"):
        return proposal(existing_id=existing_id, text=self.expansion.rule(rule_id)["source_span"]["text"])

    def mock_clinical_decision(self, rule_id, value):
        self.approvals[rule_id] = {
            **self.expansion.binding(rule_id, value, self.grants[rule_id]),
            "scope": SYNTHETIC_SCOPE, "decision": "APPROVE_SYNTHETIC_EXPERIMENT",
            "role": "CLINICIAN", "duplicate_checked": True, "reviewed_by": "fixture clinician", "reviewed_at": AT,
        }

    def approve(self, rule_id, value):
        row = self.store.submit(rule_id, value)
        self.mock_clinical_decision(rule_id, row["value"])
        return self.store.approve(rule_id, expected_revision=row["revision"])

    def test_r0083_mock_proposal_approval_and_existing_planner_selection(self):
        self.add_module_search_content()
        value = self.fixture_proposal()
        llm = Mock()
        llm.generate.return_value = json.dumps(model_decision(value))
        pending = self.store.generate(RULE, llm)
        llm.generate.assert_called_once()
        self.assertIn("Baseline fixture content", llm.generate.call_args.args[0])
        options = llm.generate.call_args.kwargs
        self.assertIs(options["context_budget"], V6_CONTEXT_BUDGET)
        schema = options["json_schema"]
        self.assertEqual(set(schema["required"]), model_decision(value).keys())
        self.assertFalse(schema["additionalProperties"])
        self.assertFalse(schema["properties"]["module"]["additionalProperties"])
        self.assertEqual(self.store.proposal_attempts(RULE)[0]["raw_response"], json.dumps(model_decision(value)))
        self.assertEqual(pending["state"], "pending")
        with self.assertRaisesRegex(ValueError, "independent_clinical_approval_unverified"):
            self.store.approve(RULE, expected_revision=1)
        self.assertEqual(self.store.experiment_catalog()["knowledge_items"], [])
        self.mock_clinical_decision(RULE, value)
        approved = self.store.approve(RULE, expected_revision=1)
        self.assertEqual(self.store.experiment_catalog()["knowledge_items"], [])
        registered = self.store.register(RULE, expected_revision=approved["revision"])
        kid = registered["knowledge_id"]
        self.assertEqual(registered["module_id"], "EDU_01b")
        review = self.store.review_catalog()
        self.assertEqual(review["version"], "v6")
        self.assertFalse(review["knowledge_items"][0]["patient_generation_allowed_after_review"])
        self.assertEqual(review["modules"][0]["v4_knowledge_linkage"]["direct_lookup_candidate_knowledge_ids"], [])
        with self.store.planning_session() as (planner, context):
            identity = {"subject_id": "SYN", "hadm_id": "SYN-A"}
            planned, evidence = plan_synthetic(
                self.expansion, planner, context, identity, dict(identity, readmission_probability=0.1),
                dict(identity, synthetic_test_only=True, patient_release_enabled=False,
                     confirmed_facts={"confirmed_heart_failure": True}, confirmed_data={}),
            )
            education = planned["education_plan"]
            self.assertIn(kid, education["selected"][0]["direct_candidate_ids"])
            self.assertIn(kid, education["goal_plan"]["focus_knowledge_ids"]["EDU_01b"])
            self.assertIn(kid, evidence["evidence"])
            self.assertFalse(education["patient_release_enabled"])
            self.assertEqual(planner.planner.plan({}, {}, shap_top_features=["has_hf"])["selected"], [])

    def test_missing_inactive_module_field_is_normalized(self):
        self.add_module_search_content()

        for rule_id, existing_id, omitted in (
            (RULE, "EDU_01b", "new_title"),
            (OTHER, None, "existing_id"),
        ):
            value = self.fixture_proposal(
                rule_id, existing_id=existing_id
            )
            decision = deepcopy(model_decision(value))
            del decision["module"][omitted]

            llm = Mock()
            llm.generate.return_value = json.dumps(decision)

            row = self.store.generate(rule_id, llm)
            self.assertEqual(row["value"], value)

    def test_new_module_generation_constraints_and_category(self):
        from types import SimpleNamespace
        from run_demo001_education_experiment import organize_categories

        value = self.fixture_proposal(OTHER, existing_id=None)
        approved = self.approve(OTHER, value)

        entry = self.store.register(
            OTHER, expected_revision=approved["revision"]
        )

        catalog = self.store.experiment_catalog()
        modules = {
            row["id"]: row for row in catalog["modules"]
        }

        mid = entry["module_id"]
        kid = entry["knowledge_id"]
        module = modules[mid]

        self.assertEqual(module["generation_constraints"], {
            "inherits_global_constraints": True,
            "module_specific": [],
        })
        self.assertEqual(module["parent_education_ids"], [mid])
        self.assertEqual(module["module_kind"], "education")

        section = {
            "module_id": mid,
            "text": value["education_text"],
            "evidence_ids": [kid],
        }

        categories = organize_categories(
            SimpleNamespace(modules=modules),
            {"sections": [section]},
            {"sections": [section]},
            [],
        )

        for i in range(1, 12):
            self.assertIn(f"EDU_{i:02}", categories)

        self.assertIn(mid, categories)
        self.assertEqual(categories[mid]["sections"], [section])

    def test_new_rule_and_edu_and_repeat_registration(self):
        value = self.fixture_proposal(OTHER, existing_id=None)
        llm = Mock()
        llm.generate.return_value = json.dumps(model_decision(value))
        pending = self.store.generate(OTHER, llm)
        self.mock_clinical_decision(OTHER, value)
        approved = self.store.approve(OTHER, expected_revision=pending["revision"])
        entry = self.store.register(OTHER, expected_revision=approved["revision"])
        catalog = self.store.experiment_catalog()
        module = next(row for row in catalog["modules"] if row["id"] == entry["module_id"])
        self.assertEqual(module["title"], "Fixture education")
        self.assertEqual(module["v6_education_goals"][0]["title"], value["goal"])
        with self.store.planning_session() as (planner, _):
            self.assertIn(entry["module_id"], [row["module_id"] for row in
                planner.planner.plan({"confirmed_heart_failure": True})["selected"]])
        with self.assertRaisesRegex(ValueError, "rule_already_registered"):
            self.store.register(OTHER, expected_revision=approved["revision"])

    def test_bad_model_output_and_permissions_leave_no_proposal(self):
        llm = Mock()
        llm.generate.return_value = '{"disease": "heart_failure", "disease": "other"}'
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            self.store.generate(RULE, llm)
        self.assertIsNone(self.store.get(RULE))
        llm.reset_mock()
        del self.grants[RULE]
        with self.assertRaisesRegex(ValueError, "no_source_permission_for_local_llm"):
            self.store.generate(RULE, llm)
        llm.generate.assert_not_called()
        self.assertIsNone(self.store.get(RULE))
        attempts = self.store.proposal_attempts(RULE)
        self.assertEqual(attempts[0]["error"], "Duplicate JSON key")
        self.assertIsNone(attempts[1]["raw_response"])
        self.encoder.encode.assert_not_called()

    def test_nested_output_and_unsupported_wording_are_recorded(self):
        self.add_module_search_content()
        value = self.fixture_proposal()
        llm = Mock()
        for output, reason in (
            ({"format": model_decision(value), "allowed_modes": ["direct_lookup"]}, "invalid_proposal_fields"),
            (dict(model_decision(value), education_text="unsupported instruction"), "invalid_proposal_fields"),
            (dict(model_decision(value), module={"existing_id": "EDU_01b", "new_title": "Extra"}), "invalid_proposal_values"),
        ):
            raw = json.dumps(output)
            llm.generate.return_value = raw
            with self.assertRaisesRegex(ValueError, reason):
                self.store.generate(RULE, llm)
            self.assertEqual(self.store.proposal_attempts(RULE)[-1]["raw_response"], raw)
            self.assertEqual(self.store.proposal_attempts(RULE)[-1]["error"], reason)
        self.assertIsNone(self.store.get(RULE))

    def test_single_mode_fence_and_permission_checked_cache(self):
        self.add_module_search_content()
        self.grants[RULE]["operations"] = ["direct_lookup", "local_llm_generation"]
        value = self.fixture_proposal()
        decision = model_decision(value, single_mode=True)
        llm = Mock()
        raw = "```json\n" + json.dumps(decision) + "\n```"
        llm.generate.return_value = "extra prose\n" + raw
        with self.assertRaises(ValueError):
            self.store.generate(RULE, llm)
        self.assertEqual(self.encoder.encode.call_count, 2)

        llm.generate.return_value = raw
        row = self.store.generate(RULE, llm)
        self.assertEqual(row["value"], value)
        self.assertEqual(self.encoder.encode.call_count, 2)
        self.assertNotIn("lookup_mode", llm.generate.call_args.kwargs["json_schema"]["required"])
        self.assertEqual(self.store.proposal_attempts(RULE)[-1]["raw_response"], raw)

        self.candidate_permissions["sources"].clear()
        with self.assertRaisesRegex(ValueError, "llm_proposal_module_not_eligible"):
            self.store.generate(RULE, llm, expected_revision=row["revision"])
        self.assertNotIn("Baseline fixture content", llm.generate.call_args.args[0])

    def test_reduced_decision_still_requires_all_fields_and_mode(self):
        value = model_decision(self.fixture_proposal(existing_id=None))
        llm = Mock()
        for missing in ("goal", "lookup_mode"):
            llm.generate.return_value = json.dumps({key: field for key, field in value.items() if key != missing})
            with self.assertRaisesRegex(ValueError, "invalid_proposal_fields"):
                self.store.generate(RULE, llm)

    def test_specialized_module_is_excluded_before_encoding(self):
        base = self.add_module_search_content()
        module = dict(base, id="EDU_01c", title="Specialist fixture", draft_education_text="specialist secret marker")
        self.expansion.catalog["modules"].append(module)
        llm = Mock()
        llm.generate.return_value = json.dumps(model_decision(self.fixture_proposal(existing_id="EDU_01c")))
        with self.assertRaisesRegex(ValueError, "llm_proposal_module_not_eligible"):
            self.store.generate(RULE, llm)
        self.assertNotIn("specialist secret marker", llm.generate.call_args.args[0])
        self.assertNotIn("specialist secret marker", str(self.encoder.encode.call_args_list))

    def search_fixture_kn(self, index, *, text=None, source=SOURCE):
        return {"id": f"KN_{index:03}", "title": f"Fixture KN {index}", "canonical_owner_module_id": "EDU_01b",
                "candidate_patient_education_text": text or f"fixture candidate {index}",
                "intended_use_after_approval": "direct_lookup", "runtime_use_enabled": False,
                "patient_release_enabled": False, "applicability": {"all_of": ["confirmed_heart_failure"]},
                "evidence_refs": [{"source_id": source, "locator": {"kind": "fixture"}}]}

    def test_rank_limits_and_permission_filtering(self):
        base = self.add_module_search_content()
        catalog = deepcopy(self.expansion.catalog)
        catalog["modules"].extend(dict(base, id=f"EDU_EXT_{i:03}", title=f"Fixture EDU {i}")
                                  for i in range(7))
        catalog["knowledge_items"] = [self.search_fixture_kn(i) for i in range(12)] + [
            self.search_fixture_kn(900, text="ungranted content sentinel", source="SRC_UNGRANTED"),
        ]
        permitted = authorized_sources(self.candidate_permissions, catalog, self.expansion.baseline_hash,
                                       self.expansion.grants, self.root)
        self.assertEqual(permitted, {SOURCE})

        def encode(values, *, documents):
            if not documents:
                return [[1, 0]]
            return [[int(json.loads(value)["id"].split("_")[-1]) + 1, 1]
                    if json.loads(value)["id"] != "EDU_01b" else [1, 1] for value in values]

        self.encoder.encode.side_effect = encode
        search = self.expansion.candidate_retriever.search
        modules, knowledge = search(self.expansion.rule(RULE), ["confirmed_heart_failure"], catalog, permitted,
                                    self.expansion.grants)
        self.assertEqual([row["id"] for row in modules], [f"EDU_EXT_{i:03}" for i in range(6, 1, -1)])
        self.assertEqual([row["id"] for row in knowledge], [f"KN_{i:03}" for i in range(11, 1, -1)])
        self.assertNotIn("ungranted content sentinel", str(self.encoder.encode.call_args_list))
        self.candidate_permissions["sources"][0]["operations"] = ["local_llm_generation"]
        self.assertEqual(authorized_sources(self.candidate_permissions, catalog, self.expansion.baseline_hash,
                                            self.expansion.grants, self.root), set())
        self.encoder.reset_mock()
        self.assertEqual(search(self.expansion.rule(RULE), ["confirmed_heart_failure"], catalog, set(),
                                self.expansion.grants), ([], []))
        self.encoder.encode.assert_not_called()

    def test_grounded_duplicate_cannot_be_omitted_or_registered(self):
        self.add_module_search_content()
        value = self.fixture_proposal()
        self.expansion.catalog["knowledge_items"].append(self.search_fixture_kn(100, text=value["education_text"]))
        llm = Mock()
        llm.generate.return_value = json.dumps(model_decision(value))
        with self.assertRaisesRegex(ValueError, "llm_proposal_known_duplicate_omitted"):
            self.store.generate(RULE, llm)
        llm.generate.return_value = json.dumps(model_decision(dict(value, duplicate_kn_id="KN_100")))
        pending = self.store.generate(RULE, llm)
        self.assertEqual(pending["duplicate_of"], "KN_100")
        with self.assertRaisesRegex(ValueError, "duplicate_knowledge"):
            self.store.approve(RULE, expected_revision=pending["revision"])

    def test_retriever_requests_only_cached_bge_model(self):
        self.add_module_search_content()
        with patch("knowledge_candidate_retriever.DenseEncoder", return_value=self.encoder) as factory:
            retriever = KnowledgeCandidateRetriever(device="cpu")
            modules, _ = retriever.search(self.expansion.rule(RULE), ["confirmed_heart_failure"],
                                          self.expansion.catalog, {SOURCE}, self.expansion.grants)
        factory.assert_called_once_with("bge-m3", device="cpu", local_files_only=True)
        self.assertEqual(modules[0]["id"], "EDU_01b")

    def test_edit_requires_new_approval_and_conditions_cannot_be_claimed(self):
        row = self.store.submit(RULE, proposal())
        self.mock_clinical_decision(RULE, row["value"])
        edited = deepcopy(row["value"])
        edited["education_text"] = "Edited synthetic text."
        current = self.store.submit(RULE, edited, expected_revision=1)
        with self.assertRaisesRegex(ValueError, "proposal_revision_conflict"):
            self.store.approve(RULE, expected_revision=1)
        with self.assertRaisesRegex(ValueError, "independent_clinical_approval_unverified"):
            self.store.approve(RULE, expected_revision=current["revision"])
        edited["required_facts"] = ["confirmed_heart_failure", "stable_from_shap"]
        current = self.store.submit(RULE, edited, expected_revision=2)
        self.mock_clinical_decision(RULE, edited)
        with self.assertRaisesRegex(ValueError, "proposal_applicability_unverified"):
            self.store.approve(RULE, expected_revision=current["revision"])
        held = self.store.hold(RULE, "fixture hold", expected_revision=3)
        self.assertEqual(held["state"], "held")
        self.assertEqual(len(self.store.history(RULE)), 4)

    def test_rag_registration_is_review_only(self):
        approved = self.approve(RULE, proposal(mode="rag_detail"))
        entry = self.store.register(RULE, expected_revision=approved["revision"])
        self.assertFalse(entry["experiment_eligible"])
        review_item, = self.store.review_catalog()["knowledge_items"]
        self.assertFalse(review_item["embedding_enabled"])
        experiment = self.store.experiment_catalog()
        self.assertEqual(experiment["knowledge_items"], [])
        self.assertEqual(experiment["knowledge_expansion_v6"]["withheld"][RULE], "rag_index_not_ready")
        llm = Mock()
        llm.generate.return_value = json.dumps(model_decision(self.fixture_proposal(OTHER, existing_id=None)))
        self.store.generate(OTHER, llm)
        self.assertNotIn(entry["knowledge_id"], llm.generate.call_args.args[0])

    def test_active_snapshot_drives_existing_prepare_and_generation(self):
        from knowledge_api import DirectGuideReplay
        from knowledge_runtime import active_snapshot
        from education_response import build_education_response
        from run_demo001_education_experiment import BGE_CONFIG, ExperimentRetriever, prepare_education_inputs, run_inputs

        modules, chunks, permissions = self.paths
        bundle = modules.parent
        baseline = read(permissions)
        row = {"chunk_id": "synthetic-baseline", "knowledge_id": "BASELINE", "embedding_text": "Fixture",
               "patient_release_enabled": False}
        chunks.write_text(json.dumps({"version": "v4", "internal_synthetic_revision": 5,
            "counts": {"retrieval_chunks": 1}, "chunks": [row], "patient_release_enabled": False}), encoding="utf-8")
        baseline["chunks_sha256"] = digest(chunks)
        permissions.write_text(json.dumps(baseline), encoding="utf-8")
        self.expansion.input_hashes.update({path.resolve(): digest(path) for path in self.paths})
        self.expansion.catalog["education_objective_policy"] = {
            "confirmed_instructions": {"assembly": "independent_of_evidence", "data_keys": []}}
        self.expansion.catalog["global_generation_constraints"] = []
        self.expansion.catalog["modules"][0]["parent_education_ids"] = ["EDU_01"]
        index = self.root / "index"
        index.mkdir()
        write_new(index / "metadata.json", [row])
        write_new(index / "manifest.json", {"format_version": 1, "input_version": "v4", "encoder": BGE_CONFIG,
            "chunk_count": 1, "purpose": "internal_education_only", "internal_education_approved": True,
            "patient_release_enabled": False})
        registry = Mock()
        registry.store.side_effect = lambda expected=None: ("fixture", ExpansionStore(self.store.path, self.expansion))
        approved = self.approve(RULE, self.fixture_proposal(existing_id=None))
        entry = self.store.register(RULE, expected_revision=approved["revision"])
        patient = {"subject_id": "SYN", "hadm_id": "SYN-A"}
        discharge = dict(patient, synthetic_test_only=True, patient_release_enabled=False,
                         confirmed_facts={"confirmed_heart_failure": True}, confirmed_data={})
        with active_snapshot(bundle, registry=registry) as (catalog, grant):
            kwargs = dict(modules=catalog, chunks_path=chunks, index=index, permission_path=grant)
            retriever = ExperimentRetriever(index, [row], SourcePermissions(grant, catalog, chunks))
            retriever._load_metadata()
            self.assertEqual(retriever.metadata, [row])
            for risk in (0.1, 0.8):
                prediction = dict(patient, readmission_probability=risk)
                prepared = prepare_education_inputs(patient, prediction, discharge, prepare_only=True, **kwargs)
                self.assertIn(entry["knowledge_id"], prepared["ready"]["evidence"])
                retriever = prepared["builder"].retriever
                self.assertIsNone(retriever)
                report = run_inputs(patient, prediction, discharge, llm_factory=DirectGuideReplay, **kwargs)
                self.assertEqual(report["knowledge_version"]["version"], entry["version"])
                result = build_education_response(report, **patient)
                self.assertIn(entry["knowledge_id"], {source["knowledge_id"] for source in result["evidence_sources"]}, report["validation"]["rule_validation"])
                self.assertIn(entry["module_id"], {category["category_id"]
                    for category in result["composed_guide"]["categories"]})
            blocked = prepare_education_inputs(patient, prediction, dict(discharge, confirmed_facts={}),
                                               prepare_only=True, **kwargs)
            self.assertNotIn(entry["knowledge_id"], blocked["ready"]["evidence"])
        with self.assertRaisesRegex(ValueError, "active_knowledge_snapshot_changed"):
            with active_snapshot(bundle, registry=registry):
                self.store.rollback(0)
        with active_snapshot(bundle, registry=registry) as (catalog, grant):
            self.assertEqual(read(catalog)["knowledge_items"], [])
            self.assertEqual(read(grant)["sources"], baseline["sources"])

    def test_snapshot_rejects_non_synthetic_input_and_mid_request_revocation(self):
        from knowledge_runtime import active_snapshot
        from run_demo001_education_experiment import prepare_education_inputs

        for path in self.paths:
            self.expansion.input_hashes[path.resolve()] = digest(path)
        approved = self.approve(RULE, self.fixture_proposal(existing_id=None))
        entry = self.store.register(RULE, expected_revision=approved["revision"])
        registry = Mock()
        registry.store.side_effect = lambda expected=None: (
            "fixture", ExpansionStore(self.store.path, self.expansion))
        bundle = self.paths[0].parent
        identity = {"subject_id": "SYN", "hadm_id": "SYN-A"}
        with self.assertRaisesRegex(ValueError, "active_knowledge_snapshot_changed"):
            with active_snapshot(bundle, registry=registry) as (modules, permissions):
                with patch("run_demo001_education_experiment._internal_chunks", return_value=[]):
                    with self.assertRaisesRegex(ValueError, "internal synthetic discharge fixture"):
                        prepare_education_inputs(identity, identity, dict(identity, synthetic_test_only=False,
                            patient_release_enabled=False, confirmed_facts={}, confirmed_data={}),
                            modules=modules, permission_path=permissions,
                            chunks_path=self.paths[1], index=self.root, prepare_only=True)
                del self.approvals[RULE]
        with active_snapshot(bundle, registry=registry) as (modules, _):
            self.assertNotIn(entry["knowledge_id"], {row["id"] for row in read(modules)["knowledge_items"]})

    def test_atomic_failure_rollback_and_baseline_preservation(self):
        base_hashes = [digest(path) for path in self.paths]
        approved = self.approve(RULE, proposal())
        publish = self.store._publish

        def fail_after_writes(*args):
            publish(*args)
            raise RuntimeError("fixture publish failure")

        with patch.object(self.store, "_publish", side_effect=fail_after_writes):
            with self.assertRaisesRegex(RuntimeError, "fixture publish failure"):
                self.store.register(RULE, expected_revision=approved["revision"])
        self.assertEqual(self.store.versions()["active"], 0)
        self.assertEqual(len(self.store.versions()["versions"]), 1)
        entry = self.store.register(RULE, expected_revision=approved["revision"])
        self.assertEqual(self.store.versions()["active"], entry["version"])
        self.store.rollback(0)
        self.assertEqual(self.store.experiment_catalog()["knowledge_items"], [])
        self.store.rollback(entry["version"])
        self.store.hold(RULE, "fixture withdrawal", expected_revision=approved["revision"])
        self.assertEqual(self.store.experiment_catalog()["knowledge_items"], [])
        with self.assertRaisesRegex(ValueError, "superseded_approval"):
            self.store.rollback(entry["version"])
        self.assertEqual(base_hashes, [digest(path) for path in self.paths])

    def test_source_hash_and_permission_are_rechecked_after_approval(self):
        approved = self.approve(RULE, proposal())
        section = self.sections[RULE]
        before = section.read_bytes()
        section.write_bytes(b"modified fixture section")
        with self.assertRaisesRegex(ValueError, "local_source_span_unverified"):
            self.store.register(RULE, expected_revision=approved["revision"])
        section.write_bytes(before)
        self.store.register(RULE, expected_revision=approved["revision"])
        del self.approvals[RULE]
        self.assertEqual(self.store.experiment_catalog()["knowledge_items"], [])
        self.assertEqual(self.store.versions()["active"], 1)
        self.store.rollback(0)
        with self.assertRaisesRegex(ValueError, "independent_clinical_approval_unverified"):
            self.store.rollback(1)
        self.assertEqual(self.store.versions()["active"], 0)


class ProposalClientTests(unittest.TestCase):
    def test_schema_and_budget_use_mocked_ollama_and_keep_legacy_defaults(self):
        client = OllamaClient()
        response = Mock(ok=True)
        response.json.return_value = {"done_reason": "stop", "message": {"content": "fixture"}}
        with patch("llm_client.requests.post", return_value=response) as post:
            self.assertEqual(client.generate("legacy"), "fixture")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["format"], "json")
            self.assertEqual(payload["options"]["num_ctx"], DEFAULT_CONTEXT_BUDGET.num_ctx)
            schema = {"type": "object", "additionalProperties": False}
            self.assertEqual(client.generate("v6", json_schema=schema, context_budget=V6_CONTEXT_BUDGET), "fixture")
            payload = post.call_args.kwargs["json"]
            self.assertEqual(payload["format"], schema)
            self.assertEqual(payload["options"]["num_ctx"], V6_CONTEXT_BUDGET.num_ctx)
            self.assertEqual(payload["options"]["num_predict"], V6_CONTEXT_BUDGET.num_predict)
            self.assertIs(client.context_budget, DEFAULT_CONTEXT_BUDGET)
            response.json.return_value = {"done_reason": "length", "message": {"content": "partial fixture"}}
            with self.assertRaises(OllamaGenerationError) as raised:
                client.generate("v6", json_schema=schema, context_budget=V6_CONTEXT_BUDGET)
            self.assertEqual(raised.exception.raw_text, "partial fixture")

    def test_context_budget_keeps_source_and_removes_weak_candidate(self):
        data = {
            "rule_excerpt": "a complete source sentence", "source_id": "SRC_FIXTURE",
            "edu_candidates": [{"id": "EDU_001", "content": "a" * 100, "similarity": 0.8}],
            "kn_candidates": [
                {"id": "KN_001", "content": "b" * 100, "similarity": 0.7},
                {"id": "KN_002", "content": "c" * 4000, "similarity": 0.1},
            ],
            "likely_duplicate_kn_id": "KN_001", "allowed_modes": ["direct_lookup"],
        }
        budget = ContextBudget(num_ctx=2300, num_predict=700, safety_margin_tokens=100)
        prompt, schema, measured = budgeted_proposal(data, budget)
        self.assertIn(data["rule_excerpt"], prompt)
        self.assertIn("EDU_001", prompt)
        self.assertNotIn("KN_002", prompt)
        self.assertEqual(schema["properties"]["duplicate_kn_id"]["enum"], ["KN_001"])
        self.assertLessEqual(measured["estimated_prompt_tokens"], budget.input_token_budget)


class InstructorReleaseTests(unittest.TestCase):
    def test_actual_release_classification_without_authorization(self):
        directory = ROOT / ".local" / "instructor_rules"
        bundle = BASE / "knowledge_v5"
        paths = (directory / "rulebase.json", directory / "release_record.json", bundle / "catalog.json")
        if not all(path.is_file() for path in paths):
            self.skipTest("Local instructor release or v5 catalog unavailable")
        rulebase, release, catalog = map(read, paths)
        validator = RuleValidator(rulebase, release)
        existing = next(item for item in catalog["knowledge_items"] if item["id"] == "KN_087")
        source = existing["evidence_refs"][0]["source_id"]
        values = proposal(source=source)
        result = classify_rule(validator.rules[RULE], values, validator, catalog)
        self.assertEqual(result.disposition, "direct_lookup")
        result = classify_rule(validator.rules["TEST2::R0042"], proposal(source=source, mode="rag_detail",
                               existing_id=existing["canonical_owner_module_id"]), validator, catalog)
        self.assertEqual((result.disposition, result.duplicate_of), ("duplicate", "KN_087"))
        for rule_id in ("TEST2::R0164", "TEST2::R0165"):
            result = classify_rule(validator.rules[rule_id], values, validator, catalog)
            self.assertEqual(result.disposition, "hold")
            self.assertIn("condition_mapping_unverified", result.reasons)

        with TemporaryDirectory() as temp:
            root = Path(temp)
            authority = FileAuthority(root / "source-grants.json", root / "clinical-decisions.json")
            expansion = Expansion.from_files(directory, bundle, authority)
            store = ExpansionStore(root / "fixture.sqlite", expansion)
            llm = Mock()
            with self.assertRaisesRegex(ValueError, "no_source_permission_for_local_llm"):
                store.generate(RULE, llm)
            llm.generate.assert_not_called()
            duplicate = proposal(source=source, mode="rag_detail", existing_id=existing["canonical_owner_module_id"])
            pending = store.submit("TEST2::R0042", duplicate)
            with self.assertRaisesRegex(ValueError, "duplicate_knowledge"):
                store.approve(pending["rule_id"], expected_revision=pending["revision"])
            self.assertEqual(store.versions()["active"], 0)


if __name__ == "__main__":
    unittest.main()
