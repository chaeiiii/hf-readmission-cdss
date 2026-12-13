"""Mock-only tests for the independent v6 knowledge expansion workflow."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from import_approved_rules import ARTIFACT_NAMES, ROOT, Expansion, FileAuthority, plan_synthetic
from knowledge_v6_store import ExpansionStore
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
        self.expansion = Expansion(
            catalog, digest(self.paths[0]), permissions, validator,
            lambda rule_id: (self.grants.get(rule_id), self.approvals.get(rule_id)),
            source_root=self.root, section_root=self.root,
        )
        self.store = ExpansionStore(self.root / "test.sqlite", self.expansion)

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
        value = proposal()
        llm = Mock()
        llm.generate.return_value = json.dumps(value)
        pending = self.store.generate(RULE, llm)
        llm.generate.assert_called_once()
        self.assertIn("known_kn_ids", llm.generate.call_args.args[0])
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

    def test_new_rule_and_edu_and_repeat_registration(self):
        value = proposal(existing_id=None, text="Unrelated synthetic registration.")
        approved = self.approve(OTHER, value)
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
