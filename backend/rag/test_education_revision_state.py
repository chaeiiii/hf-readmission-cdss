"""Exercise revision state with synthetic data and test-only secrets."""

from copy import deepcopy
import hmac
import json
import os
import unittest
from unittest.mock import patch

from education_guide_composition import compose_education_guide_with_edit_map
from education_revision_state import SECRET_ENV, issue_revision_state, verify_revision_state


class EducationRevisionStateTests(unittest.TestCase):
    def setUp(self):
        self.key = "test-only revision signing key"
        self.enterContext(patch.dict(os.environ, {SECRET_ENV: self.key}))
        encounter = {"subject_id": "SYN", "hadm_id": "VISIT"}
        self.expected = {
            **encounter,
            "base_version": 1,
            "normalized_inputs": {
                "patient": dict(encounter, clinical_context={"hf": True}),
                "prediction": dict(encounter, probability=0.3),
                "discharge": dict(encounter, followup_tests=[]),
            },
            "artifact_hashes": {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64},
        }
        component = {"knowledge_id": "KN_TEST", "method": "rag", "text": "Test name \u2014 Test explanation.",
                     "body": "Test explanation.", "confirmed_tests": [{"code": "test", "name": "Test name"}]}
        section = {"module_id": "EDU_08c", "evidence_ids": ["KN_TEST"], "components": [component],
                   "text": component["text"], "generation_constraints": {"scoped": True},
                   "evidence": [{"knowledge_id": "KN_TEST", "text": "Synthetic evidence",
                                 "sources": [{"source_id": "SRC_TEST", "locator": {"page": 2}}]}]}
        self.draft = {
            "status": "draft_requires_clinician_review", "patient_release_enabled": False,
            "confirmed_clinical_plan": {"followup_tests": [{"code": "test", "name": "Test name"}]},
            "global_generation_constraints": {"context": ["synthetic only"]},
            "sections": [section],
            "objective_validation": [{"objective_id": "test_description", "evidence_status": "satisfied"}],
            "composition": {"mode": "hybrid", "failed_evidence": [], "omitted_evidence": []},
        }
        _, self.edit_map = compose_education_guide_with_edit_map({
            "confirmed_clinical_plan": self.draft["confirmed_clinical_plan"],
            "validation": {
                "rule_validation": {"status": "checks_passed"},
                "semantic_validation": {"sections": [{"module_id": "EDU_08c",
                                                      "supported_evidence_ids": ["KN_TEST"],
                                                      "rag_assessments": {"KN_TEST": "supported"}}]},
            },
            "education_categories": {"EDU_08": {"sections": [section]}, "EDU_09": {
                "shared_module_ids": ["EDU_08c"],
            }},
        })
        self.state = issue_revision_state(self.draft, self.edit_map, **self.expected)

    def test_restores_complete_isolated_draft_and_map(self):
        self.assertTrue(self.edit_map["lines"][0]["editable"])
        self.assertTrue(self.edit_map["shared_blocks"])
        stored = json.loads(json.dumps(self.state))
        restored = verify_revision_state(stored, **self.expected)
        self.assertEqual(restored["draft"], self.draft)
        self.assertEqual(restored["edit_map"], self.edit_map)
        self.assertIsNone(restored["guide_id"])
        self.assertNotIn("normalized_inputs", restored)
        restored["draft"]["sections"][0]["components"][0]["body"] = "changed"
        self.assertEqual(stored, self.state)
        self.assertNotEqual(stored["payload"]["draft"], restored["draft"])
        self.draft["composition"]["failed_evidence"].append({"reason": "mutated issuer input"})
        self.assertFalse(stored["payload"]["draft"]["composition"]["failed_evidence"])

    def test_reordered_json_object_keys_are_accepted(self):
        expected = deepcopy(self.expected)
        expected["normalized_inputs"] = dict(reversed(list(expected["normalized_inputs"].items())))
        self.assertEqual(verify_revision_state(self.state, **expected), self.state["payload"])

    def test_blocks_tampered_body_mapping_and_signature(self):
        body, mapping, signature = (deepcopy(self.state) for _ in range(3))
        body["payload"]["draft"]["sections"][0]["components"][0]["body"] = "tampered"
        mapping["payload"]["edit_map"]["lines"][0]["line_index"] = 5
        value = signature["signature"]
        signature["signature"] = ("1" if value.startswith("0") else "0") + value[1:]
        for bad in (body, mapping, signature):
            with self.subTest(state=bad), self.assertRaisesRegex(ValueError, "^invalid_revision_signature$"):
                verify_revision_state(bad, **self.expected)

    def test_blocks_other_encounter(self):
        for field in ("subject_id", "hadm_id"):
            expected = deepcopy(self.expected)
            expected[field] = "OTHER"
            for row in expected["normalized_inputs"].values():
                row[field] = "OTHER"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"^revision_{field}_mismatch$"):
                verify_revision_state(self.state, **expected)
        expected = dict(self.expected, subject_id="OTHER")
        with self.assertRaisesRegex(ValueError, "^normalized_generation_encounter_mismatch$"):
            verify_revision_state(self.state, **expected)

    def test_blocks_input_artifact_and_version_changes(self):
        changed = deepcopy(self.expected)
        changed["normalized_inputs"]["discharge"]["followup_tests"] = None
        cases = [("generation_input_sha256", changed),
                 ("base_version", dict(self.expected, base_version=2))]
        for field in ("catalog_sha256", "chunks_sha256"):
            artifacts = dict(self.expected["artifact_hashes"], **{field: "c" * 64})
            cases.append(("artifact_hashes", dict(self.expected, artifact_hashes=artifacts)))
        for field, expected in cases:
            with self.subTest(field=field, expected=expected), self.assertRaisesRegex(
                    ValueError, f"^revision_{field}_mismatch$"):
                verify_revision_state(self.state, **expected)

    def test_blocks_even_a_valid_signature_from_an_unsupported_schema(self):
        state = deepcopy(self.state)
        state["payload"]["schema_version"] = 999
        encoded = json.dumps(state["payload"], sort_keys=True, separators=(",", ":")).encode("ascii")
        state["signature"] = hmac.digest(self.key.encode("utf-8"), encoded, "sha256").hex()
        with self.assertRaisesRegex(ValueError, "^unsupported_revision_state_schema$"):
            verify_revision_state(state, **self.expected)

    def test_issues_new_state_for_reviewed_revision_and_bound_guide(self):
        with self.assertRaisesRegex(ValueError, "^revision_guide_id_mismatch$"):
            verify_revision_state(self.state, guide_id="GUIDE", **self.expected)
        restored = verify_revision_state(self.state, **self.expected)
        expected = dict(self.expected, guide_id="GUIDE", base_version=2)
        updated = issue_revision_state(restored["draft"], restored["edit_map"], **expected)
        self.assertEqual(verify_revision_state(updated, **expected)["guide_id"], "GUIDE")
        with self.assertRaisesRegex(ValueError, "^revision_guide_id_mismatch$"):
            verify_revision_state(updated, **dict(expected, guide_id="OTHER"))
        with self.assertRaisesRegex(ValueError, "^revision_base_version_mismatch$"):
            verify_revision_state(updated, **dict(expected, base_version=1))

    def test_fails_closed_without_secret_for_issue_and_verify(self):
        os.environ.pop(SECRET_ENV)
        with self.assertRaisesRegex(ValueError, "^revision_state_secret_missing$"):
            issue_revision_state(self.draft, self.edit_map, **self.expected)
        with self.assertRaisesRegex(ValueError, "^revision_state_secret_missing$"):
            verify_revision_state(self.state, **self.expected)
