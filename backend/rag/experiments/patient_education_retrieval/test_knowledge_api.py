"""Offline admin integration tests with synthetic authorities and replay clients."""

from io import BytesIO
from copy import copy
from hashlib import sha256
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

from fastapi.testclient import TestClient

from knowledge_api import MockAuthority, ReleaseRegistry, create_app
from knowledge_runtime import active_snapshot
from knowledge_v6_store import ExpansionStore
import test_knowledge_v6 as fixture


class KnowledgeAdminTests(unittest.TestCase):
    def setUp(self):
        self.fx = fixture.ExpansionTests()
        self.fx.setUp()
        self.fx.expansion.catalog["global_generation_constraints"] = []
        self.addCleanup(self.fx.doCleanups)
        self.registry = ReleaseRegistry(
            self.fx.root / "admin",
            lambda path: ExpansionStore(path / "experiment.sqlite", self.fx.expansion),
        )
        self.value = self.fx.fixture_proposal(existing_id=None)
        self.llm = Mock()
        self.llm.generate.return_value = json.dumps(fixture.model_decision(self.value))
        self.app = create_app(self.registry, "fixture-secret", lambda key, rule: self.llm)
        encoded = b64encode(b"admin:fixture-secret").decode()
        self.client = TestClient(self.app, headers={"Authorization": "Basic " + encoded})
        self.headers = {"X-HeartLink-Admin": "1"}

    def archive(self, label, *, tamper=False, unsafe=False):
        validator = self.fx.expansion.validator
        rules = list(validator.rules.values())
        release = {
            "release_id": label, "status": "RELEASED", "version": "fixture",
            "rulebase_sha256": "a" * 64, "rules": list(validator.released_rules.values()),
            "regression": {"blocking_reasons": []}, "required_approvals": 1,
            "approvals": [{"approver": {"username": "fixture", "role": "CLINICIAN"}, "approved_at": fixture.AT}],
        }
        if tamper:
            rules = [dict(rules[0], action="tampered"), *rules[1:]]
        rulebase = {
            "version": "fixture",
            "sha256": "a" * 64,
            "rules": rules,
            "priority_graph": {
                "unresolved_conflicts": [],
                "edges": [],
            },
        }

        files = {
            "knowledge/rulebase.json": json.dumps(rulebase).encode(),
            "knowledge/release_record.json": json.dumps(release).encode(),
            "knowledge/sources.json": b"{}",
            "schemas/rule_unit.schema.json": b"{}",
        }

        manifest = {
            "format": "hfguide-bundle/1",
            "release": {
                key: release[key]
                for key in (
                    "release_id",
                    "version",
                    "rulebase_sha256",
                    "approvals",
                    "required_approvals",
                )
            },
            "counts": {
                "rules": len(rules),
                "priority_edges": 0,
            },
            "files": {
                name: sha256(raw).hexdigest()
                for name, raw in files.items()
            },
        }

        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            for name, raw in files.items():
                archive.writestr(name, raw)
            if unsafe:
                archive.writestr("../escape.json", "{}")

        return stream.getvalue()

    def upload(self, payload):
        return self.client.post("/api/releases", files={"file": ("fixture.zip", payload)}, headers=self.headers)

    def select(self, key):
        return self.client.post(f"/api/releases/{key}/select", headers=self.headers)

    def test_auth_ui_and_zip_validation(self):
        self.assertEqual(TestClient(self.app).get("/").status_code, 401)
        html = self.client.get("/").text
        self.assertIn('data-action="mock_approve"', html)
        self.assertIn('id="knowledge-search"', html)
        self.assertEqual(self.client.post("/api/releases", files={"file": ("fixture.zip", b"x")}).status_code, 403)
        for payload in (b"broken", self.archive("modified", tamper=True), self.archive("unsafe", unsafe=True)):
            self.assertEqual(self.upload(payload).status_code, 409)
        key = self.upload(self.archive("valid")).json()["id"]
        self.assertEqual(self.client.get("/api/rules").status_code, 409)
        self.assertEqual(self.select(key).status_code, 200)
        (self.registry.root / key / "rulebase.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.client.get("/api/rules").json()["detail"], "release_integrity_failure")

    def test_release_isolation_approval_and_restore(self):
        first = self.upload(self.archive("first")).json()["id"]
        second = self.upload(self.archive("second")).json()["id"]
        self.select(first)
        head = {**self.headers, "X-Release-Id": first}
        endpoint = f"/api/rules/{fixture.RULE}"
        before = self.client.get("/api/rules").json()["counts"]
        proposal = self.client.post(endpoint, headers=head, json={"action": "generate"}).json()
        self.assertEqual(proposal["state"], "pending")
        self.assertEqual(self.client.post(endpoint, headers=head, json={"action": "approve", "revision": 1}).status_code, 409)
        demo = self.client.get("/api/compare/mock-r0083")
        self.assertEqual(demo.status_code, 200, demo.text)
        self.assertEqual(demo.json()["mode"], "mock_approval_temporary_db_only")
        self.assertTrue(demo.json()["added"])
        self.assertEqual(self.client.get(endpoint).json()["proposal"]["state"], "pending")
        self.fx.mock_clinical_decision(fixture.RULE, self.value)
        approved = self.client.post(endpoint, headers=head, json={"action": "approve", "revision": 1}).json()
        result = self.client.post(endpoint, headers=head, json={
            "action": "register", "revision": approved["revision"],
        })
        self.assertEqual(result.status_code, 200, result.text)
        counts = self.client.get("/api/rules").json()["counts"]
        for name in counts:
            self.assertEqual(counts[name]["baseline"], before[name]["baseline"])
            self.assertEqual(counts[name]["active"], before[name]["active"] + 1)
        comparison = self.client.get("/api/compare")
        self.assertEqual(comparison.status_code, 200, comparison.text)
        self.assertFalse(comparison.json()["missing"])
        self.assertIn(result.json()["knowledge_id"], comparison.json()["added"])
        self.select(second)
        self.assertIsNone(self.client.get(endpoint).json()["proposal"])
        self.assertEqual(self.client.post("/api/rollback", headers=head,
                                          json={"action": "rollback", "version": 0}).status_code, 409)
        self.select(first)
        self.assertEqual(self.client.get(endpoint).json()["proposal"]["state"], "approved")
        self.assertEqual(self.client.post("/api/rollback", headers=head,
                                          json={"action": "rollback", "version": 0}).status_code, 200)
        self.assertEqual(self.client.get("/api/rules").json()["counts"], before)

    def test_mock_registration_persists_in_active_snapshot_and_rolls_back(self):
        grants = self.fx.root / "source_permissions.json"
        grants.write_text(json.dumps(list(self.fx.grants.values())), encoding="utf-8")
        for path in self.fx.paths:
            self.fx.expansion.input_hashes[path.resolve()] = fixture.digest(path)

        def factory(path):
            expansion = copy(self.fx.expansion)
            expansion.authority = MockAuthority(grants, self.fx.root / "candidate_permissions.json",
                                                path / "mock-decisions.sqlite")
            return ExpansionStore(path / "demo.sqlite", expansion)

        self.registry.store_factory = factory
        key = self.upload(self.archive("demo")).json()["id"]
        self.select(key)
        headers = {**self.headers, "X-Release-Id": key}
        endpoint = f"/api/rules/{fixture.RULE}"
        pending = self.client.post(endpoint, headers=headers, json={"action": "submit", "proposal": self.value})
        self.assertEqual(pending.status_code, 200, pending.text)
        self.assertEqual(self.client.post(endpoint, headers=headers,
            json={"action": "approve", "revision": 1}).status_code, 409)
        approved = self.client.post(endpoint, headers=headers, json={"action": "mock_approve", "revision": 1})
        self.assertEqual(approved.status_code, 200, approved.text)
        result = self.client.post(endpoint, headers=headers,
                                  json={"action": "register", "revision": approved.json()["revision"]})
        self.assertEqual(result.status_code, 200, result.text)
        kid = result.json()["knowledge_id"]
        self.assertEqual(self.client.get(endpoint).json()["knowledge"][0]["id"], kid)
        self.assertEqual(self.client.get("/api/knowledge", params={"q": kid}).json()[0]["id"], kid)
        self.assertIn(kid, self.client.get("/api/compare").json()["added"])
        with active_snapshot(self.fx.paths[0].parent, registry=self.registry) as (catalog, _):
            self.assertIn(kid, {row["id"] for row in fixture.read(catalog)["knowledge_items"]})
        for version in (0, result.json()["version"]):
            rolled = self.client.post("/api/rollback", headers=headers, json={"action": "rollback", "version": version})
            self.assertEqual(rolled.status_code, 200, rolled.text)
            self.assertEqual(bool(self.client.get(endpoint).json()["knowledge"]), version != 0)
        self.llm.generate.assert_not_called()

    def test_concurrent_reupload_is_idempotent_and_inactive(self):
        payload = self.archive("concurrent")
        with ThreadPoolExecutor(max_workers=4) as workers:
            result = list(workers.map(self.registry.upload, [payload] * 4))
        self.assertEqual(len({row["id"] for row in result}), 1)
        self.assertEqual(len(self.registry.releases()), 1)
        self.assertFalse(self.registry.releases()[0]["active"])


if __name__ == "__main__":
    unittest.main()
