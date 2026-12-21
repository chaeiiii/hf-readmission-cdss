"""HTTP contract tests with mocked generation, retrieval and semantic models."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import os
from threading import Event
import unittest
from unittest.mock import Mock, patch

try:
    from fastapi.testclient import TestClient
except ImportError as exc:
    raise unittest.SkipTest("FastAPI and httpx are required for the HTTP tests") from exc

from backend.rag import education_api as api
from backend.rag.education_revision_state import SECRET_ENV, issue_revision_state, verify_revision_state


class EducationApiRevisionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {SECRET_ENV: "test signing key", api.C_TOKEN_ENV: "test-api-token"}))
        stack.enter_context(patch.object(api, "ALLOWED_CLIENT_IPS", api.ALLOWED_CLIENT_IPS | {"testclient"}))
        self.client = stack.enter_context(TestClient(api.app))
        self.auth = {"Authorization": "Bearer test-api-token"}
        self.encounter = {"subject_id": "SYN", "hadm_id": "ADM"}
        self.generation_request = {"is_synthetic": True, **self.encounter}
        self.inputs = tuple(deepcopy(self.encounter) for _ in range(3))
        self.artifacts = {"catalog_sha256": "a" * 64, "chunks_sha256": "b" * 64}
        permission = Mock(scope="internal_synthetic_education_generation", artifacts=self.artifacts)
        stack.enter_context(patch.object(api, "check_configuration", return_value=permission))
        stack.enter_context(patch.object(api, "adapt_s5_payload", side_effect=lambda data: data))
        stack.enter_context(patch.object(api, "adapt_education_input", return_value=self.inputs))
        self.prepare = stack.enter_context(patch.object(api, "prepare_education_inputs", return_value={
            "builder": Mock(), "ready": {}, "plan": {}, "withheld": [], "permissions": permission,
        }))
        self.llm = stack.enter_context(patch.object(api, "OllamaClient"))
        self.revise = stack.enter_context(patch.object(api, "apply_education_revision", side_effect=self.accept))
        self.target = {"category_id": "EDU_02", "block_id": "EDU_02.EDU_02c.0", "line_index": 0}
        self.component = {"knowledge_id": "KN_TEST", "method": "rag", "body": "Synthetic text.", "text": "Synthetic text."}
        section = {"module_id": "EDU_02c", "text": self.component["text"], "components": [self.component],
                   "evidence_ids": ["KN_TEST"], "evidence": []}
        self.draft = {"status": "draft_requires_clinician_review", "patient_release_enabled": False,
                      "confirmed_clinical_plan": {}, "global_generation_constraints": {}, "sections": [section]}
        self.review = {"status": "draft_requires_clinician_review", "draft": self.draft,
                       "rule_validation": {"status": "checks_passed"},
                       "semantic_validation": {"sections": [{"module_id": "EDU_02c",
                                                             "rag_assessments": {"KN_TEST": "supported"},
                                                             "supported_evidence_ids": ["KN_TEST"]}]}}
        self.report = {**self.encounter, "status": "internal_draft", "artifact_hashes": self.artifacts,
                       "validation": self.review, "education_categories": {"EDU_02": {"sections": [section]}}}
        self.generate = stack.enter_context(patch.object(api, "run_inputs", return_value=self.report))
        self.route = "/patient-education/GUIDE/revisions"

    def request_body(self, state, **overrides):
        return {"base_version": 1, "generation_request": self.generation_request, "revision_state": state,
                "target": self.target, "edit": {"mode": "direct", "replacement_body": "Revised body."}, **overrides}

    def initial_state(self, *, guide_id=None):
        headers = dict(self.auth)
        if guide_id is not None:
            headers["X-HeartLink-Guide-Id"] = guide_id
        response = self.client.post("/patient-education", json=self.generation_request, headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        return response.json()["revision_state"]

    def accept(self, state, target, *, binding, **kwargs):
        baseline = verify_revision_state(state, **binding)
        self.assertEqual(target, self.target)
        new_state = issue_revision_state(baseline["draft"], baseline["edit_map"], **dict(binding, base_version=2))
        return {"status": "accepted", "base_version": 1, "version": 2, "revision_state": new_state,
                "guide_content": {"validation": {"status": "verified"}, "patient_release_enabled": False},
                "requires_clinician_review": True, "patient_release_enabled": False}

    def test_authenticated_success_returns_full_content_and_bound_new_state(self):
        state = self.initial_state(guide_id="GUIDE")
        response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "accepted")
        self.assertEqual(body["validation"], body["guide_content"]["validation"])
        self.assertFalse(body["patient_release_enabled"])
        self.assertEqual(body["revision_state"]["payload"]["guide_id"], "GUIDE")
        self.assertEqual(body["revision_state"]["payload"]["base_version"], 2)
        self.revise.assert_called_once()
        self.llm.assert_not_called()
        self.assertIsNone(self.revise.call_args.kwargs["semantic_llm"])
        self.assertIsNone(self.revise.call_args.kwargs["llm"])

    def test_v6_revision_pins_paths_and_rejects_previous_catalog(self):
        from contextlib import nullcontext
        from pathlib import Path

        state = self.initial_state(guide_id="GUIDE")
        modules, permission_path = Path("pinned/catalog.json"), Path("pinned/permissions.json")
        current = self.prepare.return_value["permissions"]
        current.knowledge_version = {"version": 1, "release_id": "fixture"}
        with patch.object(api, "KNOWLEDGE_PROFILE", "v6"), \
                patch.object(api, "knowledge_snapshot", side_effect=lambda: nullcontext((modules, permission_path))):
            response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
            self.assertEqual(response.status_code, 200, response.json())
            self.assertEqual(response.json()["guide_content"]["knowledge_version"], current.knowledge_version)
            self.assertEqual(self.prepare.call_args.kwargs["modules"], modules)
            self.assertEqual(self.prepare.call_args.kwargs["permission_path"], permission_path)
            self.prepare.reset_mock()
            current.artifacts = dict(self.artifacts, catalog_sha256="c" * 64)
            response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
            self.assertEqual(response.status_code, 409)
            self.prepare.assert_not_called()

    def test_delete_uses_existing_route_and_rejects_extra_body(self):
        state = self.initial_state(guide_id="GUIDE")
        invalid = ({"mode": "delete", "replacement_body": ""}, {"mode": "direct", "replacement_body": " "})
        for edit in invalid:
            with self.subTest(edit=edit):
                response = self.client.post(self.route, json=self.request_body(state, edit=edit), headers=self.auth)
                self.assertEqual(response.status_code, 422)
        self.revise.assert_not_called()
        response = self.client.post(self.route, json=self.request_body(state, edit={"mode": "delete"}), headers=self.auth)
        self.assertEqual(response.status_code, 200, response.json())
        self.assertEqual(response.json()["version"], 2)
        self.assertEqual(self.revise.call_args.kwargs["mode"], "delete")
        self.llm.assert_not_called()

    def test_editor_fields_return_confirmed_labels_and_body_only_for_editable_lines(self):
        plan = {
            "discharge_medications": [{"name": "example-med", "display_name": "Confirmed medication",
                                      "dose": "Synthetic dose"}],
            "followup_tests": [{"code": "example-test", "test_name": "Confirmed test",
                                "scheduled_date": "2030-01-05"}],
        }
        self.draft["confirmed_clinical_plan"] = plan
        cases = (
            ("EDU_02", "EDU_02c", "KN_TEST", "rag", "Confirmed medication", "Medication education.",
             {"confirmed_medications": ["example-med"]}),
            ("EDU_08", "EDU_08c", "KN_LAB", "direct", "Confirmed test", "Confirmed test has a stated purpose.",
             {"confirmed_tests": [{"code": "example-test", "name": "Confirmed test"}]}),
            ("EDU_01", "EDU_01a", "KN_GENERAL", "rag", None, "General education.", {}),
        )
        self.draft["sections"].clear()
        self.review["semantic_validation"]["sections"].clear()
        self.review["semantic_validation"]["status"] = "assisted_support"
        self.report["education_categories"].clear()
        for category_id, mid, kid, method, label, text_body, bindings in cases:
            display = f"{label} \u2014 {text_body}" if bindings.get("confirmed_medications") else text_body
            part = {"knowledge_id": kid, "method": method, "text": display, "body": text_body, **bindings}
            section = {"module_id": mid, "text": display, "components": [part],
                       "evidence_ids": [kid], "evidence": []}
            self.draft["sections"].append(section)
            self.report["education_categories"][category_id] = {"sections": [section]}
            check = {"module_id": mid, "supported_evidence_ids": [kid], "rag_assessments": {kid: "supported"}}
            if method == "direct":
                check.update(verified_direct={kid: display}, source_based_direct_ids=[kid])
            self.review["semantic_validation"]["sections"].append(check)
        # Duplicated display text has two origins and must stay locked.
        section = self.draft["sections"][-1]
        merged = dict(section["components"][0], knowledge_id="KN_MERGED")
        section["components"].append(merged)
        section["evidence_ids"].append("KN_MERGED")
        check = self.review["semantic_validation"]["sections"][-1]
        check["supported_evidence_ids"].append("KN_MERGED")
        check["rag_assessments"]["KN_MERGED"] = "supported"

        response = self.client.post("/patient-education", json=self.generation_request, headers=self.auth)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        lines = self.display_lines(result)
        self.assertEqual(lines["Medication education."]["edit_fields"],
                         {"label": "Confirmed medication", "editable_body": "Medication education."})
        self.assertEqual(lines["Confirmed test has a stated purpose."]["edit_fields"],
                         {"label": "Confirmed test", "editable_body": "Confirmed test has a stated purpose."})
        for rendered in ("General education.", "Scheduled date", "Synthetic dose"):
            if rendered == "Scheduled date":
                locked = next(line for text, line in lines.items() if "2030-01-05" in text)
            elif rendered == "Synthetic dose":
                locked = next(line for text, line in lines.items() if "Synthetic dose" in text)
            else:
                locked = lines[rendered]
            self.assertNotIn("edit_fields", locked)
            self.assertEqual("delete_target" in locked, rendered == "General education.")
        state = result["revision_state"]
        binding = api._revision_binding(self.inputs, self.artifacts, 1, None)
        verified = verify_revision_state(state, **binding)
        self.assertEqual(verified["draft"], self.draft)
        self.assertTrue(all("edit_fields" not in line for line in verified["edit_map"]["lines"]))
        unsigned = self.client.post("/patient-education", json=self.generation_request).json()
        self.assertTrue(all("edit_fields" not in line for line in self.display_lines(unsigned).values()))

    def test_revision_response_exposes_current_body_without_changing_old_signed_state(self):
        state = self.initial_state(guide_id="GUIDE")
        next_draft = deepcopy(state["payload"]["draft"])
        section = next_draft["sections"][0]
        section["text"] = section["components"][0]["body"] = section["components"][0]["text"] = "Revised body."
        report = dict(self.report, validation=dict(self.review, draft=next_draft))
        content = api.build_education_response(report, **self.encounter)
        binding_v2 = api._revision_binding(self.inputs, self.artifacts, 2, "GUIDE")
        updated = issue_revision_state(next_draft, state["payload"]["edit_map"], **binding_v2)
        self.revise.side_effect = None
        self.revise.return_value = {"status": "accepted", "revision_state": updated, "guide_content": content}
        response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        line = self.display_lines(result["guide_content"])["Revised body."]
        self.assertEqual(line["edit_fields"], {"label": None, "editable_body": "Revised body."})
        self.assertEqual(result["revision_state"], updated)
        self.assertEqual(verify_revision_state(updated, **binding_v2)["edit_map"], state["payload"]["edit_map"])
        self.llm.assert_not_called()

    @staticmethod
    def display_lines(content):
        return {line["text"]: line for category in content["composed_guide"]["categories"]
                for block in category["blocks"] for line in block["lines"]}

    def test_direct_lookup_target_is_issued_and_forwarded_for_both_edit_modes(self):
        self.component["method"] = "direct"
        self.review["semantic_validation"]["sections"][0]["verified_direct"] = {
            "KN_TEST": self.component["text"],
        }
        self.review["objective_validation"] = [{"objective_id": "test", "module_id": "EDU_02c",
                                                "rendered_in": "EDU_02c", "knowledge_id": "KN_TEST",
                                                "kind": "fixed_required", "outcome": "supported_inclusion"}]
        state = self.initial_state(guide_id="GUIDE")
        line, = state["payload"]["edit_map"]["lines"]
        self.assertTrue(line["editable"])
        self.assertEqual(line["origins"][0]["method"], "direct")
        for edit in ({"mode": "ai", "instruction": "Simplify."},
                     {"mode": "direct", "replacement_body": "New education body."}):
            with self.subTest(mode=edit["mode"]):
                result = self.client.post(self.route, json=self.request_body(state, edit=edit), headers=self.auth)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(self.revise.call_args.kwargs["mode"], edit["mode"])
        rejected = self.client.post(self.route, json=self.request_body(state, edit={
            "mode": "direct", "replacement_body": "New education body.", "body_origin": "ai_revision",
        }), headers=self.auth)
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(rejected.json()["reason"], "invalid_revision_edit")
        self.assertEqual(self.revise.call_count, 2)

    def test_unbound_state_requires_explicit_initial_association(self):
        state = self.initial_state()
        self.assertNotEqual(state["payload"]["state_id"], self.initial_state()["payload"]["state_id"])
        request = self.request_body(state)
        for headers, reason in ((self.auth, "revision_guide_id_mismatch"),
                                ({**self.auth, "X-HeartLink-Initial-State-Id": "wrong"},
                                 "initial_revision_state_id_mismatch")):
            response = self.client.post(self.route, json=request, headers=headers)
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json()["reason"], reason)
        self.llm.assert_not_called()
        headers = {**self.auth, "X-HeartLink-Initial-State-Id": state["payload"]["state_id"]}
        response = self.client.post(self.route, json=request, headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["revision_state"]["payload"]["guide_id"], "GUIDE")

    def test_auth_tampering_stale_version_locked_target_and_other_guide_short_circuit(self):
        state = self.initial_state(guide_id="GUIDE")
        tampered = deepcopy(state)
        tampered["payload"]["draft"]["sections"][0]["components"][0]["body"] = "Changed"
        baseline = verify_revision_state(state, **api._revision_binding(self.inputs, self.artifacts, 1, "GUIDE"))
        baseline["edit_map"]["lines"][0].update(editable=False, reason="direct_lookup")
        locked = issue_revision_state(baseline["draft"], baseline["edit_map"],
                                      **api._revision_binding(self.inputs, self.artifacts, 1, "GUIDE"))
        cases = [
            (self.route, self.request_body(state), {"Authorization": "Bearer wrong"}, 401, "revision_authentication_failed"),
            (self.route, self.request_body(tampered), self.auth, 409, "invalid_revision_signature"),
            (self.route, self.request_body(state, base_version=2), self.auth, 409, "revision_base_version_mismatch"),
            (self.route, self.request_body(locked), self.auth, 409, "revision_target_locked"),
            ("/patient-education/OTHER/revisions", self.request_body(state), self.auth, 409, "revision_guide_id_mismatch"),
            (self.route, self.request_body(state, guide_content={}), self.auth, 422, "invalid_revision_request"),
        ]
        for route, request, headers, code, reason in cases:
            with self.subTest(reason=reason):
                response = self.client.post(route, json=request, headers=headers)
                self.assertEqual(response.status_code, code)
                self.assertEqual(response.json()["reason"], reason)
                self.assertNotIn("revision_state", response.json())
        self.prepare.assert_not_called()
        self.revise.assert_not_called()
        self.llm.assert_not_called()

    def test_revision_http_logs_link_ids_and_redact_runtime_data(self):
        state = self.initial_state(guide_id="13")
        route = "/patient-education/13/revisions"
        correlation = "3fd3c600-0357-4d40-aa34-062a3d121b50"
        headers = {**self.auth, "X-Request-ID": correlation}
        request = self.request_body(state, edit={"mode": "ai", "instruction": "PRIVATE_INSTRUCTION"})
        with self.assertLogs(api.revision_logger.name, level="INFO") as capture:
            response = self.client.post(route, json=request, headers=headers)
        self.assertEqual(response.status_code, 200)
        event = json.loads(capture.records[0].getMessage())
        self.assertEqual(len(capture.records), 1)
        self.assertEqual(event["request_id"], response.headers["X-Request-ID"])
        self.assertEqual(event["correlation_id"], correlation)
        self.assertEqual(event["guide_id"], "13")
        self.assertEqual(event["base_version"], 1)
        self.assertEqual(event["mode"], "ai")
        self.assertEqual(event["category_id"], "EDU_02")
        self.assertEqual(event["block_id"], self.target["block_id"])
        self.assertEqual(event["line_index"], 0)
        self.assertEqual(event["http_status"], 200)
        self.assertIsNone(event["reason"])
        self.assertTrue(event["started_at"] and event["finished_at"])
        self.assertGreaterEqual(event["elapsed_ms"], 0)
        self.assertIn("preparation_and_retrieval", event["stages"])
        self.assertNotIn("generator_llm", event["stages"])
        for value in ("PRIVATE_INSTRUCTION", "test-api-token", "test signing key",
                      state["signature"], "Synthetic text.", "clinical_context", "generation_request"):
            self.assertNotIn(value, capture.records[0].getMessage())

        self.prepare.side_effect = RuntimeError("PRIVATE_EXCEPTION_TOKEN")
        with self.assertLogs(api.revision_logger.name, level="INFO") as capture:
            failed = self.client.post(route, json=request, headers=headers)
        event = json.loads(capture.records[0].getMessage())
        self.assertEqual(failed.status_code, 500)
        self.assertEqual(event["reason"], "education_revision_failed")
        self.assertEqual(event["failure_stage"], "preparation_and_retrieval")
        self.assertNotEqual(event["request_id"], response.headers["X-Request-ID"])
        self.assertNotIn("PRIVATE_EXCEPTION_TOKEN", capture.records[0].getMessage())

    def test_revision_http_logs_auth_signature_and_framework_input_failures(self):
        state = self.initial_state(guide_id="GUIDE")
        tampered = deepcopy(state)
        tampered["signature"] = "0" * 64
        scenarios = [
            ("401", {"Authorization": "Bearer PRIVATE_TOKEN"}, {"json": self.request_body(state)},
             "revision_authentication_failed", "authentication"),
            ("409", self.auth, {"json": self.request_body(tampered)}, "invalid_revision_signature", "signature_validation"),
            ("422", self.auth, {"content": "{PRIVATE_RAW", "headers": {"Content-Type": "application/json"}},
             "invalid_request_body", "input_validation"),
        ]
        for code, auth, kwargs, reason, stage in scenarios:
            with self.subTest(reason=reason), self.assertLogs(api.revision_logger.name, level="INFO") as capture:
                headers = {**auth, **kwargs.pop("headers", {})}
                response = self.client.post(self.route, headers=headers, **kwargs)
                event = json.loads(capture.records[0].getMessage())
                self.assertEqual(str(response.status_code), code)
                self.assertEqual(event["request_id"], response.headers["X-Request-ID"])
                self.assertEqual(event["reason"], reason)
                self.assertEqual(event["failure_stage"], stage)
                self.assertEqual(event["llm_calls"], 0)
                self.assertNotIn("preparation_and_retrieval", event["stages"])
                self.assertNotIn("PRIVATE", capture.records[0].getMessage())

    def test_changed_input_or_artifacts_are_rejected_before_model_setup(self):
        state = self.initial_state(guide_id="GUIDE")
        self.inputs[0]["changed"] = True
        response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["reason"], "revision_generation_input_sha256_mismatch")
        self.inputs[0].pop("changed")
        self.prepare.return_value["permissions"] = Mock(
            scope="internal_synthetic_education_generation",
            artifacts=dict(self.artifacts, chunks_sha256="c" * 64),
        )
        response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["reason"], "revision_artifact_or_scope_changed")
        self.llm.assert_not_called()

    def test_validation_failure_returns_reason_without_a_new_version(self):
        state = self.initial_state(guide_id="GUIDE")
        self.revise.side_effect = None
        self.revise.return_value = {"status": "rejected", "reason": "revision_rule_validation_failed"}
        response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json(), {"status": "rejected", "reason": "revision_rule_validation_failed",
                                           "requires_clinician_review": True, "patient_release_enabled": False})

    def test_generation_lock_is_shared_with_revision(self):
        state = self.initial_state(guide_id="GUIDE")
        started, finish = Event(), Event()

        def generate(*args, **kwargs):
            started.set()
            if not finish.wait(timeout=5):
                raise RuntimeError("Mock generation wait timed out")
            return self.report

        self.generate.side_effect = generate
        with ThreadPoolExecutor(max_workers=1) as executor:
            current = executor.submit(self.client.post, "/patient-education", json=self.generation_request)
            try:
                self.assertTrue(started.wait(timeout=5))
                response = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["Retry-After"], "30")
                self.llm.assert_not_called()
            finally:
                finish.set()
            self.assertEqual(current.result(timeout=5).status_code, 200)
        self.assertFalse(api.GENERATION_LOCK.locked())

    def test_prompt_comparison_keeps_rejections_and_skips_reviewer_by_default(self):
        from backend.rag.experiments.patient_education_retrieval import compare_education_revision_prompts as experiment

        state = self.initial_state(guide_id="GUIDE")
        model = Mock()
        model.generate.side_effect = ['{"body":"Synthetic text."}', '{"body":"Simpler text."}']

        def candidate(*args, llm, prompt_variant, **kwargs):
            body = json.loads(llm.generate(prompt_variant))["body"]
            if prompt_variant == "legacy":
                raise ValueError("revision_unchanged")
            draft = deepcopy(self.draft)
            draft["sections"][0]["components"][0]["body"] = body
            return {"status": "pending_review", "draft": draft}

        case = {"case_id": "med-rag", "domain": "medication", "method": "rag",
                "instruction": "Make it easier to read.", "request_file": "request.json"}
        with TemporaryDirectory() as folder, patch.object(experiment, "build_revision_candidate", side_effect=candidate):
            directory = Path(folder)
            (directory / "request.json").write_text(json.dumps(self.request_body(state)), encoding="utf-8")
            result = experiment.compare_case(case, directory, model)
        legacy, improved = result["results"]
        self.assertEqual((legacy["status"], legacy["reason"]), ("rejected", "revision_unchanged"))
        self.assertEqual((improved["status"], improved["after"]), ("pending_review", "Simpler text."))
        self.assertEqual([row["llm_calls"] for row in result["results"]], [1, 1])
        self.assertEqual([row["reviewer_calls"] for row in result["results"]], [0, 0])
        self.assertIsNone(improved["request_fulfilled"])
        self.revise.assert_not_called()

    def test_legacy_generation_is_unchanged_without_auth_or_signing_key(self):
        state = self.initial_state(guide_id="GUIDE")
        legacy = self.client.post("/patient-education", json=self.generation_request).json()
        self.assertNotIn("revision_state", legacy)
        with patch.dict(os.environ, {SECRET_ENV: ""}):
            response = self.client.post("/patient-education", json=self.generation_request, headers=self.auth)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), legacy)
            disabled = self.client.post(self.route, json=self.request_body(state), headers=self.auth)
        self.assertEqual(disabled.status_code, 503)
        self.assertEqual(disabled.json()["reason"], "revision_disabled")
        self.llm.assert_not_called()
