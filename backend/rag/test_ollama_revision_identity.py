"""Ollama identity metadata and call guards; every HTTP request is mocked."""

import unittest
from unittest.mock import Mock, patch

import requests

from education_revision_reuse import ModelIdentityGuard
from llm_client import OllamaClient


DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64


class OllamaIdentityTests(unittest.TestCase):
    def setUp(self):
        self.get = self.enterContext(patch("llm_client.requests.get"))
        self.post = self.enterContext(patch("llm_client.requests.post"))
        self.client = OllamaClient(model="gemma4:12b", base_url="http://synthetic.invalid:11434/")
        self.get.return_value = Mock(ok=True)
        self.get.return_value.json.return_value = {"models": [{"name": "gemma4:12b", "digest": DIGEST}]}
        self.post.return_value = Mock(ok=True)
        self.post.return_value.json.return_value = {"done_reason": "stop", "message": {"content": '{"body":"synthetic"}'}}

    def test_tag_unchanged_and_digest_resolved_before_and_after_call(self):
        guard = ModelIdentityGuard(self.client)
        self.assertEqual(guard.verified_digest, DIGEST)
        self.assertEqual(guard.generate("synthetic prompt"), '{"body":"synthetic"}')
        self.assertEqual(self.get.call_count, 3)  # Request identity + both sides of generation.
        for call in self.get.call_args_list:
            self.assertEqual(call.args[0], "http://synthetic.invalid:11434/api/tags")
            self.assertEqual(call.kwargs["timeout"], 5)
        self.assertEqual(self.post.call_args.kwargs["json"]["model"], "gemma4:12b")
        self.assertEqual(self.client.model, "gemma4:12b")
        self.assertNotIn("/api/show", str(self.get.call_args_list))

    def test_lookup_failure_malformed_missing_and_ambiguous_models(self):
        for body in ({}, [], {"models": None}, {"models": []},
                     {"models": [{"name": "other:latest", "digest": DIGEST}]},
                     {"models": [{"name": "gemma4:12b", "digest": "invalid"}]},
                     {"models": [{"name": "gemma4:12b", "digest": value}
                                 for value in (DIGEST, OTHER_DIGEST)]}):
            with self.subTest(body=body):
                self.get.return_value.json.return_value = body
                self.assertIsNone(self.client.get_model_digest())
        self.get.return_value.ok = False
        self.assertIsNone(self.client.get_model_digest())
        self.get.side_effect = requests.Timeout()
        self.assertIsNone(self.client.get_model_digest())
        self.get.side_effect = None
        self.get.return_value.ok = True
        self.get.return_value.json.side_effect = ValueError("invalid JSON")
        self.assertIsNone(self.client.get_model_digest())
        self.post.assert_not_called()

    def test_latest_alias_and_bare_digest_normalized_without_changing_tag(self):
        self.client.model = "registry.invalid:11434/team/synthetic"
        self.get.return_value.json.return_value = {"models": [{
            "name": "registry.invalid:11434/team/synthetic:latest", "digest": "a" * 64}]}
        self.assertEqual(self.client.get_model_digest(), DIGEST)
        self.assertEqual(self.client.model, "registry.invalid:11434/team/synthetic")

    def test_changed_digest_after_call_does_not_return_output(self):
        self.get.side_effect = [Mock(ok=True, json=Mock(return_value={"models": [
            {"name": "gemma4:12b", "digest": value}]})) for value in (DIGEST, DIGEST, OTHER_DIGEST)]
        guard = ModelIdentityGuard(self.client)
        with self.assertRaises(RuntimeError):
            guard.generate("synthetic prompt")
        self.assertTrue(guard.changed)
        self.assertIsNone(guard.verified_digest)
        self.post.assert_called_once()

    def test_identity_checked_even_when_model_request_fails(self):
        self.get.side_effect = [Mock(ok=True, json=Mock(return_value={"models": [
            {"name": "gemma4:12b", "digest": value}]})) for value in (DIGEST, DIGEST, OTHER_DIGEST)]
        self.post.side_effect = requests.Timeout()
        guard = ModelIdentityGuard(self.client)
        with self.assertRaises(requests.Timeout):
            guard.generate("synthetic prompt")
        self.assertTrue(guard.changed)
        self.assertEqual(self.get.call_count, 3)


if __name__ == "__main__":
    unittest.main()
