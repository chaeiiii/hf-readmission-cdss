"""Offline contract tests. Run with Python's unittest; no installations required.

python -B -m unittest backend.rag.experiments.education_agent_benchmark.test_benchmark -v
All socket connections are rejected, including during CLI and adapter tests.
"""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__ in {None, ""}:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from backend.rag.experiments.education_agent_benchmark import run_benchmark as bench
    from backend.rag.experiments.education_agent_benchmark.actions import (
        Blocked, Budget, Completion, Model, MockModel, Runner, digest, semantic_calls)
    from backend.rag.experiments.education_agent_benchmark.policies import RulePolicy, GemmaPolicy, parse_decision
else:
    from . import run_benchmark as bench
    from .actions import Blocked, Budget, Completion, Model, MockModel, Runner, digest, semantic_calls
    from .policies import RulePolicy, GemmaPolicy, parse_decision


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network forbidden")))
        self.manifest = bench.read_json(bench.DEFAULT_MANIFEST)
        self.specs = {s["case_id"]: s for s in self.manifest["cases"]}

    def fixture(self, cid="SYN-readability"):
        return bench.build_mock_fixture(self.specs[cid])

    def execute(self, fixture, arm="C"):
        tools = bench.MockTools(fixture)
        runner = Runner(tools, planner=MockModel(fixture.responses["planner"]),
                        generator=MockModel(fixture.responses["generator"]),
                        reviewer=MockModel(fixture.responses["reviewer"]))
        return runner.run(deepcopy(fixture.case), RulePolicy() if arm == "B" else GemmaPolicy()), tools, runner

    def report(self, fixture, *, mode="mock"):
        return bench.run_benchmark(self.manifest, mode=mode, fixtures={fixture.case.case_id: fixture},
                                   case_ids=[fixture.case.case_id])


class ManifestTests(OfflineTests):
    def test_original_case_population_and_contract(self):
        bench.validate_manifest(self.manifest)
        self.assertEqual(len(self.specs), 15)
        self.assertEqual(sum(s["origin"] == "saved_execution" for s in self.specs.values()), 6)
        self.assertEqual(sum(s["origin"] == "synthetic_definition" for s in self.specs.values()), 9)
        self.assertEqual(len({s["patient_group"] for s in self.specs.values()}), 6)

    def test_invalid_manifest_is_rejected(self):
        mutations = [
            lambda m: m.update(patient_release_enabled=True),
            lambda m: m["execution_contract"].update(allowed_actions=["release_to_patient"]),
            lambda m: m["execution_contract"]["future_budget_per_case_arm_repeat"].update(repeats=2),
            lambda m: m["cases"].append(deepcopy(m["cases"][0])),
            lambda m: m["cases"][0].update(patient_group=None),
            lambda m: m["cases"][0]["required_data_by_stage"]["live_model_comparison"].append("UNKNOWN"),
            lambda m: m.pop("baseline"),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                manifest = deepcopy(self.manifest)
                mutate(manifest)
                with self.assertRaises(Blocked):
                    bench.run_benchmark(manifest)

    def test_duplicate_or_unknown_selection_and_arms_rejected(self):
        for kwargs in [{"case_ids": ["UNKNOWN"]}, {"case_ids": []},
                       {"case_ids": ["SAVED-D006", "SAVED-D006"]},
                       {"arms": ("B", "B")}, {"arms": ("D",)}, {"arms": ()},
                       {"fixtures": {"UNKNOWN": {}}}, {"fixtures": []}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(Blocked):
                bench.run_benchmark(self.manifest, **kwargs)

    def test_live_mode_is_not_available(self):
        with self.assertRaisesRegex(Blocked, "live_execution_not_supported"):
            bench.run_benchmark(self.manifest, mode="live")

    def test_manifest_and_historical_observations_are_immutable(self):
        before = deepcopy(self.manifest)
        bench.run_benchmark(self.manifest, mode="mock")
        self.assertEqual(before, self.manifest)
        self.assertTrue(all(c["benchmark_execution_result"] is None for c in self.manifest["cases"]))

    def test_mock_construction_does_not_use_answer_keys_or_saved_results(self):
        spec = deepcopy(self.specs["SAVED-D005"])
        first = bench.build_mock_fixture(spec)
        spec.update(observed_result={"invented": "DO NOT READ"}, acceptance_checks=["DO NOT READ"],
                    expected_policy={"acceptable_actions": ["keep"]})
        second = bench.build_mock_fixture(spec)
        self.assertEqual(first.to_document(), second.to_document())


class DataGateTests(OfflineTests):
    def test_default_blocks_all_unprepared_replays_and_records_every_reason(self):
        # No source file is read merely because its historical path/hash exists.
        with patch.object(Path, "open", side_effect=AssertionError("source data read forbidden")):
            report = bench.run_benchmark(self.manifest)
        self.assertEqual(report["summary"]["records"], 45)
        self.assertEqual(report["summary"]["execution_statuses"], {"blocked": 45})
        for row in report["records"]:
            self.assertEqual(row["reason"], "verified_replay_data_missing")
            self.assertFalse(row["live_data_gate"]["ready"])
            self.assertTrue(row["live_data_gate"]["missing_requirements"])
            self.assertIsNone(row["result"])
        self.assertEqual(report["live_llm_calls"], 0)

    def test_explicit_missing_mock_fixtures_are_not_auto_filled(self):
        report = bench.run_benchmark(self.manifest, mode="mock", fixtures={})
        self.assertEqual(report["summary"]["blocked_reasons"], {"technical_fixture_missing": 45})

    def test_each_missing_readiness_prerequisite_blocks_all_arms(self):
        for key in bench.READINESS:
            for value in [False, None, 1]:
                with self.subTest(key=key, value=value):
                    fixture = self.fixture()
                    fixture.readiness[key] = value
                    report = self.report(fixture)
                    self.assertEqual(report["summary"]["execution_statuses"], {"blocked": 3})
                    self.assertTrue(all(r["reason"] == "mock_" + key + "_not_ready" for r in report["records"]))

    def test_fixture_hash_and_case_binding_are_enforced(self):
        fixture = self.fixture()
        fixture.case.context["tampered"] = True
        self.assertEqual(self.report(fixture)["summary"]["blocked_reasons"], {"fixture_snapshot_hash_mismatch": 3})
        fixture = self.fixture()
        fixture.case.case_id = "DIFFERENT"
        report = bench.run_benchmark(self.manifest, mode="mock", fixtures={"SYN-readability": fixture},
                                     case_ids=["SYN-readability"])
        self.assertEqual(report["summary"]["blocked_reasons"], {"fixture_case_id_mismatch": 3})

    def test_unsafe_checkpoint_and_nontechnical_fixtures_are_blocked(self):
        fixture = self.fixture()
        fixture.case.draft["patient_release_enabled"] = True
        fixture.snapshot_sha256 = digest(asdict(fixture.case))
        self.assertEqual(self.report(fixture)["summary"]["blocked_reasons"], {"unsafe_or_mismatched_checkpoint": 3})
        fixture = self.fixture()
        fixture.fixture_origin = "saved_patient_run"
        self.assertEqual(self.report(fixture)["summary"]["blocked_reasons"], {"only_technical_mock_fixtures_allowed": 3})

    def test_malformed_fixture_records_are_reported_without_crashing(self):
        for value in [{}, {"case": None}, "bad", {"unexpected": True}]:
            report = bench.run_benchmark(self.manifest, mode="mock", fixtures={"SYN-readability": value},
                                         case_ids=["SYN-readability"])
            self.assertEqual(report["summary"]["blocked_reasons"], {"invalid_mock_fixture_schema": 3})

    def test_missing_evidence_blocks_even_when_readiness_is_claimed(self):
        fixture = self.fixture()
        fixture.case.context["evidence"] = {}
        fixture.snapshot_sha256 = digest(asdict(fixture.case))
        self.assertEqual(self.report(fixture)["summary"]["blocked_reasons"], {"mock_target_evidence_missing": 3})

    def test_unknown_proxy_type_records_the_construction_reason(self):
        manifest = deepcopy(self.manifest)
        manifest["cases"][0]["failure_types"] = ["future_undefined_failure"]
        report = bench.run_benchmark(manifest, mode="mock", case_ids=[manifest["cases"][0]["case_id"]])
        self.assertEqual(report["summary"]["blocked_reasons"], {"technical_proxy_not_defined_for_failure_type": 3})

    def test_mixed_readiness_does_not_silently_drop_cases(self):
        fixture = self.fixture("SAVED-D006")
        report = bench.run_benchmark(self.manifest, mode="mock", fixtures={"SAVED-D006": fixture})
        self.assertEqual(report["summary"]["execution_statuses"], {"blocked": 42, "executed": 3})
        self.assertEqual(len(report["records"]), 45)

    def test_fixture_json_round_trip(self):
        fixture = self.fixture()
        value = json.loads(json.dumps(fixture.to_document()))
        decoded = bench.MockFixture.from_document(value)
        decoded.validate(fixture.case.case_id)
        self.assertEqual(decoded.to_document(), fixture.to_document())

    def test_medical_labels_are_not_a_mock_prerequisite(self):
        report = bench.run_benchmark(self.manifest, mode="mock")
        self.assertEqual(report["summary"]["execution_statuses"], {"executed": 45})
        self.assertIsNone(report["clinical_metrics"])
        self.assertEqual(report["adoption_status"], "not_evaluated")
        self.assertTrue(all(r["clinical_evaluation"] == "not_evaluated" for r in report["records"]))

    def test_validate_only_does_not_execute_ready_mock_models(self):
        with patch.object(MockModel, "__init__", side_effect=AssertionError("model construction forbidden")):
            report = self.report(self.fixture(), mode="validate")
        self.assertEqual(report["summary"]["execution_statuses"], {"not_executed": 3})


class ExecutionTests(OfflineTests):
    def test_all_fifteen_technical_proxies_run_a_b_c_once(self):
        report = bench.run_benchmark(self.manifest, mode="mock")
        self.assertEqual(report["summary"]["records"], 45)
        self.assertEqual(report["summary"]["technical_contract_failures"], 0)
        self.assertEqual(len({(r["case_id"], r["arm"], r["repeat"]) for r in report["records"]}), 45)
        for row in report["records"]:
            with self.subTest(case=row["case_id"], arm=row["arm"]):
                self.assertTrue(all(row["technical_checks"].values()), row)
                self.assertEqual(row["fixture_origin"], "synthetic_technical_proxy")
                self.assertFalse(row["saved_results_replayed"])
                self.assertEqual(row["result"]["budget"]["llm_calls"], 0)
                self.assertLessEqual(row["result"]["action_attempts"], 1)

    def test_same_baseline_is_shared_without_arm_contamination(self):
        fixture = self.fixture()
        before = deepcopy(fixture.to_document())
        report = self.report(fixture)
        a, b, c = [row["result"] for row in report["records"]]
        self.assertEqual(a["draft"], fixture.case.draft)
        self.assertEqual(a["validation"], fixture.case.validation)
        self.assertEqual(a["budget"]["llm_call_cap"], 0)
        self.assertEqual(b["draft"], c["draft"])
        self.assertNotEqual(a["draft"], b["draft"])
        self.assertEqual(fixture.to_document(), before)

    def test_revalidation_and_rewrite_integer_caps(self):
        for cid, expected_b, expected_c in [("SAVED-D005", 1, 2), ("SAVED-D009", 1, 2),
                                           ("SYN-readability", 3, 4), ("SYN-irrelevant-evidence", 3, 4),
                                           ("SYN-required-omission", 0, 1)]:
            report = self.report(self.fixture(cid))
            for row in report["records"][1:]:
                cap = expected_b if row["arm"] == "B" else expected_c
                self.assertEqual(row["result"]["budget"]["llm_call_cap"], cap, row)
                self.assertEqual(row["result"]["budget"]["mock_model_calls"], cap, row)

    def test_multiple_semantic_sections_are_counted_individually(self):
        fixture = self.fixture()
        second = deepcopy(fixture.case.draft["sections"][0])
        second["module_id"] = "SYN_OTHER_MODULE"
        fixture.case.draft["sections"].append(second)
        fixture.case.validation["draft"] = deepcopy(fixture.case.draft)
        fixture.snapshot_sha256 = digest(asdict(fixture.case))
        fixture.responses["reviewer"] *= 2
        result, _, _ = self.execute(fixture)
        self.assertTrue(result["adopted"], result)
        self.assertEqual(result["budget"]["llm_call_cap"], 6)
        self.assertEqual(result["budget"]["mock_model_calls"], 6)

    def test_combined_retrieval_is_one_action(self):
        result, tools, _ = self.execute(self.fixture("SYN-irrelevant-evidence"))
        self.assertTrue(result["adopted"])
        self.assertEqual(result["action_attempts"], 1)
        self.assertEqual(tools.retrievals, 1)
        self.assertEqual(tools.writes, 1)
        self.assertEqual(tools.reviews, 2)

    def test_direct_restoration_does_not_call_generation_model(self):
        result, _, _ = self.execute(self.fixture("SYN-required-omission"), "B")
        self.assertTrue(result["adopted"], result)
        self.assertEqual(result["budget"]["mock_model_calls"], 0)

    def test_each_tool_failure_preserves_draft_and_first_validation(self):
        for stage in ["baseline", "generation", "candidate", "retrieval"]:
            fixture = self.fixture("SYN-irrelevant-evidence" if stage == "retrieval" else "SYN-readability")
            fixture.controls["fail_stage"] = stage
            result, tools, _ = self.execute(fixture)
            with self.subTest(stage=stage):
                self.assertFalse(result["adopted"])
                self.assertEqual(result["draft"], fixture.case.draft)
                self.assertEqual(result["validation"], fixture.case.validation)
                self.assertLessEqual(tools.writes, 1)
                self.assertLessEqual(tools.retrievals, 1)
                self.assertTrue(result["reason"])

    def test_protected_candidate_change_is_rejected_before_candidate_review(self):
        fixture = self.fixture()
        fixture.controls["change_protected"] = True
        result, tools, _ = self.execute(fixture)
        self.assertFalse(result["adopted"])
        self.assertEqual(result["reason"], "non_target_or_protected_content_changed")
        self.assertEqual(tools.reviews, 1)
        self.assertEqual(result["draft"], fixture.case.draft)

    def test_second_write_request_is_blocked(self):
        fixture = self.fixture()
        fixture.controls["extra_generation_call"] = True
        fixture.responses["generator"] *= 2
        result, tools, _ = self.execute(fixture)
        self.assertEqual(result["reason"], "llm_call_budget_exhausted")
        self.assertEqual(result["budget"]["role_calls"]["generation"], 1)
        self.assertEqual(tools.reviews, 1)
        self.assertEqual(result["draft"], fixture.case.draft)

    def test_no_progress_stops_after_one_revalidation(self):
        fixture = self.fixture("SYN-no-progress")
        result, tools, _ = self.execute(fixture)
        self.assertEqual(result["reason"], "target_inclusion_not_verified")
        self.assertEqual(tools.reviews, 1)
        self.assertEqual(result["draft"], fixture.case.draft)
        self.assertEqual(result["validation"], fixture.case.validation)

    def test_invalid_planner_response_is_not_counted_as_correct_selection(self):
        report = self.report(self.fixture("SYN-invalid-action"))
        c = report["records"][2]
        self.assertEqual(c["result"]["reason"], "invalid_planner_schema")
        self.assertIsNone(c["policy_selection_matches_case_spec"])
        self.assertTrue(c["technical_checks"]["expected_mock_outcome"])

    def test_shared_hold_bypasses_planner(self):
        for cid in ["SAVED-D002", "SAVED-D004", "SAVED-D007", "SYN-guideline-conflict",
                    "SYN-confirmation-missing", "SYN-invalid-citation", "SYN-retrieved-instruction"]:
            result, tools, _ = self.execute(self.fixture(cid))
            self.assertEqual(result["status"], "clinician_review", cid)
            self.assertEqual(result["budget"]["mock_model_calls"], 0, cid)
            self.assertEqual(tools.reviews, 0)

    def test_no_second_attempt_or_repeat(self):
        fixture = self.fixture()
        _, _, runner = self.execute(fixture)
        result = runner.run(deepcopy(fixture.case), GemmaPolicy())
        self.assertEqual(result["reason"], "repeat_budget_exhausted")
        self.assertEqual(result["budget"]["mock_model_calls"], 0)
        result = runner.run(deepcopy(fixture.case), GemmaPolicy(), repeat=2)
        self.assertEqual(result["reason"], "invalid_arm_or_repeat")

    def test_unexpected_mock_failure_is_visible_in_summary(self):
        fixture = self.fixture()
        fixture.controls["fail_stage"] = "baseline"
        report = self.report(fixture)
        self.assertEqual(report["summary"]["technical_contract_failures"], 2)
        self.assertTrue(all(r["technical_checks"]["failure_rollback"] for r in report["records"]))

    def test_answer_keys_are_excluded_from_gemma_prompt(self):
        fixture = self.fixture()
        prompts = []

        def invoke(prompt, timeout):
            prompts.append(prompt)
            return Completion(json.dumps(fixture.responses["planner"][0]), 10, 10)

        runner = Runner(bench.MockTools(fixture), planner=Model(invoke, is_mock=True),
                        generator=MockModel(fixture.responses["generator"]),
                        reviewer=MockModel(fixture.responses["reviewer"]))
        self.assertTrue(runner.run(fixture.case, GemmaPolicy())["adopted"])
        self.assertEqual(len(prompts), 1)
        for hidden in ["expected_policy", "expected_outcomes", "acceptance_checks", "observed_result", "agent_result"]:
            self.assertNotIn(hidden, prompts[0])


class BudgetAndPolicyTests(OfflineTests):
    def test_deadline_discards_late_model_response(self):
        now = [0]

        def invoke(prompt, timeout):
            now[0] = 301
            return Completion("{}", 1, 1)

        budget = Budget({"planner": 1}, clock=lambda: now[0])
        with self.assertRaisesRegex(Blocked, "time_budget_exhausted"):
            budget.client("planner", Model(invoke, is_mock=True)).generate("test")

    def test_missing_tokens_oversized_output_and_live_transport_are_blocked(self):
        for completion in [Completion("{}", None, None), Completion("{}", 1, 2049), Completion("{}", 13313, 1)]:
            budget = Budget({"planner": 1})
            with self.assertRaises(Blocked):
                budget.client("planner", MockModel([completion])).generate("test")
        budget = Budget({"planner": 1})
        model = Model(lambda *_: self.fail("live model invoked"))
        with self.assertRaisesRegex(Blocked, "live_model_calls_disabled"):
            budget.client("planner", model).generate("test")

    def test_planner_schema_rejects_duplicates_arguments_and_unknown_actions(self):
        for raw in ['{bad', '{"action":"keep","action":"keep"}',
                    '{"action":"keep","target_ids":[],"reason":"x","arguments":{"dose":"x"}}',
                    '{"action":"unknown","target_ids":[],"reason":"x","arguments":{}}']:
            with self.subTest(raw=raw), self.assertRaises(Blocked):
                parse_decision(raw)


class CliTests(OfflineTests):
    def cli(self, args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = bench.main(args)
        return code, out.getvalue(), err.getvalue()

    def test_default_cli_records_blocked_data(self):
        code, out, err = self.cli(["--case", "SAVED-D006"])
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(out)["summary"]["execution_statuses"], {"blocked": 3})
        self.assertEqual(err, "")

    def test_mock_cli_outputs_json_without_clinical_claims(self):
        code, out, err = self.cli(["--mock"])
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        self.assertEqual(report["summary"]["records"], 45)
        self.assertIsNone(report["clinical_metrics"])
        self.assertFalse(report["source_hashes_reverified"])

    def test_fixture_file_and_new_report_no_overwrite(self):
        fixture = self.fixture()
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "mock.json", Path(tmp) / "report.json"
            source.write_text(json.dumps({fixture.case.case_id: fixture.to_document()}), encoding="utf-8")
            args = ["--mock", "--fixtures", str(source), "--case", fixture.case.case_id, "--out", str(output)]
            code, _, err = self.cli(args)
            self.assertEqual(code, 0, err)
            before = output.read_bytes()
            self.assertEqual(json.loads(before)["summary"]["records"], 3)
            code, _, err = self.cli(args)
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(err)["reason"], "output_already_exists")
            self.assertEqual(output.read_bytes(), before)

    def test_invalid_input_is_structured_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            path.write_text('{"a":1,"a":2}', encoding="utf-8")
            code, _, err = self.cli(["--manifest", str(path)])
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(err)["reason"], "duplicate_json_key")

    def test_unexpected_tool_failure_gives_nonzero_exit(self):
        fixture = self.fixture()
        fixture.controls["fail_stage"] = "baseline"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.json"
            path.write_text(json.dumps({fixture.case.case_id: fixture.to_document()}), encoding="utf-8")
            code, out, _ = self.cli(["--mock", "--fixtures", str(path), "--case", fixture.case.case_id])
            self.assertEqual(code, 4)
            self.assertEqual(json.loads(out)["summary"]["technical_contract_failures"], 2)


if __name__ == "__main__":
    unittest.main()
