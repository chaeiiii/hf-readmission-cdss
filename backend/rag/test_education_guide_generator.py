"""Exercise the guide generator with a mock Ollama client and synthetic evidence."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from education_context_builder import EducationContextBuilder
from education_guide_generator import EducationGuideGenerator
from llm_client import ContextBudget, OllamaClient, OllamaGenerationError


APPROVED = {"runtime_use_enabled": True, "source_licensing_status": "approved_for_AI_ingestion",
            "medical_review_status": "approved", "review_status": "approved"}
CLINICAL = {"confirmed_discharge_medications": [{"name": "SYNTHETIC_DRUG", "dose": "1.25 mg"}],
            "confirmed_followup_appointments": [{"date": "2030-05-07"}],
            "confirmed_followup_tests": [{"code": "synthetic_test", "date": "2030-05-11"}]}
TXT = {"KN_001": "합성 교육 문장입니다.", "KN_002": "합성 기록 안내입니다."}


def module(mid, slots=()):
    return dict(APPROVED, id=mid, confirmed_data_slots=list(slots),
                applicability={"all_of": ["confirmed_heart_failure"]},
                generation_constraints={"module_specific": ["SYNTHETIC_MODULE_RESTRICTION"]},
                retrieval={"runtime_enabled": True, "rag_allowed_after_approval": True})


def knowledge(kid, mid):
    return dict(APPROVED, id=kid, related_module_ids=[mid], intended_use_after_approval="direct_lookup",
                candidate_patient_education_text=TXT[kid], applicability={"all_of": ["confirmed_heart_failure"]},
                limitations=["SYNTHETIC_LIMIT"], deduplication={"canonical_render_key": kid},
                evidence_refs=[{"source_id": "SYN", "locator": {"page": 2}}])


def selected(mid, kids=(), slots=()):
    return {"module_id": mid, "reason": "baseline_applicable", "available_slots": list(slots),
            "direct_candidate_ids": list(kids), "rag_candidate_ids": []}


class EducationGuideGeneratorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "catalog.json"
        self.catalog = dict(APPROVED, version="v4", global_generation_constraints=["SYNTHETIC_GLOBAL"],
            retrieval_policy={"runtime_enabled": True},
            modules=[module("EDU_01a"), module("EDU_03a"),
                     module("EDU_02b", ["confirmed_discharge_medications"]),
                     module("EDU_08a", ["confirmed_followup_appointments", "confirmed_followup_tests"])],
            knowledge_items=[knowledge("KN_001", "EDU_01a"), knowledge("KN_002", "EDU_03a")],
            source_registry=[dict(APPROVED, id="SYN", document="Synthetic source", official_url="https://example.test")])
        self.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True, "direct_lookup_enabled": True,
                "selected": [selected("EDU_01a", ["KN_001"]), selected("EDU_03a", ["KN_002"]),
                             selected("EDU_02b", slots=["confirmed_discharge_medications"]),
                             selected("EDU_08a", slots=["confirmed_followup_appointments", "confirmed_followup_tests"])],
                "emphasis_order": ["EDU_03a", "EDU_01a"]}
        self.context = EducationContextBuilder(self.path).build(
            plan, {"confirmed_heart_failure": True}, CLINICAL,
            required_evidence={"EDU_01a": ["KN_001"], "EDU_03a": ["KN_002"]})
        self.output = {"sections": [
            {"module_id": "EDU_01a", "text": TXT["KN_001"], "evidence_ids": ["KN_001"]},
            {"module_id": "EDU_03a", "text": TXT["KN_002"], "evidence_ids": ["KN_002"]}]}
        self.llm = Mock(spec=["generate"])
        self.llm.generate.return_value = json.dumps(self.output)

    def write_catalog(self):
        self.path.write_text(json.dumps(self.catalog, ensure_ascii=False), encoding="utf-8")

    def generate(self):
        return EducationGuideGenerator(self.path, llm=self.llm, hybrid=False).generate(self.context)


    def configure_objectives(self, supplement_mode="rag_detail"):
        owner, consumer = self.catalog["modules"][:2]
        self.catalog["knowledge_items"][0]["intended_use_after_approval"] = "rag_detail"
        self.catalog["knowledge_items"][0]["related_module_ids"] = ["EDU_01a", "EDU_03a"]
        self.catalog["knowledge_items"][0]["direct_lookup_support_scope"] = {"SYN": "Synthetic claim scope"}
        self.catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence",
            "data_keys": [*CLINICAL, "confirmed_diet_instructions"],
        }}
        owner["v4_knowledge_linkage"] = {"evidence_objectives": [
            {"objective_id": "role", "kind": "fixed_required",
             "candidates": [{"knowledge_id": "KN_001", "lookup_mode": "direct_lookup"}]},
        ]}
        consumer["v4_knowledge_linkage"] = {"evidence_objectives": [
            {"objective_id": "shared", "kind": "fixed_required",
             "candidates": [{"knowledge_id": "KN_001", "lookup_mode": "direct_lookup",
                             "render_mode": "shared_ref", "shared_from": "EDU_01a"}]},
            {"objective_id": "supplement", "kind": "optional",
             "candidates": [{"knowledge_id": "KN_002", "lookup_mode": supplement_mode}]},
        ]}
        self.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True, "direct_lookup_enabled": True,
                "selected": [selected("EDU_01a"), selected("EDU_03a")]}
        self.context = EducationContextBuilder(self.path).build(
            plan, {"confirmed_heart_failure": True}, dict(CLINICAL, confirmed_diet_instructions="Test diet")
        )
        self.llm.generate.return_value = json.dumps({"sections": self.output["sections"][:1]})
        return EducationGuideGenerator(self.path, llm=self.llm, hybrid=False)

    def test_objective_direct_override_shared_once_and_optional_failure_does_not_block(self):
        gen = self.configure_objectives()
        draft = gen.generate(self.context)
        self.assertEqual(draft["status"], "draft_requires_clinician_review")
        self.assertEqual([row["module_id"] for row in draft["sections"]], ["EDU_01a"])
        ledger = {row["objective_id"]: row for row in draft["objective_validation"]}
        self.assertEqual(ledger["shared"]["rendered_in"], "EDU_01a")
        self.assertEqual(ledger["shared"]["evidence_status"], "satisfied")
        self.assertEqual(ledger["supplement"]["evidence_status"], "withheld")
        prompt = self.llm.generate.call_args.args[0]
        payload = json.loads(prompt.splitlines()[-1])
        section, = payload["sections"]
        self.assertEqual(section["required_evidence_ids"], ["KN_001"])
        self.assertEqual(payload["global_generation_constraints"], ["SYNTHETIC_GLOBAL"])
        self.assertEqual(prompt.count("Synthetic claim scope"), 1)
        self.assertNotIn("https://example.test", prompt)
        self.assertNotIn("SYNTHETIC_DRUG", prompt)

    def test_objective_reference_requires_real_verified_owner_and_current_scope(self):
        self.configure_objectives()
        self.context["sections"][0]["evidence_keys"] = []
        result = self.generate()
        self.llm.generate.assert_not_called()
        ledger = {row["objective_id"]: row for row in result["objective_validation"]}
        self.assertEqual(ledger["role"]["reason"], "objective_evidence_mismatch")
        self.assertEqual(ledger["shared"]["reason"], "shared_evidence_not_verified")
        self.configure_objectives()
        self.context["evidence"]["KN_001"]["generation_constraints"]["source_support_scope"]["SYN"] = "Forged"
        result = self.generate()
        self.llm.generate.assert_not_called()
        self.assertEqual(result["objective_validation"][0]["reason"], "evidence_support_scope_mismatch")

    def test_objective_rechecks_source_permission_and_confirmed_test_codes(self):
        self.configure_objectives()
        self.catalog["source_registry"][0]["medical_review_status"] = "not_reviewed"
        self.write_catalog()
        result = self.generate()
        self.llm.generate.assert_not_called()
        self.assertEqual(result["objective_validation"][0]["reason"], "source_not_approved")
        self.catalog["source_registry"][0]["medical_review_status"] = "approved"
        self.catalog["modules"][0]["v4_knowledge_linkage"]["evidence_objectives"][0]["candidates"][0][
            "confirmed_test_codes_any_of"] = ["digoxin_level"]
        self.write_catalog()
        result = self.generate()
        self.llm.generate.assert_not_called()
        self.assertEqual(result["objective_validation"][0]["evidence_status"], "not_applicable")


    def configure_test_objectives(self, mid, kid, codes, mode):
        target = module(mid, ["confirmed_followup_tests"])
        target["v4_knowledge_linkage"] = {"evidence_objectives": [{
            "objective_id": f"{mid}.{kid}", "kind": "optional",
            "candidates": [{"knowledge_id": kid, "lookup_mode": mode,
                            "confirmed_test_codes_any_of": ["egfr", "uacr"] if kid == "KN_025" else []}],
        }]}
        item = dict(knowledge("KN_001", mid), id=kid,
                    deduplication={"canonical_render_key": kid},
                    candidate_patient_education_text="Synthetic test purpose",
                    candidate_knowledge_summary_ko="Synthetic test purpose")
        self.catalog["modules"] = [target]
        self.catalog["knowledge_items"] = [item]
        self.catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence", "data_keys": ["confirmed_followup_tests"],
        }}
        self.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True,
                "direct_lookup_enabled": True, "rag_search_enabled": False,
                "selected": [selected(mid, slots=["confirmed_followup_tests"])]}
        self.context = EducationContextBuilder(self.path).build(
            plan, {"confirmed_heart_failure": True, "confirmed_ckd": True},
            {"confirmed_followup_tests": [{"code": code} for code in codes]})
        return EducationGuideGenerator(self.path, llm=self.llm, hybrid=False)

    def test_confirmed_cmp_and_unsupported_test_report_unmet_until_evidence_is_acquired(self):
        generator = self.configure_test_objectives("EDU_08c", "KN_065", ["cmp", "ecg"], "rag_detail")
        result = generator.generate(self.context)
        self.llm.generate.assert_not_called()
        ledger = {row["objective_id"]: row for row in result["objective_validation"]}
        for code in ("cmp", "ecg"):
            entry = ledger[f"EDU_08c.test_purpose.{code}"]
            self.assertEqual(entry["evidence_status"], "unmet")
            self.assertEqual(entry["reason"], "confirmed_test_purpose_evidence_missing")
            self.assertEqual(entry["confirmed_test_codes"], [code])

        # Exercise the authorized retrieval path with a synthetic acquired passage.
        builder = EducationContextBuilder(self.path)
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True,
                "direct_lookup_enabled": True, "rag_search_enabled": True,
                "selected": [dict(selected("EDU_08c", slots=["confirmed_followup_tests"]),
                                  rag_allowed_by_module_policy=True)]}

        def acquire(_plan, _selected, _mid, _facts, _needs, _query, found, _rejected, rows):
            hit = builder._evidence(rows["KN_065"], "Index passage", "rag")
            hit["chunk_id"] = "SYN_CMP"
            found.append(hit)
            return "matched"

        with patch.object(builder, "_search_rag", side_effect=acquire) as search:
            self.context = builder.build(
                plan, {"confirmed_heart_failure": True, "confirmed_ckd": True},
                {"confirmed_followup_tests": [{"code": "cmp"}, {"code": "ecg"}]},
                queries={"EDU_08c": [{"objective_id": "EDU_08c.KN_065", "query": "CMP purpose"}]})
        search.assert_called_once()
        self.llm.generate.return_value = json.dumps({"sections": [
            {"module_id": "EDU_08c", "text": "종합대사검사(CMP)의 목적을 확인하세요.", "evidence_ids": ["KN_065"]}
        ]})
        result = self.generate()
        ledger = {row["objective_id"]: row for row in result["objective_validation"]}
        self.assertEqual(ledger["EDU_08c.test_purpose.cmp"]["evidence_status"], "satisfied")
        self.assertEqual(ledger["EDU_08c.test_purpose.cmp"]["content_status"], "not_verified")
        self.assertEqual(ledger["EDU_08c.test_purpose.ecg"]["evidence_status"], "unmet")

    def test_context_budget_discards_only_supplements_before_explicit_required_hold(self):
        generator = self.configure_objectives(supplement_mode="direct_lookup")
        prepared, _ = generator._prepare(self.context)
        constraints = {"catalog": self.catalog["global_generation_constraints"],
                       "context": self.context["global_generation_constraints"]}
        first, supplement = prepared
        self.assertTrue(supplement["allow_omission"])
        required_tokens = ContextBudget.estimate_tokens(len(generator._prompt([first], constraints).encode("utf-8")))
        self.assertGreater(ContextBudget.estimate_tokens(len(generator._prompt(prepared, constraints).encode("utf-8"))),
                           required_tokens)
        self.llm.context_budget = ContextBudget(num_ctx=required_tokens + 20, num_predict=10, safety_margin_tokens=10)
        result = generator.generate(self.context)
        self.assertEqual(result["status"], "draft_requires_clinician_review")
        self.assertEqual([row["evidence_ids"] for row in result["sections"]], [["KN_001"]])
        self.assertNotIn("KN_002", self.llm.generate.call_args.args[0])
        self.assertEqual(result["objective_validation"][-1]["content_status"], "omitted_context_budget")

        self.llm.reset_mock()
        self.llm.context_budget = ContextBudget(num_ctx=required_tokens + 19, num_predict=10, safety_margin_tokens=10)
        result = generator.generate(self.context)
        self.llm.generate.assert_not_called()
        self.assertEqual(result["reason"], "prompt_context_budget_exceeded")
        self.assertEqual(result["confirmed_clinical_plan"]["followup_tests"], CLINICAL["confirmed_followup_tests"])

    def test_objective_generation_failure_and_context_budget_keep_protected_plan(self):
        self.configure_objectives()
        self.llm.generate.side_effect = RuntimeError("synthetic")
        result = self.generate()
        self.assertEqual(result["reason"], "llm_call_failed")
        self.assertEqual(result["confirmed_clinical_plan"]["followup_tests"], CLINICAL["confirmed_followup_tests"])
        self.assertEqual(result["objective_validation"][0]["content_status"], "not_generated")
        self.llm.reset_mock()
        self.llm.context_budget = ContextBudget(num_ctx=50, num_predict=10, safety_margin_tokens=10)
        result = self.generate()
        self.llm.generate.assert_not_called()
        self.assertEqual(result["reason"], "prompt_context_budget_exceeded")
        self.assertEqual(result["confirmed_clinical_plan"]["other_confirmed_instructions"],
                         {"confirmed_diet_instructions": "Test diet"})

    def test_objective_optional_only_section_can_be_omitted_by_model(self):
        self.configure_objectives(supplement_mode="direct_lookup")
        result = self.generate()
        self.assertEqual(result["status"], "draft_requires_clinician_review")
        self.assertEqual(len(result["sections"]), 1)
        self.assertEqual(result["objective_validation"][-1]["evidence_status"], "satisfied")

    def test_generation_records_required_omission_for_agent(self):
        self.configure_objectives()
        self.llm.generate.return_value = '{"sections":[]}'
        result = self.generate()
        self.assertEqual(result["reason"], "missing_model_section")
        self.assertEqual([row["content_status"] for row in result["objective_validation"]],
                         ["missing", "missing", "not_generated"])


    def hybrid_medication_context(self, names=("carvedilol",), *, distinct_scopes=False, formulations=None,
                                  supplement_requires_formulation=False, direct_role=None):
        mid = "EDU_02c"
        target = module(mid)
        rows = [
            ("KN_001", "direct_lookup", "beta_blocker_purpose",
             "confirmed_discharge_medication_matches_beta_blocker", "심장이 너무 빠르게 뛰지 않도록 돕습니다."),
            ("OVERVIEW", "rag_detail", "medication_overview", None, "심부전 약은 역할이 서로 다릅니다."),
            ("SUPPLEMENT", "rag_detail", "slow_pulse",
             "confirmed_discharge_medication_matches_beta_blocker_or_digoxin",
             "베타차단제·디곡신 복용 중 어지러움이 나타날 수 있습니다."),
        ]
        if direct_role is not None:
            rows[0] = direct_role
        if distinct_scopes:
            rows[1] = ("OVERVIEW", "rag_detail", "diuretic_dehydration",
                       "confirmed_discharge_furosemide", "This medicine can cause dehydration.")
        self.catalog["modules"] = [target]
        self.catalog["knowledge_items"] = []
        target["v4_knowledge_linkage"] = {"evidence_objectives": []}
        for kid, mode, topic, condition, text in rows:
            item = dict(knowledge("KN_001", mid), id=kid, intended_use_after_approval=mode,
                        medication_education_topic=topic,
                        candidate_patient_education_text=text if mode == "direct_lookup" else None,
                        candidate_knowledge_summary_ko=text, deduplication={"canonical_render_key": kid})
            if condition:
                item["applicability"]["all_of"].append(condition)
            item["limitations"] = ["SHARED_RESTRICTION", f"SPECIFIC_{kid}"]
            self.catalog["knowledge_items"].append(item)
            target["v4_knowledge_linkage"]["evidence_objectives"].append({
                "objective_id": f"{mid}.{kid}", "kind": "fixed_required" if mode == "direct_lookup" else "optional",
                "candidates": [{"knowledge_id": kid, "lookup_mode": mode}],
            })
        if supplement_requires_formulation:
            target["v4_knowledge_linkage"]["evidence_objectives"][-1]["candidates"][0][
                "required_formulations"] = ["tablet"]
        self.catalog["education_objective_policy"] = {"confirmed_instructions": {
            "assembly": "independent_of_evidence", "data_keys": ["confirmed_discharge_medications"],
        }}
        self.write_catalog()
        plan = {"status": "synthetic_approved", "runtime_use_enabled": True, "direct_lookup_enabled": True,
                "rag_search_enabled": True, "selected": [dict(selected(mid), rag_allowed_by_module_policy=True)]}
        meds = [{"name": name, "drug_class": "beta_blocker" if name == "carvedilol" else "diuretic"}
                for name in names]
        for row in meds:
            if formulations is None:
                row["formulation"] = "tablet"
            elif row["name"] in formulations:
                row["formulation"] = formulations[row["name"]]
        builder = EducationContextBuilder(self.path)

        def acquire(_plan, _selected, _mid, _facts, _needs, _query, found, _rejected, approved_rows):
            row, = approved_rows.values()
            item = builder._evidence(row, row["candidate_knowledge_summary_ko"], "rag")
            item["chunk_id"] = "SYN_" + item["knowledge_id"]
            found.append(item)
            return "matched"

        queries = {mid: [{"objective_id": f"{mid}.{kid}", "query": "Synthetic detail"}
                         for kid in ("OVERVIEW", "SUPPLEMENT")]}
        with patch.object(builder, "_search_rag", side_effect=acquire):
            self.context = builder.build(plan, {"confirmed_heart_failure": True},
                                         {"confirmed_discharge_medications": meds}, queries=queries)
        return EducationGuideGenerator(self.path, llm=self.llm)

    def test_hybrid_formulation_specific_evidence_uses_the_same_prescription(self):
        for form in (None, "capsule", "TABLET"):
            with self.subTest(form=form):
                formulations = {"furosemide": "tablet"}
                if form is not None:
                    formulations["carvedilol"] = form
                generator = self.hybrid_medication_context(
                    ("carvedilol", "furosemide"), distinct_scopes=True, formulations=formulations,
                    supplement_requires_formulation=True)

                def respond(prompt):
                    rows = json.loads(prompt.splitlines()[-1])["sections"]
                    return json.dumps({"sections": [
                        {"module_id": row["module_id"], "text": row["evidence"][0]["text"],
                         "evidence_ids": row["required_evidence_ids"]} for row in rows
                    ]})
                self.llm.generate.side_effect = respond
                draft = generator.generate(self.context)
                components = {row["knowledge_id"]: row for row in draft["sections"][0]["components"]}
                self.assertEqual(components["KN_001"]["confirmed_medications"], ["carvedilol"])
                self.assertEqual(components["OVERVIEW"]["confirmed_medications"], ["furosemide"])
                if form == "TABLET":
                    self.assertEqual(components["SUPPLEMENT"]["confirmed_medications"], ["carvedilol"])
                else:
                    self.assertNotIn("SUPPLEMENT", components)
                medication = draft["confirmed_clinical_plan"]["discharge_medications"][0]
                if form is None:
                    self.assertNotIn("formulation", medication)
                else:
                    self.assertEqual(medication["formulation"], form)
                self.assertFalse(draft["patient_release_enabled"])

    def test_hybrid_prompts_only_bound_supplement_and_keeps_code_owned_medication_role(self):
        generator = self.hybrid_medication_context()
        def respond(prompt):
            payload = json.loads(prompt.splitlines()[-1])
            row, = payload["sections"]
            item, = row["evidence"]
            self.assertIs(item["medication_scoped"], True)
            self.assertEqual(item["applicable_medication_count"], 1)
            self.assertNotIn("confirmed_medications", item)
            self.assertNotIn("carvedilol", prompt.casefold())
            self.assertIn("'\uc774 \uc57d' when applicable_medication_count is 1", prompt)
            self.assertNotIn("디곡신", prompt)
            self.assertNotIn("심장이 너무 빠르게", prompt)
            return json.dumps({"sections": [{"module_id": row["module_id"], "text": item["text"],
                                              "evidence_ids": ["SUPPLEMENT"]}]})
        self.llm.generate.side_effect = respond
        draft = generator.generate(self.context)
        section, = draft["sections"]
        self.assertEqual(section["evidence_ids"], ["KN_001", "SUPPLEMENT"])
        self.assertEqual([part["method"] for part in section["components"]], ["direct", "rag"])
        self.assertTrue(all(part["confirmed_medications"] == ["carvedilol"] for part in section["components"]))
        self.assertTrue(section["components"][1]["text"].startswith("carvedilol "))
        exclusion, = draft["composition"]["omitted_evidence"]
        self.assertEqual((exclusion["knowledge_id"], exclusion["covered_by_evidence_ids"]),
                         ("OVERVIEW", ["KN_001"]))

    def test_hybrid_keeps_overview_when_roles_are_not_fully_covered_and_compacts_only_common_rules(self):
        generator = self.hybrid_medication_context(("carvedilol", "furosemide"))
        self.llm.generate.return_value = '{"sections":[]}'
        draft = generator.generate(self.context)
        payload = json.loads(self.llm.generate.call_args.args[0].splitlines()[-1])
        parts = {row["evidence"][0]["knowledge_id"]: row["evidence"][0] for row in payload["sections"]}
        self.assertEqual(set(parts), {"OVERVIEW", "SUPPLEMENT"})
        self.assertEqual(parts["SUPPLEMENT"]["applicable_medication_count"], 1)
        self.assertEqual(parts["OVERVIEW"]["applicable_medication_count"], 2)
        prompt = self.llm.generate.call_args.args[0]
        self.assertIn("'\uc774 \uc57d\ub4e4' when it is greater than 1", prompt)
        self.assertNotIn("carvedilol", prompt.casefold())
        self.assertNotIn("furosemide", prompt.casefold())
        self.assertIn("SHARED_RESTRICTION", payload["global_generation_constraints"])
        self.assertEqual(parts["SUPPLEMENT"]["generation_constraints"], ["SPECIFIC_SUPPLEMENT"])
        self.assertEqual(parts["OVERVIEW"]["generation_constraints"], ["SPECIFIC_OVERVIEW"])
        self.assertEqual(draft["composition"]["omitted_evidence"], [])

    def test_hybrid_masks_names_in_nested_constraints_and_scoped_text(self):
        generator = self.hybrid_medication_context(("carvedilol", "furosemide"))
        prepared, clinical, _ = generator._prepare_generation(self.context, [])
        section, = prepared
        blueprints, _ = generator._hybrid_sections(prepared, clinical, self.context, [])
        entry = deepcopy(next(row for row in blueprints[section["module_id"]]
                              if row["record"]["knowledge_id"] == "SUPPLEMENT"))
        entry["source"] = "Carvedilol may cause dizziness. Keep this conditional."
        entry["prescribed_names"] += ("sacubitril/valsartan",)
        row = generator._supplement(section, entry)
        item, = row["evidence"]
        item["generation_constraints"]["source_support_scopes"] = [
            {"support_scope": "Do not generalize carvedilol or furosemide effects to MRA."}
        ]
        item["generation_constraints"]["context"]["indexed"] = {"by_module": {
            "EDU_02c": ["Do not apply valsartan dosing rules."]
        }}
        constraints = {"catalog": ["Do not adjust SACUBITRIL / valsartan dosage."]}
        prompt = generator._prompt([row], constraints, hybrid=True)
        payload = json.loads(prompt.splitlines()[-1])
        for name in ("carvedilol", "furosemide", "sacubitril", "valsartan"):
            self.assertNotIn(name, prompt.casefold())
        self.assertIn("may cause dizziness. Keep this conditional.", prompt)
        self.assertIn("effects to MRA", prompt)
        self.assertIn("dosing rules", prompt)
        self.assertIn("Do not adjust", payload["global_generation_constraints"][0])
        self.assertIn("Carvedilol", entry["source"])
        self.assertIn("valsartan", item["generation_constraints"]["context"]["indexed"]["by_module"]["EDU_02c"][0])

    def test_hybrid_rejects_confirmed_medication_name_in_model_text(self):
        generator = self.hybrid_medication_context()
        self.llm.generate.return_value = json.dumps({"sections": [{
            "module_id": "EDU_02c.SUPPLEMENT", "text": "Carvedilol may cause dizziness.",
            "evidence_ids": ["SUPPLEMENT"],
        }]})
        draft = generator.generate(self.context)
        failure, = draft["composition"]["failed_evidence"]
        self.assertEqual(failure["reason"], "unbound_medication_mention")
        self.assertEqual(draft["sections"][0]["evidence_ids"], ["KN_001"])

    def test_hybrid_rejects_unprescribed_generated_name_and_keeps_direct_on_model_failure(self):
        generator = self.hybrid_medication_context()
        self.llm.generate.return_value = json.dumps({"sections": [{
            "module_id": "EDU_02c.SUPPLEMENT", "text": "디곡신 복용 중 어지러움이 나타날 수 있습니다.",
            "evidence_ids": ["SUPPLEMENT"],
        }]})
        for fail, reason in ((None, "unbound_medication_mention"), (RuntimeError("test"), "llm_call_failed")):
            self.llm.generate.side_effect = fail
            draft = generator.generate(self.context)
            self.assertEqual(draft["sections"][0]["evidence_ids"], ["KN_001"])
            self.assertEqual(draft["composition"]["failed_evidence"][0]["reason"], reason)
            self.assertEqual(draft["confirmed_clinical_plan"]["discharge_medications"][0]["name"], "carvedilol")

    def test_hybrid_validation_diagnostics_stay_outside_draft(self):
        generator = self.hybrid_medication_context()
        sentence = "Take digoxin."
        self.llm.generate.return_value = json.dumps({"sections": [{
            "module_id": "EDU_02c.SUPPLEMENT", "text": sentence, "evidence_ids": ["SUPPLEMENT"],
        }]})
        diagnostics = []
        draft = generator.generate(self.context, diagnostics=diagnostics)
        row = json.loads(self.llm.generate.call_args.args[0].splitlines()[-1])["sections"][0]
        self.assertEqual(diagnostics, [{
            "module_id": "EDU_02c", "knowledge_id": "SUPPLEMENT",
            "reason": "unbound_medication_mention", "generated_text": sentence,
            "scoped_evidence_text": row["evidence"][0]["text"],
        }])
        self.assertEqual(draft["composition"]["failed_evidence"][0]["reason"], diagnostics[0]["reason"])
        self.assertNotIn(sentence, json.dumps(draft))
        self.assertNotIn("scoped_evidence_text", json.dumps(draft))
        default = generator.generate(self.context)
        self.assertEqual(default["sections"], draft["sections"])
        self.assertEqual(default["composition"]["failed_evidence"], draft["composition"]["failed_evidence"])
        self.assertFalse(draft["patient_release_enabled"])

    def test_hybrid_falls_back_to_module_batches_without_dividing_evidence(self):
        generator = self.hybrid_medication_context(("carvedilol", "furosemide"))
        prepared, clinical = generator._prepare(self.context)
        first, = prepared
        second = dict(first, module_id="EDU_10a")
        report = []
        blueprints, _ = generator._hybrid_sections([first], clinical, self.context, report)
        entries = blueprints["EDU_02c"]
        blueprints["EDU_10a"] = entries
        constraints = {"catalog": [], "context": []}
        batches = [[generator._supplement(section, entry) for entry in entries if entry["record"]["method"] == "rag"]
                   for section in (first, second)]
        limit = max(ContextBudget.estimate_tokens(len(generator._prompt(parts, constraints, hybrid=True).encode("utf-8")))
                    for parts in batches)
        self.llm.context_budget = ContextBudget(num_ctx=limit + 20, num_predict=10, safety_margin_tokens=10)
        result = generator._hybrid_batches([first, second], blueprints, constraints)
        self.assertEqual(result, batches)


    def test_hybrid_uses_token_estimate_and_records_actual_ollama_batch_metrics(self):
        generator = self.hybrid_medication_context()
        generator._llm = OllamaClient()
        original_prompt = generator._prompt

        def measured_size(prepared, constraints, *, hybrid=False):
            prompt = original_prompt(prepared, constraints, hybrid=hybrid)
            return prompt + " " * (12790 - len(prompt.encode("utf-8")))

        response = Mock(ok=True)
        response.json.return_value = {
            "done_reason": "stop", "prompt_eval_count": 3159, "eval_count": 80,
            "total_duration": 120_000_000, "prompt_eval_duration": 30_000_000, "eval_duration": 70_000_000,
            "message": {"content": json.dumps({"sections": [{
                "module_id": "EDU_02c.SUPPLEMENT", "evidence_ids": ["SUPPLEMENT"],
                "text": "이 약 복용 중 어지러움이 나타날 수 있습니다.",
            }]})},
        }
        with patch.object(generator, "_prompt", side_effect=measured_size), patch(
                "llm_client.requests.post", return_value=response) as post:
            result = generator.generate(self.context)
        options = post.call_args.kwargs["json"]["options"]
        self.assertEqual((options["num_ctx"], options["num_predict"]), (16384, 2048))
        batch, = result["composition"]["batches"]
        self.assertEqual(batch["status"], "generated")
        self.assertEqual((batch["prompt_utf8_bytes"], batch["estimated_prompt_tokens"]), (12790, 6395))
        self.assertEqual((batch["actual_input_tokens"], batch["actual_output_tokens"]), (3159, 80))
        self.assertEqual((batch["llm_server_total_ms"], batch["llm_eval_ms"]), (120, 70))
        self.assertIsNotNone(batch["llm_elapsed_ms"])

    def test_hybrid_local_context_overflow_records_block_without_llm_call(self):
        generator = self.hybrid_medication_context()
        self.llm.context_budget = ContextBudget(num_ctx=100, num_predict=20, safety_margin_tokens=10)
        result = generator.generate(self.context)
        self.llm.generate.assert_not_called()
        batch, = result["composition"]["batches"]
        self.assertEqual((batch["status"], batch["reason"]), ("blocked", "prompt_context_budget_exceeded"))
        self.assertEqual(batch["input_token_budget"], 70)
        self.assertGreater(batch["estimated_prompt_tokens"], batch["input_token_budget"])
        self.assertIsNone(batch["actual_input_tokens"])
        self.assertIsNone(batch["llm_elapsed_ms"])
        self.assertEqual(result["sections"][0]["evidence_ids"], ["KN_001"])

    def test_hybrid_rejects_truncated_and_server_over_budget_responses(self):
        generator = self.hybrid_medication_context()
        generator._llm = OllamaClient()
        for done, count, expected in (
            ("length", 3159, "llm_response_truncated"),
            ("stop", 16000, "llm_context_limit_exceeded"),
        ):
            with self.subTest(done=done):
                response = Mock(ok=True)
                response.json.return_value = {
                    "done_reason": done, "prompt_eval_count": count, "eval_count": 12,
                    "message": {"content": '{"sections":['},
                }
                with patch("llm_client.requests.post", return_value=response):
                    draft = generator.generate(self.context)
                batch, = draft["composition"]["batches"]
                self.assertEqual((batch["status"], batch["reason"]), ("failed", expected))
                self.assertEqual((batch["actual_input_tokens"], batch["actual_output_tokens"]), (count, 12))
                self.assertEqual(draft["composition"]["failed_evidence"][0]["reason"], expected)
                self.assertEqual(draft["sections"][0]["evidence_ids"], ["KN_001"])

    def test_ollama_http_context_error_is_reported_without_echoing_server_detail(self):
        response = Mock(ok=False, text="context length exceeded for the supplied input")
        with patch("llm_client.requests.post", return_value=response):
            with self.assertRaisesRegex(OllamaGenerationError, "^llm_context_limit_exceeded$"):
                OllamaClient().generate("Synthetic prompt")

    def test_one_call_preserves_order_ids_sources_and_code_owned_clinical_fields(self):
        result = self.generate()
        self.llm.generate.assert_called_once()
        prompt = self.llm.generate.call_args.args[0]
        for token in ("SYNTHETIC_DRUG", "1.25 mg", "2030-05-07", "2030-05-11", "synthetic_test"):
            self.assertNotIn(token, prompt)
        self.assertEqual(result["status"], "draft_requires_clinician_review")
        self.assertFalse(result["patient_release_enabled"])
        self.assertEqual(result["confirmed_clinical_plan"]["discharge_medications"], CLINICAL["confirmed_discharge_medications"])
        self.assertEqual(result["confirmed_clinical_plan"]["followup_appointments"], CLINICAL["confirmed_followup_appointments"])
        self.assertEqual(result["confirmed_clinical_plan"]["followup_tests"], CLINICAL["confirmed_followup_tests"])
        self.assertEqual([row["module_id"] for row in result["sections"]], ["EDU_03a", "EDU_01a"])
        self.assertEqual(result["sections"][0]["evidence_ids"], ["KN_002"])
        self.assertEqual(result["sections"][0]["evidence"][0]["sources"][0]["locator"], {"page": 2})

    def test_missing_required_evidence_and_conflict_block_without_call(self):
        self.context["sections"][0]["missing_evidence_ids"] = ["KN_001"]
        self.assertEqual(self.generate()["reason"], "missing_or_conflicting_required_evidence")
        self.context["sections"][0]["missing_evidence_ids"] = []
        self.context["sections"][0]["evidence_conflicts"] = ["KN_001"]
        self.assertEqual(self.generate()["reason"], "missing_or_conflicting_required_evidence")
        self.llm.generate.assert_not_called()

    def test_approval_and_current_source_are_rechecked(self):
        self.catalog["source_registry"][0]["medical_review_status"] = "not_reviewed"
        self.write_catalog()
        self.assertEqual(self.generate()["reason"], "unapproved_source")
        self.catalog["runtime_use_enabled"] = False
        self.write_catalog()
        self.assertEqual(self.generate()["reason"], "knowledge_catalog_not_approved")
        self.llm.generate.assert_not_called()

    def test_uses_catalog_wording_for_retrieved_evidence(self):
        item = self.catalog["knowledge_items"][0]
        item.update(intended_use_after_approval="rag_detail", candidate_knowledge_summary_ko=TXT["KN_001"])
        self.context["evidence"]["KN_001"].update(method="rag", chunk_id="SYN_CHUNK",
                                                 text="UNVERIFIED_INDEX_WORDING")
        self.write_catalog()
        self.assertEqual(self.generate()["status"], "draft_requires_clinician_review")
        self.assertNotIn("UNVERIFIED_INDEX_WORDING", self.llm.generate.call_args.args[0])

    def test_invalid_model_output_is_blocked_without_retry(self):
        options = [
            ("not json", "invalid_model_output"),
            (dict(self.output, followup_tests=[]), "invalid_model_output"),
            ({"sections": self.output["sections"][:1]}, "missing_model_section"),
            ({"sections": [dict(self.output["sections"][0], evidence_ids=["KN_002"])]}, "invalid_model_evidence"),
            ({"sections": [dict(self.output["sections"][0], text="5mg을 드세요.")]}, "model_supplied_numeric_instruction"),
            ({"sections": [dict(self.output["sections"][0], text="약을 줄이세요.")]}, "model_supplied_medication_change"),
        ]
        for output, reason in options:
            with self.subTest(reason=reason):
                self.llm.reset_mock()
                self.llm.generate.return_value = output if isinstance(output, str) else json.dumps(output)
                self.assertEqual(self.generate(), {"status": "blocked", "reason": reason,
                                                  "patient_release_enabled": False})
                self.llm.generate.assert_called_once()

    def test_ollama_failure_returns_no_partial_draft(self):
        self.llm.generate.side_effect = RuntimeError("synthetic failure")
        self.assertEqual(self.generate()["reason"], "llm_call_failed")
        self.llm.generate.assert_called_once()

    def test_code_only_sections_require_no_llm(self):
        self.context["sections"] = [section for section in self.context["sections"]
                                    if section["module_id"] in {"EDU_02b", "EDU_08a"}]
        result = self.generate()
        self.llm.generate.assert_not_called()
        self.assertEqual(result["sections"], [])
        self.assertEqual(result["confirmed_clinical_plan"]["discharge_medications"],
                         CLINICAL["confirmed_discharge_medications"])


if __name__ == "__main__":
    unittest.main()
