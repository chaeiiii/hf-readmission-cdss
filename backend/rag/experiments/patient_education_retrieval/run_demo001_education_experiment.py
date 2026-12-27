"""Generate an internal DEMO-001 report using independently documented source permissions."""

import argparse
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

RAG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAG))

from build_patient_education_index import BGE_CONFIG, BGE_INPUT, BGE_INTERNAL_OUTPUT, _internal_chunks
from education_context_builder import EducationContextBuilder, _review_only
from education_evidence_planner import CASE_DIR, EducationEvidencePlanner, load_fixture_inputs
from education_guide_generator import CODE_ONLY_MODULES, EducationGuideGenerator
from education_guide_review import EducationGuideReview
from education_revision_reuse import (
    ModelIdentityGuard, GenerationIdentityGuard,
    attach_metadata, fingerprint,
)
from education_planner import (
    DEFAULT_MODULES, EducationPlanner, _available_slots, _conditions, _goal_objectives, _performed_test_facts,
)
from patient_education_retriever import PatientEducationRetriever, _applicable, _result


MODEL = "gemma4:12b"
CASE_ID = "DEMO-001"
SCOPE = "demo001_internal_education_generation"
SYNTHETIC_SCOPE = "internal_synthetic_education_generation"
SYNTHETIC_RESTRICTIONS = {
    "synthetic_test_only": True,
    "runtime_use_enabled": False,
    "patient_release_enabled": False,
    "external_distribution_enabled": False,
}
OPERATIONS = {"direct_lookup": "direct_lookup", "rag_detail": "rag_search"}
RESTRICTED_SOURCES = set()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def elapsed(start):
    return (perf_counter() - start) * 1000


def offline_plan(plan):
    return (plan.get("status") == "offline_candidates_only"
            and plan.get("runtime_use_enabled") is False
            and plan.get("patient_release_enabled") is False)


class SourcePermissions:
    def __init__(self, path, modules, chunks):
        self.chunk_version = read(chunks).get("version")
        catalog = read(modules)
        self.knowledge_v5 = catalog.get("internal_synthetic_revision", {}).get("revision") == 5
        self.knowledge_version = catalog.get("knowledge_expansion_v6")
        if self.knowledge_v5 != (self.chunk_version == "v4"):
            raise ValueError("v5 catalog and v4 chunks must be paired")
        self.artifacts = {"catalog_sha256": sha256(modules.read_bytes()).hexdigest(),
                          "chunks_sha256": sha256(chunks.read_bytes()).hexdigest()}
        self.scope = None
        self.grants = {}
        if path is not None:
            self._load_record(read(path))
        if self.knowledge_v5 and self.scope != SYNTHETIC_SCOPE:
            raise ValueError("v5 requires a matching internal synthetic source authorization")

    def _load_record(self, record):
        if (not isinstance(record, dict) or record.get("scope") not in (SCOPE, SYNTHETIC_SCOPE)
                or any(record.get(key) != value for key, value in self.artifacts.items())
                or not isinstance(record.get("sources"), list)):
            raise ValueError("Permission record must match the experiment scope and artifact SHA-256 hashes")
        scope = record["scope"]
        if scope == SYNTHETIC_SCOPE and any(
                record.get(key) is not value for key, value in SYNTHETIC_RESTRICTIONS.items()):
            raise ValueError("Synthetic experiment permissions must prohibit runtime use, release and distribution")
        grants = {}
        for grant in record["sources"]:
            if not isinstance(grant, dict):
                raise ValueError("Each source grant must be an object")
            sid = grant.get("source_id")
            reference = grant.get("permission_reference")
            permissions = grant.get("permissions")
            if (not isinstance(sid, str) or not sid.strip() or sid in grants
                    or not isinstance(reference, str) or not reference.strip()
                    or not isinstance(permissions, list)
                    or any(op not in (*OPERATIONS.values(), "local_llm_generation") for op in permissions)):
                raise ValueError("Each source grant requires a unique ID, documented authorization and explicit operations")
            grants[sid] = set(permissions)
        self.scope, self.grants = scope, grants

    def require_encounter_scope(self, subject_id):
        if self.scope == SCOPE and self.grants and subject_id != CASE_ID:
            raise ValueError("Source permission scope is limited to the DEMO-001 experiment")

    def source_reason(self, sid, mode):
        if sid in RESTRICTED_SOURCES:
            return "source_restricted_to_reference_or_candidate_storage"
        grants = self.grants.get(sid)
        if grants is None:
            return "internal_use_permission_unverified"
        if not {OPERATIONS[mode], "local_llm_generation"} <= grants:
            return "required_operations_not_permitted"
        return None

    def item_reasons(self, row, mode):
        refs = row.get("evidence_refs")
        if _review_only(row) or row.get("id", row.get("knowledge_id")) == "KN_042":
            return [{"reason": "conflict_or_review_only"}]
        if row.get("patient_release_enabled") is not False or row.get("runtime_use_enabled") is not False:
            return [{"reason": "unexpected_release_or_runtime_state"}]
        if (not isinstance(refs, list) or not refs
                or any(not isinstance(ref, dict) or not isinstance(ref.get("source_id"), str)
                       or not ref["source_id"] or not isinstance(ref.get("locator"), dict)
                       or not ref["locator"] for ref in refs)):
            return [{"reason": "missing_source_or_locator"}]
        return [{"source_id": sid, "reason": reason}
                for sid in dict.fromkeys(ref["source_id"] for ref in refs)
                if (reason := self.source_reason(sid, mode))]


class ExperimentContext(EducationContextBuilder):
    """Authorize the experiment locally and leave service approval flags intact."""

    def __init__(self, path, permissions, retriever):
        super().__init__(path, retriever=retriever)
        self.permissions = permissions
        self.direct_ms = 0

    def _access(self, plan):
        if not offline_plan(plan):
            raise ValueError("Expected the offline experiment plan")
        return True, True, True

    def _catalog_allowed(self, mode):
        return mode in OPERATIONS

    def _module_allowed(self, module, *, rag=False):
        return (module.get("runtime_use_enabled") is False and module.get("patient_release_enabled") is False
                and (not rag or module["retrieval"].get("rag_allowed_after_approval") is True))

    def _knowledge_allowed(self, item, mode):
        return item["id"] not in self.conflict_ids and not self.permissions.item_reasons(item, mode)

    def _source_allowed(self, source, mode):
        return self.permissions.source_reason(source["id"], mode) is None

    def _indexed_allowed(self, chunk):
        return not self.permissions.item_reasons(chunk, "rag_detail")

    def _catalog_row(self, kid, module, mode, facts, conflicts):
        start = perf_counter()
        try:
            return super()._catalog_row(kid, module, mode, facts, conflicts)
        finally:
            if mode == "direct_lookup":
                self.direct_ms += elapsed(start)

    def search_agent_evidence(self, planned, facts, data, context, oid, finding):
        """Retry only the applicable RAG candidates of the selected education objective."""
        mid = finding["module_id"]
        plan = planned["education_plan"]
        observed = _performed_test_facts(plan.get("performed_test_inputs", {}), self.knowledge)
        facts = dict(facts, **{key: value for key, value in observed.items() if facts.get(key) is not False})
        facts = _conditions(facts, data, _available_slots(data, self.slots | set(self._instruction_keys(data))))
        selected = next(row for row in plan["selected"] if row["module_id"] == mid)
        focus = plan["goal_plan"].get("focus_knowledge_ids", {}).get(mid, [])
        objectives = _goal_objectives(selected.get("evidence_objectives", []), focus)
        objective = next((row for row in objectives if row["objective_id"] == oid), None)
        _, _, rag_allowed = self._access(plan)
        module = self.modules[mid]
        rows = {}
        if objective and rag_allowed and self._module_allowed(module, rag=True) and selected.get(
                "rag_allowed_by_module_policy") is True:
            for link in objective["candidates"]:
                kid = link["knowledge_id"]
                if (not link["applicable"] or link["lookup_mode"] != "rag_detail"
                        or link.get("render_mode") != "inline" or link.get("review_hold_reason")
                        or kid == finding.get("knowledge_id")
                        or link["confirmed_test_codes"] != finding.get("confirmed_test_codes", [])):
                    continue
                row, _ = self._objective_catalog_row(link, module, facts, self.conflict_ids)
                if row is not None:
                    rows[kid] = (link, row)
        if not rows:
            return None, {"status": "skipped", "reason": "no_eligible_additional_evidence", "evidence_ids": []}
        # Use the reviewed catalog titles as an alternate search query. The model supplies no search terms.
        query = " ".join(row["title"] for _, row in rows.values())
        found, rejected = [], []
        status = self._search_rag(plan, dict(selected, direct_candidate_ids=[]), mid, facts, set(rows), query,
                                  found, rejected, {kid: row for kid, (_, row) in rows.items()}, required_only=True)
        for item in found:
            match = (rows[item["knowledge_id"]][0], item, mid)
            try:
                self.attach_agent_evidence(context, oid, match)
            except ValueError:
                rejected.append({"knowledge_id": item["knowledge_id"], "reason": "evidence_binding_conflict"})
                continue
            return match, {"status": "matched", "evidence_ids": [item["knowledge_id"]], "rejected": rejected}
        return None, {"status": "unavailable", "reason": status if not found else "evidence_binding_conflict",
                      "evidence_ids": [], "rejected": rejected}

    def attach_agent_evidence(self, context, oid, match):
        link, item, mid = match
        candidate = deepcopy(context)
        section = next(row for row in candidate["sections"] if row["module_id"] == mid)
        states = section["objective_coverage"]
        target = next(row for row in states if row["objective_id"] == oid)
        evidence = candidate["evidence"]
        key = self.knowledge[item["knowledge_id"]]["deduplication"]["canonical_render_key"]
        previous = target.get("evidence_key")
        if (key in evidence or key in section["evidence_conflicts"]
                or (previous and (previous not in section["evidence_keys"] or any(
                    row is not target and row.get("evidence_key") == previous
                    for sec in candidate["sections"] for row in sec.get("objective_coverage", []))))):
            raise ValueError("agent_evidence_binding_conflict")
        if previous:
            section["evidence_keys"].remove(previous)
            del evidence[previous]
        evidence[key] = deepcopy(item)
        section["evidence_keys"].append(key)
        target.pop("reason", None)
        self._satisfy_objective(target, link, key, None)
        required = [row for row in states if row["kind"] != "optional" and row["status"] != "not_applicable"]
        section["required_evidence_ids"] = list(dict.fromkeys(
            row["knowledge_id"] for row in required if row["status"] == "satisfied"))
        section["missing_evidence_ids"] = list(dict.fromkeys(
            kid for row in required if row["status"] != "satisfied" for kid in row["candidate_ids"]))
        section["direct_sufficient"] = False
        section["rag_status"] = "matched"
        return candidate


class ExperimentRetriever(PatientEducationRetriever):
    def __init__(self, index_dir, chunks, permissions, *, device=None):
        super().__init__(index_dir, encoder="bge-m3", device=device)
        self.chunks = chunks
        self.permissions = permissions
        self.trace = []
        self.metadata = None

    def _load_metadata(self):
        manifest = read(self.index_dir / "manifest.json")
        metadata = read(self.index_dir / "metadata.json")
        if (manifest.get("format_version") != 1 or manifest.get("input_version") != self.permissions.chunk_version
                or manifest.get("encoder") != BGE_CONFIG or manifest.get("chunk_count") != len(self.chunks)
                or manifest.get("purpose") != "internal_education_only"
                or manifest.get("internal_education_approved") is not True
                or manifest.get("patient_release_enabled") is not False or metadata != self.chunks):
            raise ValueError("Index does not match the internal BGE-M3 v3 artifact")
        self.metadata = metadata

    def search(self, plan, module_id, query, *, confirmed_facts=None, direct_sufficient=None, top_k=1):
        start = perf_counter()
        try:
            result = self._search(plan, module_id, query, confirmed_facts, direct_sufficient, top_k)
        except FileNotFoundError:
            result = _result("unavailable", "index_not_found")
        except ValueError:
            result = _result("failed", "incompatible_index_or_vectors")
        except Exception:
            result = _result("failed", "search_failed")
        self.trace.append({"module_id": module_id, "query": query, "top_k": top_k,
                           "elapsed_ms": elapsed(start), **result})
        return result

    def _search(self, plan, module_id, query, facts, direct_sufficient, top_k):
        if direct_sufficient is True:
            return _result("skipped", "direct_lookup_sufficient")
        if not offline_plan(plan) or direct_sufficient is not False or top_k not in (1, 2):
            return _result("skipped", "experiment_search_conditions_unmet")
        modules = [row for row in plan["selected"] if row["module_id"] == module_id]
        if len(modules) != 1 or modules[0].get("rag_allowed_by_module_policy") is not True:
            return _result("skipped", "module_search_disabled")
        module = modules[0]
        ids = set(module["rag_candidate_ids"]) - set(module["direct_candidate_ids"])
        eligible = [i for i, row in enumerate(self.chunks)
                    if row["knowledge_id"] in ids and _applicable(
                        row, module_id, facts or {},
                        conditional_food_preparation=plan.get("conditional_food_preparation") is True)
                    and not self.permissions.item_reasons(row, "rag_detail")]
        if not eligible:
            return _result("skipped", "no_permitted_applicable_candidates")
        if self.metadata is None:
            self._load_metadata()
        hits = self._search_index(query, self.metadata, eligible, top_k)
        chunk_ids = {self.metadata[i]["knowledge_id"]: self.metadata[i]["chunk_id"] for i in eligible}
        hits = [dict(hit, chunk_id=chunk_ids[hit["knowledge_id"]]) for hit in hits]
        return _result("ok", "matched", hits) if hits else _result("unavailable", "no_search_hits")


class ExperimentGenerator(EducationGuideGenerator):
    def __init__(self, builder, llm):
        self.catalog = builder
        self._llm = llm


class TimedPlanner(EducationPlanner):
    elapsed_ms = 0

    def plan(self, *args, **kwargs):
        start = perf_counter()
        try:
            return super().plan(*args, **kwargs)
        finally:
            self.elapsed_ms += elapsed(start)


class TimedReview(EducationGuideReview):
    def __init__(self, generator, llm, timings):
        super().__init__(generator, semantic_llm=llm, repair_llm=llm)
        self.timings = timings

    def _measure(self, stage, method, *args, **kwargs):
        start = perf_counter()
        try:
            return method(*args, **kwargs)
        finally:
            self.timings[stage] += elapsed(start)

    def _inspect(self, *args):
        return self._measure("rule_validation_ms", super()._inspect, *args)

    def _repair_once(self, *args):
        return self._measure("repair_ms", super()._repair_once, *args)

    def _verify_repair_proposal(self, *args):
        return self._measure("repair_ms", super()._verify_repair_proposal, *args)

    def _semantic(self, *args, **kwargs):
        return self._measure("semantic_validation_ms", super()._semantic, *args, **kwargs)


def generation_context(context, planned):
    decisions = {item["module_id"]: item for item in planned["modules"]}
    sections, withheld = [], []
    for section in context["sections"]:
        mid = section["module_id"]
        decision = decisions[mid]
        if "objective_coverage" in section:
            sections.append(section)
            pending = [row for row in section["objective_coverage"]
                       if row["kind"] != "optional" and row["status"] in {"unmet", "withheld"}]
            cmp_acquired = any(row.get("knowledge_id") == "KN_065" and row["status"] == "satisfied"
                               for row in section["objective_coverage"])
            uncovered = [code for code in decision["uncovered_test_codes"] if code != "cmp" or not cmp_acquired]
            if pending or uncovered:
                withheld.append({"module_id": mid, "reason": "required_objectives_need_review",
                                 "missing_evidence_ids": section["missing_evidence_ids"],
                                 "uncovered_test_codes": uncovered,
                                 "objectives": pending})
            continue
        if section["missing_evidence_ids"] or section["evidence_conflicts"]:
            reason = "missing_or_conflicting_required_evidence"
        elif mid in CODE_ONLY_MODULES and not section["patient_slot_keys"]:
            reason = "confirmed_plan_missing"
        elif decision["route"] == "review_required":
            reason = "evidence_planner_requires_review"
        elif mid not in CODE_ONLY_MODULES and not section["evidence_keys"]:
            reason = "no_permitted_education_evidence"
        else:
            sections.append(section)
            continue
        withheld.append({"module_id": mid, "reason": reason,
                         "missing_evidence_ids": section["missing_evidence_ids"],
                         "uncovered_test_codes": decision["uncovered_test_codes"]})
    keys = {key for section in sections for key in section["evidence_keys"]}
    keys.update(row["evidence_key"] for section in sections
                for row in section.get("objective_coverage", []) if row.get("evidence_key") in context["evidence"])
    return dict(context, sections=sections, evidence={key: context["evidence"][key] for key in sorted(keys)}), withheld


def organize_categories(builder, context, draft, withheld):
    categories = {f"EDU_{i:02}": {"sections": [], "confirmed_plan_module_ids": [],
                                "withheld_modules": [], "shared_module_ids": []} for i in range(1, 12)}
    for module in builder.modules.values():
        for parent in module.get("parent_education_ids", []):
            categories.setdefault(parent, {
                "sections": [],
                "confirmed_plan_module_ids": [],
                "withheld_modules": [],
                "shared_module_ids": [],
            })
            if parent == module["id"] and parent.startswith("EDU_EXT_"):
                categories[parent]["title"] = module["title"]
    for section in (draft or {}).get("sections", []):
        mid = section["module_id"]
        parent, *other = builder.modules[mid]["parent_education_ids"]
        categories[parent]["sections"].append(section)
        for category in other:
            categories[category]["shared_module_ids"].append(mid)
    for section in context["sections"] if draft else ():
        mid = section["module_id"]
        if mid in CODE_ONLY_MODULES:
            parent = builder.modules[mid]["parent_education_ids"][0]
            categories[parent]["confirmed_plan_module_ids"].append(mid)
    for item in withheld:
        for parent in builder.modules[item["module_id"]]["parent_education_ids"]:
            categories[parent]["withheld_modules"].append(item)
    return categories


def run(fixtures, modules, chunks_path, index, *, permission_path=None, device=None, prepare_only=False,
        llm_factory=None, enable_agent=False):
    inputs = load_fixture_inputs(fixtures, CASE_ID, extended=True)
    if inputs[0].get("subject_id") != CASE_ID:
        raise ValueError("Fixture subject or admission IDs do not match")
    return run_inputs(*inputs, modules=modules, chunks_path=chunks_path, index=index,
                      permission_path=permission_path, device=device, prepare_only=prepare_only,
                      llm_factory=llm_factory, enable_agent=enable_agent)


def _run_review_agent(review, ready, withheld, workflow, prediction, *, planned=None, facts=None, data=None):
    start = perf_counter()
    result = {"status": "skipped", "reason": "reviewed_draft_unavailable", "revalidation_accepted": False,
              "attempt_counts": {}, "history": [], "elapsed_ms": None, "iterations": 0, "llm_call_count": 0}
    if review is not None and review["draft"] is not None:
        try:
            from education_agent import build_education_agent, create_agent_state, run_goal_agent

            if planned is not None:
                catalog = workflow.generator.catalog
                outcome, checked, context = run_goal_agent(
                    review, ready, withheld, workflow, prediction,
                    goals=planned["education_plan"]["goal_plan"]["goals"],
                    search=partial(catalog.search_agent_evidence, planned, facts, data),
                    attach=catalog.attach_agent_evidence)
                if outcome["revalidation_accepted"]:
                    outcome.update(final_validation=checked, final_context=context)
                return outcome

            state = create_agent_state(review, original_draft=review["draft"], validation_context=ready,
                                       withheld_modules=withheld)
            validator = partial(workflow.review, prediction=prediction)
            outcome = build_education_agent(validator).invoke(state)
            revalidation = outcome["revalidation_result"]
            result.update(status="completed", reason=None,
                          revalidation_accepted=bool(revalidation and revalidation["status"] == "accepted"),
                          revalidation_result=revalidation, decisions=outcome["decisions"],
                          attempt_counts=outcome["attempt_counts"], history=outcome["history"])
        except Exception:
            # The initial review remains authoritative even if the optional graph fails.
            result.update(status="failed", reason="agent_execution_failed")
    result["elapsed_ms"] = elapsed(start)
    return result


def plan_internal_education(planner, permissions, patient, prediction, discharge):
    """Use confirmed plan context for v5 topic selection without putting patient values in queries."""
    if not permissions.knowledge_v5:
        return planner.plan_inputs(patient, prediction, discharge)

    discharge = deepcopy(discharge)
    facts = discharge["confirmed_facts"]
    data = discharge["confirmed_data"]
    fluid = data.get("confirmed_fluid_instructions") or {}
    limit = fluid.get("daily_limit_ml")
    facts["confirmed_positive_fluid_limit"] = (
        type(limit) in (int, float) and 0 < limit < float("inf")
        and facts.get("confirmed_fluid_instructions") is not False
    )
    if facts["confirmed_positive_fluid_limit"]:
        if any(word in (fluid.get("instructions") or "") for word in ("기록", "합산", "측정")):
            facts.setdefault("clinician_confirmed_fluid_tracking_need", True)
    planned, facts, data = planner.plan_inputs(patient, prediction, discharge)
    diet = data.get("confirmed_diet_instructions") or ""
    activity = data.get("confirmed_activity_instructions") or ""
    for queries in planned["queries"].values():
        if not isinstance(queries, list):
            continue
        for row in queries:
            if row["objective_id"] == "EDU_05a.meal_situation":
                if any(word in diet for word in ("국물", "찌개", "국·")):
                    row["query"] = "확정 저염 식사 지침에서 국이나 찌개를 먹을 때 국물을 어떻게 줄일 수 있나요?"
                elif any(word in diet for word in ("포장", "가공식품", "영양표시")):
                    row["query"] = "포장식품을 고를 때 영양표시의 1회 제공량과 나트륨을 어떻게 비교하나요?"
                else:
                    row["query"] = "저염 식사에서 포장식품의 나트륨을 비교하거나 국물 섭취를 줄이는 방법은 무엇인가요?"
            elif row["objective_id"] == "EDU_07a.activity_detail" and any(
                    word in activity for word in ("실내", "동행", "일과")):
                row["query"] = "이미 허용된 활동을 실내 일과나 도움을 받을 수 있는 시간에 어떻게 이어 갈 수 있나요?"
    return planned, facts, data


def prepare_education_inputs(patient, prediction, discharge, *, modules=DEFAULT_MODULES,
                             chunks_path=BGE_INPUT, index=BGE_INTERNAL_OUTPUT, permission_path=None,
                             device=None, prepare_only=False):
    """Build fresh, permission-checked context for generation or revision."""
    start = perf_counter()
    chunks = _internal_chunks(read(chunks_path))
    permissions = SourcePermissions(permission_path, modules, chunks_path)
    retriever = ExperimentRetriever(index, chunks, permissions, device=device)
    builder = ExperimentContext(modules, permissions, retriever)
    if set(permissions.grants) - builder.sources.keys():
        raise ValueError("Unknown source ID in permission record")
    inventory = []
    for mode, rows in (("direct_lookup", (item for item in builder.knowledge.values()
                                          if item["intended_use_after_approval"] == "direct_lookup")),
                       ("rag_detail", chunks)):
        for row in rows:
            inventory.append({"knowledge_id": row.get("id", row.get("knowledge_id")), "method": mode,
                              "withheld_reasons": permissions.item_reasons(row, mode)})
    timings = {"permission_and_inventory_ms": elapsed(start)}
    start = perf_counter()
    planner = EducationEvidencePlanner(modules)
    planner.planner = TimedPlanner(modules)
    planned, facts, data = plan_internal_education(planner, permissions, patient, prediction, discharge)
    permissions.require_encounter_scope(patient["subject_id"])
    timings["planner_and_evidence_planner_ms"] = elapsed(start)
    timings["education_planner_ms"] = planner.planner.elapsed_ms

    start = perf_counter()
    if prepare_only:
        builder.retriever = None
    context = planner.build_context(planned, facts, data, builder=builder)
    timings["context_builder_including_lookup_and_search_ms"] = elapsed(start)
    timings["direct_lookup_ms"] = builder.direct_ms
    timings["rag_search_ms"] = sum(entry["elapsed_ms"] for entry in retriever.trace)
    ready, withheld = generation_context(context, planned)
    return {"builder": builder, "plan": planned, "context": context, "ready": ready, "withheld": withheld,
            "permissions": permissions, "inventory": inventory, "retrieval_trace": retriever.trace, "timings": timings,
            "confirmed_facts": facts, "confirmed_data": data}


def run_inputs(patient: dict, prediction: dict, discharge: dict, *, modules=DEFAULT_MODULES,
               chunks_path=BGE_INPUT, index=BGE_INTERNAL_OUTPUT, permission_path=None, device=None,
               prepare_only=False, llm_factory=None, enable_agent=False, existing_draft=None):
    """Run the internal pipeline, optionally re-reviewing a prior report's validation.draft."""
    if existing_draft is not None and prepare_only:
        raise ValueError("existing_draft requires a full review, not prepare_only")
    prepared = prepare_education_inputs(patient, prediction, discharge, modules=modules,
                                        chunks_path=chunks_path, index=index, permission_path=permission_path,
                                        device=device, prepare_only=prepare_only)
    builder, planned, context = prepared["builder"], prepared["plan"], prepared["context"]
    ready, withheld = prepared["ready"], prepared["withheld"]
    permissions, timings = prepared["permissions"], prepared["timings"]
    subject_id, hadm_id = patient["subject_id"], patient["hadm_id"]
    draft, review, workflow = None, None, None
    identity_guard = None
    verified_context = None
    diagnostics = {"generation_failures": [], "semantic_evaluation_failures": []}
    generator = ExperimentGenerator(builder, None)
    status = "prepared_only" if prepare_only else "blocked_no_permitted_complete_education"
    timings.update(generator_ms=None, validator_repair_and_priority_ms=None,
                   rule_validation_ms=None, repair_ms=None, semantic_validation_ms=None)
    if existing_draft is not None:
        if not ready["evidence"]:
            raise ValueError("existing_draft cannot be reviewed without permitted education evidence")
        draft = deepcopy(existing_draft)
        # Replay must keep the exact supplied text. Use the Reviewer's rule checks
        # without a model, and reject even a mismatch that could be auto-repaired.
        preflight = EducationGuideReview(generator).review(draft, ready)
        rules = preflight["rule_validation"]
        if rules["status"] != "checks_passed" or preflight["repair"]["attempts"]:
            codes = ", ".join(dict.fromkeys(issue["code"] for issue in rules["issues"]))
            raise ValueError(f"existing_draft does not match the review context ({codes or 'rule_validation_failed'})")

    if not prepare_only and ready["evidence"]:
        if llm_factory is None:
            from llm_client import OllamaClient
            llm_factory = lambda: OllamaClient(model=MODEL)
        llm = llm_factory()
        if callable(getattr(type(llm), "get_model_digest", None)):
            guard_type = (
                GenerationIdentityGuard
                if callable(getattr(type(llm), "generate_with_metrics", None))
                else ModelIdentityGuard
            )
            identity_guard = guard_type(llm)
            llm = identity_guard
        generator = ExperimentGenerator(builder, llm)
        if existing_draft is None:
            start = perf_counter()
            draft = generator.generate(ready, diagnostics=diagnostics["generation_failures"])
            timings["generator_ms"] = elapsed(start)
        timings.update(rule_validation_ms=0, repair_ms=0, semantic_validation_ms=0)
        workflow = TimedReview(generator, llm, timings)
        start = perf_counter()
        verified_context = deepcopy(ready)
        review = workflow.review(draft, ready, prediction=prediction,
                                 diagnostics=diagnostics["semantic_evaluation_failures"])
        timings["validator_repair_and_priority_ms"] = elapsed(start)
        if review["status"] == "clinician_confirmation_required":
            status = review["status"]
        else:
            status = "partial_internal_draft" if withheld else "internal_draft"

    if review is None and not prepare_only:
        blocked = {"status": "blocked", "reason": "no_permitted_education_evidence"}
        review = EducationGuideReview(generator).review(blocked, ready)
    if enable_agent:
        # TimedReview is reused by the agent, so take a snapshot of first-pass timings.
        timings = dict(timings)
        goal_inputs = ({"planned": planned, "facts": prepared["confirmed_facts"], "data": prepared["confirmed_data"]}
                       if permissions.knowledge_v5 else {})
        agent_result = _run_review_agent(review, ready, withheld, workflow, prediction, **goal_inputs)
        if permissions.knowledge_v5:
            if agent_result["revalidation_accepted"]:
                review = agent_result.pop("final_validation")
                ready = agent_result.pop("final_context")
                verified_context = deepcopy(ready)
                ready, updated_withheld = generation_context(ready, planned)
                ready_modules = {row["module_id"] for row in ready["sections"]}
                withheld = [row for row in withheld if row["module_id"] not in ready_modules] + updated_withheld
                sections = {row["module_id"]: row for row in ready["sections"]}
                context = dict(context, sections=[sections.get(row["module_id"], row) for row in context["sections"]])
                status = (review["status"] if review["status"] == "clinician_confirmation_required" else
                          "partial_internal_draft" if withheld else "internal_draft")
            if review and review["draft"] is not None:
                draft = review["draft"]
                if agent_result["status"] in {"clinician_review_required", "failed"}:
                    status = "clinician_confirmation_required"
                    review = dict(review, status=status)
    if (
        identity_guard is not None
        and verified_context is not None
        and verified_context == ready
        and review is not None
        and review.get("draft") is not None
        and review.get("rule_validation", {}).get("status") == "checks_passed"
        and review.get("semantic_validation", {}).get("status")
            in {"assisted_support", "not_applicable"}
        and status in {"internal_draft", "partial_internal_draft"}
    ):
        identity_guard.check()
        if identity_guard.verified_digest is not None:
            try:
                attach_metadata(
                    review,
                    fingerprint(generator, verified_context, identity_guard)
                )
            except (KeyError, ValueError, TypeError, OSError):
                # Metadata is optional; never bypass full validation.
                pass

    reviewed = review["draft"] if review else None
    return {
        "case_id": subject_id, "subject_id": subject_id, "hadm_id": hadm_id,
        "scope": permissions.scope or (SCOPE if subject_id == CASE_ID else SYNTHETIC_SCOPE),
        "synthetic_test_only": True, "status": status,
        "runtime_use_enabled": False, "patient_release_enabled": False, "requires_clinician_review": True,
        "model": MODEL, "encoder": BGE_CONFIG, "artifact_hashes": permissions.artifacts,
        **({"knowledge_version": permissions.knowledge_version} if permissions.knowledge_version else {}),
        "evidence_inventory": prepared["inventory"], "plan": planned, "context_sections": context["sections"],
        "withheld_modules": withheld, "retrieval_trace": prepared["retrieval_trace"], "generated_draft": draft,
        "validation": review, "priority_education": review["priority_education"] if reviewed else [],
        "education_categories": organize_categories(builder, ready, reviewed, withheld),
        "confirmed_clinical_plan": (
            review.get("confirmed_clinical_plan") or (reviewed or {}).get("confirmed_clinical_plan")
            if review else generator._clinical_plan(ready)
        ),
        "objective_validation": review.get("objective_validation", []) if review else [],
        "timings_ms": timings, "internal_diagnostics": diagnostics,
        **({"agent_result": agent_result} if enable_agent else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Permission JSON: scope=demo001_internal_education_generation, catalog_sha256 and chunks_sha256 "
        "from a prepare-only report, and sources=[{source_id, permission_reference, permissions}]. "
        "Permission values: direct_lookup, rag_search, local_llm_generation. Record only documented grants."))
    parser.add_argument("--out", type=Path, required=True, help="New report path; never overwritten")
    parser.add_argument("--permissions", type=Path, help="Separate source-rights record for this experiment")
    parser.add_argument("--index", type=Path, default=BGE_INTERNAL_OUTPUT)
    parser.add_argument("--device")
    parser.add_argument("--prepare-only", action="store_true", help="Report inventory/gaps without offline model calls")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists; use a new report path")
    report = run(CASE_DIR, DEFAULT_MODULES, BGE_INPUT, args.index, permission_path=args.permissions,
                 device=args.device, prepare_only=args.prepare_only)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f'{report["status"]}: {args.out}')


if __name__ == "__main__":
    main()
