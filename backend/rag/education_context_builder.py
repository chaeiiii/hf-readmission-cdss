"""Assemble education evidence and confirmed facts for clinician review.

Supply the same confirmed input used by the planner. Configured modules use
objective_coverage and emit only non-duplicated evidence_keys. Other modules
use optional required_evidence mapped to clinically required knowledge IDs. These IDs
check coverage after search and must come from the care workflow. Queries must
use confirmed education concepts and omit patient identifiers. A module may
provide multiple topical queries with separate required evidence IDs.
"""

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

if __package__:
    from .education_planner import DEFAULT_MODULES, _available_slots, _conditions, _objective_plan, _goal_objectives, _performed_test_facts, _apply_lifestyle_policy, _module_confirmation_groups, _module_knowledge_requirements, _unmet_groups
    from .patient_education_retriever import _applicable, _citations, _runtime_approved
else:
    from education_planner import DEFAULT_MODULES, _available_slots, _conditions, _objective_plan, _goal_objectives, _performed_test_facts, _apply_lifestyle_policy, _module_confirmation_groups, _module_knowledge_requirements, _unmet_groups
    from patient_education_retriever import _applicable, _citations, _runtime_approved


def _records(rows):
    result = {}
    for row in rows:
        key = row["id"]
        if key in result:
            raise ValueError(f"Duplicate catalog ID: {key}")
        result[key] = row
    return result


def _ids(values):
    if not isinstance(values, (list, tuple)) or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Expected a list of IDs or slot keys")
    return list(dict.fromkeys(values))


def _approved(record):
    return (record.get("runtime_use_enabled") is True
            and record.get("source_licensing_status") == "approved_for_AI_ingestion"
            and record.get("medical_review_status") == "approved"
            and record.get("artifact_state") != "offline_review_only")


def _review_only(record):
    return (record.get("review_only_conflict_record") is True
            or record.get("patient_generation_allowed_after_review") is False
            or record.get("intended_retrieval_audience") == "clinician_review_only")


class EducationContextBuilder:
    """Use v4 approval records and an optional PatientEducationRetriever."""

    def __init__(self, modules_path=DEFAULT_MODULES, *, retriever=None):
        catalog = json.loads(Path(modules_path).read_text(encoding="utf-8-sig"))
        if catalog.get("version") != "v4":
            raise ValueError("Expected education modules v4")
        _apply_lifestyle_policy(catalog)
        self.modules = _records(catalog["modules"])
        self.knowledge = _records(catalog["knowledge_items"])
        self.sources = _records(catalog["source_registry"])
        self.conflict_ids = {"KN_042", *(_records(catalog.get("v4_source_conflicts", [])))}
        self.global_constraints = catalog["global_generation_constraints"]
        self.catalog_approved = _approved(catalog)
        self.catalog_rag_enabled = catalog.get("retrieval_policy", {}).get("runtime_enabled") is True
        self.retriever = retriever
        self.instruction_policy = catalog.get("education_objective_policy", {}).get("confirmed_instructions", {})
        self.slots = {slot for module in self.modules.values() for slot in module["confirmed_data_slots"]}

    def _catalog_allowed(self, mode):
        return self.catalog_approved and (mode != "rag_detail" or self.catalog_rag_enabled)

    def _access(self, plan):
        active = plan.get("runtime_use_enabled") is True and plan.get("status") != "offline_candidates_only"
        return (active and self._catalog_allowed("direct_lookup"),
                active and self._catalog_allowed("direct_lookup") and plan.get("direct_lookup_enabled") is True,
                active and self._catalog_allowed("rag_detail") and plan.get("rag_search_enabled") is True)

    def _module_allowed(self, module, *, rag=False):
        return (_approved(module) and module.get("review_status") == "approved"
                and (not rag or module["retrieval"].get("runtime_enabled") is True))

    def _knowledge_allowed(self, item, mode):
        return _approved(item) and item.get("review_status") == "approved"

    def _source_allowed(self, source, mode):
        return _approved(source)

    def _indexed_allowed(self, chunk):
        return _runtime_approved(chunk)
    
    def _direct_text(self, item, module_id):
        text = item.get("candidate_patient_education_text")
        if text is not None:
            return text

        ref = item.get("direct_text_ref")
        if not isinstance(ref, dict) or ref.get("module_id") != module_id:
            return None

        if module_id not in item.get("related_module_ids", []):
            return None

        module = self.modules.get(module_id)
        if module is None:
            return None

        text = module.get("draft_education_text")
        if not isinstance(text, str) or not text.strip():
            return None

        return (
            text
            if sha256(text.encode("utf-8")).hexdigest() == ref.get("sha256")
            else None
        )

    def _catalog_row(self, kid, module, mode, facts, conflicts):
        item = self.knowledge.get(kid)
        if item is None or item.get("intended_use_after_approval") != mode:
            if kid in conflicts or (item and _review_only(item)):
                return None, "conflict_or_review_only"
            return None, "unknown_or_wrong_evidence_type"
        return self._approved_catalog_row(kid, module, mode, facts, conflicts)

    def _approved_catalog_row(self, kid, module, mode, facts, conflicts):
        item = self.knowledge[kid]
        if kid in conflicts or _review_only(item):
            return None, "conflict_or_review_only"
        if mode not in {"direct_lookup", "rag_detail"}:
            return None, "unknown_or_wrong_evidence_type"
        if not self._knowledge_allowed(item, mode):
            return None, "knowledge_not_approved"
        if _unmet_groups(facts, _module_knowledge_requirements(module, kid, item)):
            return None, "conditions_unmet"
        mid = module["id"]
        row = dict(item, module_ids=item["related_module_ids"],
                   module_applicability={mid: module["applicability"]})
        if not _applicable(row, mid, facts, confirmation_groups=_module_confirmation_groups(module)):
            return None, "conditions_unmet"
        refs = row.get("evidence_refs")
        if not isinstance(refs, list) or not refs or not isinstance(row.get("limitations"), list):
            return None, "evidence_missing"
        sources = {}
        for ref in refs:
            if (not isinstance(ref, dict) or not isinstance(ref.get("source_id"), str)
                    or not isinstance(ref.get("locator"), dict) or not ref["locator"]):
                return None, "evidence_missing"
            source = self.sources.get(ref["source_id"])
            if not source or not self._source_allowed(source, mode):
                return None, "source_not_approved"
            sources[source["id"]] = source
        row["source_records"] = list(sources.values())
        return row, None

    @staticmethod
    def _evidence(item, text, method, *, chunk=None, similarity=None):
        sources = item["source_records"]
        constraints = {
            "knowledge": deepcopy(item["limitations"]),
            "sources": {source["id"]: deepcopy(source.get("additional_restrictions", [])) for source in sources},
        }
        result = {"knowledge_id": item["id"], "method": method, "text": text,
                  "sources": _citations(item), "generation_constraints": constraints}
        if method == "direct" and item.get("direct_lookup_support_scope"):
            scopes = item["direct_lookup_support_scope"]
            constraints["source_support_scope"] = {
                source["id"]: scopes[source["id"]] for source in sources if source["id"] in scopes
            }
        if chunk is not None:
            constraints["indexed"] = {"limitations": deepcopy(chunk["limitations"]),
                                      "generation_constraints": deepcopy(chunk["generation_constraints"])}
            result["chunk_id"] = chunk["chunk_id"]
            result["similarity"] = similarity
        return result

    def _resolve_hit(self, hit, allowed_rows, metadata, module_id, facts):
        if not isinstance(hit, dict) or not isinstance(hit.get("knowledge_id"), str):
            return None, "invalid_search_hit"
        kid = hit["knowledge_id"]
        item = allowed_rows.get(kid)
        score = hit.get("similarity")
        if item is None or type(score) not in (int, float) or not math.isfinite(score):
            return None, "invalid_search_hit"
        citations = _citations(item)
        matches = [
            chunk for chunk in metadata
            if chunk.get("knowledge_id") == kid and not _review_only(chunk) and self._indexed_allowed(chunk)
            and _applicable(chunk, module_id, facts,
                            conditional_food_preparation=item.get("conditional_food_preparation") is True)
            and _citations(chunk) == hit.get("sources")
            and all(citation in citations for citation in hit["sources"])
        ]
        if len(matches) != 1:
            return None, "stale_or_ambiguous_search_hit"
        chunk = matches[0]
        text = chunk.get("embedding_text")
        if (not isinstance(text, str) or not text.strip()
                or not isinstance(chunk.get("limitations"), list)
                or not isinstance(chunk.get("generation_constraints"), dict)):
            return None, "indexed_content_missing"
        result = self._evidence(item, text, "rag", chunk=chunk, similarity=score)
        result["sources"] = deepcopy(hit["sources"])
        return result, None

    def build(self, plan, confirmed_facts=None, confirmed_data=None, *, queries=None, required_evidence=None,
              conflicted_knowledge_ids=(), conflicted_slots=()):
        data = {} if confirmed_data is None else confirmed_data
        original_facts = {} if confirmed_facts is None else confirmed_facts
        queries = {} if queries is None else queries
        required = {} if required_evidence is None else required_evidence
        conflicts = self.conflict_ids | set(_ids(conflicted_knowledge_ids))
        blocked_slots = set(_ids(conflicted_slots))
        clean_data = {key: value for key, value in data.items() if key not in blocked_slots}
        clean_facts = {key: value for key, value in original_facts.items() if key not in blocked_slots}
        separate_instructions = self.instruction_policy.get("assembly") == "independent_of_evidence"
        instruction_keys = set(self._instruction_keys(clean_data)) if separate_instructions else set()
        present = _available_slots(clean_data, self.slots | instruction_keys)
        performed = _performed_test_facts(plan.get("performed_test_inputs", {}), self.knowledge)
        clean_facts.update({key: value for key, value in performed.items()
                            if key not in blocked_slots and clean_facts.get(key) is not False})
        facts = _conditions(clean_facts, clean_data, present)
        can_use, direct_enabled, rag_enabled = self._access(plan)
        seen_modules, evidence, inconsistent = set(), {}, set()
        sections, objective_entries = [], []
        confirmed_slots = {}
        for selected in plan["selected"]:
            mid = selected["module_id"]
            if mid in seen_modules or mid not in self.modules:
                raise ValueError(f"Duplicate or unknown selected module: {mid}")
            seen_modules.add(mid)
            module = self.modules[mid]
            slots = module["confirmed_data_slots"]
            available = [slot for slot in slots if slot in selected["available_slots"]
                         and slot in present and facts.get(slot) is True]
            confirmed_slots.update({slot: deepcopy(clean_data[slot]) for slot in available})
            section = {"module_id": mid, "reason": selected["reason"], "patient_slot_keys": available,
                       "missing_slots": [slot for slot in slots if slot not in available],
                       "conflicted_slots": [slot for slot in slots if slot in blocked_slots],
                       "generation_constraints": deepcopy(module["generation_constraints"]),
                       "evidence_keys": [], "withheld_evidence": []}
            sections.append(section)
            if "evidence_objectives" in module.get("v4_knowledge_linkage", {}):
                objective_entries.append((selected, module, section))
                continue
            needs = _ids(required[mid]) if mid in required else None
            direct_rows = _ids(selected["direct_candidate_ids"])
            current = []
            if can_use and self._module_allowed(module):
                for kid in direct_rows:
                    if not direct_enabled:
                        section["withheld_evidence"].append({"knowledge_id": kid, "reason": "direct_lookup_disabled"})
                        continue
                    row, reason = self._catalog_row(kid, module, "direct_lookup", facts, conflicts)
                    text = self._direct_text(row, mid) if row else None
                    if isinstance(text, str) and text.strip():
                        current.append(self._evidence(row, text, "direct"))
                    else:
                        section["withheld_evidence"].append({"knowledge_id": kid,
                            "reason": reason or "direct_content_missing"})

            direct_covered = {entry["knowledge_id"] for entry in current}
            if needs is not None:
                sufficient = set(needs).issubset(direct_covered)
            else:
                rag_possible = (selected.get("rag_allowed_by_module_policy") is True
                                and bool(selected["rag_candidate_ids"]))
                sufficient = bool(direct_covered) and not rag_possible
                if direct_covered and rag_possible:
                    sufficient = None
            section["direct_sufficient"] = sufficient
            query = queries.get(mid)
            if isinstance(query, list):
                topic_searches = self._collect_topic_queries(
                    plan, selected, module, facts, conflicts, rag_enabled, needs,
                    direct_covered, query, current, section["withheld_evidence"])
                section["topic_searches"] = topic_searches
                statuses = {topic["status"] for topic in topic_searches}
                section["rag_status"] = next(iter(statuses)) if len(statuses) == 1 else (
                    "matched" if "matched" in statuses else
                    "direct_lookup_sufficient" if statuses <= {"direct_lookup_sufficient", "already_covered"}
                    else "required_evidence_unmet")
                section["withheld_evidence"] = list({
                    (entry["knowledge_id"], entry["reason"]): entry for entry in section["withheld_evidence"]
                }.values())
            else:
                section["rag_status"] = self._collect_rag(
                    plan, selected, module, facts, conflicts, rag_enabled,
                    sufficient, needs, direct_covered, query, current, section["withheld_evidence"])

            for entry in current:
                kid = entry["knowledge_id"]
                key = self.knowledge[kid]["deduplication"]["canonical_render_key"]
                previous = evidence.get(key)
                if previous is not None and {k: v for k, v in previous.items() if k != "similarity"} != {
                        k: v for k, v in entry.items() if k != "similarity"}:
                    inconsistent.add(key)
                evidence.setdefault(key, entry)
                if key not in section["evidence_keys"]:
                    section["evidence_keys"].append(key)
            section["required_evidence_ids"] = needs

        for key in inconsistent:
            del evidence[key]
        deferred = {module["id"] for _, module, _ in objective_entries}
        owners, acquired = {}, {}
        for section in sections:
            if section["module_id"] in deferred:
                continue
            removed = [key for key in section["evidence_keys"] if key in inconsistent]
            section["evidence_keys"] = [key for key in section["evidence_keys"] if key not in inconsistent]
            covered = {evidence[key]["knowledge_id"] for key in section["evidence_keys"]}
            section["missing_evidence_ids"] = [kid for kid in section["required_evidence_ids"] or () if kid not in covered]
            for topic in section.get("topic_searches", []):
                topic["missing_evidence_ids"] = [kid for kid in topic["required_evidence_ids"] if kid not in covered]
                if topic["missing_evidence_ids"] and topic["status"] == "matched":
                    topic["status"] = "required_evidence_unmet"
            if section.get("topic_searches") and section["missing_evidence_ids"] and section["rag_status"] == "matched":
                section["rag_status"] = "required_evidence_unmet"
            section["evidence_conflicts"] = removed
            if removed:
                section["direct_sufficient"] = None
            for key in section["evidence_keys"]:
                item = evidence[key]
                owner = section["module_id"]
                owners.setdefault(key, owner)
                acquired[(owner, item["knowledge_id"], item["method"])] = key

        self._build_objectives(plan, objective_entries, facts, clean_data, conflicts, queries,
                               direct_enabled, rag_enabled, evidence, owners, acquired)
        confirmed = {"facts": {key: value for key, value in clean_facts.items()
                               if (key == "ckd_history_counseling" or
                                   key.startswith(("confirmed_", "clinician_confirmed_", "patient_reported_")))
                               and type(value) is bool},
                     "heart_failure_type": clean_data.get("confirmed_hf_type")
                     if facts.get("confirmed_supported_hf_type") is True else None,
                     "slots": confirmed_slots}
        context = {
            "status": "internal_review_only", "confirmed_patient_data": confirmed,
            "sections": sections, "excluded_modules": deepcopy(plan.get("excluded", [])),
            "emphasis_order": [mid for mid in plan.get("emphasis_order", []) if mid in seen_modules],
            "evidence": evidence, "global_generation_constraints": deepcopy(self.global_constraints),
            "patient_release_enabled": False,
        }
        # Only acquired evidence can become generation emphasis. No raw feature values
        # or unvalidated goal evidence are passed to the generator.
        focus = plan.get("goal_plan", {}).get("focus_knowledge_ids", {})
        for section in sections:
            section["focus_evidence_ids"] = [kid for kid in focus.get(section["module_id"], [])
                if any(evidence[key]["knowledge_id"] == kid for key in section["evidence_keys"])]
        if separate_instructions:
            context["confirmed_discharge_instructions"] = self._confirmed_instructions(
                clean_data, facts, present, blocked_slots
            )
        return context


    def _objective_catalog_row(self, link, module, facts, conflicts):
        # The method comes from _objective_plan over this builder's catalog.
        # The remaining approval, source and applicability checks are identical.
        kid, mode = link["knowledge_id"], link["lookup_mode"]
        if self.knowledge[kid]["intended_use_after_approval"] == mode:
            return self._catalog_row(kid, module, mode, facts, conflicts)
        return self._approved_catalog_row(kid, module, mode, facts, conflicts)

    def _objective_evidence(self, plan, selected, module, objective, facts, conflicts,
                            direct_enabled, rag_enabled, query):
        applicable = [link for link in objective["candidates"] if link["applicable"]]
        if not applicable:
            return [], [], []

        results, pending_shared, rag_rows, reasons = [], [], {}, []
        mid = module["id"]
        for link in applicable:
            if link.get("review_hold_reason") or link.get("render_mode") == "withheld":
                reasons.append(("withheld", link.get("review_hold_reason", "review_only")))
                continue
            mode = link["lookup_mode"]
            rag = mode == "rag_detail"
            if not (rag_enabled if rag else direct_enabled) or not self._module_allowed(module, rag=rag):
                reasons.append(("withheld", "approval_or_runtime_blocked"))
                continue
            if rag and (selected.get("rag_allowed_by_module_policy") is not True
                        or module["retrieval"]["rag_allowed_after_approval"] is not True):
                reasons.append(("withheld", "module_search_disabled"))
                continue
            row, reason = self._objective_catalog_row(link, module, facts, conflicts)
            if row is None:
                reasons.append(("withheld", reason))
                continue
            if link.get("render_mode") == "shared_ref":
                pending_shared.append(link)
            elif rag:
                rag_rows[link["knowledge_id"]] = row
            else:
                text = self._direct_text(row, mid)
                if isinstance(text, str) and text.strip():
                    results.append((link, self._evidence(row, text, "direct")))
                    break
                reasons.append(("unmet", "direct_content_missing"))

        if not results and rag_rows:
            found, rejected = [], []
            scoped = dict(selected, direct_candidate_ids=[])
            status = self._search_rag(
                plan, scoped, mid, facts, None, query, found, rejected, rag_rows
            )
            if found:
                hit = found[0]
                link = next(link for link in applicable if link["knowledge_id"] == hit["knowledge_id"]
                            and link["lookup_mode"] == "rag_detail")
                results.append((link, hit))
            else:
                reasons.extend(("withheld", item["reason"]) for item in rejected)
                reasons.append(("unmet", status))
        return results, pending_shared, reasons

    def _build_objectives(self, plan, entries, facts, data, conflicts, queries,
                          direct_enabled, rag_enabled, evidence, owners, acquired):
        unresolved, tasks = [], []
        for selected, module, section in entries:
            mid = module["id"]
            objective_queries = {row["objective_id"]: row["query"] for row in (queries.get(mid) or ())
                                 if isinstance(row, dict) and "objective_id" in row and "query" in row}
            section["objective_coverage"] = []
            section["evidence_conflicts"] = []
            focus = plan.get("goal_plan", {}).get("focus_knowledge_ids", {}).get(mid, [])
            for objective in _goal_objectives(_objective_plan(module, self.knowledge, facts, data), focus):
                oid = objective["objective_id"]
                candidates = [link for link in objective["candidates"] if link["applicable"]]
                state = {"objective_id": oid, "kind": objective["kind"], "status": "not_applicable",
                         "candidate_ids": [link["knowledge_id"] for link in candidates],
                         "confirmed_test_codes": list(dict.fromkeys(
                             code for link in candidates for code in link["confirmed_test_codes"]))}
                section["objective_coverage"].append(state)
                optional = objective["kind"] == "optional"
                has_direct = any(link["lookup_mode"] == "direct_lookup"
                                 and link.get("render_mode") != "shared_ref" for link in candidates)
                priority = 2 if optional else (0 if has_direct else 1)
                tasks.append((priority, mid, oid, selected, module, section, objective,
                              state, objective_queries.get(oid)))

        required_direct = set()
        for priority, mid, _, selected, module, section, objective, state, query in sorted(
                tasks, key=lambda task: task[:3]):
            found, shared, reasons = self._objective_evidence(
                plan, selected, module, objective, facts, conflicts,
                direct_enabled, rag_enabled, query)
            if found:
                link, item = found[0]
                canonical = self.knowledge[item["knowledge_id"]]["deduplication"]["canonical_render_key"]
                if priority == 2 and item["method"] == "rag" and canonical in required_direct:
                    state.update(status="not_applicable", reason="covered_by_required_direct")
                    continue
                key = canonical
                previous = evidence.get(key)
                if (previous and previous["knowledge_id"] == item["knowledge_id"]
                        and previous["method"] != item["method"]):
                    key = f"{canonical}:{item['method']}"
                    previous = evidence.get(key)
                if previous and {k: v for k, v in previous.items() if k != "similarity"} != {
                        k: v for k, v in item.items() if k != "similarity"}:
                    reasons.append(("withheld", "evidence_conflict"))
                else:
                    evidence.setdefault(key, item)
                    owner = owners.setdefault(canonical, mid)
                    acquired[(mid, item["knowledge_id"], item["method"])] = key
                    if owner == mid and not any(
                            self.knowledge[evidence[other]["knowledge_id"]]["deduplication"][
                                "canonical_render_key"] == canonical for other in section["evidence_keys"]):
                        section["evidence_keys"].append(key)
                    self._satisfy_objective(state, link, key, owner if owner != mid else None)
                    if priority != 2 and item["method"] == "direct" and owner == mid:
                        required_direct.add(canonical)
            if state["status"] != "satisfied":
                unresolved.append((section, state, shared, reasons))

        for section, state, links, reasons in unresolved:
            for link in links:
                method = "direct" if link["lookup_mode"] == "direct_lookup" else "rag"
                key = acquired.get((link["shared_from"], link["knowledge_id"], method))
                if key is not None:
                    self._satisfy_objective(state, link, key, link["shared_from"])
                    break
            else:
                if links:
                    reasons.append(("unmet", "shared_evidence_not_acquired"))
                if reasons:
                    state["status"], state["reason"] = next(
                        (pair for pair in reasons if pair[0] == "unmet"), reasons[0])
                    section["withheld_evidence"].extend(
                        {"knowledge_id": kid, "reason": state["reason"]}
                        for kid in state["candidate_ids"])
                    if state["kind"] != "optional" and state["reason"] == "evidence_conflict":
                        section["evidence_conflicts"].extend(dict.fromkeys(
                            self.knowledge[kid]["deduplication"]["canonical_render_key"]
                            for kid in state["candidate_ids"]))

        for _, _, section in entries:
            states = section["objective_coverage"]
            required = [state for state in states
                        if state["kind"] != "optional" and state["status"] != "not_applicable"]
            section["required_evidence_ids"] = list(dict.fromkeys(
                state["knowledge_id"] for state in required if state["status"] == "satisfied"))
            section["missing_evidence_ids"] = list(dict.fromkeys(
                kid for state in required if state["status"] != "satisfied" for kid in state["candidate_ids"]))
            section["direct_sufficient"] = all(
                state["status"] == "satisfied" and evidence[state["evidence_key"]]["method"] == "direct"
                for state in required)
            section["rag_status"] = ("approval_or_runtime_blocked" if not rag_enabled else
                                     "matched" if any(state.get("evidence_key")
                                                      and evidence[state["evidence_key"]]["method"] == "rag"
                                                      for state in states) else "no_supplemental_evidence")

    @staticmethod
    def _satisfy_objective(state, link, key, owner):
        state.update(status="satisfied", knowledge_id=link["knowledge_id"], evidence_key=key,
                     render_mode="shared_ref" if owner else "inline",
                     confirmed_test_codes=link["confirmed_test_codes"])
        if owner:
            state["shared_from"] = owner

    def _instruction_keys(self, data):
        optional = ("confirmed_discharge_reference_weight", "confirmed_weight_contact_criteria")
        return tuple(dict.fromkeys([*self.instruction_policy.get("data_keys", []),
                                    *(key for key in optional if key in data)]))

    def _confirmed_instructions(self, data, facts, present, blocked):
        keys = self._instruction_keys(data)
        if data.get("confirmed_followup_appointments") == [] and facts.get("confirmed_followup_appointments") is True:
            present = present | {"confirmed_followup_appointments"}
        keep_unknown = self.instruction_policy.get("preserve_unknown") is True
        return {
            key: deepcopy(data[key]) if key in present and facts.get(key) is True and key not in blocked else None
            for key in keys if key in present or keep_unknown
        }

    def _collect_topic_queries(self, plan, selected, module, facts, conflicts, enabled,
                               needs, direct_covered, queries, current, withheld):
        topics = {}
        if not queries or needs is None:
            raise ValueError("Topical queries require declared module evidence requirements")
        for query in queries:
            topic = query["topic"]
            ids = _ids(query["required_evidence_ids"])
            if (not isinstance(topic, str) or not topic or topic in topics
                    or not 1 <= len(ids) <= 2 or not set(ids) <= set(needs)
                    or not isinstance(query["query"], str) or not query["query"].strip()):
                raise ValueError("Invalid topical query or evidence requirements")
            topics[topic] = dict(query, required_evidence_ids=ids)

        searches = []
        for topic, details in topics.items():
            ids = details["required_evidence_ids"]
            covered = {entry["knowledge_id"] for entry in current}
            if set(ids) <= covered:
                status = "direct_lookup_sufficient" if set(ids) <= direct_covered else "already_covered"
            else:
                status = self._collect_rag(
                    plan, selected, module, facts, conflicts, enabled, False, ids,
                    direct_covered, details["query"], current, withheld, required_only=True)
            searches.append({"topic": topic, "status": status, "required_evidence_ids": ids})
        return searches

    def _collect_rag(self, plan, selected, module, facts, conflicts, enabled, sufficient,
                     needs, direct_covered, query, current, withheld, *, required_only=False):
        if not enabled or not self._module_allowed(module, rag=True):
            return "approval_or_runtime_blocked"
        if sufficient is True:
            return "direct_lookup_sufficient"
        if selected.get("rag_allowed_by_module_policy") is not True or module["retrieval"]["rag_allowed_after_approval"] is not True:
            return "module_search_disabled"
        if sufficient is None:
            return "direct_lookup_sufficiency_unconfirmed"
        rows = {}
        for kid in _ids(selected["rag_candidate_ids"]):
            if kid in direct_covered:
                continue
            row, reason = self._catalog_row(kid, module, "rag_detail", facts, conflicts)
            if row is not None:
                rows[kid] = row
            else:
                withheld.append({"knowledge_id": kid, "reason": reason})
        if not rows:
            return "no_approved_applicable_candidates"
        already_covered = {entry["knowledge_id"] for entry in current}
        if required_only and not (set(needs) - already_covered).intersection(rows):
            return "no_approved_required_evidence"
        return self._search_rag(plan, selected, module["id"], facts, needs, query, current,
                                withheld, rows, required_only=required_only)

    def _search_rag(self, plan, selected, mid, facts, needs, query, current, withheld,
                    rows, *, required_only=False):
        if not isinstance(query, str) or not query.strip() or self.retriever is None:
            return "query_or_retriever_missing"

        scoped = dict(plan, selected=[dict(selected, rag_candidate_ids=list(rows))],
                      conditional_food_preparation=rows.get("KN_079", {}).get("conditional_food_preparation") is True)
        already_covered = {entry["knowledge_id"] for entry in current}
        def search(top_k):
            return self.retriever.search(scoped, mid, query, confirmed_facts=facts,
                                         direct_sufficient=False, top_k=top_k)

        result = search(1)
        if result["status"] != "ok":
            return result["reason"]
        if not result["hits"]:
            return "no_verified_search_hits"
        try:
            metadata = json.loads((self.retriever.index_dir / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "index_metadata_unavailable"
        if not isinstance(metadata, list) or any(not isinstance(chunk, dict) for chunk in metadata):
            return "index_metadata_unavailable"
        def verified(hit):
            entry, reason = self._resolve_hit(hit, rows, metadata, mid, facts)
            if entry is None:
                kid = hit.get("knowledge_id") if isinstance(hit, dict) else None
                withheld.append({"knowledge_id": kid if isinstance(kid, str) else None, "reason": reason})
            return entry

        initial_count = len(current)
        first_hit = result["hits"][0]
        first = verified(first_hit)
        if (first is not None and first["knowledge_id"] not in already_covered
                and (not required_only or first["knowledge_id"] in needs)):
            current.append(first)

        first_id = first_hit.get("knowledge_id") if isinstance(first_hit, dict) else None
        if not isinstance(first_id, str):
            first_id = None
        remaining = set(needs or ()) - {entry["knowledge_id"] for entry in current}
        if remaining.intersection(rows.keys() - {first_id}) and len(rows) > 1:
            expanded = search(2)
            hits = expanded.get("hits", [])
            if (expanded["status"] == "ok" and len(hits) == 2 and isinstance(hits[0], dict)
                    and hits[0].get("knowledge_id") == first_id):
                second = verified(hits[1])
                if second is not None and second["knowledge_id"] in remaining:
                    key = self.knowledge[second["knowledge_id"]]["deduplication"]["canonical_render_key"]
                    if all(self.knowledge[entry["knowledge_id"]]["deduplication"]["canonical_render_key"] != key
                           for entry in current):
                        current.append(second)
        return "matched" if len(current) > initial_count else "no_verified_search_hits"
