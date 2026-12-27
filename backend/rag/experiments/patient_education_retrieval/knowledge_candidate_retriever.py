"""Rank independently authorized catalog candidates without a persisted index."""

import json

from prepare_knowledge_v5 import digest
from build_patient_education_index import DenseEncoder
from education_evidence_planner import CODE_ONLY
from education_planner import (
    _education_module_allowed, _module_confirmation_groups, _module_knowledge_requirements, _requirements, _unmet_groups,
)
from rule_validator import confined_path, nonempty, strings
from run_demo001_education_experiment import OPERATIONS, SYNTHETIC_SCOPE


EDU_LIMIT = 5
KN_LIMIT = 10


def authorized_sources(record, catalog, baseline_hash, grants, source_root):
    """Require explicit v6 in-memory search and local LLM use, in addition to the v5 grants."""
    if record is None:
        return set()
    if (not isinstance(record, dict) or record.get("scope") != SYNTHETIC_SCOPE
            or record.get("knowledge_revision") != 6 or record.get("baseline_sha256") != baseline_hash
            or not isinstance(record.get("sources"), list)):
        raise ValueError("invalid_catalog_candidate_permissions")
    sources = {row["id"]: row for row in catalog["source_registry"]}
    seen, allowed = set(), set()
    for grant in record["sources"]:
        sid = grant.get("source_id") if isinstance(grant, dict) else None
        if not nonempty(sid) or sid in seen or sid not in sources:
            raise ValueError("invalid_catalog_candidate_source")
        seen.add(sid)
        operations = grant.get("operations")
        source = sources[sid]
        if (not nonempty(grant.get("permission_reference")) or not strings(operations)
                or not set(operations) <= {*OPERATIONS.values(), "local_llm_generation"}
                or not {"rag_search", "local_llm_generation"} <= set(operations)
                or grants.source_reason(sid, "rag_detail") is not None
                or not nonempty(grant.get("source_sha256")) or grant["source_sha256"] != source.get("source_sha256")):
            continue
        path = confined_path(source_root, source.get("local_path"))
        try:
            if path is not None and digest(path) == grant["source_sha256"]:
                allowed.add(sid)
        except OSError:
            continue
    return allowed


def references_allowed(refs, allowed):
    return (isinstance(refs, list) and bool(refs)
            and all(isinstance(ref, dict) and nonempty(ref.get("source_id"))
                    and ref["source_id"] in allowed and isinstance(ref.get("locator"), dict)
                    and bool(ref["locator"]) for ref in refs))


def snippets(*values, limit=320):
    return "\n".join(dict.fromkeys(value.strip() for value in values if nonempty(value)))[:limit]


class KnowledgeCandidateRetriever:
    def __init__(self, *, encoder=None, device=None):
        self.encoder = encoder
        self.device = device

    def search(self, rule, facts, catalog, granted_sources, grants, *, allowed_modes=tuple(OPERATIONS)):
        if not granted_sources:
            return [], []
        modules_by_id = {row["id"]: row for row in catalog["modules"]}
        knowledge = []
        for item in catalog["knowledge_items"]:
            mode = item.get("intended_use_after_approval")
            if (mode not in OPERATIONS
                    or not references_allowed(item.get("evidence_refs"), granted_sources)
                    or grants.item_reasons(item, mode)):
                continue
            owner = item["canonical_owner_module_id"]
            owner_scope = modules_by_id.get(owner, {}).get("content_ownership", {}).get("scope")
            content = snippets(item.get("candidate_patient_education_text"), item.get("candidate_knowledge_summary_ko"))
            knowledge.append({
                "id": item["id"], "title": item["title"], "content": content,
                "scope": {"owner": owner_scope, "knowledge": item.get("direct_lookup_support_scope") or item.get("limitations", [])},
                "applicability": item.get("applicability", {}), "module_id": owner, "lookup_mode": mode,
            })

        confirmed = dict.fromkeys(facts, True)
        modules = []
        for module in catalog["modules"]:
            mid = module["id"]
            applicability = module.get("applicability", {})
            rag_allowed = module.get("retrieval", {}).get("rag_allowed_after_approval") is True
            if (mid in CODE_ONLY or not _education_module_allowed(mid)
                    or module.get("runtime_use_enabled") is not False
                    or module.get("patient_release_enabled") is not False
                    or ("direct_lookup" not in allowed_modes and not rag_allowed)
                    or _unmet_groups(confirmed, (*_requirements(applicability), *_module_confirmation_groups(module)))):
                continue
            linkage = module.get("v4_knowledge_linkage", {})
            linked_ids = set(linkage.get("direct_lookup_candidate_knowledge_ids", ())) | set(
                linkage.get("rag_detail_candidate_knowledge_ids", ()))
            content = [row["content"] for row in knowledge if (row["module_id"] == mid or row["id"] in linked_ids)
                       and not _unmet_groups(confirmed, (*_requirements(row["applicability"]),
                                                          *_module_knowledge_requirements(module, row["id"], row)))]
            if references_allowed(module.get("sources"), granted_sources):
                content = [module.get("draft_education_text"), *content]
            if not any(nonempty(text) for text in content):
                continue
            modules.append({
                "id": mid, "title": module["title"], "content": snippets(*content),
                "scope": module.get("content_ownership", {}).get("scope", module["title"]),
                "applicability": applicability,
                "rag_allowed": rag_allowed,
            })

        rows = modules + knowledge
        if not rows:
            return [], []
        if self.encoder is None:
            self.encoder = DenseEncoder("bge-m3", device=self.device, local_files_only=True)
        query = {key: rule.get(key) for key in ("action", "action_object", "guide_category", "scope", "conditions")}
        query["excerpt"] = rule["source_span"]["text"]
        scores = self._scores(query, rows)
        ranked = [dict(row, similarity=float(score)) for row, score in zip(rows, scores)]
        ordering = lambda row: (-row["similarity"], row["id"])
        return (sorted(ranked[:len(modules)], key=ordering)[:EDU_LIMIT],
                sorted(ranked[len(modules):], key=ordering)[:KN_LIMIT])

    def _scores(self, query, rows):
        import numpy as np

        def encode(value):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

        vector = np.asarray(self.encoder.encode([encode(query)], documents=False), dtype=float)
        vectors = np.asarray(self.encoder.encode([encode(row) for row in rows], documents=True), dtype=float)
        if (vector.ndim != 2 or vector.shape[0] != 1 or vectors.shape != (len(rows), vector.shape[1])
                or not np.isfinite(vector).all() or not np.isfinite(vectors).all()):
            raise ValueError("invalid_candidate_embeddings")
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(vector)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("invalid_candidate_embedding_norm")
        return (vectors @ vector[0]) / norms
