"""Search approved patient-education rows from one selected planner module."""

from copy import deepcopy
import json
import math
from pathlib import Path

if __package__:
    from .build_patient_education_index import (
        BGE_CONFIG, BGE_OUTPUT, DEFAULT_OUTPUT, DenseEncoder, _approved_sources, _permits_ingestion,
    )
    from .education_planner import EXECUTION_BARRIERS, MODULE_CONFIRMATIONS, _allows_ckd_history, _requirements, _unmet_groups
else:
    from build_patient_education_index import (
        BGE_CONFIG, BGE_OUTPUT, DEFAULT_OUTPUT, DenseEncoder, _approved_sources, _permits_ingestion,
    )
    from education_planner import EXECUTION_BARRIERS, MODULE_CONFIRMATIONS, _allows_ckd_history, _requirements, _unmet_groups


def _result(status, reason, hits=()):
    return {"status": status, "reason": reason, "hits": list(hits)}


def _runtime_approved(row):
    return (
        _permits_ingestion(row)
        and row.get("embedding_enabled") is True
        and row.get("review_status") == "approved"
        and row.get("runtime_use_enabled") is True
        and _approved_sources(row)
        and all(source.get("runtime_use_enabled") is True for source in row["source_records"])
    )


def _applicable(row, module_id, facts, *, confirmation_groups=None, conditional_food_preparation=False):
    if (
        not isinstance(row.get("module_ids"), list)
        or module_id not in row["module_ids"]
        or not isinstance(row.get("module_applicability"), dict)
    ):
        return False
    prevention = conditional_food_preparation and module_id == "EDU_11b" and row.get("knowledge_id") == "KN_079"
    for applicability in (row.get("applicability"), row["module_applicability"].get(module_id)):
        if not isinstance(applicability, dict):
            return False
        for key in ("all_of", "any_of"):
            conditions = applicability.get(key, [])
            if not isinstance(conditions, list) or any(
                    not isinstance(condition, str) or not condition for condition in conditions):
                return False
        requirements = _requirements(applicability)
        if prevention:
            # Recheck confirmed diet scope below, without the historic preparation barrier.
            requirements = (group for group in requirements
                            if group not in {("confirmed_food_preparation_barrier",),
                                             ("confirmed_diet_plan",), EXECUTION_BARRIERS})
        if _unmet_groups(facts, requirements):
            return False
    if prevention:
        return facts.get("confirmed_heart_failure") is True and any(
            facts.get(key) is True for key in ("confirmed_diet_plan", "confirmed_diet_instructions"))
    groups = MODULE_CONFIRMATIONS.get(module_id, ()) if confirmation_groups is None else confirmation_groups
    if module_id == "EDU_09b" and facts.get("confirmed_ckd") is not True:
        if (facts.get("confirmed_ckd") is False or not _allows_ckd_history(row["module_applicability"][module_id])
                or not _allows_ckd_history(row["applicability"])):
            return False
        if confirmation_groups is None:
            groups = (("ckd_history_counseling",),)
    return not _unmet_groups(facts, groups)


def _citations(row):
    sources = {source["id"]: source for source in row["source_records"]}
    result = []
    seen = set()
    for ref in row["evidence_refs"]:
        sid = ref["source_id"]
        key = sid, json.dumps(ref["locator"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append({"source_id": sid, "document": sources[sid].get("document"),
                           "official_url": sources[sid].get("official_url"),
                           "locator": deepcopy(ref["locator"])})
    return result


class PatientEducationRetriever:
    """Use the existing documents.faiss and metadata.json index pair."""

    def __init__(self, index_dir=None, *, encoder="bge-m3", device=None):
        if encoder not in ("bge-m3", "e5"):
            raise ValueError(f"Unknown encoder: {encoder}")
        if index_dir is None:
            index_dir = BGE_OUTPUT if encoder == "bge-m3" else DEFAULT_OUTPUT
        self.index_dir = Path(index_dir)
        self.encoder = encoder
        self.device = device
        self._embedder = None

    def _encode_query(self, query):
        if self._embedder is None:
            self._embedder = DenseEncoder(self.encoder, self.device)
        return self._embedder.encode([query], documents=False)

    def _manifest_error(self, chunk_count):
        path = self.index_dir / "manifest.json"
        if not path.exists():
            return None if self.encoder == "e5" else "missing_index_manifest"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "invalid_index_manifest"
        if not isinstance(manifest, dict):
            return "invalid_index_manifest"
        if manifest.get("purpose") == "internal_education_only" or manifest.get("internal_education_approved") is True:
            return "index_internal_only"
        if (self.encoder != "bge-m3" or manifest.get("format_version") != 1
                or manifest.get("encoder") != BGE_CONFIG
                or manifest.get("purpose") != "approved_retrieval"
                or manifest.get("internal_education_approved") is not False
                or manifest.get("patient_release_enabled") is not False
                or manifest.get("source_licensing_status") != "approved_for_AI_ingestion"
                or manifest.get("medical_review_status") != "approved"
                or manifest.get("chunk_count") != chunk_count):
            return "incompatible_index_manifest"
        return None

    def search(self, plan, module_id, query, *, confirmed_facts=None, direct_sufficient=None, top_k=1):
        """Pass v4 confirmed condition flags and a query made from confirmed education concepts.

        When the module has direct candidates, the caller must establish that
        direct lookup is insufficient before the retriever can run.
        """
        if not isinstance(plan, dict) or not isinstance(plan.get("selected"), list):
            return _result("failed", "invalid_plan")
        modules = [row for row in plan["selected"] if isinstance(row, dict) and row.get("module_id") == module_id]
        if not modules:
            return _result("skipped", "module_not_selected")
        if len(modules) != 1:
            return _result("failed", "invalid_plan")
        row = modules[0]
        if direct_sufficient is True:
            return _result("skipped", "direct_lookup_sufficient")
        if (
            plan.get("rag_search_enabled") is not True
            or plan.get("runtime_use_enabled") is not True
            or plan.get("status") == "offline_candidates_only"
        ):
            return _result("skipped", "plan_search_disabled")
        if row.get("rag_allowed_by_module_policy") is not True:
            return _result("skipped", "module_search_disabled")
        if direct_sufficient is not None and direct_sufficient is not False:
            return _result("failed", "invalid_direct_lookup_decision")
        direct_ids = row.get("direct_candidate_ids")
        if not isinstance(direct_ids, list) or any(not isinstance(kid, str) or not kid for kid in direct_ids):
            return _result("failed", "invalid_candidates")
        if direct_ids and direct_sufficient is not False:
            return _result("skipped", "direct_lookup_sufficiency_unconfirmed")
        candidates = row.get("rag_candidate_ids")
        if not isinstance(candidates, list) or any(not isinstance(kid, str) or not kid for kid in candidates):
            return _result("failed", "invalid_candidates")
        allowed = set(candidates) - set(direct_ids) - {"KN_042"}
        if not allowed:
            return _result("skipped", "no_rag_candidates")
        if not isinstance(query, str) or not query.strip() or type(top_k) is not int or top_k < 1:
            return _result("failed", "invalid_query_or_top_k")
        facts = {} if confirmed_facts is None else confirmed_facts
        if not isinstance(facts, dict) or any(value is not None and type(value) is not bool for value in facts.values()):
            return _result("failed", "invalid_confirmed_facts")

        try:
            metadata = json.loads((self.index_dir / "metadata.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return _result("unavailable", "index_not_found")
        except (OSError, ValueError):
            return _result("failed", "invalid_index_metadata")
        if not isinstance(metadata, list) or any(not isinstance(item, dict) for item in metadata):
            return _result("failed", "invalid_index_metadata")
        chunk_ids = [item.get("chunk_id") for item in metadata]
        if any(not isinstance(cid, str) or not cid for cid in chunk_ids) or len(set(chunk_ids)) != len(chunk_ids):
            return _result("failed", "invalid_index_metadata")
        manifest_error = self._manifest_error(len(metadata))
        if manifest_error:
            return _result("failed", manifest_error)

        eligible = [
            i for i, item in enumerate(metadata)
            if isinstance(item.get("knowledge_id"), str) and item["knowledge_id"] in allowed
            and item.get("review_only_conflict_record") is not True
            and item.get("patient_generation_allowed_after_review") is not False
            and item.get("intended_retrieval_audience") != "clinician_review_only"
            and _runtime_approved(item) and _applicable(item, module_id, facts)
        ]
        if not eligible:
            return _result("skipped", "no_approved_applicable_candidates")

        try:
            hits = self._search_index(query.strip(), metadata, eligible, top_k)
        except FileNotFoundError:
            return _result("unavailable", "index_not_found")
        except Exception:
            return _result("failed", "search_failed")
        return _result("ok", "matched", hits) if hits else _result("unavailable", "no_search_hits")

    def _search_index(self, query, metadata, eligible, top_k):
        import faiss
        import numpy as np

        index_file = self.index_dir / "documents.faiss"
        if not index_file.is_file():
            raise FileNotFoundError(index_file)
        index = faiss.read_index(str(index_file))
        if (not isinstance(index, faiss.IndexFlatIP) or index.ntotal != len(metadata)
                or (self.encoder == "bge-m3" and index.d != BGE_CONFIG["dimension"])):
            raise ValueError("Index and metadata do not match")
        vector = np.ascontiguousarray(self._encode_query(query), dtype=np.float32)
        if (vector.shape != (1, index.d) or not np.isfinite(vector).all()
                or not np.isclose(np.linalg.norm(vector), 1)):
            raise ValueError("Invalid normalized query embedding")
        selector = faiss.IDSelectorBatch(np.asarray(eligible, dtype=np.int64))
        scores, indices = index.search(vector, len(eligible), params=faiss.SearchParameters(sel=selector))
        eligible_set = set(eligible)
        ranked = []
        for row, score in zip(indices[0], scores[0]):
            if row == -1:
                continue
            if int(row) not in eligible_set or not math.isfinite(score):
                raise ValueError("Invalid FAISS result")
            ranked.append((int(row), float(score)))

        hits, seen = [], set()
        for row, score in sorted(ranked, key=lambda pair: (-pair[1], pair[0])):
            item = metadata[row]
            kid = item["knowledge_id"]
            if kid in seen:
                continue
            seen.add(kid)
            hits.append({"knowledge_id": kid, "similarity": score, "sources": _citations(item)})
            if len(hits) == top_k:
                break
        return hits
