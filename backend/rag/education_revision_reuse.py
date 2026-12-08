"""Conservative, server-derived eligibility for signed revision review reuse.

Call only after signature verification and fresh whole-draft rule/evidence checks.
Mutable model tags intentionally cannot populate or consume this cache.
Set HEARTLINK_REVISION_REUSE_ENABLED=1 to opt in; it is off by default.
"""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import time


MAX_AGE_SECONDS = 3600


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                             allow_nan=False).encode()).hexdigest()


def fingerprint(generator, context, model):
    identity = getattr(model, "model", None)
    if not isinstance(identity, str) or not re.fullmatch(r"(?:[^\s]+@)?sha256:[0-9a-f]{64}", identity):
        return None
    policy_files = ("education_revision.py", "education_revision_reuse.py", "education_guide_review.py",
                    "education_guide_generator.py", "education_revision_state.py", "patient_guide_validator.py",
                    "education_context_builder.py", "education_planner.py", "education_evidence_planner.py",
                    "education_guide_composition.py", "evaluate_rag_grounding.py", "llm_client.py")
    policy = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in policy_files}
    catalog = generator.catalog
    budget = getattr(model, "context_budget", None)
    options = ({name: getattr(budget, name) for name in ("num_ctx", "num_predict", "safety_margin_tokens")}
               if budget is not None and type(getattr(budget, "num_ctx", None)) is int else None)
    return _digest({"context": context, "modules": catalog.modules, "knowledge": catalog.knowledge,
                    "sources": catalog.sources, "constraints": catalog.global_constraints,
                    "instruction_policy": catalog.instruction_policy,
                    "policy": policy, "model": identity, "options": options})


def reusable(snapshot, draft, context, origin, key):
    if os.environ.get("HEARTLINK_REVISION_REUSE_ENABLED", "0") != "1":
        return False, "disabled"
    meta = snapshot.get("reuse_metadata", {})
    if key is None or not isinstance(meta, dict) or meta.get("fingerprint") != key:
        return False, "identity_or_context_changed"
    stamp = meta.get("verified_at")
    if type(stamp) not in (int, float) or not 0 <= time() - stamp <= MAX_AGE_SECONDS:
        return False, "expired"
    if meta.get("draft_sha256") != _digest(draft) or snapshot.get("pending_manual_components"):
        return False, "draft_or_pending_manual"
    semantic = snapshot.get("semantic_validation", {})
    if semantic.get("status") not in {"assisted_support", "not_applicable"}:
        return False, "semantic_incomplete"
    checks = semantic.get("sections", [])
    if len(checks) != len(draft["sections"]) or len({c["module_id"] for c in checks}) != len(checks):
        return False, "coverage_incomplete"
    by_id = {c["module_id"]: c for c in checks}
    for section in draft["sections"]:
        check = by_id.get(section["module_id"], {})
        if check.get("verdict") != "supported" or check.get("invalid_objective_ids"):
            return False, "semantic_incomplete"
        for part in section.get("components", []):
            kid = part["knowledge_id"]
            if part["method"] == "direct" and "body_origin" not in part:
                if check.get("verified_direct", {}).get(kid) != part["text"]:
                    return False, "coverage_incomplete"
            elif (check.get("rag_assessments", {}) | check.get("revised_direct_assessments", {})).get(kid) != "supported":
                return False, "semantic_incomplete"
    objectives = snapshot.get("objective_validation", [])
    if {r["objective_id"] for r in objectives} != {r["objective_id"] for r in draft.get("objective_validation", [])}:
        return False, "objective_coverage_changed"
    for row in objectives:
        allowed = {"supported_inclusion", "not_applicable"}
        if row["kind"] == "optional":
            allowed |= {"optional_content_omitted", "optional_content_omitted_context_budget"}
        if row.get("outcome") not in allowed:
            return False, "objectives_incomplete"
        # A cross-module dependency requires the established full review path.
        owner, declared = row.get("rendered_in"), row.get("module_id")
        if owner and declared and owner != declared and origin["module_id"] in (owner, declared):
            return False, "shared_objective"
    return True, "eligible"


def restore_review(rules, snapshot):
    result = deepcopy(rules)
    result.update({key: deepcopy(snapshot[key]) for key in
                   ("semantic_validation", "objective_validation", "priority_education") if key in snapshot})
    return result


def attach_metadata(review, key, prior=None):
    if key is not None:
        # Reuse does not renew the age of unchanged semantic assessments.
        stamp = prior["verified_at"] if prior else time()
        review["reuse_metadata"] = {"fingerprint": key, "verified_at": stamp,
                                    "draft_sha256": _digest(review["draft"])}
