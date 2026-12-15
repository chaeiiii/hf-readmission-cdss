"""Conservative, server-derived eligibility for signed revision review reuse.

Call only after signature verification and fresh whole-draft rule/evidence checks.
Model calls keep their tag; only server-resolved digests identify cached reviews.
Set HEARTLINK_REVISION_REUSE_ENABLED=1 to opt in; it is off by default.
"""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from time import time

if __package__:
    from .llm_client import normalize_model_digest
else:
    from llm_client import normalize_model_digest


MAX_AGE_SECONDS = 3600


class ModelIdentityGuard:
    """Request-local identity checks, including every model call's failure path.

    Lookup failures are sticky: full validation may continue, but cannot mint
    reusable metadata. A changed identity can never produce an adopted result.
    """

    def __init__(self, client):
        self.client = client
        self.model = getattr(client, "model", None)
        self.base_url = getattr(client, "base_url", None)
        self.context_budget = getattr(client, "context_budget", None)
        self.reference_digest = None
        self.unavailable = self.changed = self.require_verified = False
        self.check()

    @property
    def verified_digest(self):
        return None if self.unavailable or self.changed else self.reference_digest

    def check(self):
        try:
            digest = normalize_model_digest(self.client.get_model_digest())
        except Exception:
            digest = None
        if digest is None:
            self.unavailable = True
        elif self.reference_digest is None:
            self.reference_digest = digest
        elif digest != self.reference_digest:
            self.changed = True
        if self.model != getattr(self.client, "model", None) or self.base_url != getattr(self.client, "base_url", None):
            self.changed = True

    def _assert_identity(self):
        if self.changed or self.require_verified and self.verified_digest is None:
            raise RuntimeError("revision_model_identity_unverified")

    def _guarded_call(self, method, *args, **kwargs):
        self.check()
        self._assert_identity()
        try:
            result = method(*args, **kwargs)
        finally:
            self.check()
        self._assert_identity()
        return result

    def generate(self, prompt, **kwargs):
        return self._guarded_call(
            self.client.generate, prompt, **kwargs
        )


class GenerationIdentityGuard(ModelIdentityGuard):
    """Preserve generation metrics while tracking model identity."""

    def generate_with_metrics(self, prompt, **kwargs):
        return self._guarded_call(
            self.client.generate_with_metrics, prompt, **kwargs
        )


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                             allow_nan=False).encode()).hexdigest()


def fingerprint(generator, context, model):
    if not isinstance(model, ModelIdentityGuard) or model.verified_digest is None:
        return None
    identity = {"tag": model.model, "digest": model.verified_digest,
                "server": model.base_url if isinstance(model.base_url, str) else None}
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


def reusable(snapshot, draft, key):
    if os.environ.get("HEARTLINK_REVISION_REUSE_ENABLED", "0") != "1":
        return False, "disabled"
    meta = snapshot.get("reuse_metadata", {})
    if key is None or not isinstance(meta, dict) or meta.get("fingerprint") != key:
        return False, "identity_or_context_changed"
    stamp = meta.get("verified_at")
    if type(stamp) not in (int, float) or not 0 <= time() - stamp <= MAX_AGE_SECONDS:
        return False, "expired"
    if meta.get("draft_sha256") != _digest(draft):
        return False, "draft_or_pending_manual"
    return verified_coverage(snapshot, draft, allow_pending=True)


def verified_coverage(snapshot, draft, *, allow_pending=False):
    """Check signed review coverage after live rule and evidence validation."""
    pending = {(row["module_id"], row["knowledge_id"]) for row in snapshot.get("pending_manual_components", [])}
    if pending and not allow_pending:
        return False, "draft_or_pending_manual"
    if pending and not pending <= {(section["module_id"], part["knowledge_id"])
                                   for section in draft["sections"] for part in section.get("components", [])
                                   if part.get("body_origin") == "manual_revision" or part["method"] == "rag"}:
        return False, "coverage_incomplete"
    semantic = snapshot.get("semantic_validation", {})
    if semantic.get("status") not in ({"not_run"} if pending else {"assisted_support", "not_applicable"}):
        return False, "semantic_incomplete"
    checks = semantic.get("sections", [])
    if len(checks) != len(draft["sections"]) or len({c["module_id"] for c in checks}) != len(checks):
        return False, "coverage_incomplete"
    by_id = {c["module_id"]: c for c in checks}
    for section in draft["sections"]:
        check = by_id.get(section["module_id"], {})
        mid = section["module_id"]
        expected = "not_run" if any(owner == mid for owner, _ in pending) else "supported"
        if check.get("verdict") != expected or check.get("invalid_objective_ids"):
            return False, "semantic_incomplete"
        for part in section.get("components", []):
            kid = part["knowledge_id"]
            if (mid, kid) in pending:
                if kid in check.get("supported_evidence_ids", []) or (
                        check.get("rag_assessments", {}) | check.get("revised_direct_assessments", {})).get(kid) != "not_run":
                    return False, "semantic_incomplete"
                continue
            if part["method"] == "direct" and "body_origin" not in part:
                if check.get("verified_direct", {}).get(kid) != part["text"]:
                    return False, "coverage_incomplete"
            elif (check.get("rag_assessments", {}) | check.get("revised_direct_assessments", {})).get(kid) != "supported":
                return False, "semantic_incomplete"
    objectives = snapshot.get("objective_validation", [])
    draft_rows = draft.get("objective_validation", [])
    draft_objectives = {r["objective_id"]: r for r in draft_rows}
    if (len(objectives) != len(draft_objectives) or len(draft_rows) != len(draft_objectives)
            or {r["objective_id"] for r in objectives} != draft_objectives.keys()):
        return False, "objective_coverage_changed"
    deleted = {(row["module_id"], row["knowledge_id"]) for row in snapshot.get("deleted_components", [])}
    for row in objectives:
        source = draft_objectives[row["objective_id"]]
        if any(row.get(field) != source.get(field) for field in (
                "module_id", "kind", "knowledge_id", "evidence_key", "rendered_in", "evidence_status",
                "confirmed_test_codes", "confirmed_tests", "medical_review_required")):
            return False, "objective_coverage_changed"
        if (row.get("rendered_in"), row.get("knowledge_id")) in pending and row.get("outcome") == "inclusion_not_verified":
            continue
        allowed = {"supported_inclusion", "not_applicable"}
        if row["kind"] == "optional":
            allowed |= {"optional_content_omitted", "optional_content_omitted_context_budget"}
        if (row.get("rendered_in"), row.get("knowledge_id")) in deleted:
            allowed.add("required_content_missing")
        if row.get("outcome") not in allowed:
            return False, "objectives_incomplete"
    return True, "pending_manual" if pending else "eligible"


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


def retain_metadata_for_unchanged(review, snapshot, baseline):
    prior = snapshot.get("reuse_metadata", {})
    if prior.get("draft_sha256") == _digest(baseline) and type(prior.get("verified_at")) in (int, float):
        attach_metadata(review, prior.get("fingerprint"), prior)
