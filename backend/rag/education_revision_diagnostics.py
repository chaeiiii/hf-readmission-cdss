"""Safe, request-scoped metrics for education revisions."""

from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from hashlib import sha256
import re
from time import perf_counter
from uuid import UUID, uuid4


_SAFE_CODES = frozenset("""
invalid_request_body access_denied revision_disabled revision_authentication_failed
invalid_revision_request invalid_revision_edit invalid_generation_request education_generation_busy
invalid_initial_revision_binding initial_revision_state_id_mismatch
revision_artifact_or_scope_changed education_revision_failed revision_state_verification_failed
invalid_revision_state invalid_revision_signature unsupported_revision_state_schema revision_state_secret_missing
invalid_revision_encounter invalid_revision_guide_id invalid_revision_base_version invalid_revision_artifact_hashes
invalid_revision_json invalid_revision_validation_snapshot
invalid_normalized_generation_inputs normalized_generation_encounter_mismatch
revision_subject_id_mismatch revision_hadm_id_mismatch revision_guide_id_mismatch revision_base_version_mismatch
revision_generation_input_sha256_mismatch revision_artifact_hashes_mismatch
invalid_revision_mode invalid_revision_target revision_target_locked invalid_revision_component
revision_context_mismatch revision_unchanged revision_protected_education_content
revision_manual_source_content_changed manual_medication_instruction_blocked manual_medication_instruction_needs_review
empty_revision_body empty_revision_instruction revision_llm_unavailable revision_llm_failed
invalid_revision_llm_response invalid_revision_prompt_variant revision_candidate_failed
revision_baseline_rules_or_evidence_failed revision_baseline_semantic_validation_failed revision_baseline_review_failed
revision_rule_validation_failed revision_semantic_validation_failed revision_objective_inclusion_not_verified
revision_source_preservation_not_verified revision_required_objective_regressed revision_objective_ledger_changed
revision_target_removed revision_review_changed_draft revision_target_not_independently_displayed
revision_delete_unverified revision_delete_evidence_changed revision_delete_required_objective
revision_review_or_response_failed non_target_content_withheld
unbound_medication_mention prohibited_instruction model_supplied_numeric_instruction model_supplied_medication_change
confirmed_test_binding_mismatch unconfirmed_test_plan unconfirmed_appointment unconfirmed_diagnosis
unapproved_evidence unapproved_source evidence_content_mismatch evidence_content_or_source_changed
evidence_source_mismatch evidence_support_scope_mismatch missing_evidence missing_required_evidence
missing_or_conflicting_required_evidence knowledge_catalog_not_approved module_not_approved
invalid_context invalid_review_input untrusted_direct_revision_origin hybrid_content_or_binding_changed
objective_validation_changed confirmed_clinical_plan_changed global_constraints_changed module_constraints_changed
invalid_draft invalid_model_output invalid_model_evidence missing_model_evidence missing_model_section
legacy_rule_error legacy_rule_warning required_content_missing required_evidence_missing
objective_inclusion_not_verified source_preservation_not_verified semantic_not_run semantic_evaluation_failed
semantic_not_supported semantic_partially_supported semantic_insufficient_evidence
invalid_objective_quote invalid_objective_mentions_type objective_quote_not_in_draft objective_evidence_not_supported
unknown_objective_id objective_test_binding_mismatch llm_call_failed invalid_response_json duplicate_response_json_key
missing_or_invalid_evidence_verdict invalid_supported_evidence_ids invalid_evidence_assessments invalid_verdict
missing_or_invalid_supported_evidence_ids_field missing_or_invalid_verdict_field prompt_construction_failed
""".split())
_CATEGORY = r"EDU_(?:0[1-9]|1[01]|EXT_\d{3,})"
_BLOCK = re.compile(
    rf"{_CATEGORY}\.(?:(?:medication|appointment|test|education)\.\d{{1,4}}"
    rf"|(?:{_CATEGORY}[a-z]?|EDU_SHARED_LAB_\d{{2}})\.\d{{1,4}}"
    r"|test_education\.(?:serum_creatinine|bun|egfr|serum_sodium|serum_potassium|serum_albumin|cmp|uacr|digoxin_level)"
    r"|(?:followup_appointments|followup_tests|discharge_medications|confirmed_discharge_reference_weight"
    r"|confirmed_weight_contact_criteria|confirmed_contact_information|confirmed_diet_instructions"
    r"|confirmed_fluid_instructions|confirmed_activity_instructions))"
)


def safe_reason(value):
    return value if isinstance(value, str) and value in _SAFE_CODES else "unclassified_rejection"


def _uuid(value):
    try:
        if isinstance(value, str) and len(value) == 36:
            normalized = str(UUID(value))
            return normalized if normalized == value.lower() else None
    except ValueError:
        return None


def _guide(value):
    if not isinstance(value, str) or not value:
        return None
    if re.fullmatch(r"[0-9]{1,20}|(?:REVISION-V[0-9]{1,4}|PROMPT-COMPARE)-D[0-9]{3}", value):
        return value
    return _uuid(value) or "sha256:" + sha256(value.encode("utf-8")).hexdigest()[:16]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def measure(trace, name):
    return trace.measure(name) if trace is not None else nullcontext()


class RevisionDiagnostics:
    def __init__(self, correlation_id=None):
        self.request_id = str(uuid4())
        self.correlation_id = _uuid(correlation_id)
        self.started_at = _now()
        self.started = perf_counter()
        self.metadata = {}
        self.steps = {}
        self.review_details = {}
        self.failure_stage = self.reason = None

    def capture(self, guide_id, payload=None):
        self.metadata["guide_id"] = _guide(guide_id)
        if not isinstance(payload, dict):
            return
        version, target, edit = (payload.get(key) for key in ("base_version", "target", "edit"))
        if type(version) is int and 0 <= version < 10**12:
            self.metadata["base_version"] = version
        if isinstance(edit, dict) and edit.get("mode") in ("ai", "direct", "delete"):
            self.metadata["mode"] = edit["mode"]
        if isinstance(target, dict):
            category, block, idx = (target.get(key) for key in ("category_id", "block_id", "line_index"))
            if isinstance(category, str) and re.fullmatch(_CATEGORY, category):
                self.metadata["category_id"] = category
            if isinstance(block, str) and _BLOCK.fullmatch(block):
                self.metadata["block_id"] = block
            if type(idx) is int and 0 <= idx < 10**6:
                self.metadata["line_index"] = idx

    @contextmanager
    def measure(self, name):
        step = self.steps.setdefault(name, {"calls": 0, "elapsed_ms": 0.0})
        step["calls"] += 1
        start = perf_counter()
        try:
            yield
        finally:
            step["elapsed_ms"] += (perf_counter() - start) * 1000

    def fail(self, reason, stage):
        if self.reason is None:
            self.reason, self.failure_stage = safe_reason(reason), stage

    def record_review(self, stage, review, diagnostics):
        rule_codes = {safe_reason(row.get("code")) for row in review.get("rule_validation", {}).get("issues", [])}
        diagnostic_codes = {safe_reason(row.get("reason")) for row in diagnostics}
        failure_codes = {safe_reason(row.get("reason")) for row in review.get("revised_direct_failures", [])}
        outcomes = {}
        for row in review.get("objective_validation", []):
            code = row.get("outcome")
            if code in ("supported_inclusion", "not_applicable", "inclusion_not_verified",
                        "required_content_missing", "optional_content_omitted", "evidence_withheld",
                        "insufficient_evidence", "medical_review_hold", "generation_blocked",
                        "optional_content_omitted_context_budget"):
                outcomes[code] = outcomes.get(code, 0) + 1
        self.review_details[stage] = {"rule_codes": sorted(rule_codes), "diagnostic_codes": sorted(diagnostic_codes),
                                      "direct_failure_codes": sorted(failure_codes), "objective_outcomes": outcomes}

    def event(self, status_code):
        steps = {key: dict(row, elapsed_ms=round(row["elapsed_ms"], 3)) for key, row in self.steps.items()}
        def model_calls(name):
            return steps.get(name, {}).get("calls", 0)
        return {"event": "education_revision", "request_id": self.request_id,
                "correlation_id": self.correlation_id, **self.metadata,
                "started_at": self.started_at, "finished_at": _now(),
                "http_status": status_code, "reason": self.reason, "failure_stage": self.failure_stage,
                "elapsed_ms": round((perf_counter() - self.started) * 1000, 3), "stages": steps,
                "generator_llm_calls": model_calls("generator_llm"), "reviewer_llm_calls": model_calls("reviewer_llm"),
                "llm_calls": model_calls("generator_llm") + model_calls("reviewer_llm"),
                "review_details": self.review_details}


class RevisionModelMetrics:
    def __init__(self, client, trace, stage):
        self.client, self.trace, self.stage = client, trace, stage

    def generate(self, prompt):
        with self.trace.measure(self.stage):
            return self.client.generate(prompt)
