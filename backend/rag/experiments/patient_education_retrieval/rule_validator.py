"""Validate instructor releases and independent v6 review evidence offline."""

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from run_demo001_education_experiment import OPERATIONS, SYNTHETIC_SCOPE


RULE_ID = re.compile(r"[A-Za-z0-9_-]+::R[0-9]{4}")
SHA256 = re.compile(r"[0-9a-f]{64}")
REVISION_METADATA = {"review", "provenance", "status"}
REQUIRED_FIELDS = {
    "rule_id", "guideline_id", "source_span", "action", "action_object",
    "action_object_concept_id", "method", "constraints", "purpose", "penalties",
    "deontic", "cor", "loe", "enforcement", "phase", "guide_category", "scope",
    "conditions", "exceptions", "exception_of", "is_contraindication", "status",
    "provenance",
}


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def matches(pattern, value):
    return isinstance(value, str) and bool(pattern.fullmatch(value))


def timestamp(value):
    if not nonempty(value):
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset() is not None
    except ValueError:
        return False


def strings(value):
    return isinstance(value, list) and all(nonempty(element) for element in value)


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def revision_digest(rule):
    return canonical_digest({key: value for key, value in rule.items() if key not in REVISION_METADATA})


def span_valid(span, guideline):
    return (
        isinstance(span, dict)
        and nonempty(span.get("section_id"))
        and span["section_id"].startswith(f"{guideline}::")
        and matches(SHA256, span.get("section_sha256"))
        and type(span.get("start")) is int and type(span.get("end")) is int
        and 0 <= span["start"] < span["end"]
        and nonempty(span.get("text"))
        and span["end"] - span["start"] == len(span["text"].encode("utf-8"))
    )


def index_records(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of rule records")
    records = {}
    for row in rows:
        key = row.get("rule_id") if isinstance(row, dict) else None
        if not matches(RULE_ID, key) or key in records:
            raise ValueError("Rule records require unique, fully qualified IDs")
        records[key] = row
    return records


class RuleValidator:
    def __init__(self, rulebase, release):
        self.rules = index_records(rulebase.get("rules"))
        self.released_rules = index_records(release.get("rules"))
        approvals = release.get("approvals")
        approvers = set()
        if isinstance(approvals, list):
            for entry in approvals:
                approver = entry.get("approver") if isinstance(entry, dict) else None
                if (isinstance(approver, dict) and approver.get("role") == "CLINICIAN"
                        and nonempty(approver.get("username")) and timestamp(entry.get("approved_at"))):
                    approvers.add(approver["username"])
        required = release.get("required_approvals")
        regression = release.get("regression")
        graph = rulebase.get("priority_graph")
        self.release_valid = (
            release.get("status") == "RELEASED"
            and nonempty(release.get("release_id"))
            and nonempty(release.get("version")) and release["version"] == rulebase.get("version")
            and matches(SHA256, release.get("rulebase_sha256"))
            and release["rulebase_sha256"] == rulebase.get("sha256")
            and self.rules.keys() == self.released_rules.keys()
            and type(required) is int and 0 < required <= len(approvers)
            and isinstance(regression, dict) and regression.get("blocking_reasons") == []
            and isinstance(graph, dict) and graph.get("unresolved_conflicts") == []
        )

    def validate(self, rule):
        """Return review reasons and the subset of conditions safely mapped to planner facts."""
        reasons = []
        rule_id = rule["rule_id"]
        fields = set(rule)
        guideline = rule.get("guideline_id")
        if (
            not REQUIRED_FIELDS <= fields <= REQUIRED_FIELDS | {"review"}
            or not nonempty(guideline) or rule_id.split("::")[0] != guideline
            or not all(nonempty(rule.get(key)) for key in (
                "action", "action_object", "deontic", "cor", "loe", "phase", "guide_category"
            ))
            or any(rule.get(key) is not None and not isinstance(rule[key], str)
                   for key in ("action_object_concept_id", "method", "purpose", "exception_of"))
            or not strings(rule.get("constraints")) or not strings(rule.get("exceptions"))
            or rule.get("penalties") is not None or type(rule.get("is_contraindication")) is not bool
            or rule.get("enforcement") not in ("HARD", "SOFT")
            or not self._provenance_valid(rule.get("provenance"))
        ):
            reasons.append("invalid_rule_fields")
        if not span_valid(rule.get("source_span"), guideline):
            reasons.append("invalid_source_span")
        review = rule.get("review")
        if (rule.get("status") != "APPROVED" or not isinstance(review, dict)
                or review.get("decision") != "APPROVE"
                or not nonempty(review.get("reviewed_by")) or not timestamp(review.get("reviewed_at"))
                or ("note" in review and not isinstance(review["note"], str))):
            reasons.append("rule_approval_missing")
        if not self.release_valid:
            reasons.append("release_approval_invalid")
        elif self.released_rules.get(rule_id, {}).get("revision_sha256") != revision_digest(rule):
            reasons.append("rule_revision_not_released")
        if (rule.get("phase") != "POST_DISCHARGE" or rule.get("deontic") != "CONSENSUS"
                or rule.get("cor") != "NONE" or rule.get("loe") != "NONE"
                or rule.get("enforcement") != "SOFT" or rule.get("is_contraindication") is not False):
            reasons.append("clinical_directive_requires_review")
        if rule.get("constraints") or rule.get("exceptions") or rule.get("exception_of") is not None:
            reasons.append("constraints_or_exceptions_require_review")
        scope = rule.get("scope")
        facts = ()
        if self._confirmed_hf_scope(scope, rule_id):
            facts = ("confirmed_heart_failure",)
        else:
            reasons.append("scope_mapping_unverified")
        if rule.get("conditions") is not None:
            reasons.append("condition_mapping_unverified")
        return tuple(reasons), facts

    @staticmethod
    def _provenance_valid(value):
        return (
            isinstance(value, dict)
            and set(value) == {"run_id", "prompt_version", "model", "attempt"}
            and all(nonempty(value[key]) for key in ("run_id", "prompt_version", "model"))
            and type(value["attempt"]) is int and value["attempt"] >= 1
        )

    @staticmethod
    def _confirmed_hf_scope(scope, rule_id):
        if not isinstance(scope, dict):
            return False
        value = scope.get("value")
        operator = scope.get("operator")
        return (
            set(scope) == {"atom_id", "concept_id", "source_phrase", "operator", "value",
                           "unit", "temporal", "tolerance", "hard"}
            and scope["atom_id"] == f"{rule_id}::s1"
            and scope["concept_id"] == "hf:HeartFailure"
            and scope["source_phrase"] in ("심부전", "심부전 환자")
            and (operator == "EQ" and value is True
                 or operator == "IN" and isinstance(value, list) and len(value) == 1 and value[0] is True)
            and all(scope[key] is None for key in ("unit", "temporal", "tolerance"))
            and type(scope["hard"]) is bool
        )


def verify_source(rule, authority, sources, mode, grants, source_root, review_root):
    """Check independently supplied permission and the exact local source span."""
    if not span_valid(rule.get("source_span"), rule.get("guideline_id")):
        raise ValueError("invalid_source_span")
    if not isinstance(authority, dict):
        raise ValueError("v6_source_permission_unverified")
    sid = authority.get("source_id")
    if not nonempty(sid) or sid not in sources:
        raise ValueError("source_mapping_unverified")
    source = sources[sid]
    operations = authority.get("operations")
    if (authority.get("scope") != SYNTHETIC_SCOPE or authority.get("knowledge_revision") != 6
            or authority.get("rule_id") != rule["rule_id"]
            or authority.get("rule_revision_sha256") != revision_digest(rule)
            or not matches(SHA256, authority.get("source_sha256"))
            or authority["source_sha256"] != source.get("source_sha256")
            or not nonempty(authority.get("permission_reference"))
            or not nonempty(authority.get("verified_by")) or not timestamp(authority.get("verified_at"))
            or not strings(operations)
            or not set(operations) <= {*OPERATIONS.values(), "local_llm_generation"}
            or not {OPERATIONS[mode], "local_llm_generation"} <= set(operations)):
        raise ValueError("v6_source_permission_unverified")
    if reason := grants.source_reason(sid, mode):
        raise ValueError(reason)
    span = rule["source_span"]
    locator = authority.get("locator")
    if not valid_locator(locator, span, source):
        raise ValueError("source_locator_unverified")
    source_path = confined_path(source_root, source.get("local_path"))
    section_path = confined_path(review_root, authority.get("section_path"))
    try:
        source_bytes = source_path.read_bytes() if source_path else b""
        section = section_path.read_bytes() if section_path else b""
    except OSError as error:
        raise ValueError("local_source_or_section_unavailable") from error
    if source_path is None or sha256(source_bytes).hexdigest() != authority["source_sha256"]:
        raise ValueError("local_source_missing_or_changed")
    if (sha256(section).hexdigest() != span["section_sha256"]
            or section[span["start"]:span["end"]] != span["text"].encode("utf-8")):
        raise ValueError("local_source_span_unverified")
    if locator["kind"] == "markdown_section":
        lines = source_bytes.splitlines(keepends=True)
        if locator["line_end"] > len(lines) or section not in b"".join(
                lines[locator["line_start"] - 1:locator["line_end"]]):
            raise ValueError("local_markdown_locator_mismatch")
    return {"source_id": sid, "locator": dict(locator),
            "verification": "checked_against_reviewed_local_section"}


def valid_locator(locator, span, source):
    if not isinstance(locator, dict) or locator.get("section") != span["section_id"]:
        return False
    if locator.get("kind") == "pdf_page_and_section":
        pages = locator.get("pdf_pages")
        count = source.get("pdf_page_count")
        return (locator.keys() == {"kind", "section", "pdf_pages"} and type(count) is int
                and isinstance(pages, list) and bool(pages)
                and all(type(page) is int and 1 <= page <= count for page in pages)
                and Path(source.get("local_path") or "").suffix.casefold() == ".pdf")
    if locator.get("kind") == "markdown_section":
        start, end = locator.get("line_start"), locator.get("line_end")
        return (locator.keys() == {"kind", "section", "line_start", "line_end"}
                and type(start) is int and type(end) is int and 1 <= start <= end
                and Path(source.get("local_path") or "").suffix.casefold() == ".md")
    return False


def confined_path(root, value):
    if not nonempty(value) or Path(value).is_absolute():
        return None
    try:
        path = (root / value).resolve()
        return path if path.is_relative_to(root.resolve()) and path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None
