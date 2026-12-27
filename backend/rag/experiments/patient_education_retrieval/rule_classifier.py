"""Validate and classify model or editor proposals using the existing education policy."""

from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import unicodedata

from rule_validator import nonempty, strings
from run_demo001_education_experiment import OPERATIONS
from education_evidence_planner import CODE_ONLY
from education_guide_generator import _unique_json_object
from education_planner import _education_module_allowed


DISEASE = "heart_failure"
PROPOSAL_FIELDS = {
    "disease", "duplicate_kn_id", "module", "goal", "required_facts",
    "lookup_mode", "lookup_reason", "title", "education_text", "source_id", "review_items",
}


@dataclass(frozen=True)
class Classification:
    disposition: str
    reasons: tuple[str, ...]
    duplicate_of: str | None = None


def parse_proposal(value, catalog):
    if isinstance(value, str):
        value = json.loads(value, object_pairs_hook=_unique_json_object)
    if not isinstance(value, dict) or value.keys() != PROPOSAL_FIELDS:
        raise ValueError("invalid_proposal_fields")
    duplicate, module = value["duplicate_kn_id"], value["module"]
    if (not all(nonempty(value[key]) and len(value[key]) <= 2000 for key in (
            "goal", "lookup_reason", "title", "education_text", "source_id"))
            or value["disease"] != DISEASE
            or not nonempty(value["lookup_mode"]) or value["lookup_mode"] not in OPERATIONS
            or not strings(value["required_facts"]) or not strings(value["review_items"])
            or not value["review_items"] or len(value["review_items"]) > 20
            or any(len(text) > 1000 for text in value["review_items"])
            or len(set(value["required_facts"])) != len(value["required_facts"])
            or (duplicate is not None and (not nonempty(duplicate)
                or all(item["id"] != duplicate for item in catalog["knowledge_items"])))
            or not isinstance(module, dict) or module.keys() != {"existing_id", "new_title"}
            or sum(nonempty(module[key]) for key in module) != 1
            or any(field is not None and (not nonempty(field) or len(field) > 160) for field in module.values())):
        raise ValueError("invalid_proposal_values")
    if not any(source["id"] == value["source_id"] for source in catalog["source_registry"]):
        raise ValueError("unknown_proposed_source")
    if module["existing_id"] is not None and not any(row["id"] == module["existing_id"] for row in catalog["modules"]):
        raise ValueError("unknown_proposed_module")
    return deepcopy(value)


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def rule_topic(rule):
    return tuple(normalize(rule[key]) if nonempty(rule.get(key)) else "" for key in ("action", "action_object"))


def find_duplicate(rule, proposal, catalog):
    if proposal["duplicate_kn_id"]:
        return proposal["duplicate_kn_id"]
    span = rule.get("source_span")
    excerpt = span.get("text") if isinstance(span, dict) else None
    targets = {normalize(text) for text in (proposal["education_text"], excerpt) if nonempty(text)} - {""}
    action, _ = rule_topic(rule)
    for item in catalog["knowledge_items"]:
        texts = [normalize(text) for text in (item.get("candidate_patient_education_text"),
                 item.get("candidate_knowledge_summary_ko")) if nonempty(text)]
        if targets.intersection(texts):
            return item["id"]
        if len(action) < 10 or not any(
                ref.get("source_id") == proposal["source_id"] for ref in item.get("evidence_refs", [])):
            continue
        for text in texts:
            matches = SequenceMatcher(None, action, text, autojunk=False).get_matching_blocks()
            if max(block.size for block in matches) * 2 >= len(action) and (
                    sum(block.size for block in matches) * 5 >= len(action) * 4):
                return item["id"]
    return None


def classify_rule(rule, proposal, validator, catalog):
    reasons, facts = validator.validate(rule)
    if set(proposal["required_facts"]) != set(facts) or not facts:
        reasons = (*reasons, "proposal_applicability_unverified")
    mid = proposal["module"]["existing_id"]
    if mid:
        module = next(row for row in catalog["modules"] if row["id"] == mid)
        if (mid in CODE_ONLY or not _education_module_allowed(mid)
                or module.get("runtime_use_enabled") is not False
                or module.get("patient_release_enabled") is not False
                or (proposal["lookup_mode"] == "rag_detail"
                    and module.get("retrieval", {}).get("rag_allowed_after_approval") is not True)):
            reasons = (*reasons, "module_policy_disallows_candidate")
    elif any(normalize(row["title"]) == normalize(proposal["module"]["new_title"]) for row in catalog["modules"]):
        reasons = (*reasons, "duplicate_module_title")
    duplicate = find_duplicate(rule, proposal, catalog)
    if duplicate:
        return Classification("duplicate", (*reasons, "duplicate_knowledge"), duplicate)
    if reasons:
        return Classification("hold", reasons)
    return Classification(proposal["lookup_mode"], ())
