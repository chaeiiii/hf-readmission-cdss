"""Import verified instructor release bundles for synthetic education."""

import hashlib
import json
import re
import zipfile

from pathlib import Path, PurePosixPath

from rule_validator import RuleValidator


MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_TOTAL_SIZE = 100 * 1024 * 1024
MAX_FILES = 200

REQUIRED_FILES = {
    "knowledge/rulebase.json",
    "knowledge/release_record.json",
    "knowledge/sources.json",
    "schemas/rule_unit.schema.json",
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique_object,
    )


def load_bundle(bundle_path):
    bundle_path = Path(bundle_path)

    if bundle_path.stat().st_size > MAX_TOTAL_SIZE:
        raise ValueError("bundle_too_large")

    with zipfile.ZipFile(bundle_path) as z:
        infos = z.infolist()
        names = [info.filename for info in infos]

        if len(infos) > MAX_FILES:
            raise ValueError("too_many_files")

        if len(names) != len(set(names)):
            raise ValueError("duplicate_bundle_files")

        if sum(i.file_size for i in infos) > MAX_TOTAL_SIZE:
            raise ValueError("bundle_too_large")

        for info in infos:
            name = info.filename
            path = PurePosixPath(name)

            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in name
                or ":" in name
                or info.is_dir()
            ):
                raise ValueError("invalid_bundle_path")

            if info.file_size > MAX_FILE_SIZE:
                raise ValueError("bundle_file_too_large")

        manifest = parse_json(z.read("manifest.json"))

        if manifest.get("format") != "hfguide-bundle/1":
            raise ValueError("unsupported_bundle_format")

        hashes = manifest["files"]

        if not REQUIRED_FILES <= set(hashes):
            raise ValueError("missing_required_files")

        if set(names) != set(hashes) | {"manifest.json"}:
            raise ValueError("unexpected_bundle_files")

        verified = {}

        for name, expected in hashes.items():
            raw = z.read(name)
            actual = hashlib.sha256(raw).hexdigest()

            if actual != expected:
                raise ValueError(f"hash_mismatch:{name}")

            if name in REQUIRED_FILES:
                verified[name] = raw

    rb = parse_json(verified["knowledge/rulebase.json"])
    release = parse_json(
        verified["knowledge/release_record.json"]
    )

    meta = manifest["release"]

    for key in (
        "release_id",
        "version",
        "rulebase_sha256",
        "approvals",
        "required_approvals",
    ):
        if meta.get(key) != release.get(key):
            raise ValueError(f"release_metadata_mismatch:{key}")

    if len(rb["rules"]) != manifest["counts"]["rules"]:
        raise ValueError("rule_count_mismatch")

    if (
        len(rb["priority_graph"]["edges"])
        != manifest["counts"]["priority_edges"]
    ):
        raise ValueError("priority_count_mismatch")

    validator = RuleValidator(rb, release)

    if not validator.release_valid:
        raise ValueError("invalid_release")

    return {
        "manifest": manifest,
        "rulebase": rb,
        "release": release,
        "sources": parse_json(
            verified["knowledge/sources.json"]
        ),
        "rule_schema": parse_json(
            verified["schemas/rule_unit.schema.json"]
        ),
        "validator": validator,
        "synthetic_test_only": True,
        "runtime_use_enabled": False,
        "patient_release_enabled": False,
        "external_distribution_enabled": False,
    }


def list_rules(bundle):
    validator = bundle["validator"]
    rows = []

    for rule_id, rule in validator.rules.items():
        reasons, facts = validator.validate(rule)

        rows.append({
            "rule_id": rule_id,
            "guideline_id": rule["guideline_id"],
            "category": rule["guide_category"],
            "text": rule["source_span"]["text"],
            "status": (
                "REVIEW_CANDIDATE" if not reasons
                else "HOLD"
            ),
            "review_reasons": list(reasons),
            "required_facts": list(facts),
        })

    return rows
