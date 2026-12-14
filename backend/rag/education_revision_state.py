"""Server-to-server integrity for the exact reviewed draft and its edit coordinates.

A signed state is not encrypted and does not authorize evidence use. Keep it in
backend storage and recheck current evidence, permission and clinical context
with the Reviewer before using a restored draft.
"""

from hashlib import sha256
import hmac
import json
import os
import re
from uuid import uuid4


SECRET_ENV = "HEARTLINK_REVISION_STATE_SECRET"
SCHEMA_VERSION = 2
_STATE_ID = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ARTIFACT_KEYS = {"catalog_sha256", "chunks_sha256"}
_PAYLOAD_KEYS = {"schema_version", "state_id", "subject_id", "hadm_id", "guide_id", "base_version",
                 "generation_input_sha256", "artifact_hashes", "draft", "edit_map"}


def _canonical_json(value):
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        if json.loads(encoded) == value:
            return encoded
    except (TypeError, ValueError, RecursionError):
        pass
    raise ValueError("invalid_revision_json")


def _signature(encoded):
    key = os.environ.get(SECRET_ENV)
    if not key or not key.strip():
        raise ValueError("revision_state_secret_missing")
    return hmac.digest(key.encode("utf-8"), encoded, "sha256").hex()


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def _binding(subject_id, hadm_id, guide_id, base_version, normalized_inputs, artifact_hashes):
    if not _identifier(subject_id) or not _identifier(hadm_id):
        raise ValueError("invalid_revision_encounter")
    if guide_id is not None and not _identifier(guide_id):
        raise ValueError("invalid_revision_guide_id")
    if type(base_version) is not int or base_version < 0:
        raise ValueError("invalid_revision_base_version")
    if (not isinstance(normalized_inputs, dict) or normalized_inputs.keys() != {"patient", "prediction", "discharge"}
            or any(not isinstance(row, dict) for row in normalized_inputs.values())):
        raise ValueError("invalid_normalized_generation_inputs")
    if any(row.get("subject_id") != subject_id or row.get("hadm_id") != hadm_id
           for row in normalized_inputs.values()):
        raise ValueError("normalized_generation_encounter_mismatch")
    if (not isinstance(artifact_hashes, dict) or artifact_hashes.keys() != _ARTIFACT_KEYS
            or any(not isinstance(value, str) or not _SHA256.fullmatch(value) for value in artifact_hashes.values())):
        raise ValueError("invalid_revision_artifact_hashes")
    return {"subject_id": subject_id, "hadm_id": hadm_id, "guide_id": guide_id, "base_version": base_version,
            "generation_input_sha256": sha256(_canonical_json(normalized_inputs)).hexdigest(),
            "artifact_hashes": artifact_hashes}


def _check_content(draft, edit_map):
    if (not isinstance(draft, dict) or draft.get("status") != "draft_requires_clinician_review"
            or draft.get("patient_release_enabled") is not False or not isinstance(draft.get("sections"), list)
            or not isinstance(draft.get("confirmed_clinical_plan"), dict)
            or not isinstance(draft.get("global_generation_constraints"), dict)):
        raise ValueError("invalid_revision_draft")
    if (not isinstance(edit_map, dict) or edit_map.keys() != {"lines", "shared_blocks"}
            or any(not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
                   for rows in edit_map.values())):
        raise ValueError("invalid_revision_edit_map")


def revision_validation_snapshot(review):
    """Keep server verification results with the version they describe."""
    return {key: review[key] for key in (
        "semantic_validation", "objective_validation", "priority_education", "pending_manual_components", "reuse_metadata",
        "deleted_components",
    ) if key in review}


def issue_revision_state(draft, edit_map, *, subject_id, hadm_id, base_version, normalized_inputs,
                         artifact_hashes, guide_id=None, validation_snapshot=None):
    """Sign the exact Reviewer draft and internal edit map for one version.

    Pass the adapted patient, prediction and discharge objects as normalized_inputs.
    Issue again after review of an accepted revision, using its new version and
    C's assigned guide ID. Only an authenticated C workflow may associate an
    unbound initial state with a guide it has just stored.
    """
    binding = _binding(subject_id, hadm_id, guide_id, base_version, normalized_inputs, artifact_hashes)
    _check_content(draft, edit_map)
    payload = {"schema_version": SCHEMA_VERSION, "state_id": uuid4().hex, **binding, "draft": draft, "edit_map": edit_map}
    if validation_snapshot is not None:
        if not isinstance(validation_snapshot, dict):
            raise ValueError("invalid_revision_validation_snapshot")
        payload["validation_snapshot"] = validation_snapshot
    encoded = _canonical_json(payload)
    return {"payload": json.loads(encoded), "signature": _signature(encoded)}


def verify_revision_state(state, *, subject_id, hadm_id, base_version, normalized_inputs,
                          artifact_hashes, guide_id=None):
    """Verify a stored version and return a detached payload, including the exact draft.

    Derive expected bindings from C's authoritative encounter and version, the
    adapted original input and B's current artifact hashes. None matches only
    an initial unbound guide ID. Follow verification with live permission,
    evidence and Reviewer checks.
    """
    if (not isinstance(state, dict) or state.keys() != {"payload", "signature"}
            or not isinstance(state["payload"], dict)):
        raise ValueError("invalid_revision_state")
    signature = state["signature"]
    if not isinstance(signature, str) or not _SHA256.fullmatch(signature):
        raise ValueError("invalid_revision_signature")
    encoded = _canonical_json(state["payload"])
    if not hmac.compare_digest(signature, _signature(encoded)):
        raise ValueError("invalid_revision_signature")

    payload = json.loads(encoded)
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported_revision_state_schema")
    fields = payload.keys() - {"validation_snapshot"}
    if (fields != _PAYLOAD_KEYS or type(payload["base_version"]) is not int
            or not isinstance(payload.get("validation_snapshot", {}), dict)
            or not isinstance(payload["state_id"], str) or not _STATE_ID.fullmatch(payload["state_id"])):
        raise ValueError("invalid_revision_state")
    expected = _binding(subject_id, hadm_id, guide_id, base_version, normalized_inputs, artifact_hashes)
    for field, value in expected.items():
        if payload[field] != value:
            raise ValueError(f"revision_{field}_mismatch")
    _check_content(payload["draft"], payload["edit_map"])
    return payload
