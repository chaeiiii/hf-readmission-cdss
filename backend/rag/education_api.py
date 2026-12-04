
"""HeartLink B API for internal synthetic patient education."""

from hmac import compare_digest
import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
    run_inputs,
    prepare_education_inputs,
    ExperimentGenerator,
    SourcePermissions,
    DEFAULT_MODULES,
    BGE_INPUT,
    BGE_INTERNAL_OUTPUT,
    MODEL,
)
from backend.rag.s5_prediction_adapter import adapt_s5_payload
from backend.rag.education_input_adapter import adapt_education_input
from backend.rag.education_response import build_education_response
from backend.rag.education_guide_composition import compose_education_guide_with_edit_map
from backend.rag.education_revision import _target_origin, apply_education_revision
from backend.rag.education_revision_state import (
    SECRET_ENV, issue_revision_state, revision_validation_snapshot, verify_revision_state,
)
from backend.rag.llm_client import OllamaClient


logger = logging.getLogger(__name__)

PERMISSION_PATH = Path(
    os.environ.get(
        "HEARTLINK_PERMISSION_PATH",
        str(
            Path.home()
            / "hf-readmission-cdss"
            / "synthetic_source_permissions_v9.json"
        ),
    )
)

DEVICE = os.environ.get("HEARTLINK_DEVICE", "cuda")

GENERATION_LOCK = Lock()
C_TOKEN_ENV = "HEARTLINK_C_BACKEND_TOKEN"
INITIAL_VERSION = 1
NO_STORE = {"Cache-Control": "no-store"}

ALLOWED_CLIENT_IPS = {
    "127.0.0.1",
    "192.168.0.20",
    "192.168.0.47",
}

app = FastAPI(
    title="HeartLink Patient Education API",
    description="Internal synthetic patient education generation.",
    version="1.0.0",
)


@app.middleware("http")
async def restrict_client_ip(request: Request, call_next):
    client_ip = request.client.host if request.client else None

    if client_ip not in ALLOWED_CLIENT_IPS:
        logger.warning("Blocked API access from %s", client_ip)
        return JSONResponse(
            status_code=403,
            content={"detail": "Access denied"},
        )

    return await call_next(request)


def check_configuration():
    for path in (
        DEFAULT_MODULES,
        BGE_INPUT,
        BGE_INTERNAL_OUTPUT,
        PERMISSION_PATH,
    ):
        if not Path(path).exists():
            raise RuntimeError("Required artifact not found")

    permissions = SourcePermissions(
        PERMISSION_PATH,
        DEFAULT_MODULES,
        BGE_INPUT,
    )

    if permissions.scope != "internal_synthetic_education_generation":
        raise RuntimeError("Invalid permission scope")

    return permissions


@app.get("/health")
def health():
    try:
        check_configuration()
    except Exception:
        logger.exception("Configuration check failed")

        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "configuration_ready": False,
                "synthetic_test_only": True,
            },
        )

    return {
        "status": "ok",
        "configuration_ready": True,
        "generation_busy": GENERATION_LOCK.locked(),
        "model": MODEL,
        "synthetic_test_only": True,
        "runtime_use_enabled": False,
        "patient_release_enabled": False,
    }


def _revision_credentials():
    key = os.environ.get(SECRET_ENV, "")
    token = os.environ.get(C_TOKEN_ENV, "")
    if key.strip() and token.strip() and not compare_digest(key.encode("utf-8"), token.encode("utf-8")):
        return token
    return None


def _authorized_c(request, token):
    scheme, _, supplied = request.headers.get("Authorization", "").partition(" ")
    return token is not None and scheme.lower() == "bearer" and compare_digest(
        supplied.encode("utf-8"), token.encode("utf-8"))


def _revision_binding(inputs, artifacts, base_version, guide_id):
    patient, _, _ = inputs
    return {"subject_id": patient["subject_id"], "hadm_id": patient["hadm_id"], "guide_id": guide_id,
            "base_version": base_version, "artifact_hashes": artifacts,
            "normalized_inputs": dict(zip(("patient", "prediction", "discharge"), inputs))}


def _revision_failure(status_code, reason, *, headers=None):
    return JSONResponse(status_code=status_code, headers={**NO_STORE, **(headers or {})},
                        content={"status": "rejected", "reason": reason,
                                 "requires_clinician_review": True, "patient_release_enabled": False})


@app.post("/patient-education")
def generate_patient_education(payload: dict, request: Request):
    try:
        normalized = adapt_s5_payload(payload)

        patient, prediction, discharge = adapt_education_input(
            normalized
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    if not GENERATION_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="Education generation is busy",
            headers={"Retry-After": "30"},
        )

    try:
        check_configuration()

        report = run_inputs(
            patient,
            prediction,
            discharge,
            permission_path=PERMISSION_PATH,
            device=DEVICE,
            prepare_only=False,
        )

        response = build_education_response(
            report,
            subject_id=patient["subject_id"],
            hadm_id=patient["hadm_id"],
        )

        review = report.get("validation") or {}
        if (_authorized_c(request, _revision_credentials())
                and review.get("rule_validation", {}).get("status") == "checks_passed" and review.get("draft")):
            _, edit_map = compose_education_guide_with_edit_map(response, review=review)
            guide_id = request.headers.get("X-HeartLink-Guide-Id") or None
            if guide_id is None or guide_id.strip():
                try:
                    response["revision_state"] = issue_revision_state(
                        review["draft"], edit_map, **_revision_binding(
                            (patient, prediction, discharge), report["artifact_hashes"], INITIAL_VERSION, guide_id),
                        validation_snapshot=revision_validation_snapshot(review))
                except ValueError:
                    logger.warning("Reviewed guide could not be issued with revision state")
                else:
                    return JSONResponse(content=response, headers=NO_STORE)
        return JSONResponse(content=response)

    except Exception as exc:
        logger.exception("Patient education generation failed")

        raise HTTPException(
            status_code=500,
            detail="Patient education generation failed",
        ) from exc

    finally:
        GENERATION_LOCK.release()



@app.post("/patient-education/{guide_id}/revisions")
def revise_patient_education(guide_id: str, payload: dict, request: Request):
    token = _revision_credentials()
    if token is None:
        return _revision_failure(503, "revision_disabled")
    if not _authorized_c(request, token):
        return _revision_failure(401, "revision_authentication_failed", headers={"WWW-Authenticate": "Bearer"})
    if (not guide_id.strip()
            or payload.keys() != {"base_version", "generation_request", "revision_state", "target", "edit"}
            or type(payload["base_version"]) is not int or payload["base_version"] < INITIAL_VERSION):
        return _revision_failure(422, "invalid_revision_request")

    edit = payload["edit"]
    mode = edit.get("mode") if isinstance(edit, dict) else None
    field = {"direct": "replacement_body", "ai": "instruction"}.get(mode) if isinstance(mode, str) else None
    if field is None or edit.keys() != {"mode", field} or not isinstance(edit[field], str) or not edit[field].strip():
        return _revision_failure(422, "invalid_revision_edit")
    try:
        inputs = adapt_education_input(adapt_s5_payload(payload["generation_request"]))
    except ValueError:
        return _revision_failure(422, "invalid_generation_request")

    if not GENERATION_LOCK.acquire(blocking=False):
        return _revision_failure(503, "education_generation_busy", headers={"Retry-After": "30"})
    try:
        permissions = check_configuration()
        version = payload["base_version"]
        state = payload["revision_state"]
        binding = _revision_binding(inputs, permissions.artifacts, version, guide_id)
        initial_state_id = request.headers.get("X-HeartLink-Initial-State-Id")
        try:
            if initial_state_id is not None and version != INITIAL_VERSION:
                return _revision_failure(409, "invalid_initial_revision_binding")
            expected = binding if initial_state_id is None else dict(binding, guide_id=None)
            baseline = verify_revision_state(state, **expected)
            if initial_state_id is not None and baseline["state_id"] != initial_state_id:
                return _revision_failure(409, "initial_revision_state_id_mismatch")
            _target_origin(baseline["edit_map"], payload["target"])
            if initial_state_id is not None:
                # Authenticated C attests that it owns this initial state for this guide.
                state = issue_revision_state(baseline["draft"], baseline["edit_map"], **binding,
                                             validation_snapshot=baseline.get("validation_snapshot"))
        except ValueError as exc:
            return _revision_failure(409, str(exc))

        prepared = prepare_education_inputs(*inputs, modules=DEFAULT_MODULES, chunks_path=BGE_INPUT,
                                            index=BGE_INTERNAL_OUTPUT, permission_path=PERMISSION_PATH, device=DEVICE)
        fresh = prepared["permissions"]
        if fresh.scope != permissions.scope or fresh.artifacts != permissions.artifacts:
            return _revision_failure(409, "revision_artifact_or_scope_changed")
        llm = OllamaClient(model=MODEL) if mode == "ai" else None
        result = apply_education_revision(
            state, payload["target"], binding=binding, generator=ExperimentGenerator(prepared["builder"], None),
            context=prepared["ready"], plan=prepared["plan"], withheld_modules=prepared["withheld"],
            semantic_llm=llm, llm=llm, **edit,
        )
        if result["status"] != "accepted":
            return _revision_failure(409, result["reason"])
        return JSONResponse(content={**result, "validation": result["guide_content"]["validation"]}, headers=NO_STORE)
    except Exception:
        logger.exception("Patient education revision failed")
        return _revision_failure(500, "education_revision_failed")
    finally:
        GENERATION_LOCK.release()
