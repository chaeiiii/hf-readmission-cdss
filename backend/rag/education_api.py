
"""HeartLink B API for internal synthetic patient education."""

from contextlib import nullcontext
from hmac import compare_digest
import json
import re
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
from backend.rag.education_guide_composition import add_edit_fields, compose_education_guide_with_edit_map
from backend.rag.education_revision import _delete_origins, _target_origin, apply_education_revision
from backend.rag.education_revision_state import (
    SECRET_ENV, issue_revision_state, revision_validation_snapshot, verify_revision_state,
)
from backend.rag.education_revision_diagnostics import RevisionDiagnostics
from backend.rag.llm_client import OllamaClient


logger = logging.getLogger(__name__)
revision_logger = logging.getLogger("uvicorn.error.heartlink.revision")
_REVISION_PATH = re.compile(r"/patient-education/([^/]+)/revisions/?")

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

KNOWLEDGE_PROFILE = os.environ.get(
    "HEARTLINK_KNOWLEDGE_PROFILE", "legacy"
)

if KNOWLEDGE_PROFILE not in {"legacy", "v5", "v6"}:
    raise RuntimeError("Invalid knowledge profile")

if KNOWLEDGE_PROFILE == "v6":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments/patient_education_retrieval"))

if KNOWLEDGE_PROFILE in {"v5", "v6"}:
    ROOT = Path(__file__).resolve().parents[2]
    V5_BUNDLE = Path(os.environ.get(
        "HEARTLINK_V5_BUNDLE",
        str(ROOT / "backend/rag/experiments/patient_education_retrieval/knowledge_v5"),
    ))
    DEFAULT_MODULES = V5_BUNDLE / "catalog.json"
    BGE_INPUT = V5_BUNDLE / "chunks.json"
    PERMISSION_PATH = V5_BUNDLE / "permissions.json"
    BGE_INTERNAL_OUTPUT = Path(os.environ.get(
        "HEARTLINK_V5_INDEX",
        str(ROOT / ".local/knowledge_v5_index"),
    ))

ENABLE_AGENT = os.environ.get(
    "HEARTLINK_ENABLE_AGENT", "0"
) == "1"

DEVICE = os.environ.get("HEARTLINK_DEVICE", "cuda")

GENERATION_LOCK = Lock()
C_TOKEN_ENV = "HEARTLINK_C_BACKEND_TOKEN"
INITIAL_VERSION = 1
NO_STORE = {"Cache-Control": "no-store"}

ALLOWED_CLIENT_IPS = {"127.0.0.1"} | {
    address.strip() for address in os.environ.get("HEARTLINK_EDUCATION_ALLOWED_CLIENT_IPS", "").split(",")
    if address.strip()
}

app = FastAPI(
    title="HeartLink Patient Education API",
    description="Internal synthetic patient education generation.",
    version="1.0.0",
)


@app.middleware("http")
async def restrict_client_ip(request: Request, call_next):
    path = _REVISION_PATH.fullmatch(request.url.path) if request.method == "POST" else None
    trace = None
    if path:
        correlation = request.headers.get("X-Request-ID")
        if correlation in (request.headers.get("Authorization", "").partition(" ")[2],
                           os.environ.get(C_TOKEN_ENV), os.environ.get(SECRET_ENV)):
            correlation = None
        trace = RevisionDiagnostics(correlation)
    if trace:
        trace.capture(path.group(1))
        request.state.revision_diagnostics = trace

    client_ip = request.client.host if request.client else None
    if client_ip not in ALLOWED_CLIENT_IPS:
        if trace:
            trace.fail("access_denied", "access_control")
        else:
            logger.warning("Blocked education API access")
        response = JSONResponse(status_code=403, content={"detail": "Access denied"})
    elif trace:
        try:
            response = await call_next(request)
        except Exception:
            trace.fail("education_revision_failed", "api_execution")
            response = _revision_failure(500, "education_revision_failed")
    else:
        return await call_next(request)

    if trace:
        if response.status_code == 422:
            trace.fail("invalid_request_body", "input_validation")
        response.headers["X-Request-ID"] = trace.request_id
        revision_logger.info("%s", json.dumps(trace.event(response.status_code), ensure_ascii=True))
    return response


def knowledge_snapshot():
    if KNOWLEDGE_PROFILE == "v6":
        from knowledge_runtime import active_snapshot

        return active_snapshot(V5_BUNDLE)
    return nullcontext((DEFAULT_MODULES, PERMISSION_PATH))


def check_configuration(modules=None, permission_path=None):
    modules = modules if modules is not None else DEFAULT_MODULES
    permission_path = permission_path if permission_path is not None else PERMISSION_PATH
    for path in (
        modules,
        BGE_INPUT,
        BGE_INTERNAL_OUTPUT,
        permission_path,
    ):
        if not Path(path).exists():
            raise RuntimeError("Required artifact not found")

    permissions = SourcePermissions(
        permission_path,
        modules,
        BGE_INPUT,
    )

    if permissions.scope != "internal_synthetic_education_generation":
        raise RuntimeError("Invalid permission scope")

    return permissions


@app.get("/health")
def health():
    try:
        with knowledge_snapshot() as (modules, permission_path):
            check_configuration(modules, permission_path)
    except Exception as exc:
        logger.warning("Education configuration check failed (%s)", type(exc).__name__)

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
        with knowledge_snapshot() as (modules, permission_path):
            check_configuration(modules, permission_path) if KNOWLEDGE_PROFILE == "v6" else check_configuration()

            report = run_inputs(
                patient,
                prediction,
                discharge,
                modules=modules,
                chunks_path=BGE_INPUT,
                index=BGE_INTERNAL_OUTPUT,
                permission_path=permission_path,
                device=DEVICE,
                prepare_only=False,
                enable_agent=ENABLE_AGENT,
            )

            response = build_education_response(
                report,
                subject_id=patient["subject_id"],
                hadm_id=patient["hadm_id"],
            )
            if "knowledge_version" in report:
                response["knowledge_version"] = report["knowledge_version"]
                response["artifact_hashes"] = report["artifact_hashes"]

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
                        add_edit_fields(response, review["draft"], edit_map)
                        return JSONResponse(content=response, headers=NO_STORE)
            return JSONResponse(content=response)

    except Exception as exc:
        logger.error("Patient education generation failed (%s)", type(exc).__name__)

        raise HTTPException(
            status_code=500,
            detail="Patient education generation failed",
        ) from exc

    finally:
        GENERATION_LOCK.release()



@app.post("/patient-education/{guide_id}/revisions")
def revise_patient_education(guide_id: str, payload: dict, request: Request):
    trace = getattr(request.state, "revision_diagnostics", None) or RevisionDiagnostics()
    trace.capture(guide_id, payload)

    def fail(status, reason, stage, **kwargs):
        trace.fail(reason, stage)
        return _revision_failure(status, reason, **kwargs)

    with trace.measure("authentication"):
        token = _revision_credentials()
        if token is None:
            return fail(503, "revision_disabled", "authentication")
        if not _authorized_c(request, token):
            return fail(401, "revision_authentication_failed", "authentication",
                        headers={"WWW-Authenticate": "Bearer"})

    with trace.measure("input_validation"):
        if (not guide_id.strip()
                or payload.keys() != {"base_version", "generation_request", "revision_state", "target", "edit"}
                or type(payload["base_version"]) is not int or payload["base_version"] < INITIAL_VERSION):
            return fail(422, "invalid_revision_request", "input_validation")

        edit = payload["edit"]
        mode = edit.get("mode") if isinstance(edit, dict) else None
        field = {"direct": "replacement_body", "ai": "instruction"}.get(mode) if isinstance(mode, str) else None
        valid_edit = (edit.keys() == {"mode"} if mode == "delete" else
                      field is not None and edit.keys() == {"mode", field}
                      and isinstance(edit[field], str) and bool(edit[field].strip()))
        if not valid_edit:
            return fail(422, "invalid_revision_edit", "input_validation")
        try:
            inputs = adapt_education_input(adapt_s5_payload(payload["generation_request"]))
        except ValueError:
            return fail(422, "invalid_generation_request", "input_validation")

    if not GENERATION_LOCK.acquire(blocking=False):
        return fail(503, "education_generation_busy", "generation_lock", headers={"Retry-After": "30"})
    stage = "configuration"
    try:
        with knowledge_snapshot() as (modules, permission_path):
            with trace.measure(stage):
                permissions = check_configuration(modules, permission_path) if KNOWLEDGE_PROFILE == "v6" else check_configuration()
            version = payload["base_version"]
            state = payload["revision_state"]
            binding = _revision_binding(inputs, permissions.artifacts, version, guide_id)
            initial_state_id = request.headers.get("X-HeartLink-Initial-State-Id")
            stage = "signature_validation"
            with trace.measure(stage):
                try:
                    if initial_state_id is not None and version != INITIAL_VERSION:
                        return fail(409, "invalid_initial_revision_binding", stage)
                    expected = binding if initial_state_id is None else dict(binding, guide_id=None)
                    baseline = verify_revision_state(state, **expected)
                    if initial_state_id is not None and baseline["state_id"] != initial_state_id:
                        return fail(409, "initial_revision_state_id_mismatch", stage)
                except ValueError as exc:
                    return fail(409, str(exc), stage)
            stage = "target_validation"
            with trace.measure(stage):
                try:
                    if mode == "delete":
                        _delete_origins(baseline["edit_map"], payload["target"])
                    else:
                        _target_origin(baseline["edit_map"], payload["target"], manual=mode == "direct")
                    if initial_state_id is not None:
                        # C attests that it owns this initial state for this guide.
                        state = issue_revision_state(baseline["draft"], baseline["edit_map"], **binding,
                                                     validation_snapshot=baseline.get("validation_snapshot"))
                except ValueError as exc:
                    return fail(409, str(exc), stage)

            stage = "preparation_and_retrieval"
            with trace.measure(stage):
                prepared = prepare_education_inputs(*inputs, modules=modules, chunks_path=BGE_INPUT,
                                                    index=BGE_INTERNAL_OUTPUT, permission_path=permission_path,
                                                    device=DEVICE)
                fresh = prepared["permissions"]
                if fresh.scope != permissions.scope or fresh.artifacts != permissions.artifacts:
                    return fail(409, "revision_artifact_or_scope_changed", stage)
            stage = "revision_pipeline"
            with trace.measure(stage):
                llm = OllamaClient(model=MODEL) if mode == "ai" else None
                result = apply_education_revision(
                    state, payload["target"], binding=binding, generator=ExperimentGenerator(prepared["builder"], None),
                    context=prepared["ready"], plan=prepared["plan"], withheld_modules=prepared["withheld"],
                    semantic_llm=llm, llm=llm, trace=trace, **edit,
                )
            if result["status"] != "accepted":
                return fail(409, result["reason"], stage)
            stage = "api_response"
            with trace.measure(stage):
                signed = result["revision_state"]["payload"]
                if KNOWLEDGE_PROFILE == "v6":
                    result["guide_content"]["knowledge_version"] = prepared["permissions"].knowledge_version
                    result["guide_content"]["artifact_hashes"] = signed["artifact_hashes"]
                add_edit_fields(result["guide_content"], signed["draft"], signed["edit_map"])
                return JSONResponse(content={**result, "validation": result["guide_content"]["validation"]}, headers=NO_STORE)
    except Exception:
        return fail(500, "education_revision_failed", stage)
    finally:
        GENERATION_LOCK.release()
