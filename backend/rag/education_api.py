
"""HeartLink B API for internal synthetic patient education."""

import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.rag.experiments.patient_education_retrieval.run_demo001_education_experiment import (
    run_inputs,
    SourcePermissions,
    DEFAULT_MODULES,
    BGE_INPUT,
    BGE_INTERNAL_OUTPUT,
    MODEL,
)
from backend.rag.s5_prediction_adapter import adapt_s5_payload
from backend.rag.education_input_adapter import adapt_education_input
from backend.rag.education_response import build_education_response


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


@app.post("/patient-education")
def generate_patient_education(payload: dict):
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

        return JSONResponse(content=response)

    except Exception as exc:
        logger.exception("Patient education generation failed")

        raise HTTPException(
            status_code=500,
            detail="Patient education generation failed",
        ) from exc

    finally:
        GENERATION_LOCK.release()
