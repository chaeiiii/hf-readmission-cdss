from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI, Request, HTTPException

from .config import (
    MODEL_VERSION,
    THRESHOLD,
    FEATURES,
    REQUEST_FEATURES,
    DERIVED_FEATURES,
    CATEGORY_VALUES,
    CUTOFF_HOURS,
    INTENSIVE_GROUP,
    STANDARD_GROUP
)

from .schemas import (
    PredictionRequest,
    PredictionResponse,
    PredictionWithExplanation
)

from .predictor import Predictor
from .explainer import Explainer

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.predictor = Predictor()

    app.state.explainer = Explainer(
        app.state.predictor
    )

    app.state.ready = True

    print("[C2 MODEL LOADED]")
    print("[PLATT CALIBRATOR LOADED]")
    print("[SHAP BACKGROUND LOADED]")
    print("[API READY]")

    try:
        yield
    finally:
        app.state.ready = False


app = FastAPI(
    title="Heart Failure Readmission CDSS API",
    description=(
        "30-day unplanned readmission risk prediction "
        "and patient-level SHAP explanation"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):

    return {
        "status": "ok",
        "model_loaded": bool(
            request.app.state.ready
        ),
        "model_version": MODEL_VERSION,
        "xai_available": True
    }


@app.get("/model-info")
def model_info():

    return {
        "model_version": MODEL_VERSION,
        "algorithm": "TabPFN-v3.5",
        "cutoff_hours": CUTOFF_HOURS,
        "prediction_horizon_days": 30,
        "feature_count": len(FEATURES),
        "request_feature_count": len(
            REQUEST_FEATURES
        ),
        "derived_feature_count": len(
            DERIVED_FEATURES
        ),
        "calibration": "Platt Scaling",
        "threshold": THRESHOLD,
        "threshold_operator": ">=",
        "selection_policy": "fixed_threshold",
        "prediction_time_basis": "request_time",
        "management_groups": [
            INTENSIVE_GROUP,
            STANDARD_GROUP
        ],
        "xai_method": "Permutation SHAP",
        "category_values": CATEGORY_VALUES,
        "feature_order": FEATURES,
        "request_features": REQUEST_FEATURES,
        "derived_features": DERIVED_FEATURES
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    payload: PredictionRequest,
    request: Request
):

    try:

        _, response = (
            request.app.state.predictor.predict(
                payload
            )
        )

        return response

    except Exception:

        logger.error("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )


def predict_and_explain(payload, request):

    predictor = request.app.state.predictor
    explainer = request.app.state.explainer

    with predictor.lock:

        frame, prediction = predictor.predict(
            payload
        )

        explanation = explainer.explain(
            frame,
            prediction.risk_probability
        )

    return PredictionWithExplanation(
        **prediction.model_dump(),
        explanation=explanation
    )


@app.post(
    "/explain",
    response_model=PredictionWithExplanation
)
def explain(
    payload: PredictionRequest,
    request: Request
):

    try:

        return predict_and_explain(
            payload,
            request
        )

    except Exception:

        logger.error("Explanation failed")

        raise HTTPException(
            status_code=500,
            detail="Explanation failed"
        )


@app.post(
    "/predict-with-explanation",
    response_model=PredictionWithExplanation
)
def predict_with_explanation(
    payload: PredictionRequest,
    request: Request
):

    try:

        return predict_and_explain(
            payload,
            request
        )

    except Exception:

        logger.error("Prediction with explanation failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction with explanation failed"
        )


from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):

    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {
                    "loc": [
                        part if isinstance(part, int)
                        or part in REQUEST_FEATURES
                        or part in (
                            "body", "subject_id", "hadm_id",
                            "admittime", "prediction_time"
                        )
                        else "<field>"
                        for part in error["loc"]
                    ],
                    "msg": "Invalid request input",
                    "type": error["type"]
                }
                for error in exc.errors()
            ]
        }
    )


ALLOWED_IPS = {
    ip.strip()
    for ip in os.environ.get(
        "HF_ALLOWED_IPS",
        "127.0.0.1"
    ).split(",")
    if ip.strip()
}


@app.middleware("http")
async def restrict_client_ip(request: Request, call_next):

    client_ip = (
        request.client.host
        if request.client
        else None
    )

    if client_ip not in ALLOWED_IPS:
        return JSONResponse(
            status_code=403,
            content={"detail": "Access denied"}
        )

    return await call_next(request)
