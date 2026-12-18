"""Validate and read the local, versioned C2 evaluation results."""
from contextlib import contextmanager
from math import fsum, isclose
import os
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.c2_input import C2Request, LAB_CODES, align_demo_case, configured_c2_api_url, is_isolated_c2_database, load_demo_cases
from app.database import get_connection
from app.readmission_prediction import local_time


MODEL_VERSION = "C2_48H_FP32_V1"
THRESHOLD = 0.33
ADDITIVITY_TOLERANCE = 1e-5
router = APIRouter(prefix="/patients", tags=["격리 C2 평가 결과"])


class ResponsePart(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RiskFactor(ResponsePart):
    feature: str
    value: str | int | float | None
    shap_pp: float
    direction: Literal["increase", "decrease"]


class Explanation(ResponsePart):
    method: Literal["Permutation SHAP"]
    probability_type: Literal["platt_calibrated"]
    base_probability: float = Field(ge=0, le=1)
    unit: Literal["percentage_point"]
    risk_increasing_factors: list[RiskFactor] = Field(max_length=5)
    risk_decreasing_factors: list[RiskFactor] = Field(max_length=5)
    other_contribution_pp: float
    reconstructed_probability: float
    additivity_error: float = Field(ge=0)


class C2Response(ResponsePart):
    subject_id: int = Field(strict=True)
    hadm_id: int = Field(strict=True)
    prediction_time: AwareDatetime
    model_version: Literal["C2_48H_FP32_V1"]
    raw_probability: float = Field(ge=0, le=1, strict=True)
    risk_probability: float = Field(ge=0, le=1, strict=True)
    threshold: float = Field(strict=True)
    management_group: Literal["집중관리군", "표준관리군"]
    explanation: Explanation


def validate_prediction(payload: C2Request, body: dict) -> C2Response:
    result = C2Response.model_validate(body)
    if ((result.subject_id, result.hadm_id, result.prediction_time)
            != (payload.subject_id, payload.hadm_id, payload.prediction_time)):
        raise ValueError("C2 response identifiers or prediction time did not match the input")
    expected_group = "집중관리군" if result.risk_probability >= THRESHOLD else "표준관리군"
    if result.threshold != THRESHOLD or result.management_group != expected_group:
        raise ValueError("C2 threshold or management group did not match the calibrated probability")

    xai = result.explanation
    increases, decreases = xai.risk_increasing_factors, xai.risk_decreasing_factors
    if any(f.direction != "increase" or f.shap_pp <= 0 for f in increases) or any(
        f.direction != "decrease" or f.shap_pp >= 0 for f in decreases
    ):
        raise ValueError("C2 explanation contains inconsistent contribution signs")
    factors = increases + decreases
    if len({f.feature for f in factors}) != len(factors):
        raise ValueError("C2 explanation contains duplicate features")

    expected = payload.model_dump(exclude={"subject_id", "hadm_id", "admittime", "prediction_time"})
    expected["los_days"] = (payload.prediction_time - payload.admittime).total_seconds() / 86400
    for code in LAB_CODES:
        for when in ("first", "last"):
            feature = f"{code}_{when}"
            expected[feature + "_missing"] = int(expected[feature] is None)
    for factor in factors:
        if factor.feature not in expected:
            raise ValueError(f"C2 explanation returned unexpected feature {factor.feature}")
        value = expected[factor.feature]
        if isinstance(factor.value, (int, float)) and isinstance(value, (int, float)):
            matches = isclose(factor.value, value, rel_tol=1e-6, abs_tol=1e-7)
        else:
            matches = factor.value == value
        if not matches:
            raise ValueError(f"C2 explanation input did not match for {factor.feature}")

    reconstructed = xai.base_probability + fsum([xai.other_contribution_pp, *(f.shap_pp for f in factors)]) / 100
    if (abs(reconstructed - result.risk_probability) > ADDITIVITY_TOLERANCE
            or not isclose(reconstructed, xai.reconstructed_probability, abs_tol=1e-8, rel_tol=0)
            or not isclose(abs(xai.reconstructed_probability - result.risk_probability), xai.additivity_error,
                           abs_tol=1e-8, rel_tol=0)):
        raise ValueError("C2 explanation failed probability additivity validation")
    return result


C2_RESULT_ROWS = """
            SELECT a.subject_id, a.hadm_id, a.admittime, newest.error,
                   saved.model_version, saved.expected_discharge, saved.response
            FROM cdss_demo.admissions a
            LEFT JOIN LATERAL (
                SELECT error FROM cdss_demo.c2_prediction_runs
                WHERE hadm_id = a.hadm_id ORDER BY run_id DESC LIMIT 1
            ) newest ON TRUE
            LEFT JOIN LATERAL (
                SELECT model_version, expected_discharge, response FROM cdss_demo.c2_prediction_runs
                WHERE hadm_id = a.hadm_id AND error IS NULL ORDER BY run_id DESC LIMIT 1
            ) saved ON TRUE
            WHERE a.dischtime IS NULL
"""


def evaluation_error(error: str | None) -> str | None:
    if error is None:
        return None
    if error.startswith("C2 HTTP ") and error.removeprefix("C2 HTTP ").isdigit():
        return f"C2 모델 API가 평가 요청을 처리하지 못했습니다. (HTTP {error.removeprefix('C2 HTTP ')})"
    if error.startswith("C2 transport failed:"):
        return "C2 모델 API 연결 또는 응답 시간에 문제가 있어 평가하지 못했습니다."
    return "C2 모델 응답이 입력 또는 결과 검증 조건을 충족하지 않았습니다."


def present_c2_result(row, *, can_evaluate: bool):
    stored = row["response"]
    result = None
    if stored is not None:
        result = {
            "subject_id": row["subject_id"], "hadm_id": row["hadm_id"],
            "model_version": row["model_version"], "prediction_time": stored["prediction_time"],
            "expected_discharge": row["expected_discharge"],
            "readmission_probability": stored["risk_probability"], "management_group": stored["management_group"],
            "top_features": [
                {"feature": f["feature"], "feature_value": f["value"],
                 "direction": f["direction"], "shap_value_pp": f["shap_pp"]}
                for f in stored["explanation"]["risk_increasing_factors"]
            ] if stored["management_group"] == "집중관리군" else [],
        }
    return {
        "subject_id": row["subject_id"], "hadm_id": row["hadm_id"], "can_evaluate": can_evaluate,
        "latest_attempt_failed": row["error"] is not None, "latest_attempt_error": evaluation_error(row["error"]),
        "result": result,
    }


@router.get("/c2-results")
def read_c2_results(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if os.getenv("HEARTLINK_C2_DEMO") != "1":
        return {"enabled": False, "admissions": []}
    cases = {}
    with contextmanager(get_connection)() as conn:
        if (request.client is None or request.client.host not in {"127.0.0.1", "::1"}
                or not is_isolated_c2_database(conn)):
            raise HTTPException(403, "C2 시연 결과는 격리 환경에서만 조회할 수 있습니다.")
        if configured_c2_api_url():
            try:
                cases = {(subject, case.admission_id): case for subject, case in load_demo_cases().items()}
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                # Saved results are still available when the interactive input source cannot be loaded.
                pass
        rows = conn.execute(C2_RESULT_ROWS + " ORDER BY a.subject_id, a.hadm_id").fetchall()

    admissions = []
    for row in rows:
        case = cases.get((row["subject_id"], row["hadm_id"]))
        matching_case = case is not None and align_demo_case(row["subject_id"], case, local_time(row["admittime"])) is not None
        admissions.append(present_c2_result(row, can_evaluate=matching_case))
    return {"enabled": True, "admissions": admissions}
