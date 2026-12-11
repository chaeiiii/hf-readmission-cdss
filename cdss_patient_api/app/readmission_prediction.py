"""Build prediction requests from synthetic patient DB snapshots (provisional API contract)."""
from http.client import HTTPConnection, HTTPSConnection, HTTPException as HTTPClientError
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from app.database import get_connection
from app.s5_demo import CASES, MOCK_URL, MOCK_VERSION

router = APIRouter(prefix="/patients", tags=["가상 환자 재입원 예측"])
TIMEOUT_SECONDS = 60
EXPLANATION_TIMEOUT_SECONDS = 120


class Feature(BaseModel):
    feature: str
    feature_value: str | float | None
    direction: str


class Prediction(BaseModel):
    subject_id: str
    hadm_id: str
    model_version: str
    readmission_probability: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    management_group: str | None
    top_features: list[Feature]


class S5Prediction(BaseModel):
    subject_id: int = Field(strict=True)
    hadm_id: int = Field(strict=True)
    prediction_time: datetime
    model_version: Literal["S5_48H_FP32"]
    risk_probability: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    threshold: float = Field(strict=True, ge=0, le=1, allow_inf_nan=False)
    management_group: Literal["표준관리군", "집중관리군"]


class S5IncreasingFactor(BaseModel):
    feature: str
    value: str | float | bool | None
    shap_pp: float = Field(strict=True, gt=0, allow_inf_nan=False)
    direction: Literal["increase"]


class S5Explanation(BaseModel):
    risk_increasing_factors: list[S5IncreasingFactor] = Field(max_length=5)


def reject_invalid_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


# Provisional request schema, based on demo_001_request.json.
# Naive timestamps in this synthetic DB are interpreted as Korea local time.
KST = timezone(timedelta(hours=9))
LAB_UNITS = {
    "creatinine": "mg/dL", "bun": "mg/dL", "sodium": "mEq/L",
    "potassium": "mEq/L", "hemoglobin": "g/dL", "wbc": "K/uL",
    "platelet": "K/uL", "bicarbonate": "mEq/L", "glucose": "mg/dL",
}
COMORBIDITY_CODES = ("af", "ihd", "htn", "vhd", "ckd", "dm", "copd")
MEDICATION_CODES = ("loop_diuretic", "beta_blocker", "acei", "arb", "arni", "mra", "sglt2i")
CXR_FIELDS = ("cxr_cardiomegaly", "cxr_pleural_effusion", "cxr_edema")
ECG_STATUS_FIELDS = ("ecg_af_status", "ecg_lbbb_status", "ecg_lvh_status")


def local_time(value: datetime) -> datetime:
    return value.replace(tzinfo=KST) if value.tzinfo is None else value.astimezone(KST)


def build_prediction_payload(patient, admission, s5_demo=None) -> tuple[dict, list[str]]:
    """Use validated PatientDetail / AdmissionDetail, not the fixed test JSON."""
    warnings = []
    lab = admission.labs
    med = admission.medications
    ecg = admission.ecg
    echo = admission.echo
    cxr = admission.cxr
    # Use the synthetic data snapshot, not the current wall clock or expected discharge.
    times = [local_time(s.as_of_time) for s in (lab, med) if s is not None]
    prediction_time = max(times) if times else None
    admittime = local_time(admission.admittime)
    if s5_demo:
        expected_at = datetime.fromisoformat(s5_demo["expected_discharge_at"])
        prediction_time = expected_at - timedelta(hours=48)
        if admission.expected_discharge != expected_at.date():
            warnings.append("DB 퇴원 예정일과 S5 데모 예정 시각이 일치하지 않습니다.")
        if len(times) != 2 or any(t != prediction_time for t in times):
            warnings.append("혈액검사·약물 스냅샷이 S5 데모 기준 시각과 일치하지 않습니다.")
        if prediction_time < admittime:
            warnings.append("S5 데모 예측 기준 시각이 입원 이전입니다.")
        ecg_at = datetime.fromisoformat(s5_demo["ecg_at"])
        echo_at = datetime.fromisoformat(s5_demo["echo_at"])
        if not ecg or ecg.exam_date != ecg_at.date() or not admittime <= ecg_at <= prediction_time:
            ecg = None
        if not echo or not admittime <= echo_at <= prediction_time:
            echo = None
        cxr = None
    if prediction_time is None:
        warnings.append("혈액검사·약물 스냅샷 기준 시각이 없어 예측 시점을 확정할 수 없습니다.")
    if len(set(times)) > 1:
        warnings.append("혈액검사와 약물의 기준 시각이 다릅니다. 동일 예측 시점 기준으로 확인해 주세요.")
    if any(t < admittime for t in times):
        warnings.append("입원일시 이전의 스냅샷 기준 시각이 있습니다.")
    if prediction_time is not None and not s5_demo:
        exam_dates = [ecg.exam_date if ecg else None, cxr.exam_date if cxr else None]
        if echo:
            exam_dates.extend([echo.lvef_date, echo.lvedd_date, echo.la_dimen_date])
        if any(d is not None and d > prediction_time.date() for d in exam_dates):
            warnings.append("예측 기준일 이후 검사 결과가 포함되어 있습니다.")
    lab_by_code = {item.lab_code: item for item in lab.items} if lab else {}
    lab_items = []
    for code, default_unit in LAB_UNITS.items():
        item = lab_by_code.get(code)
        lab_items.append({
            "lab_code": code,
            "first_value": item.first_value if item else None,
            "last_value": item.last_value if item else None,
            "unit": item.unit if item else default_unit,
        })
        if item and item.unit is None and (item.first_value is not None or item.last_value is not None):
            warnings.append(f"{code} 검사 단위가 확인되지 않습니다.")
    no_cxr = cxr is None or (cxr.exam_date is None and all(getattr(cxr, f) is None for f in CXR_FIELDS))
    if cxr is not None and cxr.exam_date is None and not no_cxr:
        warnings.append("CXR 소견은 있으나 검사일이 없습니다.")
    cxr_map = {1: "positive", 0: "negative", -1: "uncertain", None: "unmentioned"}
    payload = {
        "subject_id": patient.subject_id,
        "hadm_id": admission.hadm_id,
        "gender": patient.gender,
        "age": patient.age,
        "admittime": admittime.isoformat(),
        "dischtime": None,  # get_patient only returns current admissions
        "prediction_time": prediction_time.isoformat() if prediction_time else None,
        "prior_admission_count": admission.prior_admission_count,
        "prior_admission_count_365d": admission.prior_admission_count_365d,
        "has_prior_admission": admission.has_prior_admission,
        "labs": {"items": lab_items},
        "comorbidities": {"items": [
            {"code": code, "present": getattr(admission.comorbidities, f"has_{code}_prior", None)}
            for code in COMORBIDITY_CODES
        ]},
        "medications": {"flags": {
            code: getattr(med.flags, f"rx_{code}_pre24h_enteral", None) if med else None
            for code in MEDICATION_CODES
        }},
        "ecg": {
            **{f: getattr(ecg, f, None) for f in ("heart_rate", "qrs_duration", "qtc_bazett")},
            **{f: getattr(ecg, f) if ecg else "no_ecg" for f in ECG_STATUS_FIELDS},
        },
        "echo": {
            f"echo_{field}": getattr(echo, f"{field}_last", None)
            if not s5_demo or getattr(echo, f"{field}_date", None) == echo_at.date() else None
            for field in ("lvef", "lvedd", "la_dimen")
        },
    }
    if not s5_demo:
        payload["cxr"] = {f: "no_cxr" if no_cxr else cxr_map[getattr(cxr, f)] for f in CXR_FIELDS}
    return payload, warnings


def load_prediction_payload(subject_id: str, hadm_id: str, connection) -> tuple[dict, list[str]]:
    # main.py imports this router; import the existing query function only at request time
    # to avoid a circular import during app startup.
    from app.main import PatientDetail, get_patient
    patient = PatientDetail.model_validate(get_patient(connection=connection, subject_id=subject_id))
    admission = next((a for a in patient.current_admissions if a.hadm_id == hadm_id), None)
    if admission is None:
        raise HTTPException(404, "선택한 환자의 현재 입원 기록을 찾을 수 없습니다.")
    demo_enabled = os.getenv("HEARTLINK_S5_DEMO") == "1" or live_s5_request_file()
    s5_demo = CASES.get((subject_id, hadm_id)) if demo_enabled else None
    return build_prediction_payload(patient, admission, s5_demo)


def post_prediction(base_url: str, payload: dict, *, explain: bool = False) -> dict:
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError:
        raise HTTPException(503, "예측 API 주소 설정을 확인해 주세요.") from None
    if url.scheme not in {"http", "https"} or not url.hostname or url.path or url.query or url.fragment or url.username is not None:
        raise HTTPException(503, "예측 API의 Base URL 설정을 확인해 주세요.")

    connection_type = HTTPSConnection if url.scheme == "https" else HTTPConnection
    timeout = EXPLANATION_TIMEOUT_SECONDS if explain else TIMEOUT_SECONDS
    endpoint = "/predict-with-explanation" if explain else "/predict"
    connection = connection_type(url.hostname, port, timeout=timeout)
    try:
        request_body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        connection.request("POST", endpoint, request_body, {"Content-Type": "application/json"})
        upstream = connection.getresponse()
        if upstream.status != 200:
            raise HTTPException(502, f"예측 API에서 요청을 처리하지 못했습니다. (HTTP {upstream.status})")
        body = json.loads(upstream.read(), parse_constant=reject_invalid_constant)
        if not isinstance(body, dict):
            raise ValueError("Prediction response must be an object")
        return body
    except TimeoutError:
        raise HTTPException(504, "예측 API의 응답 시간이 초과되었습니다.") from None
    except (OSError, HTTPClientError) as exc:
        print("Prediction API Error:", repr(exc), flush=True)
        raise HTTPException(502, "예측 API에 연결할 수 없습니다. 서버 실행 상태와 네트워크를 확인해 주세요.") from None
    except ValueError:
        raise HTTPException(502, "예측 API의 응답 형식을 확인해 주세요.") from None
    finally:
        connection.close()


def request_prediction(payload: dict) -> dict:
    is_s5_case = (payload["subject_id"], payload["hadm_id"]) in CASES
    s5_demo = is_s5_case and os.getenv("HEARTLINK_S5_DEMO") == "1"
    base_url = MOCK_URL if s5_demo else os.getenv("HEARTLINK_PREDICTION_API_URL", "").strip().rstrip("/")
    body = post_prediction(base_url, payload)
    try:
        prediction = Prediction.model_validate(body)
    except ValueError:
        raise HTTPException(502, "예측 API의 응답 형식을 확인해 주세요.") from None
    if (prediction.subject_id, prediction.hadm_id) != (payload["subject_id"], payload["hadm_id"]):
        raise HTTPException(502, "선택한 환자·입원과 예측 결과의 식별자가 일치하지 않습니다.")
    if is_s5_case and (prediction.model_version == MOCK_VERSION) != s5_demo:
        raise HTTPException(502, "S5 데모 설정과 예측 결과의 모델 구분이 일치하지 않습니다.")
    return body


def live_s5_request_file() -> str | None:
    return None if os.getenv("HEARTLINK_S5_DEMO") == "1" else os.getenv("HEARTLINK_S5_LIVE_REQUEST_FILE")


def load_live_s5_requests(request_file: str) -> dict[tuple[str, str], dict]:
    try:
        catalog = json.loads(Path(request_file).read_text(encoding="utf-8"), parse_constant=reject_invalid_constant)
        requests = {(r["subject_id"], r["hadm_id"]): r for r in catalog["requests"]}
        mapped = {
            (row["demo_subject_id"], row["demo_hadm_id"]): requests[row["subject_id"], row["hadm_id"]]
            for row in catalog["id_mapping"]
        }
        used_ids = {(r["subject_id"], r["hadm_id"]) for r in mapped.values()}
        if (set(mapped) != CASES.keys() or len(mapped) != len(catalog["id_mapping"]) or
            len(used_ids) != len(mapped) or len(requests) != len(mapped) or
            len(requests) != len(catalog["requests"]) or
            any(type(value) is not int or value <= 0 for ids in requests for value in ids)):
            raise ValueError("Invalid S5 demo mappings")
        return mapped
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "실제 S5 요청 파일의 가상 환자 ID 매핑을 확인해 주세요.") from None


def validated_live_s5_request(payload: dict, request_file: str) -> dict:
    subject_id, hadm_id = payload["subject_id"], payload["hadm_id"]
    request = load_live_s5_requests(request_file).get((subject_id, hadm_id))
    if request is None:
        raise HTTPException(422, "실제 S5 확인 화면에서는 D001~D010의 지정 입원만 조회할 수 있습니다.")
    if any(request.get(field) != payload[field] for field in ("admittime", "prediction_time")):
        raise HTTPException(422, "DB 기준 시각과 실제 S5 요청이 일치하지 않습니다.")
    current_values = {
        key: payload[key] for key in ("age", "gender", "prior_admission_count", "prior_admission_count_365d")
    }
    current_values.update({f"has_{item['code']}_prior": item["present"] for item in payload["comorbidities"]["items"]})
    for item in payload["labs"]["items"]:
        if item["lab_code"] != "platelet":
            current_values.update({f"{item['lab_code']}_{when}": item[f"{when}_value"] for when in ("first", "last")})
    for code in ("loop_diuretic", "beta_blocker", "acei", "arb", "mra"):
        value = payload["medications"]["flags"][code]
        current_values[f"rx_{code}_pre24h_enteral"] = "Unknown" if value is None else str(value)
    current_values.update(payload["ecg"])
    current_values.update(payload["echo"])
    if any(key not in request or request[key] != value for key, value in current_values.items()):
        raise HTTPException(422, "현재 환자 임상정보와 검증된 실제 S5 요청 값이 일치하지 않습니다.")
    return request


def request_live_s5(payload: dict, request_file: str, *, explain: bool = False) -> dict:
    subject_id, hadm_id = payload["subject_id"], payload["hadm_id"]
    request = validated_live_s5_request(payload, request_file)
    base_url = os.getenv("HEARTLINK_PREDICTION_API_URL", "").strip().rstrip("/")
    body = post_prediction(base_url, request, explain=explain)
    try:
        result = S5Prediction.model_validate(body)
        explanation = S5Explanation.model_validate(body.get("explanation")) if explain else None
    except ValueError:
        raise HTTPException(502, "A의 실제 S5 응답 형식을 확인해 주세요.") from None
    if (result.subject_id, result.hadm_id) != (request["subject_id"], request["hadm_id"]) or (
        result.prediction_time != datetime.fromisoformat(request["prediction_time"])
    ):
        raise HTTPException(502, "A의 실제 S5 응답이 선택한 입원 및 기준 시각과 일치하지 않습니다.")
    expected_group = "집중관리군" if result.risk_probability >= result.threshold else "표준관리군"
    if result.management_group != expected_group:
        raise HTTPException(502, "A의 예측 확률과 관리군이 일치하지 않습니다.")
    return {
        "subject_id": payload["subject_id"],
        "hadm_id": payload["hadm_id"],
        "model_version": result.model_version,
        "readmission_probability": result.risk_probability,
        "threshold": result.threshold,
        "management_group": result.management_group,
        "top_features": [
            {"feature": factor.feature, "feature_value": factor.value,
             "shap_value_pp": factor.shap_pp, "direction": factor.direction}
            for factor in explanation.risk_increasing_factors
        ] if explanation else [],
    }


@router.get("/{subject_id}/admissions/{hadm_id}/prediction-request")
def prediction_request_preview(subject_id: str, hadm_id: str, response: Response,
                               connection: Annotated[object, Depends(get_connection)]):
    """Development preview: no external model call and no risk prediction."""
    response.headers["Cache-Control"] = "no-store"
    payload, warnings = load_prediction_payload(subject_id, hadm_id, connection)
    return {"payload": payload, "warnings": warnings}


@router.get("/{subject_id}/admissions/{hadm_id}/readmission-prediction")
def readmission_prediction(subject_id: str, hadm_id: str, response: Response,
                           connection: Annotated[object, Depends(get_connection)]):
    response.headers["Cache-Control"] = "no-store"
    payload = checked_prediction_payload(subject_id, hadm_id, connection)
    request_file = live_s5_request_file()
    if request_file:
        return request_live_s5(payload, request_file)
    return request_prediction(payload)


@router.get("/{subject_id}/admissions/{hadm_id}/readmission-explanation")
def readmission_explanation(subject_id: str, hadm_id: str, response: Response,
                            connection: Annotated[object, Depends(get_connection)]):
    response.headers["Cache-Control"] = "no-store"
    request_file = live_s5_request_file()
    if not request_file:
        raise HTTPException(404, "실제 S5 확인 화면에서 기여요인을 조회할 수 있습니다.")
    return request_live_s5(checked_prediction_payload(subject_id, hadm_id, connection), request_file, explain=True)


def checked_prediction_payload(subject_id: str, hadm_id: str, connection) -> dict:
    payload, warnings = load_prediction_payload(subject_id, hadm_id, connection)
    if warnings:
        raise HTTPException(422, "예측 입력 검증 필요: " + " / ".join(warnings))
    return payload
