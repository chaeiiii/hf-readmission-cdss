"""실행: python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"""
from datetime import date, datetime
import os
import re
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
import psycopg

from app.c2_input import router as c2_input_router
from app.c2_evaluate import router as c2_evaluation_router
from app.outcomes import router as outcomes_router
from app.c2_results import router as c2_results_router
from app.clinical_history import router as clinical_history_router
from app.database import get_connection, get_write_connection
from app.patient_education import router as patient_education_router
from app.readmission_prediction import live_s5_request_file, load_live_s5_requests, router as readmission_prediction_router


class PatientSummary(BaseModel):
    subject_id: str
    patient_name: str
    gender: Literal["M", "F", "U"]
    age: int = Field(ge=0)
    birth_date: date | None = None


class PatientSearchResponse(BaseModel):
    items: list[PatientSummary]
    total: int


class AdmissionSummary(BaseModel):
    hadm_id: str
    admittime: datetime
    expected_discharge: date | None
    prior_admission_count: int | None = None
    prior_admission_count_365d: int | None = None
    has_prior_admission: int | None = None
    attending_physician: str | None = None
    department: str | None = None


class ComorbiditySummary(BaseModel):
    has_af_prior: Literal[0, 1] | None
    has_ihd_prior: Literal[0, 1] | None
    has_htn_prior: Literal[0, 1] | None
    has_vhd_prior: Literal[0, 1] | None
    has_ckd_prior: Literal[0, 1] | None
    has_dm_prior: Literal[0, 1] | None
    has_copd_prior: Literal[0, 1] | None


COMORBIDITY_FIELDS = tuple(ComorbiditySummary.model_fields)
LAB_CODES = (
    "creatinine", "bun", "sodium", "potassium", "hemoglobin",
    "wbc", "platelet", "bicarbonate", "glucose",
)


class LabItem(BaseModel):
    lab_code: str
    display_name: str
    unit: str | None
    first_value: float | None = Field(ge=0, allow_inf_nan=False)
    last_value: float | None = Field(ge=0, allow_inf_nan=False)


class LabSnapshot(BaseModel):
    as_of_time: datetime
    items: list[LabItem]


class MedicationFlags(BaseModel):
    rx_loop_diuretic_pre24h_enteral: Literal[0, 1] | None
    rx_beta_blocker_pre24h_enteral: Literal[0, 1] | None
    rx_acei_pre24h_enteral: Literal[0, 1] | None
    rx_arb_pre24h_enteral: Literal[0, 1] | None
    rx_arni_pre24h_enteral: Literal[0, 1] | None
    rx_mra_pre24h_enteral: Literal[0, 1] | None
    rx_sglt2i_pre24h_enteral: Literal[0, 1] | None


MEDICATION_FIELDS = tuple(MedicationFlags.model_fields)


class MedicationSnapshot(BaseModel):
    as_of_time: datetime
    flags: MedicationFlags


EcgStatus = Literal["explicit", "uncertain", "unmentioned", "no_ecg"]


class EcgResult(BaseModel):
    exam_date: date | None
    heart_rate: float | None
    qrs_duration: float | None
    qtc_bazett: float | None
    ecg_af_status: EcgStatus
    ecg_lbbb_status: EcgStatus
    ecg_lvh_status: EcgStatus


class EchoResult(BaseModel):
    lvef_last: float | None
    lvef_date: date | None
    lvedd_last: float | None
    lvedd_date: date | None
    la_dimen_last: float | None
    la_dimen_date: date | None


class CxrResult(BaseModel):
    exam_date: date | None
    cxr_cardiomegaly: Literal[-1, 0, 1] | None
    cxr_pleural_effusion: Literal[-1, 0, 1] | None
    cxr_edema: Literal[-1, 0, 1] | None


class AdmissionDetail(AdmissionSummary):
    medical_history_summary: list[str] | None = None
    ecg: EcgResult | None
    echo: EchoResult | None
    cxr: CxrResult | None
    # 행 자체가 없을 때만 null입니다. 행이 있고 7개 값이 모두 null인 경우와 구분합니다.
    comorbidities: ComorbiditySummary | None
    labs: LabSnapshot | None
    medications: MedicationSnapshot | None


class PatientDetail(PatientSummary):
    current_admissions: list[AdmissionDetail]


class ExpectedDischargeUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_discharge: date | None = Field(
        ...,
        description="YYYY-MM-DD 형식의 퇴원 예정일. null을 보내면 예정일을 해제합니다.",
        examples=["2026-11-14"],
    )

    @field_validator("expected_discharge", mode="before")
    @classmethod
    def validate_date_format(cls, value):
        if value is not None and (
            not isinstance(value, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None
        ):
            raise ValueError("YYYY-MM-DD 형식의 날짜 또는 null을 입력해 주세요.")
        return value


class ExpectedDischargeResponse(AdmissionSummary):
    subject_id: str


app = FastAPI(
    title="CDSS 가상 환자 조회 API",
    version="0.7.0",
    description="가상 환자 조회, 퇴원 예정일 저장, 재입원 예측 및 퇴원교육 초안 API.",
)
origins = [value.strip() for value in os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
).split(",") if value.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "PATCH", "POST"],
    allow_headers=["Content-Type"],
)
router = APIRouter(prefix="/patients", tags=["환자 조회"])
Connection = Annotated[psycopg.Connection, Depends(get_connection)]
WriteConnection = Annotated[psycopg.Connection, Depends(get_write_connection)]
PATIENT_DISPLAY_NAME = """
    CASE WHEN p.patient_name ~ '^가상환자 [A-J]$'
              AND p.subject_id = 'D0' || lpad(strpos('ABCDEFGHIJ', right(p.patient_name, 1))::text, 2, '0')
         THEN '가상환자 ' || right(p.subject_id, 2)
         ELSE p.patient_name
    END
"""


@app.get("/health", tags=["실행 확인"])
def health():
    """API 프로세스 확인입니다. 이 응답만으로 DB 연결 성공을 의미하지는 않습니다."""
    return {"status": "ok", "service": "cdss-patient-api"}


@app.get("/health/db", tags=["실행 확인"])
def database_health(connection: Connection):
    """서비스용 가상 데이터 테이블 9개에 실제 조회가 가능한지 확인합니다."""
    connection.execute("SELECT birth_date FROM cdss_demo.patients LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.admissions LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.comorbidities LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.lab_features LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.lab_items LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.ecg_results LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.echo_results LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.cxr_results LIMIT 1").fetchone()
    connection.execute("SELECT 1 FROM cdss_demo.medications LIMIT 1").fetchone()
    return {"status": "ok", "database": "connected", "schema": "cdss_demo"}


@router.get("", response_model=PatientSearchResponse)
def search_patients(
    connection: Connection,
    subject_id: Annotated[str | None, Query(min_length=1, max_length=64, description="기존 호출 호환용 정확한 환자 ID. q와 함께 사용하지 않습니다.")] = None,
    q: Annotated[str | None, Query(min_length=1, max_length=100, description="환자 ID 전체 또는 환자 이름 일부. 현재 입원 환자만 검색합니다.")] = None,
    limit: Annotated[int, Query(ge=1, le=50, description="검색 결과 최대 표시 건수")] = 20,
):
    """q는 ID 완전 일치 또는 이름 부분 일치입니다. %, _, !도 문자 그대로 찾습니다."""
    if (subject_id is None) == (q is None):
        raise HTTPException(422, "q(환자 ID 또는 이름) 또는 subject_id 중 하나만 입력해 주세요.")
    if subject_id is not None:
        subject_id = subject_id.strip()
        if not subject_id:
            raise HTTPException(422, "환자 ID를 입력해 주세요.")
        rows = connection.execute(
            f"""
            SELECT p.subject_id, {PATIENT_DISPLAY_NAME} AS patient_name, p.gender, p.age, p.birth_date
            FROM cdss_demo.patients AS p
            WHERE p.subject_id = %s
              AND EXISTS (
                  SELECT 1 FROM cdss_demo.admissions AS a
                  WHERE a.subject_id = p.subject_id AND a.dischtime IS NULL
              )
            ORDER BY p.subject_id
            """,
            (subject_id,),
        ).fetchall()
        return {"items": rows, "total": len(rows)}
    term = q.strip()
    if not term:
        raise HTTPException(422, "환자 ID 또는 이름을 입력해 주세요.")
    # SQL 바인딩과 별개로 LIKE의 특수 문자를 이스케이프하여 전체 목록 오검색을 막습니다.
    literal = term.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    rows = connection.execute(
        f"""
        SELECT p.subject_id, display.patient_name, p.gender, p.age, p.birth_date,
               COUNT(*) OVER() AS search_total
        FROM cdss_demo.patients AS p
        CROSS JOIN LATERAL (SELECT {PATIENT_DISPLAY_NAME} AS patient_name) AS display
        WHERE (LOWER(p.subject_id) = LOWER(%s)
               OR display.patient_name ILIKE %s ESCAPE '!'
               OR p.patient_name ILIKE %s ESCAPE '!')
          AND EXISTS (
              SELECT 1 FROM cdss_demo.admissions AS a
              WHERE a.subject_id = p.subject_id AND a.dischtime IS NULL
          )
        ORDER BY CASE WHEN LOWER(p.subject_id) = LOWER(%s) THEN 0 ELSE 1 END,
                 display.patient_name, p.subject_id
        LIMIT %s
        """,
        (term, f"%{literal}%", f"%{literal}%", term, limit),
    ).fetchall()
    total = rows[0]["search_total"] if rows else 0
    return {"items": [{key: value for key, value in row.items() if key != "search_total"} for row in rows], "total": total}


@router.get("/current", response_model=PatientSearchResponse)
def list_current_patients(connection: Connection):
    """현재 입원 환자 목록은 예측·교육 생성 이력에 의존하지 않습니다."""
    rows = connection.execute(
        f"""
        SELECT p.subject_id, {PATIENT_DISPLAY_NAME} AS patient_name, p.gender, p.age, p.birth_date
        FROM cdss_demo.patients AS p
        WHERE EXISTS (
            SELECT 1 FROM cdss_demo.admissions AS a
            WHERE a.subject_id = p.subject_id AND a.dischtime IS NULL
        )
        ORDER BY p.subject_id
        """
    ).fetchall()
    return {"items": rows, "total": len(rows)}


@router.get("/s5-live", response_model=PatientSearchResponse)
def list_s5_live_patients(connection: Connection):
    request_file = live_s5_request_file()
    if not request_file:
        raise HTTPException(404, "실제 S5 확인 화면에서 사용할 수 있는 목록입니다.")
    subject_ids, admission_ids = zip(*load_live_s5_requests(request_file))
    rows = connection.execute(
        f"""
        SELECT p.subject_id, {PATIENT_DISPLAY_NAME} AS patient_name, p.gender, p.age, p.birth_date
        FROM unnest(%s::text[], %s::text[]) AS demo(subject_id, hadm_id)
        JOIN cdss_demo.patients AS p ON p.subject_id = demo.subject_id
        JOIN cdss_demo.admissions AS a
            ON a.subject_id = demo.subject_id AND a.hadm_id = demo.hadm_id AND a.dischtime IS NULL
        ORDER BY p.subject_id
        """,
        (list(subject_ids), list(admission_ids)),
    ).fetchall()
    return {"items": rows, "total": len(rows)}


@router.get("/{subject_id}", response_model=PatientDetail)
def get_patient(
    connection: Connection,
    subject_id: Annotated[str, Path(min_length=1, max_length=64)],
    include_history_summary: bool = False,
):
    """환자 선택 후 현재 입원정보를 함께 반환합니다. 여러 건이면 모두 반환합니다."""
    patient = connection.execute(
        f"""
        SELECT p.subject_id, {PATIENT_DISPLAY_NAME} AS patient_name, p.gender, p.age, p.birth_date
        FROM cdss_demo.patients AS p WHERE p.subject_id = %s
        """,
        (subject_id,),
    ).fetchone()
    if patient is None:
        raise HTTPException(404, "해당 환자를 찾을 수 없습니다.")
    admissions = connection.execute(
        """
        SELECT a.hadm_id, a.admittime, a.expected_discharge,
               a.attending_physician,
               a.department,
               a.prior_admission_count,
               a.prior_admission_count_365d,
               a.has_prior_admission,
               c.hadm_id AS comorbidity_hadm_id,
               c.has_af_prior, c.has_ihd_prior, c.has_htn_prior,
               c.has_vhd_prior, c.has_ckd_prior, c.has_dm_prior,
               c.has_copd_prior,
               f.hadm_id AS lab_hadm_id, f.as_of_time AS lab_as_of_time,
               f.creatinine_first, f.creatinine_last,
               f.bun_first, f.bun_last,
               f.sodium_first, f.sodium_last,
               f.potassium_first, f.potassium_last,
               f.hemoglobin_first, f.hemoglobin_last,
               f.wbc_first, f.wbc_last,
               f.platelet_first, f.platelet_last,
               f.bicarbonate_first, f.bicarbonate_last,
               f.glucose_first, f.glucose_last,
               m.hadm_id AS medication_hadm_id, m.as_of_time AS medication_as_of_time,
               m.rx_loop_diuretic_pre24h_enteral,
               m.rx_beta_blocker_pre24h_enteral,
               m.rx_acei_pre24h_enteral,
               m.rx_arb_pre24h_enteral,
               m.rx_arni_pre24h_enteral,
               m.rx_mra_pre24h_enteral,
               m.rx_sglt2i_pre24h_enteral,
               to_jsonb(e) - 'hadm_id' AS ecg,
               to_jsonb(t) - 'hadm_id' AS echo,
               to_jsonb(x) - 'hadm_id' AS cxr
        FROM cdss_demo.admissions AS a
        LEFT JOIN cdss_demo.comorbidities AS c ON c.hadm_id = a.hadm_id
        LEFT JOIN cdss_demo.lab_features AS f ON f.hadm_id = a.hadm_id
        LEFT JOIN cdss_demo.ecg_results AS e ON e.hadm_id = a.hadm_id
        LEFT JOIN cdss_demo.echo_results AS t ON t.hadm_id = a.hadm_id
        LEFT JOIN cdss_demo.cxr_results AS x ON x.hadm_id = a.hadm_id
        LEFT JOIN cdss_demo.medications AS m ON m.hadm_id = a.hadm_id
        WHERE a.subject_id = %s AND a.dischtime IS NULL
        ORDER BY a.admittime DESC, a.hadm_id
        """,
        (subject_id,),
    ).fetchall()
    history_by_admission = {}
    if include_history_summary and admissions:
        rows = connection.execute("""
            SELECT a.hadm_id,
                   CASE WHEN count(h.history_id) = 0 AND p.medical_history_reviewed_at IS NULL THEN NULL
                        ELSE coalesce(array_agg(DISTINCT h.condition_name ORDER BY h.condition_name)
                             FILTER (WHERE h.condition_name IS NOT NULL), '{}'::text[]) END AS conditions
            FROM cdss_demo.admissions AS a
            JOIN cdss_demo.patients AS p USING (subject_id)
            LEFT JOIN cdss_demo.medical_history AS h ON h.subject_id = a.subject_id
                 AND (h.diagnosed_on IS NULL OR h.diagnosed_on <= a.admittime::date)
            WHERE a.subject_id = %s AND a.hadm_id = ANY(%s)
            GROUP BY a.hadm_id, p.medical_history_reviewed_at
        """, (subject_id, [row["hadm_id"] for row in admissions])).fetchall()
        history_by_admission = {row["hadm_id"]: row["conditions"] for row in rows}
    # 입원이 여러 건이어도 검사 사전은 한 번만 조회합니다.
    lab_metadata = {}
    if any(admission.get("lab_hadm_id") is not None for admission in admissions):
        metadata_rows = connection.execute(
            """
            SELECT lab_code, display_name, unit
            FROM cdss_demo.lab_items
            WHERE lab_code = ANY(%s)
            ORDER BY sort_order, lab_code
            """,
            (list(LAB_CODES),),
        ).fetchall()
        lab_metadata = {row["lab_code"]: row for row in metadata_rows}
    details = []
    for admission in admissions:
        comorbidities = None
        if admission.get("comorbidity_hadm_id") is not None:
            comorbidities = {field: admission[field] for field in COMORBIDITY_FIELDS}
        labs = None
        if admission.get("lab_hadm_id") is not None:
            labs = {
                "as_of_time": admission["lab_as_of_time"],
                "items": [
                    {
                        "lab_code": code,
                        "display_name": lab_metadata.get(code, {}).get("display_name", code),
                        "unit": lab_metadata.get(code, {}).get("unit"),
                        "first_value": admission[f"{code}_first"],
                        "last_value": admission[f"{code}_last"],
                    }
                    for code in LAB_CODES
                ],
            }
        medications = None
        if admission.get("medication_hadm_id") is not None:
            medications = {
                "as_of_time": admission["medication_as_of_time"],
                "flags": {field: admission[field] for field in MEDICATION_FIELDS},
            }
        details.append({
                  "hadm_id": admission["hadm_id"],
                  "admittime": admission["admittime"],
                  "expected_discharge": admission["expected_discharge"],
                  "attending_physician": admission["attending_physician"],
                  "department": admission["department"],
                  "prior_admission_count": admission["prior_admission_count"],
                  "prior_admission_count_365d": admission["prior_admission_count_365d"],
                  "has_prior_admission": admission["has_prior_admission"],
                  "medical_history_summary": history_by_admission.get(admission["hadm_id"]),
                  "comorbidities": comorbidities,
                  "labs": labs,
                  "medications": medications,
                  "ecg": admission.get("ecg"),
                  "echo": admission.get("echo"),
                  "cxr": admission.get("cxr"), 
                  })
    return {**patient, "current_admissions": details}


@router.patch(
    "/{subject_id}/admissions/{hadm_id}/expected-discharge",
    response_model=ExpectedDischargeResponse,
    responses={
        404: {"description": "해당 환자의 입원 기록이 없음"},
        409: {"description": "이미 퇴원한 입원 기록"},
        422: {"description": "날짜 형식 오류 또는 입원일보다 이른 예정일"},
        503: {"description": "DB 저장 실패"},
    },
)
def update_expected_discharge(
    subject_id: Annotated[str, Path(min_length=1, max_length=64)],
    hadm_id: Annotated[str, Path(min_length=1, max_length=64)],
    payload: ExpectedDischargeUpdate,
    connection: WriteConnection,
):
    """선택한 환자의 현재 입원에 대해서만 예정일을 저장합니다. 실제 퇴원일은 바꾸지 않습니다."""
    admission = connection.execute(
        """
        SELECT subject_id, hadm_id, admittime, dischtime
        FROM cdss_demo.admissions
        WHERE subject_id = %s AND hadm_id = %s
        FOR UPDATE
        """,
        (subject_id, hadm_id),
    ).fetchone()
    if admission is None:
        raise HTTPException(404, "해당 환자의 입원 기록을 찾을 수 없습니다.")
    if admission["dischtime"] is not None:
        raise HTTPException(409, "이미 퇴원한 입원의 예정일은 수정할 수 없습니다. 다시 조회해 주세요.")
    if payload.expected_discharge is not None and payload.expected_discharge < admission["admittime"].date():
        raise HTTPException(422, "퇴원 예정일은 입원일보다 빠를 수 없습니다.")
    row = connection.execute(
        """
        UPDATE cdss_demo.admissions
        SET expected_discharge = %s
        WHERE subject_id = %s AND hadm_id = %s AND dischtime IS NULL
        RETURNING subject_id, hadm_id, admittime, expected_discharge
        """,
        (payload.expected_discharge, subject_id, hadm_id),
    ).fetchone()
    if row is None:
        raise HTTPException(409, "입원 기록이 변경되었습니다. 다시 조회해 주세요.")
    # 성공 응답 전에 COMMIT을 끝내서, 저장 실패를 200으로 표시하지 않습니다.
    connection.commit()
    return row


app.include_router(c2_results_router)
app.include_router(c2_evaluation_router)
app.include_router(router)
app.include_router(clinical_history_router)
app.include_router(readmission_prediction_router)
app.include_router(c2_input_router)
app.include_router(outcomes_router)
app.include_router(patient_education_router)
