"""Read-only patient histories for clinical review, independent of prediction inputs."""
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from psycopg import Connection
from pydantic import AwareDatetime, BaseModel

from app.database import get_connection


router = APIRouter(prefix="/patients", tags=["과거력"])
KST = timezone(timedelta(hours=9))
Availability = Literal["recorded", "no_records", "unknown"]


class Diagnosis(BaseModel):
    diagnosis_name: str
    diagnosis_code: str | None
    code_system: str | None
    source: str
    is_synthetic: bool


class MedicalCondition(BaseModel):
    history_id: int
    condition_name: str
    diagnosed_on: date | None
    diagnosis_code: str | None
    code_system: str | None
    source: str
    is_synthetic: bool


class MedicalHistory(BaseModel):
    status: Availability
    conditions: list[MedicalCondition]


class IntensiveCareStay(BaseModel):
    intime: datetime
    outtime: datetime


class PastAdmission(BaseModel):
    hadm_id: str
    admitted_at: datetime
    discharged_at: datetime
    source: str | None
    is_synthetic: bool
    icu_stays: list[IntensiveCareStay] | None
    primary_diagnosis: Diagnosis | None
    secondary_diagnoses: list[Diagnosis]


class AdmissionCounts(BaseModel):
    total: int
    last_30_days: int
    last_90_days: int
    last_365_days: int


class AdmissionGroup(BaseModel):
    diagnosis_name: str | None
    diagnosis_code: str | None
    code_system: str | None
    count: int
    latest_admitted_at: datetime
    records: list[PastAdmission]


class AdmissionHistory(BaseModel):
    status: Availability
    cutoff_at: datetime
    counts: AdmissionCounts | None
    groups: list[AdmissionGroup]


class ClinicalHistory(BaseModel):
    subject_id: str
    hadm_id: str
    medical_history: MedicalHistory
    admission_history: AdmissionHistory


def availability(has_records: bool, reviewed_at: datetime | None) -> Availability:
    if has_records:
        return "recorded"
    return "no_records" if reviewed_at is not None else "unknown"


def group_admissions(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        diagnoses = row["diagnoses"]
        primary = next((diagnosis for diagnosis in diagnoses if diagnosis["diagnosis_role"] == "primary"), None)
        if primary and primary["diagnosis_code"]:
            key = (primary["code_system"], primary["diagnosis_code"])
        elif primary:
            key = (None, primary["diagnosis_name"])
        else:
            key = None
        group = groups.setdefault(key, {
            "diagnosis_name": primary["diagnosis_name"] if primary else None,
            "diagnosis_code": primary["diagnosis_code"] if primary else None,
            "code_system": primary["code_system"] if primary else None,
            "count": 0,
            "latest_admitted_at": row["admitted_at"],
            "records": [],
        })
        group["count"] += 1
        group["records"].append({
            **row,
            "primary_diagnosis": primary,
            "secondary_diagnoses": [diagnosis for diagnosis in diagnoses if diagnosis["diagnosis_role"] == "secondary"],
        })
    return sorted(
        groups.values(),
        key=lambda group: (group["diagnosis_name"] is not None, group["count"], group["latest_admitted_at"]),
        reverse=True,
    )


@router.get("/{subject_id}/admissions/{hadm_id}/clinical-history", response_model=ClinicalHistory)
def get_clinical_history(
    subject_id: str,
    hadm_id: str,
    response: Response,
    connection: Annotated[Connection, Depends(get_connection)],
    prediction_time: AwareDatetime | None = None,
):
    response.headers["Cache-Control"] = "no-store"
    context = connection.execute("""
        SELECT a.admittime, p.medical_history_reviewed_at, p.admission_history_reviewed_at
        FROM cdss_demo.admissions AS a
        JOIN cdss_demo.patients AS p USING (subject_id)
        WHERE a.subject_id = %s AND a.hadm_id = %s
    """, (subject_id, hadm_id)).fetchone()
    if context is None:
        raise HTTPException(404, "선택한 환자의 입원 기록을 찾을 수 없습니다.")

    # The database stores local KST timestamps without a time zone.
    model_cutoff = (prediction_time.astimezone(KST).replace(tzinfo=None)
                    if prediction_time is not None else context["admittime"])
    cutoff = min(context["admittime"], model_cutoff)
    conditions = connection.execute("""
        SELECT history_id, condition_name, diagnosed_on, diagnosis_code, code_system, source, is_synthetic
        FROM cdss_demo.medical_history
        WHERE subject_id = %s AND (diagnosed_on IS NULL OR diagnosed_on <= %s)
        ORDER BY condition_name, diagnosed_on DESC NULLS LAST, history_id
    """, (subject_id, model_cutoff.date())).fetchall()
    rows = connection.execute("""
        SELECT past.hadm_id, past.admittime AS admitted_at, past.dischtime AS discharged_at,
               past.history_source AS source, past.history_is_synthetic AS is_synthetic,
               past.history_icu_stays AS icu_stays,
               COALESCE(d.diagnoses, '[]'::jsonb) AS diagnoses
        FROM cdss_demo.admissions AS past
        LEFT JOIN LATERAL (
            SELECT jsonb_agg(to_jsonb(dx) - 'hadm_id' - 'sequence_no' ORDER BY dx.sequence_no) AS diagnoses
            FROM cdss_demo.admission_diagnoses AS dx
            WHERE dx.hadm_id = past.hadm_id
        ) AS d ON true
        WHERE past.subject_id = %s AND past.hadm_id <> %s
          AND past.dischtime <= %s AND past.admittime <= past.dischtime
        ORDER BY past.admittime DESC, past.hadm_id
    """, (subject_id, hadm_id, cutoff)).fetchall()

    admission_status = availability(bool(rows), context["admission_history_reviewed_at"])
    counts = None
    if admission_status != "unknown":
        counts = {"total": len(rows)}
        for days in (30, 90, 365):
            since = cutoff - timedelta(days=days)
            counts[f"last_{days}_days"] = sum(row["discharged_at"] >= since for row in rows)

    return {
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "medical_history": {
            "status": availability(bool(conditions), context["medical_history_reviewed_at"]),
            "conditions": conditions,
        },
        "admission_history": {
            "status": admission_status,
            "cutoff_at": cutoff.replace(tzinfo=KST),
            "counts": counts,
            "groups": group_admissions(rows),
        },
    }
