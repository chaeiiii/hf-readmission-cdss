"""Build a signed-B generation request from a saved, validated local C2 run."""
from datetime import date, datetime
import json
import os
from pathlib import Path

from fastapi import HTTPException

from app.c2_input import C2_LOCK, build_demo_payload, is_isolated_c2_database, load_demo_cases, local_time, read_c2_admission
from app.c2_results import MODEL_VERSION, validate_prediction


CATALOG = Path(__file__).resolve().parents[1] / "demo" / "c2_education_catalog.json"


def align_synthetic_plan(plan: dict, delta, cutoff: datetime, expected: date) -> dict:
    """Shift only synthetic dates and exclude plans not yet confirmed at the cutoff."""
    def shift(value, key):
        if isinstance(value, dict):
            return {k: shift(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [shift(v, key) for v in value]
        if isinstance(value, str):
            if key.endswith("_at") or key == "education_as_of":
                return (datetime.fromisoformat(value) + delta).isoformat()
            if key in {"appointment_date", "scheduled_date"}:
                return (date.fromisoformat(value) + delta).isoformat()
        return value

    plan = shift(plan, "")
    plan["education_as_of"] = cutoff.isoformat()
    confirmations = plan.get("confirmations", {})
    for key, value in confirmations.items():
        if value and datetime.fromisoformat(value) > cutoff:
            confirmations[key] = None

    def available(item):
        confirmed = item.get("confirmed_at")
        if "confirmed_at" in item and (not confirmed or datetime.fromisoformat(confirmed) > cutoff):
            return False
        return all(not item.get(key) or date.fromisoformat(item[key]) >= expected
                   for key in ("appointment_date", "scheduled_date"))

    for key in ("medications", "appointments", "followup_tests"):
        if isinstance(plan.get(key), list):
            eligible = [item for item in plan[key] if available(item)]
            plan[key] = eligible if eligible or confirmations.get(f"{key}_confirmed_at") else None
    for key in ("diet", "fluid", "activity", "weight", "contact"):
        if isinstance(plan.get(key), dict) and not available(plan[key]):
            plan[key] = None
    return plan


def generation_identity_matches(generation: dict, subject_id: str, hadm_id: str) -> bool:
    if generation.get("is_synthetic") is not True:
        return False
    ids = (generation.get("subject_id"), generation.get("hadm_id"))
    model = generation.get("model_result")
    if not isinstance(model, dict) or model.get("model_version") != MODEL_VERSION:
        return ids == (subject_id, hadm_id)
    case = load_demo_cases().get(subject_id)
    return (case is not None and case.admission_id == hadm_id
            and ids == (case.subject_id, case.hadm_id) == (model.get("subject_id"), model.get("hadm_id")))


def lock_c2_education_basis(conn, subject_id: str, hadm_id: str):
    if not conn.execute(f"SELECT pg_try_advisory_xact_lock({C2_LOCK}) AS acquired").fetchone()["acquired"]:
        raise HTTPException(409, "C2 평가가 진행 중입니다. 평가가 끝난 뒤 다시 시도해 주세요.")
    read_c2_admission(conn, subject_id, hadm_id, lock=True)


def current_c2_education_basis(conn, hadm_id: str):
    if not conn.execute("SELECT to_regclass('cdss_demo.c2_prediction_runs') AS runs").fetchone()["runs"]:
        return None
    return conn.execute("""
        SELECT a.expected_discharge, latest.response
        FROM cdss_demo.admissions a
        JOIN LATERAL (
            SELECT expected_discharge, response, error
            FROM cdss_demo.c2_prediction_runs
            WHERE hadm_id = a.hadm_id AND model_version = %s
            ORDER BY run_id DESC LIMIT 1
        ) latest ON latest.error IS NULL AND latest.expected_discharge = a.expected_discharge
        WHERE a.hadm_id = %s AND a.dischtime IS NULL
    """, (MODEL_VERSION, hadm_id)).fetchone()


def load_c2_education_payload(conn, subject_id: str, hadm_id: str) -> dict:
    if not is_isolated_c2_database(conn):
        raise HTTPException(403, "C2 교육 초안은 격리 시연 환경에서만 생성할 수 있습니다.")
    admission = read_c2_admission(conn, subject_id, hadm_id)
    run = conn.execute("""
        SELECT expected_discharge, prediction_time, input_snapshot, response, error
        FROM cdss_demo.c2_prediction_runs
        WHERE hadm_id = %s AND model_version = %s
        ORDER BY run_id DESC LIMIT 1
    """, (hadm_id, MODEL_VERSION)).fetchone()
    if not run or run["error"] is not None or run["expected_discharge"] != admission["expected_discharge"]:
        raise HTTPException(409, "현재 퇴원 예정일에 유효한 저장 C2 평가가 필요합니다.")
    stored = build_demo_payload(subject_id, hadm_id, admission, run["prediction_time"])
    snapshot = stored.model_dump(mode="json")
    if snapshot != run["input_snapshot"]:
        raise HTTPException(409, "현재 임상 입력과 저장 C2 평가의 입력이 일치하지 않습니다.")

    history = conn.execute("""
        SELECT a.prior_admission_count, a.prior_admission_count_365d, to_jsonb(c) AS flags
        FROM cdss_demo.admissions a
        LEFT JOIN cdss_demo.comorbidities c USING (hadm_id)
        WHERE a.subject_id = %s AND a.hadm_id = %s
    """, (subject_id, hadm_id)).fetchone()
    configured_catalog = os.getenv("HEARTLINK_C2_EDUCATION_CATALOG", "").strip()
    catalog_path = Path(configured_catalog) if configured_catalog else CATALOG
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(503, "승인된 C2 합성 교육 카탈로그 설정을 확인해 주세요.") from None

    try:
        result = validate_prediction(stored, run["response"])
        matches = [row for row in catalog
                   if (row["subject_id"], row["hadm_id"]) == (subject_id, hadm_id)]
        if len(matches) != 1 or matches[0]["is_synthetic"] is not True:
            raise ValueError
        template = matches[0]
        context, plan = template["clinical_context"], template["discharge_plan"]
        original_case = load_demo_cases()[subject_id]
        original_discharge = original_case.original_expected_discharge_at
        if (datetime.fromisoformat(context["admitted_at"]) != original_case.admittime
                or (context["age"], context["gender"]) != (stored.age, stored.gender)
                or original_discharge is None
                or context["expected_discharge_date"] != local_time(original_discharge).date().isoformat()
                or context["discharged_at"] is not None
                or context["prior_admissions"] != {
                    "count": history["prior_admission_count"], "count_365d": history["prior_admission_count_365d"],
                }
                or any(history["flags"][key] != value for key, value in context["comorbidities"].items())):
            raise ValueError

        # The catalog date identifies the synthetic source. The request uses the admission's
        # saved date after it has been matched to the validated C2 run above.
        delta = stored.admittime - original_case.admittime
        context["admitted_at"] = stored.admittime.isoformat()
        context["expected_discharge_date"] = admission["expected_discharge"].isoformat()
        plan = align_synthetic_plan(plan, delta, stored.prediction_time, admission["expected_discharge"])

        # Use the same observations as C2. Older/context-only observations cannot be recast as current ones.
        cutoff = stored.prediction_time.isoformat()
        labs = context["labs"]
        medications = context["inpatient_medication_snapshot"]
        for source in (labs, medications):
            source["as_of"] = (datetime.fromisoformat(source["as_of"]) + delta).isoformat()
        for item in labs["items"]:
            for phase in ("first", "last"):
                key = f"{item['lab_code']}_{phase}"
                if key in snapshot or datetime.fromisoformat(labs["as_of"]) != stored.prediction_time:
                    item[f"{phase}_value"] = snapshot.get(key)
        for group in medications["flags"]:
            key = f"rx_{group}_pre24h_enteral"
            if key in snapshot:
                medications["flags"][group] = {"0": 0, "1": 1, "Unknown": None}[snapshot[key]]
            elif datetime.fromisoformat(medications["as_of"]) != stored.prediction_time:
                medications["flags"][group] = None
        labs["as_of"] = medications["as_of"] = cutoff
        return {
            "is_synthetic": True, "subject_id": result.subject_id, "hadm_id": result.hadm_id,
            "model_result": run["response"], "clinical_context": context, "discharge_plan": plan,
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise HTTPException(409, "저장 C2 결과와 임상정보·퇴원 계획을 대조할 수 없습니다.") from None
