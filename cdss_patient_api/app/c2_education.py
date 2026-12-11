"""Build a signed-B generation request from a saved, validated local C2 run."""
from datetime import datetime
import json
from pathlib import Path

from fastapi import HTTPException

from app.c2_input import build_demo_payload, is_isolated_c2_database, load_demo_cases, read_c2_admission
from app.c2_results import MODEL_VERSION, validate_prediction


CATALOG = Path(__file__).resolve().parents[2] / "outputs/heartlink-b-s5-live/HEARTLINK_B_13patients_draft.json"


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
    try:
        result = validate_prediction(stored, run["response"])
        matches = [row for row in json.loads(CATALOG.read_text(encoding="utf-8"))
                   if (row["subject_id"], row["hadm_id"]) == (subject_id, hadm_id)]
        if len(matches) != 1 or matches[0]["is_synthetic"] is not True:
            raise ValueError
        template = matches[0]
        context, plan = template["clinical_context"], template["discharge_plan"]
        expected = run["expected_discharge"].isoformat()
        if (datetime.fromisoformat(context["admitted_at"]) != stored.admittime
                or (context["age"], context["gender"]) != (stored.age, stored.gender)
                or context["expected_discharge_date"] != expected
                or context["discharged_at"] is not None
                or context["prior_admissions"] != {
                    "count": history["prior_admission_count"], "count_365d": history["prior_admission_count_365d"],
                }
                or any(history["flags"][key] != value for key, value in context["comorbidities"].items())):
            raise ValueError

        # Use the same observations as C2. Older/context-only observations cannot be recast as current ones.
        cutoff = stored.prediction_time.isoformat()
        labs = context["labs"]
        medications = context["inpatient_medication_snapshot"]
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
        education_time = datetime.fromisoformat(plan["education_as_of"])
        if education_time < stored.prediction_time:
            # The demo draft can be prepared at evaluation time; the confirmation timestamps stay intact.
            plan["education_as_of"] = cutoff
        return {
            "is_synthetic": True, "subject_id": result.subject_id, "hadm_id": result.hadm_id,
            "model_result": run["response"], "clinical_context": context, "discharge_plan": plan,
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise HTTPException(409, "저장 C2 결과와 임상정보·퇴원 계획을 대조할 수 없습니다.") from None
