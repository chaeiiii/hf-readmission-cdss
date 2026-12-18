"""Run C2 evaluations for the isolated demo from the dashboard or batch."""
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
import json
import os
from time import perf_counter
from typing import Annotated
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from fastapi import APIRouter, HTTPException, Request as APIRequest, Response
import psycopg
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from app.c2_input import (
    C2_LOCK, KST, build_demo_payload, configured_c2_api_url, evaluation_window, is_isolated_c2_database,
    load_demo_cases, local_time, matching_demo_case, read_c2_admission,
)
from app.c2_results import C2_RESULT_ROWS, MODEL_VERSION, present_c2_result, validate_prediction
from app.database import connection_options, get_connection, get_write_connection
from app.readmission_prediction import reject_invalid_constant


router = APIRouter(prefix="/patients", tags=["격리 C2 평가 실행"])


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_discharge: Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]


def prepare_snapshot(payload):
    snapshot = payload.model_dump(mode="json")
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return snapshot, encoded, sha256(encoded).hexdigest()


def request_c2_evaluation(client, base_url, payload, encoded):
    raw, error = None, None
    start = perf_counter()
    try:
        request = Request(base_url + "/predict-with-explanation", method="POST", data=encoded,
                          headers={"Content-Type": "application/json"})
        with client.open(request, timeout=300) as response:
            body = json.load(response, parse_constant=reject_invalid_constant)
        if not isinstance(body, dict):
            raise ValueError("C2 response was not a JSON object")
        raw = body
        validate_prediction(payload, raw)
    except HTTPError as exc:
        error = f"C2 HTTP {exc.code}"
    except (URLError, OSError) as exc:
        error = "C2 transport failed: " + type(getattr(exc, "reason", exc)).__name__
    except ValidationError as exc:
        error = "C2 response schema rejected: " + ", ".join(
            ".".join(map(str, e["loc"])) for e in exc.errors(include_input=False)[:4]
        )
    except ValueError as exc:
        error = str(exc)
    return raw, error, round((perf_counter() - start) * 1000)


def save_evaluation(conn, hadm_id, saved_date, payload, snapshot, digest, outcome):
    raw, error, elapsed = outcome
    conn.execute("""
        INSERT INTO cdss_demo.c2_prediction_runs
            (hadm_id, model_version, prediction_time, expected_discharge, input_hash,
             input_snapshot, response, elapsed_ms, error)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (hadm_id, MODEL_VERSION, payload.prediction_time, saved_date, digest,
          Jsonb(snapshot), Jsonb(raw) if raw is not None else None, elapsed, error))


@router.get("/{subject_id}/admissions/{hadm_id}/c2-evaluation-window")
def read_evaluation_window(subject_id: str, hadm_id: str, request: APIRequest, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if os.getenv("HEARTLINK_C2_DEMO") != "1" or request.client is None or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "C2 평가 시간은 격리 시연 환경에서만 조회할 수 있습니다.")
    with contextmanager(get_connection)() as conn:
        if not is_isolated_c2_database(conn):
            raise HTTPException(403, "C2 평가 시간은 격리 시연 DB에서만 조회할 수 있습니다.")
        admission = read_c2_admission(conn, subject_id, hadm_id)
    admitted = local_time(admission["admittime"])
    matching_demo_case(subject_id, hadm_id, admitted)
    expected = admission["expected_discharge"]
    opens_at, closes_at = evaluation_window(expected, admitted) if expected else (None, None)
    return {"server_time": datetime.now(KST), "expected_discharge": expected,
            "opens_at": opens_at, "closes_at": closes_at}


@router.post("/{subject_id}/admissions/{hadm_id}/c2-evaluations")
def evaluate_admission(subject_id: str, hadm_id: str, body: EvaluationRequest, request: APIRequest, response: Response):
    cutoff = datetime.now(KST)
    response.headers["Cache-Control"] = "no-store"
    if os.getenv("HEARTLINK_C2_DEMO") != "1" or request.client is None or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(403, "C2 평가는 격리 시연 환경에서만 실행할 수 있습니다.")
    base_url = configured_c2_api_url()
    if base_url is None:
        raise HTTPException(503, "격리 C2 모델 API 연결을 설정해 주세요.")

    with contextmanager(get_write_connection)() as conn:
        if not is_isolated_c2_database(conn):
            raise HTTPException(403, "C2 평가는 격리 시연 DB에서만 실행할 수 있습니다.")
        admission = read_c2_admission(conn, subject_id, hadm_id)
        saved_date = admission["expected_discharge"]
        if saved_date is None:
            raise HTTPException(409, "퇴원 예정일을 먼저 저장해 주세요.")
        if saved_date.isoformat() != body.expected_discharge:
            raise HTTPException(409, "저장된 퇴원 예정일이 바뀌었습니다. 환자 정보를 다시 조회해 주세요.")
        payload = build_demo_payload(subject_id, hadm_id, admission, demo_time=cutoff)
        if not conn.execute(f"SELECT pg_try_advisory_xact_lock({C2_LOCK}) AS acquired").fetchone()["acquired"]:
            raise HTTPException(409, "다른 C2 평가가 진행 중입니다. 완료 후 다시 시도해 주세요.")

        snapshot, encoded, digest = prepare_snapshot(payload)
        client = build_opener(ProxyHandler({}))
        outcome = request_c2_evaluation(client, base_url, payload, encoded)
        if read_c2_admission(conn, subject_id, hadm_id, lock=True) != admission:
            raise HTTPException(409, "평가 중 입원 정보가 변경되었습니다. 최신 정보로 다시 평가해 주세요.")
        save_evaluation(conn, hadm_id, saved_date, payload, snapshot, digest, outcome)
        row = conn.execute(C2_RESULT_ROWS + " AND a.subject_id = %s AND a.hadm_id = %s", (subject_id, hadm_id)).fetchone()
        conn.commit()

    if outcome[1] is not None:
        response.status_code = 502
    return present_c2_result(row, can_evaluate=True)


def evaluate_cases(conn, base_url: str) -> int:
    client = build_opener(ProxyHandler({}))
    failures = 0
    for subject, case in sorted(load_demo_cases().items()):
        admission = read_c2_admission(conn, subject, case.admission_id)
        payload = build_demo_payload(subject, case.admission_id, admission)
        snapshot, encoded, digest = prepare_snapshot(payload)
        saved_date = admission["expected_discharge"]
        existing = conn.execute("""
            SELECT run_id, elapsed_ms FROM cdss_demo.c2_prediction_runs
            WHERE hadm_id = %s AND model_version = %s AND expected_discharge = %s AND input_hash = %s AND error IS NULL
        """, (case.admission_id, MODEL_VERSION, saved_date, digest)).fetchone()
        if existing:
            print(json.dumps({"patient": subject, "status": "reused", **existing}), flush=True)
            continue

        outcome = request_c2_evaluation(client, base_url, payload, encoded)
        save_evaluation(conn, case.admission_id, saved_date, payload, snapshot, digest, outcome)
        _, error, elapsed = outcome
        failures += error is not None
        print(json.dumps({"patient": subject, "status": "failed" if error else "saved",
                          "elapsed_ms": elapsed, "error": error}), flush=True)
    return failures


def main() -> int:
    address = configured_c2_api_url()
    if address is None:
        raise SystemExit("Set HEARTLINK_C2_DEMO=1 and a dedicated loopback HEARTLINK_C2_API_URL before evaluating.")
    with psycopg.connect(**connection_options(read_only=False), autocommit=True) as conn:
        if not is_isolated_c2_database(conn):
            raise SystemExit("C2 evaluation requires the isolated HEARTLINK demo database.")
        locked = conn.execute(f"SELECT pg_try_advisory_lock({C2_LOCK}) AS acquired").fetchone()
        if not locked["acquired"]:
            raise SystemExit("A C2 evaluation is already running.")
        return int(evaluate_cases(conn, address) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
