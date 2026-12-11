"""Run the approved local demo cases sequentially through a dedicated C2 tunnel."""
from hashlib import sha256
import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from app.c2_input import build_demo_payload, is_isolated_c2_database, load_demo_cases, read_c2_admission
from app.c2_results import MODEL_VERSION, validate_prediction
from app.database import connection_options
from app.readmission_prediction import reject_invalid_constant


def evaluate_cases(conn, base_url: str) -> int:
    client = build_opener(ProxyHandler({}))
    failures = 0
    for subject, case in sorted(load_demo_cases().items()):
        admission = read_c2_admission(conn, subject, case.admission_id)
        payload = build_demo_payload(subject, case.admission_id, admission)
        snapshot = payload.model_dump(mode="json")
        encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        digest = sha256(encoded).hexdigest()
        saved_date = admission["expected_discharge"]
        existing = conn.execute("""
            SELECT run_id, elapsed_ms FROM cdss_demo.c2_prediction_runs
            WHERE hadm_id = %s AND model_version = %s AND expected_discharge = %s AND input_hash = %s AND error IS NULL
        """, (case.admission_id, MODEL_VERSION, saved_date, digest)).fetchone()
        if existing:
            print(json.dumps({"patient": subject, "status": "reused", **existing}), flush=True)
            continue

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
        elapsed = round((perf_counter() - start) * 1000)
        conn.execute("""
            INSERT INTO cdss_demo.c2_prediction_runs
                (hadm_id, model_version, prediction_time, expected_discharge, input_hash,
                 input_snapshot, response, elapsed_ms, error)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (case.admission_id, MODEL_VERSION, payload.prediction_time, saved_date, digest,
              Jsonb(snapshot), Jsonb(raw) if raw is not None else None, elapsed, error))
        failures += error is not None
        print(json.dumps({"patient": subject, "status": "failed" if error else "saved",
                          "elapsed_ms": elapsed, "error": error}), flush=True)
    return failures


def main() -> int:
    address = os.getenv("HEARTLINK_C2_API_URL", "").strip().rstrip("/")
    url = urlsplit(address)
    if (os.getenv("HEARTLINK_C2_DEMO") != "1" or url.scheme != "http"
            or url.hostname != "127.0.0.1" or url.port in {None, 8010}
            or url.path or url.query or url.fragment or url.username is not None):
        raise SystemExit("Set HEARTLINK_C2_DEMO=1 and a dedicated loopback HEARTLINK_C2_API_URL before evaluating.")
    with psycopg.connect(**connection_options(read_only=False), autocommit=True) as conn:
        if not is_isolated_c2_database(conn):
            raise SystemExit("C2 evaluation requires the isolated HEARTLINK demo database.")
        locked = conn.execute("SELECT pg_try_advisory_lock(hashtext('heartlink-c2-demo')) AS acquired").fetchone()
        if not locked["acquired"]:
            raise SystemExit("A C2 evaluation is already running.")
        return int(evaluate_cases(conn, address) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
