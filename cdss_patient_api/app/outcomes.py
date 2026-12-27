"""Local synthetic discharge outcome import and read-only analytics."""
from contextlib import contextmanager
import csv
from datetime import date, datetime, timedelta
from decimal import Decimal
import os
from pathlib import Path
import re
import sys
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response
import psycopg

from app.c2_input import is_isolated_c2_database
from app.database import connection_options, get_connection
from app.prediction_common import KST


AS_OF = datetime.fromisoformat("2026-12-09T00:00:00+09:00")
FOLLOWUP = timedelta(days=30)
DETAIL_PAGE_SIZE = 20
Group = Literal["standard", "intensive"]
Outcome = Literal["readmitted", "not_readmitted", "pending", "unknown"]
router = APIRouter(tags=["성과 분석"])

LEGACY_FIELDS = (
    "subject_id", "hadm_id", "discharge_at", "model_version", "risk_probability",
    "management_group", "guide_generated", "guide_confirmed", "readmission_at",
    "followup_status", "is_synthetic",
)
FIELDS = (*LEGACY_FIELDS, "admission_day")

REPORT_SQL = """
WITH params AS (
    SELECT %s::timestamptz AS as_of, %s::date AS date_from, %s::date AS date_to,
           %s::text AS selected_group, %s::text AS selected_outcome,
           %s::boolean AS include_details, %s::text AS search_id
), cohort AS (
    SELECT subject_id, hadm_id, management_group, guide_generated, guide_confirmed,
           admission_day,
           (discharge_at AT TIME ZONE 'Asia/Seoul')::date AS discharge_day,
           (readmission_at AT TIME ZONE 'Asia/Seoul')::date AS readmission_day,
           to_char(discharge_at AT TIME ZONE 'Asia/Seoul', 'YYYY-MM') AS month,
           CASE
               WHEN followup_status = 'unknown' THEN 'unknown'
               WHEN followup_status = 'pending' OR discharge_at + interval '720 hours' > as_of THEN 'pending'
               WHEN readmission_at <= as_of THEN 'readmitted'
               ELSE 'not_readmitted'
           END AS outcome
    FROM cdss_demo.synthetic_outcomes CROSS JOIN params
    WHERE discharge_at <= as_of
      AND (date_from IS NULL OR (discharge_at AT TIME ZONE 'Asia/Seoul')::date >= date_from)
      AND (date_to IS NULL OR (discharge_at AT TIME ZONE 'Asia/Seoul')::date <= date_to)
), counts AS (
    SELECT management_group, month, count(*) AS discharged,
           count(*) FILTER (WHERE outcome IN ('readmitted', 'not_readmitted')) AS completed,
           count(*) FILTER (WHERE outcome = 'readmitted') AS readmitted,
           count(*) FILTER (WHERE outcome = 'pending') AS pending,
           count(*) FILTER (WHERE outcome = 'unknown') AS unknown,
           count(*) FILTER (WHERE guide_generated) AS generated,
           count(*) FILTER (WHERE guide_confirmed) AS confirmed
    FROM cohort GROUP BY GROUPING SETS ((), (management_group), (month))
), stats AS (
    SELECT *, round(100.0 * readmitted / nullif(completed, 0), 1) AS readmission_rate,
           round(100.0 * generated / nullif(discharged, 0), 1) AS generation_rate,
           round(100.0 * confirmed / nullif(discharged, 0), 1) AS confirmation_rate
    FROM counts
), details AS (
    SELECT subject_id, hadm_id, admission_day, discharge_day, management_group, outcome, readmission_day,
           guide_generated, guide_confirmed
    FROM cohort CROSS JOIN params
    WHERE include_details
      AND (selected_group IS NULL OR management_group = selected_group)
      AND (selected_outcome IS NULL OR outcome = selected_outcome)
      AND (search_id IS NULL OR strpos(lower(subject_id), search_id) > 0
           OR strpos(lower(hadm_id), search_id) > 0)
), detail_page AS (
    SELECT * FROM details ORDER BY discharge_day DESC, hadm_id DESC LIMIT %s OFFSET %s
)
SELECT (SELECT to_jsonb(s) FROM stats s WHERE management_group IS NULL AND month IS NULL) AS summary,
       coalesce((SELECT jsonb_agg(s ORDER BY management_group DESC) FROM stats s
                 WHERE management_group IS NOT NULL), '[]') AS groups,
       coalesce((SELECT jsonb_agg(s ORDER BY month) FROM stats s WHERE month IS NOT NULL), '[]') AS monthly,
       (SELECT count(*) FROM details) AS detail_total,
       coalesce((SELECT jsonb_agg(d ORDER BY discharge_day DESC, hadm_id DESC) FROM detail_page d), '[]') AS details
"""


@router.get("/outcomes")
def read_outcomes(
    response: Response, date_from: date | None = None, date_to: date | None = None,
    group: Group | None = None, outcome: Outcome | None = None,
    include_details: bool = False, q: str | None = Query(None, max_length=64),
    page: int = Query(1, ge=1, le=100_000),
):
    if os.getenv("HEARTLINK_C2_DEMO") != "1":
        raise HTTPException(404, "격리 시연 환경에서만 조회할 수 있습니다.")
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "시작일은 종료일보다 늦을 수 없습니다.")
    with contextmanager(get_connection)() as conn:
        if not is_isolated_c2_database(conn):
            raise HTTPException(404, "격리 시연 환경에서만 조회할 수 있습니다.")
        search_id = (q or "").strip().lower() or None
        report = conn.execute(REPORT_SQL, (
            AS_OF, date_from, date_to, group, outcome, include_details, search_id,
            DETAIL_PAGE_SIZE, (page - 1) * DETAIL_PAGE_SIZE,
        )).fetchone()
    response.headers["Cache-Control"] = "no-store"
    return {"as_of": AS_OF, "detail_page_size": DETAIL_PAGE_SIZE, **report}


def parse_outcomes(path: Path) -> list[tuple]:
    rows, seen = [], set()
    boolean = {"true": True, "false": False}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames not in (list(LEGACY_FIELDS), list(FIELDS)):
            raise ValueError("Unexpected outcomes CSV columns")
        for number, row in enumerate(reader, 2):
            try:
                sid, hid = row["subject_id"], row["hadm_id"]
                discharged = datetime.fromisoformat(row["discharge_at"])
                readmitted = datetime.fromisoformat(row["readmission_at"]) if row["readmission_at"] else None
                probability = Decimal(row["risk_probability"])
                group, status = row["management_group"], row["followup_status"]
                generated, confirmed = boolean[row["guide_generated"]], boolean[row["guide_confirmed"]]
                if (None in row or not re.fullmatch(r"OUT-P[0-9]+", sid) or not re.fullmatch(r"OUT-A[0-9]+", hid)
                        or hid in seen or row["is_synthetic"] != "true" or not row["model_version"]
                        or not probability.is_finite() or not 0 <= probability <= 1
                        or group != ("intensive" if probability >= Decimal("0.33") else "standard")
                        or (confirmed and not generated) or status not in {"completed", "pending", "unknown"}
                        or discharged.tzinfo is None or discharged > AS_OF
                        or (status == "completed" and discharged + FOLLOWUP > AS_OF)
                        or (status == "pending" and discharged + FOLLOWUP <= AS_OF)
                        or (readmitted is not None and (readmitted.tzinfo is None
                            or not discharged < readmitted <= min(AS_OF, discharged + FOLLOWUP)))):
                    raise ValueError
                discharge_day = discharged.astimezone(KST).date()
                if row.get("admission_day"):
                    admission_day = date.fromisoformat(row["admission_day"])
                else:
                    # Keep the demo stay rule in sync with 20261211_synthetic_outcomes_admission_day.sql.
                    admission_day = discharge_day - timedelta(days=3 + int(hid[-1]) % 5)
                if admission_day > discharge_day:
                    raise ValueError
            except (ValueError, TypeError, KeyError, ArithmeticError):
                raise ValueError(f"Invalid or duplicate outcomes record on CSV line {number}") from None
            seen.add(hid)
            rows.append((sid, hid, discharged, row["model_version"], probability, group, generated, confirmed,
                         readmitted, status, True, admission_day))
    if not rows:
        raise ValueError("The outcomes CSV has no records")
    return rows


def import_outcomes(path: Path) -> None:
    rows = parse_outcomes(path)
    columns = ", ".join(FIELDS)
    values = ", ".join("%s" for _ in FIELDS)
    root = Path(__file__).resolve().parents[1]
    schema = root / "migrations/bootstrap/add_synthetic_outcomes.sql"
    migration = root / "migrations/20261211_synthetic_outcomes_admission_day.sql"
    with psycopg.connect(**connection_options(read_only=False)) as conn:
        if not is_isolated_c2_database(conn):
            raise RuntimeError("Outcomes may only be imported into the isolated local database")
        conn.execute(schema.read_text(encoding="utf-8"))
        conn.execute(migration.read_text(encoding="utf-8"))
        created = 0
        for row in rows:
            added = conn.execute(f"""
                INSERT INTO cdss_demo.synthetic_outcomes ({columns}) VALUES ({values})
                ON CONFLICT (hadm_id) DO NOTHING
            """, row).rowcount
            if not added:
                existing = conn.execute(f"""
                    SELECT {columns} FROM cdss_demo.synthetic_outcomes WHERE hadm_id = %s
                """, (row[1],)).fetchone()
                if tuple(existing[field] for field in FIELDS) != row:
                    raise ValueError(f"Stored row differs for {row[1]}")
            created += added
    print(f"Verified {len(rows)} CSV rows, imported {created}, skipped {len(rows) - created} duplicates")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m app.outcomes path/to/outcomes.csv")
    import_outcomes(Path(sys.argv[1]))
