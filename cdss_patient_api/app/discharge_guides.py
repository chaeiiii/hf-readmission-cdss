"""Append-only persistence for synthetic patient education guides."""
from copy import deepcopy
from typing import Annotated

from fastapi import HTTPException
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.c2_education import current_c2_education_basis, lock_c2_education_basis
from app.c2_results import MODEL_VERSION as C2_MODEL_VERSION
from app.education_review import editable_line, review_assessment


nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
STALE_EVALUATION_MESSAGE = "현재 C2 평가와 일치하지 않는 안내문입니다. 최신 평가로 안내문을 다시 생성해 주세요."


class RevisionTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category_id: nonblank
    block_id: nonblank
    line_index: int = Field(ge=0, strict=True)


class LineEdit(RevisionTarget):
    text: nonblank


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    expected_version_no: int = Field(gt=0, strict=True)
    reviewer_label: str | None = Field(default=None, max_length=80)
    review_note: str | None = Field(default=None, max_length=2000)


class Edit(Review):
    edits: list[LineEdit] = Field(min_length=1, max_length=250)


class Confirm(Review):
    reviewed: bool = Field(default=False, strict=True)


def check_admission(conn, subject_id: str, hadm_id: str):
    if not conn.execute(
        "SELECT 1 FROM cdss_demo.admissions WHERE subject_id=%s AND hadm_id=%s",
        (subject_id, hadm_id),
    ).fetchone():
        raise HTTPException(404, "선택한 가상 환자의 입원 기록을 찾을 수 없습니다.")


def lock_admission(conn, hadm_id):
    # Advisory locks serialize writers without granting UPDATE on either append-only table.
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"heartlink:guide:{hadm_id}",))


def append_version(conn, guide_id, version_no, content, change, reviewer=None, note=None):
    row = conn.execute("""
        INSERT INTO cdss_demo.discharge_guide_versions
        (guide_id, version_no, guide_content, change_type, review_status, reviewer_label, review_note)
        VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *
    """, (guide_id, version_no, Jsonb(content), change,
          "confirmed" if change == "confirmed" else "pending_review", reviewer, note)).fetchone()
    return row

def append_revision_state(conn, guide_id, version_no, state):
    conn.execute("""
        INSERT INTO cdss_demo.discharge_guide_revision_states
            (guide_id, version_no, revision_state)
        VALUES (%s, %s, %s)
    """, (guide_id, version_no, Jsonb(state)))


def store_generated(conn, subject_id, hadm_id, request, original, *, revision_state=None, raw_response=None):
    check_admission(conn, subject_id, hadm_id)
    lock_admission(conn, hadm_id)
    prediction = request["model_result"]
    guide = conn.execute("""
        INSERT INTO cdss_demo.discharge_guides
        (hadm_id, generation_no, model_version, prediction_snapshot, generation_request, original_response, upstream_status)
        SELECT %s, COALESCE(MAX(generation_no),0)+1, %s,%s,%s,%s,%s
        FROM cdss_demo.discharge_guides WHERE hadm_id=%s
        RETURNING guide_id
    """, (hadm_id, prediction["model_version"], Jsonb(prediction), Jsonb(request),
          Jsonb(original if raw_response is None else raw_response), original["status"], hadm_id)).fetchone()
    version = append_version(conn, guide["guide_id"], 1, original, "generated")
    if revision_state is not None:
        append_revision_state(conn, guide["guide_id"], version["version_no"], revision_state)
    return read_guide_version(conn, hadm_id, guide["guide_id"], version["version_no"])

_VERSIONS = """
    SELECT g.generation_no, g.upstream_status, g.model_version, v.*, c.mode AS revision_mode,
           g.prediction_snapshot AS _basis_prediction,
           g.generation_request #>> '{clinical_context,expected_discharge_date}' AS _basis_date
    FROM cdss_demo.discharge_guides g
    JOIN cdss_demo.discharge_guide_versions v USING (guide_id)
    LEFT JOIN cdss_demo.discharge_guide_revision_candidates c
      ON c.guide_id = v.guide_id AND c.applied_version_no = v.version_no
    WHERE g.hadm_id=%s
"""
_NEWEST = " ORDER BY g.generation_no DESC, v.version_no DESC"


def evaluation_basis(row, current):
    if row["model_version"] != C2_MODEL_VERSION:
        return None
    snapshot = row["_basis_prediction"] or {}
    expected_date = row["_basis_date"]
    prediction_time = snapshot.get("prediction_time")
    return {
        "prediction_time": prediction_time,
        "expected_discharge": expected_date,
        "current": bool(prediction_time and current and expected_date == current["expected_discharge"].isoformat()
                        and snapshot == current["response"]),
    }


def present(row, current=None):
    if row is None:
        return None
    public = {key: value for key, value in row.items() if key not in {"_basis_prediction", "_basis_date"}}
    return {"evaluation_basis": evaluation_basis(row, current), **public,
            **review_assessment(row["guide_content"], change_type=row.get("change_type"),
                                clinician_reviewed=row["review_status"] == "confirmed")}


def read_guide_version(conn, hadm_id, guide_id, version_no):
    row = conn.execute(_VERSIONS + " AND g.guide_id = %s AND v.version_no = %s",
                       (hadm_id, guide_id, version_no)).fetchone()
    current = current_c2_education_basis(conn, hadm_id) if row and row["model_version"] == C2_MODEL_VERSION else None
    return present(row, current)


def read_guides(conn, hadm_id, *, history=False):
    if history:
        rows = conn.execute(_VERSIONS + _NEWEST, (hadm_id,)).fetchall()
    else:
        # One SQL snapshot for both the newest version and latest confirmed version.
        rows = conn.execute(
            "(" + _VERSIONS + _NEWEST + " LIMIT 1) UNION ALL (" + _VERSIONS
            + " AND v.review_status='confirmed'" + _NEWEST + " LIMIT 1)"
            + " ORDER BY generation_no DESC, version_no DESC",
            (hadm_id, hadm_id),
        ).fetchall()
    current = current_c2_education_basis(conn, hadm_id) if any(row["model_version"] == C2_MODEL_VERSION for row in rows) else None
    versions = [present(row, current) for row in rows]
    if history:
        return {"versions": versions}
    return {"latest": versions[0] if versions else None, "confirmed": versions[1] if len(versions) > 1 else None}

def load_revision_base(conn, subject_id, hadm_id, guide_id, expected_version_no):
    check_admission(conn, subject_id, hadm_id)
    row = conn.execute("""
        WITH latest AS (
            SELECT v.guide_id, v.version_id, v.version_no, v.review_status,
                   v.guide_content, g.generation_request
            FROM cdss_demo.discharge_guides AS g
            JOIN cdss_demo.discharge_guide_versions AS v USING (guide_id)
            WHERE g.hadm_id = %s AND g.guide_id = %s
            ORDER BY v.version_no DESC
            LIMIT 1
        )
        SELECT latest.version_id, latest.version_no, latest.generation_request,
               base.guide_content, state.revision_state
        FROM latest
        LEFT JOIN cdss_demo.discharge_guide_versions AS base
          ON base.guide_id = latest.guide_id
         AND base.version_no = latest.version_no
             - CASE WHEN latest.review_status = 'confirmed' THEN 1 ELSE 0 END
         AND (
             latest.review_status <> 'confirmed'
             OR (
                 (latest.guide_content #>> '{c_final_review,reviewed_version_id}')
                     = base.version_id::text
                 AND (latest.guide_content - 'c_final_review') = base.guide_content
             )
         )
        LEFT JOIN cdss_demo.discharge_guide_revision_states AS state
          ON state.guide_id = base.guide_id AND state.version_no = base.version_no
    """, (hadm_id, guide_id)).fetchone()

    if row is None:
        raise HTTPException(404, "선택한 입원의 안내문을 찾을 수 없습니다.")
    if row["version_no"] != expected_version_no:
        raise HTTPException(409, "다른 변경이 저장됐습니다. 최신 버전을 다시 조회해 주세요.")
    if row["revision_state"] is None:
        raise HTTPException(409, "B 수정 상태가 없는 안내문입니다. 새 초안을 생성해 주세요.")

    state = row["revision_state"]
    b_version_no = state["payload"].get("base_version")
    if type(b_version_no) is not int or b_version_no < 1:
        raise HTTPException(409, "저장된 B 수정 버전을 확인할 수 없습니다.")

    return {
        "c_version_id": row["version_id"],
        "c_version_no": row["version_no"],
        "b_version_no": b_version_no,
        "generation_request": row["generation_request"],
        "guide_content": row["guide_content"],
        "revision_state": state,
    }


def protected_revision_line(block, line):
    return bool(line.get("clinical_refs")) or block.get("kind") in {"appointment", "confirmed_instruction", "plan_status"}


def check_revision_target(base, target: RevisionTarget, *, delete=False):
    coordinates = target.model_dump()
    blocks = [
        block
        for category in base["guide_content"]["composed_guide"]["categories"]
        if category["category_id"] == target.category_id
        for block in category["blocks"]
        if block["block_id"] == target.block_id
    ]
    if len(blocks) != 1 or target.line_index >= len(blocks[0]["lines"]):
        raise HTTPException(409, "저장된 안내문에서 수정할 문장의 위치를 확인할 수 없습니다.")

    block = blocks[0]
    line = block["lines"][target.line_index]
    if protected_revision_line(block, line):
        raise HTTPException(409, "확정 임상정보와 그 참조 문구는 수정하거나 삭제할 수 없습니다.")
    if delete:
        advertised = line.get("delete_target")
        if (
            not isinstance(advertised, dict)
            or type(advertised.get("line_index")) is not int
            or advertised != coordinates
        ):
            raise HTTPException(409, "현재 안내문에서 이 문장은 삭제할 수 없습니다.")
        return line

    edit_map = base["revision_state"]["payload"].get("edit_map")
    entries = edit_map.get("lines") if isinstance(edit_map, dict) else None
    if not isinstance(entries, list):
        raise HTTPException(409, "B 서명 상태에서 수정 가능한 문장 목록을 확인할 수 없습니다.")

    matches = [
        entry for entry in entries
        if isinstance(entry, dict)
        and type(entry.get("line_index")) is int
        and all(entry.get(key) == value for key, value in coordinates.items())
    ]
    if len(matches) != 1 or matches[0].get("editable") is not True:
        raise HTTPException(409, "B 서명 상태에서 이 문장의 수정이 허용되지 않았습니다.")

    return line

def read_editable_targets(conn, subject_id, hadm_id, guide_id, expected_version_no):
    base = load_revision_base(
        conn, subject_id, hadm_id, guide_id, expected_version_no
    )

    targets = []

    for category in base["guide_content"]["composed_guide"]["categories"]:
        for block in category["blocks"]:
            for index, line in enumerate(block["lines"]):
                target = RevisionTarget(
                    category_id=category["category_id"],
                    block_id=block["block_id"],
                    line_index=index,
                )

                try:
                    check_revision_target(base, target)
                except HTTPException as exc:
                    if exc.status_code == 409:
                        continue
                    raise

                targets.append(target.model_dump())

    return {
        "guide_id": guide_id,
        "version_no": base["c_version_no"],
        "editable_targets": targets,
    }




def store_revision_candidate(
    conn, subject_id, hadm_id, guide_id, base, target: RevisionTarget, edit, candidate,
):
    lock_admission(conn, hadm_id)
    current = load_revision_base(
        conn, subject_id, hadm_id, guide_id, base["c_version_no"],
    )
    if (
        current["c_version_id"] != base["c_version_id"]
        or current["revision_state"] != base["revision_state"]
    ):
        raise HTTPException(409, "수정 기준이 변경됐습니다. 최신 버전을 다시 조회해 주세요.")

    row = conn.execute("""
        INSERT INTO cdss_demo.discharge_guide_revision_candidates (
            guide_id, base_c_version_no, base_b_version_no, b_version_no,
            mode, target, edit, guide_content, revision_state
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (guide_id, base_c_version_no) WHERE status = 'pending'
        DO NOTHING
        RETURNING candidate_id, guide_id, base_c_version_no,
                  base_b_version_no, b_version_no, mode, status
    """, (
        guide_id, base["c_version_no"], base["b_version_no"], candidate["b_version_no"],
        edit["mode"], Jsonb(target.model_dump()), Jsonb(edit),
        Jsonb(candidate["guide_content"]), Jsonb(candidate["revision_state"]),
    )).fetchone()

    if row is None:
        raise HTTPException(409, "이 버전에 이미 반영 또는 취소를 기다리는 수정 후보가 있습니다.")

    return {**row, "target": target.model_dump(), "guide_content": candidate["guide_content"]}

def get_pending_revision_candidate(conn, hadm_id, guide_id, candidate_id):
    row = conn.execute("""
        SELECT c.status, c.base_c_version_no, c.base_b_version_no,
               c.mode, c.guide_content, c.revision_state,
               g.generation_no, g.upstream_status, g.model_version
        FROM cdss_demo.discharge_guide_revision_candidates AS c
        JOIN cdss_demo.discharge_guides AS g USING (guide_id)
        WHERE g.hadm_id = %s AND c.guide_id = %s AND c.candidate_id = %s
    """, (hadm_id, guide_id, candidate_id)).fetchone()

    if row is None:
        raise HTTPException(404, "선택한 안내문의 수정 후보를 찾을 수 없습니다.")
    if row["status"] != "pending":
        raise HTTPException(409, "이미 반영하거나 취소한 수정 후보입니다.")
    return row


def apply_revision_candidate(conn, subject_id, hadm_id, guide_id, candidate_id, request: Review):
    if not request.reviewer_label:
        raise HTTPException(422, "수정본을 반영하는 시연용 검토자 식별값을 입력해 주세요.")

    lock_admission(conn, hadm_id)
    current = load_revision_base(
        conn, subject_id, hadm_id, guide_id, request.expected_version_no,
    )
    candidate = get_pending_revision_candidate(conn, hadm_id, guide_id, candidate_id)
    if (
        candidate["base_c_version_no"] != current["c_version_no"]
        or candidate["base_b_version_no"] != current["b_version_no"]
    ):
        raise HTTPException(409, "수정 후보의 기준 버전이 바뀌었습니다. 최신 버전을 다시 조회해 주세요.")

    content = dict(candidate["guide_content"])
    content.pop("c_final_review", None)
    new_version_no = current["c_version_no"] + 1
    change = "ai_edit" if candidate["mode"] == "ai" else "manual_edit"

    append_version(
        conn, guide_id, new_version_no, content, change,
        request.reviewer_label, request.review_note or None,
    )
    append_revision_state(conn, guide_id, new_version_no, candidate["revision_state"])

    applied = conn.execute("""
        UPDATE cdss_demo.discharge_guide_revision_candidates
        SET status = 'applied', resolved_at = now(), applied_version_no = %s
        WHERE guide_id = %s AND candidate_id = %s AND status = 'pending'
        RETURNING candidate_id
    """, (new_version_no, guide_id, candidate_id)).fetchone()
    if applied is None:
        raise HTTPException(409, "수정 후보가 이미 처리됐습니다.")

    return read_guide_version(conn, hadm_id, guide_id, new_version_no)

def cancel_revision_candidate(conn, subject_id, hadm_id, guide_id, candidate_id):
    check_admission(conn, subject_id, hadm_id)
    lock_admission(conn, hadm_id)
    get_pending_revision_candidate(conn, hadm_id, guide_id, candidate_id)

    row = conn.execute("""
        UPDATE cdss_demo.discharge_guide_revision_candidates
        SET status = 'cancelled', resolved_at = now()
        WHERE guide_id = %s AND candidate_id = %s AND status = 'pending'
        RETURNING candidate_id, status
    """, (guide_id, candidate_id)).fetchone()

    if row is None:
        raise HTTPException(409, "수정 후보가 이미 처리됐습니다.")
    return row


def edit_lines(content, edits):
    updated = deepcopy(content)
    updated.pop("c_final_review", None)
    lines = {}
    protected = set()
    for category in updated["composed_guide"]["categories"]:
        for block in category["blocks"]:
            for index, line in enumerate(block["lines"]):
                key = category["category_id"], block["block_id"], index
                if key in lines:
                    raise HTTPException(422, "안내문 문구의 식별자가 중복됩니다.")
                lines[key] = line
                if not editable_line(block, line):
                    protected.add(key)
    seen = set()
    changed = False
    for edit in edits:
        key = edit.category_id, edit.block_id, edit.line_index
        if key in seen or key not in lines:
            raise HTTPException(422, "수정할 문구의 위치가 올바르지 않습니다.")
        if key in protected:
            raise HTTPException(422, "확정 임상정보와 그 참조 문구는 수정할 수 없습니다.")
        seen.add(key)
        if lines[key]["text"] != edit.text:
            lines[key].update(text=edit.text, manually_edited=True)
            changed = True
    if not changed:
        raise HTTPException(422, "변경된 교육 문구가 없습니다.")
    return updated


def write_review(conn, subject_id, hadm_id, guide_id, request: Review, *, confirm=False):
    check_admission(conn, subject_id, hadm_id)
    lock_admission(conn, hadm_id)
    row = conn.execute(_VERSIONS + " AND g.guide_id=%s ORDER BY v.version_no DESC LIMIT 1",
                       (hadm_id, guide_id)).fetchone()
    if row is None:
        raise HTTPException(404, "선택한 입원의 안내문을 찾을 수 없습니다.")
    if row["version_no"] != request.expected_version_no:
        raise HTTPException(409, "다른 변경이 저장됐습니다. 최신 버전을 다시 조회해 주세요.")
    content = row["guide_content"]
    if confirm:
        if row["review_status"] == "confirmed":
            raise HTTPException(409, "이미 확정된 버전입니다.")
        if not request.reviewed or not request.reviewer_label:
            raise HTTPException(422, "이 버전의 최종 검토를 확인하고 시연용 검토자를 등록해 주세요.")
        if row["model_version"] == C2_MODEL_VERSION:
            lock_c2_education_basis(conn, subject_id, hadm_id)
            if not evaluation_basis(row, current_c2_education_basis(conn, hadm_id))["current"]:
                raise HTTPException(409, STALE_EVALUATION_MESSAGE)
        if conn.execute("""
            SELECT 1 FROM cdss_demo.discharge_guide_revision_candidates
            WHERE guide_id = %s AND status = 'pending' LIMIT 1
        """, (guide_id,)).fetchone():
            raise HTTPException(409, "반영 또는 취소를 기다리는 수정 후보가 있습니다.")
        assessment = review_assessment(
            content, change_type=row.get("change_type"), clinician_reviewed=request.reviewed,
        )
        blocked = assessment["confirmation_blockers"] + assessment["clinician_review_pending"]
        if blocked:
            raise HTTPException(409, "미해결 항목으로 확정할 수 없습니다. " + " / ".join(blocked))
        content = deepcopy(content)
        content["c_final_review"] = {
            "reviewed_version_id": row["version_id"],
            "reviewed_version_no": row["version_no"],
            "reviewer_label": request.reviewer_label,
            "review_note": request.review_note,
            "reviewed_at": conn.execute("SELECT now() AS reviewed_at").fetchone()["reviewed_at"].isoformat(),
            "scope": "synthetic_demo",
        }
        change = "confirmed"
    else:
        signed_version = conn.execute("""
            SELECT 1
            FROM cdss_demo.discharge_guide_revision_states
            WHERE guide_id = %s
            LIMIT 1
        """, (guide_id,)).fetchone()
        if signed_version is not None:
            raise HTTPException(
                409,
                "B 서명 상태가 있는 안내문입니다. 수정 후보를 생성하고 검토한 뒤 반영해 주세요.",
            )

        content = edit_lines(content, request.edits)
        change = "manual_edit"
        
    version = append_version(conn, guide_id, row["version_no"] + 1, content, change,
                             request.reviewer_label or None, request.review_note or None)
    return read_guide_version(conn, hadm_id, guide_id, version["version_no"])
