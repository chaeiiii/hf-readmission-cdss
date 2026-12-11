"""Run against a disposable GPU database with the approved D001/D002/D009 fixtures."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
import json
import os
import socket
import sys

import uvicorn

from app import patient_education
from app.database import get_connection
from app.main import app


def add_objective_fixture(raw, required, optional):
    draft = deepcopy(raw)
    objective = draft["validation"]["objective_validation"]
    summary = {}
    for kind in ("required", "optional"):
        items = [item for item in objective.get("objectives", [])
                 if (item["kind"] == "optional") == (kind == "optional")]
        summary[kind] = {"total": len(items), "by_outcome": dict(Counter(item["outcome"] for item in items))}
    objective.update(required_status=required, optional_status=optional, summary=summary)
    return draft


def verify(fixtures_dir):
    assert os.environ["PGDATABASE"].startswith("heartlink_c_guide_test_")
    fixtures = {sid: json.loads((fixtures_dir / f"{sid}_education_response.json").read_text(encoding="utf-8-sig"))
                for sid in ("D001", "D002", "D004", "D007", "D009")}
    # Simulate the new B fields on historical verified responses for this isolated test only.
    for sid in ("D002", "D004", "D007", "D009"):
        fixtures[sid] = add_objective_fixture(
            fixtures[sid], "needs_review" if sid in {"D004", "D007", "D009"} else "checks_passed", "checks_passed",
        )
    calls = []
    positive = add_objective_fixture(fixtures["D001"], "checks_passed", "needs_review")

    def mock_upstream(payload):
        sid, hadm = payload["subject_id"], payload["hadm_id"]
        assert hadm == "A" + sid[1:] and payload["is_synthetic"] is True
        assert "api_raw_responses" not in payload["model_result"]
        original = positive if sid == "D001" and calls.count("D001") == 1 else fixtures[sid]
        calls.append(sid)
        patient_education.EducationDraft.model_validate(original)
        return original

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, lifespan="off", log_level="warning"))
    thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)

    def call(sid, method="GET", suffix="", body=None, status=200, hadm=None):
        adm = hadm or "A" + sid[1:]
        request = Request(origin + f"/patients/{sid}/admissions/{adm}/patient-education" + suffix,
                          method=method, data=json.dumps(body).encode() if body is not None else None,
                          headers={"Content-Type": "application/json"})
        try:
            response = build_opener(ProxyHandler({})).open(request, timeout=12)
        except HTTPError as error:
            response = error
        with response:
            data = json.load(response)
            assert response.code == status, (sid, method, suffix, response.code, data)
            return data

    def edit_for(version, text):
        categories = version["guide_content"]["composed_guide"]["categories"]
        category, block = next((c, b) for c in categories for b in c["blocks"] if b["lines"])
        return {"expected_version_no": version["version_no"], "edits": [
            {"category_id": category["category_id"], "block_id": block["block_id"], "line_index": 0, "text": text}]}

    with patch.object(patient_education, "post_education", mock_upstream):
        thread.start()
        try:
            end = monotonic() + 10
            while not server.started and thread.is_alive() and monotonic() < end:
                sleep(0.1)
            assert server.started
            first = {}
            for sid in fixtures:
                assert call(sid) == {"latest": None, "confirmed": None}
                entry = call(sid, "POST")["saved"]
                first[sid] = entry
                assert entry["generation_no"] == entry["version_no"] == 1
                assert entry["guide_content"] == fixtures[sid]
                assert call(sid)["latest"] == entry
                if sid == "D002":
                    assert not entry["confirmation_blockers"]
                    assert any("퇴원 처방" in item for item in entry["review_recommendations"])
                    assert any("하루 수분 제한량" in item for item in entry["review_recommendations"])
                elif sid != "D009":
                    assert entry["confirmation_blockers"]

                result = call(
                    sid, "POST", f"/{entry['guide_id']}/confirm",
                    {
                        "expected_version_no": 1,
                        "reviewer_label": "fixture",
                        "review_note": "fixture",
                        "reviewed": True,
                    },
                    409 if entry["confirmation_blockers"] else 200,
                )
                if not entry["confirmation_blockers"]:
                    assert result["review_status"] == "confirmed"

            assert first["D001"]["verification"]["legacy"]
            assert all(any("EDU_08c" in x for x in first[sid]["confirmation_blockers"]) for sid in ("D004", "D007"))
            assert any("체중 변화" in x for x in first["D009"]["review_recommendations"])
            assert not any("체중 변화" in x for x in first["D009"]["confirmation_blockers"])
            with contextmanager(get_connection)() as conn:
                row = conn.execute("SELECT * FROM cdss_demo.discharge_guides WHERE guide_id=%s",
                                   (first["D009"]["guide_id"],)).fetchone()
                assert row["original_response"] == fixtures["D009"]
                assert row["generation_request"]["subject_id"] == "D009"
                assert row["prediction_snapshot"]["model_version"] == "S5_48H_FP32"

            version=first["D001"]
            url=f"/{version['guide_id']}"
            edits=[edit_for(version, f"시연용 수정 문구 {i}") for i in (1,2)]
            # Two independent clients compete for version 1.
            def compete(edit):
                try:
                    return call("D001", "PATCH", url, edit)
                except AssertionError as exc:
                    assert exc.args[0][3] == 409
                    return None
            with ThreadPoolExecutor(max_workers=2) as pool:
                winners=[winner for winner in pool.map(compete, edits) if winner is not None]
            assert len(winners)==1 and winners[0]["version_no"]==2
            recorded=winners[0]["guide_content"]
            assert recorded["confirmed_clinical_plan"]==fixtures["D001"]["confirmed_clinical_plan"]
            lines=[line for group in recorded["composed_guide"]["categories"] for block in group["blocks"] for line in block["lines"]]
            assert sum(line.get("manually_edited") is True for line in lines)==1
            assert call("D001", suffix="/history")["versions"][1]["guide_content"]==fixtures["D001"]
            call("D002", "PATCH", url, edits[0], 404)
            call("D001", hadm="A002", status=404)

            passing=call("D001", "POST")["saved"]
            assert passing["generation_no"]==2 and not passing["confirmation_blockers"] and passing["review_recommendations"]
            protected = next((c, b) for c in passing["guide_content"]["composed_guide"]["categories"]
                             for b in c["blocks"] if b.get("clinical_refs") and b["lines"])
            c,b = protected
            call("D001", "PATCH", f"/{passing['guide_id']}", {"expected_version_no": 1, "edits": [
                {"category_id": c["category_id"], "block_id": b["block_id"], "line_index": 0, "text": "fixture"}]}, 422)
            call("D001", "POST", f"/{passing['guide_id']}/confirm",
                 {"expected_version_no": 1, "reviewer_label": "fixture", "review_note": "fixture"}, 422)
            confirmed=call("D001", "POST", f"/{passing['guide_id']}/confirm",
                           {"expected_version_no": 1, "reviewer_label": "fixture", "review_note": "fixture", "reviewed": True})
            assert confirmed["version_no"]==2 and confirmed["review_status"]=="confirmed"
            assert confirmed["guide_content"]["c_final_review"]["reviewed_version_no"]==1
            revised=call("D001", "PATCH", f"/{passing['guide_id']}", edit_for(confirmed,"시연용 새 버전 문구"))
            assert revised["version_no"]==3 and revised["review_status"]=="pending_review"
            assert "c_final_review" not in revised["guide_content"]
            call("D001", "POST", f"/{passing['guide_id']}/confirm",
                 {"expected_version_no": 3, "reviewer_label": "fixture", "review_note": "fixture"}, 422)
            assert call("D001")["confirmed"]==confirmed
            regenerated=call("D001", "POST")["saved"]
            assert regenerated["generation_no"]==3 and call("D001")["confirmed"]==confirmed
            assert len(call("D001", suffix="/history")["versions"])==6
            print("PASS D001/D002/D004/D007/D009: legacy, clinical and required blockers, optional recommendation, protected fields, explicit review and history.")
        finally:
            server.should_exit=True
            thread.join(5)
            listener.close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
