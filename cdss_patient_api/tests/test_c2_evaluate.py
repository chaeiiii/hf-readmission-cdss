from datetime import date, datetime, timedelta
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.c2_input import DemoCase, KST, LabEvent
from app.main import app


PATH = "/patients/D006/admissions/A006/c2-evaluations"
WINDOW_PATH = "/patients/D006/admissions/A006/c2-evaluation-window"
EXPECTED_DATE = date(2026, 12, 17)
ADMISSION = {"admittime": datetime(2026, 12, 10, 10, tzinfo=KST),
             "expected_discharge": EXPECTED_DATE, "age": 70, "gender": "F"}
ENV = {"HEARTLINK_C2_DEMO": "1", "HEARTLINK_C2_API_URL": "http://127.0.0.1:18010"}
CASE = DemoCase(
    subject_id=900006, hadm_id=990006, admission_id="A006", admittime=ADMISSION["admittime"],
    prediction_time=datetime(2026, 12, 14, 18, tzinfo=KST),
    prescription_inventory_available_at=None, prescription_inventory_complete=False,
    labs=[
        LabEvent(labevent_id=1, code="creatinine", charttime=datetime(2026, 12, 14, 11, tzinfo=KST),
                 storetime=datetime(2026, 12, 14, 12, tzinfo=KST), value=1.25),
        LabEvent(labevent_id=2, code="creatinine", charttime=datetime(2026, 12, 15, 11, tzinfo=KST),
                 storetime=datetime(2026, 12, 15, 15, tzinfo=KST), value=9.9),
        LabEvent(labevent_id=3, code="creatinine", charttime=datetime(2026, 12, 16, 10, tzinfo=KST),
                 storetime=datetime(2026, 12, 16, 11, tzinfo=KST), value=9.9),
    ], prescriptions=[], ecg=[], echo=[],
)


def submit(cutoff, *, lock=True, error=None, final_admission=ADMISSION, **extra):
    conn = Mock()
    server_state = {
        "subject_id": "D006", "hadm_id": "A006", "model_version": "C2_48H_FP32_V1",
        "expected_discharge": date(2026, 12, 16) if error else EXPECTED_DATE,
        "response": {"prediction_time": "2026-12-14T18:00:00+09:00" if error else cutoff.isoformat(),
                     "risk_probability": .141, "management_group": "표준관리군"}, "error": error,
    }
    conn.execute.return_value.fetchone.side_effect = [{"acquired": lock}, server_state]

    def connection():
        yield conn

    with patch.dict("os.environ", ENV), patch("app.c2_evaluate.get_write_connection", connection), \
            patch("app.c2_evaluate.is_isolated_c2_database", return_value=True), \
            patch("app.c2_evaluate.read_c2_admission", side_effect=[ADMISSION, final_admission]), \
            patch("app.c2_input.load_demo_cases", return_value={"D006": CASE}), \
            patch("app.c2_evaluate.datetime", wraps=datetime) as clock, \
            patch("app.c2_evaluate.request_c2_evaluation", return_value=({}, error, 8)) as model, \
            TestClient(app, client=("127.0.0.1", 50000)) as client:
        clock.now.return_value = cutoff
        response = client.post(PATH, json={"expected_discharge": EXPECTED_DATE.isoformat(), **extra})
    return response, conn, model


def test_evaluation_uses_current_cutoff_and_keeps_future_labs_out():
    cutoff = datetime(2026, 12, 15, 14, tzinfo=KST)
    response, conn, model = submit(cutoff)
    assert response.status_code == 200
    payload = model.call_args.args[2]
    assert payload.prediction_time == cutoff
    # Both an unreleased result and a future measurement must be excluded.
    assert payload.creatinine_last == 1.25
    assert response.json()["result"]["expected_discharge"] == EXPECTED_DATE.isoformat()
    conn.commit.assert_called_once()


def test_rejects_concurrent_runs_and_client_clock_overrides():
    cutoff = datetime(2026, 12, 15, 6, tzinfo=KST)
    calls = [(409, submit(cutoff, lock=False)),
             (422, submit(cutoff, prediction_time=cutoff.isoformat()))]
    for status, (response, conn, model) in calls:
        assert response.status_code == status
        model.assert_not_called()
        conn.commit.assert_not_called()


def test_announced_window_matches_evaluation_api_boundaries():
    def connection():
        yield Mock()

    with patch.dict("os.environ", ENV), patch("app.c2_evaluate.get_connection", connection), \
            patch("app.c2_evaluate.is_isolated_c2_database", return_value=True), \
            patch("app.c2_evaluate.read_c2_admission", return_value=ADMISSION), \
            patch("app.c2_input.load_demo_cases", return_value={"D006": CASE}), \
            TestClient(app, client=("127.0.0.1", 50000)) as client:
        window = client.get(WINDOW_PATH)
    assert window.status_code == 200
    assert window.json()["opens_at"] == "2026-12-15T06:00:00+09:00"
    assert window.json()["closes_at"] == "2026-12-17T06:00:00+09:00"

    opens_at = datetime.fromisoformat(window.json()["opens_at"])
    closes_at = datetime.fromisoformat(window.json()["closes_at"])
    for cutoff in (opens_at, closes_at):
        response, _, model = submit(cutoff)
        assert response.status_code == 200
        assert response.json()["can_evaluate"] is True
        assert model.call_args.args[2].prediction_time == cutoff

    one_second = timedelta(seconds=1)
    for cutoff in (opens_at - one_second, closes_at + one_second):
        response, conn, model = submit(cutoff)
        assert response.status_code == 409
        assert "06:00 KST" in response.json()["detail"]
        model.assert_not_called()
        conn.commit.assert_not_called()


def test_model_failure_preserves_last_success_and_reports_reason():
    cutoff = datetime(2026, 12, 15, 12, tzinfo=KST)
    response, conn, model = submit(cutoff, error="C2 HTTP 503")
    assert response.status_code == 502
    outcome = response.json()
    assert outcome["latest_attempt_failed"] is True
    assert "HTTP 503" in outcome["latest_attempt_error"]
    assert outcome["result"]["expected_discharge"] == "2026-12-16"
    model.assert_called_once()
    conn.commit.assert_called_once()


def test_does_not_save_when_admission_changes_during_inference():
    response, conn, model = submit(datetime(2026, 12, 15, 12, tzinfo=KST),
                                   final_admission={**ADMISSION, "expected_discharge": date(2026, 12, 18)})
    assert response.status_code == 409
    model.assert_called_once()
    conn.execute.assert_called_once()
    conn.commit.assert_not_called()
