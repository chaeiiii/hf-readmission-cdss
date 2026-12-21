from copy import deepcopy
from datetime import date, datetime, timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest

from app.c2_input import KST, evaluation_window, verify_window
from app.c2_education import align_synthetic_plan, load_c2_education_payload
from app.c2_results import MODEL_VERSION
from app.discharge_guides import evaluation_basis
from app.main import app


ADMITTED = datetime(2026, 12, 5, 10, tzinfo=KST)
CUTOFF = datetime(2026, 12, 15, 14, tzinfo=KST)
EXPECTED = date(2026, 12, 17)
BASELINE = datetime(2026, 12, 11, 18, tzinfo=KST)
PREDICTION = {"model_version": MODEL_VERSION, "prediction_time": CUTOFF.isoformat(), "risk_probability": .164}


def test_shifted_plan_does_not_claim_future_confirmation():
    plan = {"education_as_of": "2026-12-12T16:00:00+09:00",
            "confirmations": {"medications_confirmed_at": "2026-12-12T15:00:00+09:00"},
            "medications": [{"confirmed_at": "2026-12-12T15:00:00+09:00"}],
            "appointments": [{"appointment_date": "2026-12-18", "confirmed_at": "2026-12-10T08:00:00+09:00"}]}
    shifted = align_synthetic_plan(plan, timedelta(days=3), CUTOFF, EXPECTED)
    assert shifted["medications"] is None
    assert shifted["confirmations"]["medications_confirmed_at"] is None
    assert shifted["education_as_of"] == CUTOFF.isoformat()
    assert shifted["appointments"][0]["appointment_date"] == "2026-12-21"

@pytest.mark.parametrize("catalog_date", ["2026-12-11", "2026-12-17"])
def test_generation_uses_current_date_after_validating_catalog_identity(tmp_path, monkeypatch, catalog_date):
    plan = {
        "education_as_of": CUTOFF.isoformat(), "medications": [{"id": "prescription"}],
        "followup_tests": [{"id": "test"}], "followup_appointments": [{"id": "appointment"}],
    }
    template = {
        "subject_id": "D001", "hadm_id": "A001", "is_synthetic": True, "discharge_plan": deepcopy(plan),
        "clinical_context": {"admitted_at": ADMITTED.isoformat(), "expected_discharge_date": catalog_date,
            "discharged_at": None, "age": 70, "gender": "F", "prior_admissions": {"count": 1, "count_365d": 1},
            "comorbidities": {}, "labs": {"as_of": BASELINE.isoformat(), "items": []},
            "inpatient_medication_snapshot": {"as_of": BASELINE.isoformat(), "flags": {}}},
    }
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps([template]), encoding="utf-8")
    monkeypatch.setenv("HEARTLINK_C2_EDUCATION_CATALOG", str(catalog))
    stored = SimpleNamespace(admittime=ADMITTED, prediction_time=CUTOFF, age=70, gender="F", model_dump=lambda **_: {})
    run = {"expected_discharge": EXPECTED, "prediction_time": CUTOFF, "input_snapshot": {}, "response": PREDICTION, "error": None}
    history = {"prior_admission_count": 1, "prior_admission_count_365d": 1, "flags": {}}
    conn = Mock()
    conn.execute.return_value.fetchone.side_effect = [run, history]
    with patch("app.c2_education.is_isolated_c2_database", return_value=True), \
            patch("app.c2_education.read_c2_admission", return_value={"expected_discharge": EXPECTED}), \
            patch("app.c2_education.build_demo_payload", return_value=stored), \
            patch("app.c2_education.validate_prediction", return_value=SimpleNamespace(subject_id=900001, hadm_id=990001)), \
            patch("app.c2_education.load_demo_cases", return_value={"D001": SimpleNamespace(admittime=ADMITTED, original_expected_discharge_at=BASELINE)}):
        if catalog_date != "2026-12-11":
            with pytest.raises(HTTPException) as rejection:
                load_c2_education_payload(conn, "D001", "A001")
            assert rejection.value.status_code == 409
            return
        payload = load_c2_education_payload(conn, "D001", "A001")
    assert payload["clinical_context"]["expected_discharge_date"] == EXPECTED.isoformat()
    assert payload["model_result"] == PREDICTION
    assert payload["discharge_plan"] == plan


def test_guide_freshness_checks_saved_date_and_exact_evaluation():
    source = {"model_version": MODEL_VERSION, "_basis_prediction": PREDICTION, "_basis_date": EXPECTED.isoformat()}
    current = {"expected_discharge": EXPECTED, "response": PREDICTION}
    assert evaluation_basis(source, current)["current"] is True
    assert evaluation_basis(source, {**current, "expected_discharge": date(2026, 12, 18)})["current"] is False
    assert evaluation_basis(source, {**current, "response": {**PREDICTION, "risk_probability": .185}})["current"] is False
    assert evaluation_basis(source, None)["current"] is False
    assert evaluation_basis({"model_version": "S5"}, None) is None


@pytest.mark.parametrize("current, expected_status", [(False, 409), (True, 200)])
def test_only_a_current_confirmed_version_can_be_printed(current, expected_status):
    def connection():
        yield Mock()

    version = {"review_status": "confirmed", "change_type": "confirmed", "evaluation_basis": {"current": current}}
    with patch("app.patient_education.get_connection", connection), \
            patch("app.patient_education.read_guide_version", return_value=version), TestClient(app) as client:
        response = client.get("/patients/D001/admissions/A001/patient-education/14/versions/2/print-access")
    assert response.status_code == expected_status


def test_evaluation_window_and_server_validation_include_both_boundaries():
    expected = date(2026, 12, 19)
    opens, closes = evaluation_window(expected, ADMITTED)
    assert opens == datetime(2026, 12, 17, 6, tzinfo=KST)
    assert closes == datetime(2026, 12, 19, 6, tzinfo=KST)
    for time in (opens, closes):
        verify_window(expected, ADMITTED, time)
