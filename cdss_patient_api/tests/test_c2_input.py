from datetime import date, datetime, timedelta
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.c2_input import (
    KST, DemoCase, EcgStudy, EchoMeasurement, LabEvent, Prescription,
    align_demo_case, assemble_request, echo_features, ecg_features, lab_features, load_demo_cases,
    prescription_features, verify_window,
)
from app.main import app


ADMISSION = datetime(2026, 12, 5, 10, tzinfo=KST)
PREDICTION = datetime(2026, 12, 9, 18, tzinfo=KST)
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
PATH = "/patients/D001/admissions/A001/c2-prediction-request"


def demo_case():
    observation = LabEvent(labevent_id=1, code="creatinine", charttime=ADMISSION,
                           storetime=ADMISSION + HOUR, value=1.0)
    return DemoCase(subject_id=900001, hadm_id=990001, admission_id="A001",
                    admittime=ADMISSION, prediction_time=PREDICTION,
                    prescription_inventory_available_at=None, prescription_inventory_complete=False,
                    labs=[observation], prescriptions=[], ecg=[], echo=[])


class C2InputTests(unittest.TestCase):
    def test_rebased_cases_preserve_values_and_reject_unapproved_shift(self):
        case = demo_case()
        admitted = ADMISSION + 6 * DAY
        aligned = align_demo_case("D001", case, admitted)
        self.assertIsNotNone(aligned)
        self.assertEqual(aligned.admittime, admitted)
        before = assemble_request(case, ADMISSION, PREDICTION, age=70, gender="F")
        after = assemble_request(aligned, admitted, PREDICTION + 6 * DAY, age=70, gender="F")
        self.assertEqual(before.model_dump(exclude={"admittime", "prediction_time"}),
                         after.model_dump(exclude={"admittime", "prediction_time"}))
        self.assertIsNone(align_demo_case("D001", case, admitted + HOUR))

    def test_approved_directory_merges_synthetic_fixture_without_an_archive(self):
        case = demo_case()
        retained = {"cases": {"D001": case.model_dump(mode="json")}}
        supplement = LabEvent(labevent_id=2, code="creatinine", charttime=PREDICTION - 2 * HOUR,
                              storetime=PREDICTION - HOUR, value=1.2)
        additions = {"cases": {"D001": {"labs": [supplement.model_dump(mode="json")]}}}
        with TemporaryDirectory() as fixture_dir:
            for filename, data in (("c2_retained.json", retained), ("c2_supplements.json", additions)):
                (Path(fixture_dir) / filename).write_text(json.dumps(data), encoding="utf-8")
            load_demo_cases.cache_clear()
            self.addCleanup(load_demo_cases.cache_clear)
            with patch.dict("os.environ", {"HEARTLINK_C2_DEMO_DIR": fixture_dir}):
                loaded = load_demo_cases()
        self.assertEqual(set(loaded), {"D001"})
        request = assemble_request(loaded["D001"], ADMISSION, PREDICTION, age=70, gender="F")
        self.assertEqual(len(request.model_dump()), 36)
        self.assertEqual((request.creatinine_first, request.creatinine_last), (1.0, 1.2))
        self.assertEqual(request.rx_acei_pre24h_enteral, "Unknown")

    def test_lab_edges_availability_ties_and_creatinine_zero(self):
        def lab(id, code, chart, store, value):
            return LabEvent(labevent_id=id, code=code, charttime=chart, storetime=store, value=value)

        events = [
            lab(1, "creatinine", ADMISSION, ADMISSION, 0),
            lab(2, "creatinine", ADMISSION + HOUR, ADMISSION + HOUR, 2),
            lab(3, "bun", ADMISSION + DAY, ADMISSION + DAY, 21),
            lab(4, "bun", ADMISSION + DAY, ADMISSION + DAY, 23),
            lab(5, "bun", PREDICTION - 2 * DAY, PREDICTION - 2 * DAY, 28),
            lab(6, "bun", PREDICTION, PREDICTION, 31),
            lab(7, "bun", PREDICTION, PREDICTION + HOUR, 35),
            lab(8, "bun", PREDICTION - HOUR, None, 37),
            lab(9, "bun", PREDICTION + HOUR, PREDICTION + HOUR, 38),
            lab(10, "glucose", PREDICTION - 2 * DAY, PREDICTION - DAY, 115),
        ]
        values = lab_features(events, ADMISSION, PREDICTION)
        self.assertEqual(values["creatinine_first"], 2)
        self.assertIsNone(values["creatinine_last"])
        self.assertEqual((values["bun_first"], values["bun_last"]), (21, 31))
        self.assertEqual(values["glucose_last"], 115)

    def test_prescription_priority_and_observation(self):
        earlier = PREDICTION - HOUR
        def rx(drug, route="PO", recorded=earlier, start=earlier, stop=PREDICTION + HOUR):
            return Prescription(drug=drug, route=route, entertime=recorded, starttime=start, stoptime=stop)

        events = [
            rx("  FUROSEMIDE  ", "PO/NG"),
            rx("furosemide", None),
            rx("enalapril", start=PREDICTION),  # touches the open right boundary
            rx("losartan potassium", start=PREDICTION - 2 * DAY, stop=PREDICTION - DAY),
            rx("spironolactone", recorded=PREDICTION + HOUR),
            rx("metoprolol", "IV"),
            rx("inv-enalapril"),
        ]
        conditions = {"inventory_available_at": earlier, "inventory_complete": True}
        values = prescription_features(events, ADMISSION, PREDICTION, **conditions)
        self.assertEqual(list(values.values()), ["1", "0", "Unknown", "0", "0"])
        self.assertEqual(set(prescription_features([], ADMISSION, PREDICTION, **conditions).values()), {"Unknown"})
        conditions["inventory_complete"] = False
        self.assertEqual(list(prescription_features(events, ADMISSION, PREDICTION, **conditions).values()),
                         ["1", "Unknown", "Unknown", "Unknown", "Unknown"])

    def test_imaging_latest_eligible_current_admission(self):
        now = PREDICTION
        def ecg(id, exam, available, **changes):
            return EcgStudy(study_id=id, exam_at=exam, available_at=available, **{
                "heart_rate": 75, "qrs_duration": 100, "qtc_bazett": 440,
                "ecg_af_status": "unmentioned", "ecg_lbbb_status": "unmentioned", "ecg_lvh_status": "unmentioned",
                **changes,
            })
        def echo(id, measured, available, test_type, value, field="echo_lvef"):
            return EchoMeasurement(measurement_id=id, measured_at=measured, available_at=available,
                                   field=field, test_type=test_type, value=value)

        studies = [
            ecg(1, now - 2 * HOUR, now - HOUR),
            ecg(2, now - 2 * HOUR, now - HOUR, heart_rate=None),
            ecg(3, now - HOUR, now + HOUR),
            ecg(4, ADMISSION - HOUR, ADMISSION - HOUR),
            ecg(5, now + HOUR, now + HOUR),
        ]
        self.assertIsNone(ecg_features(studies, ADMISSION, now)["heart_rate"])
        case = demo_case().model_copy(update={
            "ecg": [ecg(6, now, now, ecg_lbbb_status="uncertain")],
        })
        with self.assertRaises(ValidationError):
            assemble_request(case, ADMISSION, now, age=72, gender="M")
        measurements = [
            echo(1, now - 2 * HOUR, now, "tte", 42),
            echo(2, now - 2 * HOUR, now, "tte", 0),
            echo(3, now, now + HOUR, "tte", 45),
            echo(4, now, now, "tee", 46),
            echo(5, now - 3 * HOUR, now, "tte", 5, field="echo_lvedd"),
            echo(6, ADMISSION - HOUR, ADMISSION, "tte", 4, field="echo_la_dimen"),
        ]
        self.assertEqual(echo_features(measurements, ADMISSION, now),
                         {"echo_lvef": None, "echo_lvedd": 5, "echo_la_dimen": None})


class C2PreviewTests(unittest.TestCase):
    def test_production_rejects_override_and_checks_actual_clock(self):
        def connection():
            class Admission:
                def execute(self, query, params):
                    return self

                def fetchone(self):
                    return {"admittime": ADMISSION, "expected_discharge": date(2026, 12, 11), "age": 72, "gender": "M"}
            yield Admission()

        with patch.dict("os.environ", {"HEARTLINK_C2_DEMO": "0"}), \
                patch("app.c2_input.get_connection", connection), \
                patch("app.c2_input.load_demo_cases", side_effect=AssertionError("production loaded synthetic sources")), \
                patch("app.c2_input.datetime", wraps=datetime) as clock, TestClient(app) as client:
            clock.now.return_value = PREDICTION
            self.assertEqual(client.get(PATH, params={"demo_prediction_time": PREDICTION.isoformat()}).status_code, 403)
            self.assertEqual(client.get(PATH).status_code, 503)
            clock.now.return_value = PREDICTION - DAY
            self.assertEqual(client.get(PATH).status_code, 409)

    def test_demo_flag_does_not_allow_nonlocal_client(self):
        def connection():
            class Identity:
                def execute(self, query):
                    return self

                def fetchone(self):
                    return {"db": "heartlink_history_demo", "port": 56217, "address": "127.0.0.1"}
            yield Identity()

        with patch.dict("os.environ", {"HEARTLINK_C2_DEMO": "1"}), \
                patch("app.c2_input.get_connection", connection), TestClient(app) as client:
            self.assertEqual(client.get(PATH).status_code, 403)
