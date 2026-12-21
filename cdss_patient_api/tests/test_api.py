"""DB 대역으로 API 계약·예외·바인딩을 검증합니다. 실제 PostgreSQL 통합 테스트는 아닙니다."""
from datetime import datetime
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import psycopg
from app.database import get_connection
from app.main import app

PATIENT = {"subject_id":"DEMO-001", "patient_name":"[REDACTED]", "gender":"M", "age":72}
ADMISSION = {
    "hadm_id": "ADM-001",
    "admittime": datetime(2026, 11, 4, 10),
    "expected_discharge": None,
    "attending_physician": None,
    "department": None,
    "prior_admission_count": 2,
    "prior_admission_count_365d": 1,
    "has_prior_admission": 1,
}


class FakeConnection:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        self.value = next(self.results)
        return self

    def fetchone(self):
        return self.value

    def fetchall(self):
        return self.value


class PatientApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(app.dependency_overrides.clear)

    def database(self, *results):
        fake = FakeConnection(results)
        def override():
            yield fake
        app.dependency_overrides[get_connection] = override
        return fake

    def test_search_contract(self):
        fake = self.database([PATIENT])
        result = self.client.get('/patients', params={'subject_id':'DEMO-001'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {'items':[{**PATIENT, 'birth_date': None}], 'total':1})
        self.assertEqual(fake.calls[0][1], ('DEMO-001',))

    def test_unknown_search_is_empty(self):
        self.database([])
        result = self.client.get('/patients', params={'subject_id':'DEMO-999'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {'items':[], 'total':0})

    def test_current_roster_does_not_require_prediction_or_discharge_date(self):
        fake = self.database([PATIENT])
        result = self.client.get('/patients/current')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {'items':[{**PATIENT, 'birth_date': None}], 'total':1})
        sql, _ = fake.calls[0]
        self.assertIn('a.dischtime IS NULL', sql)
        self.assertNotIn('expected_discharge', sql)
        self.assertNotIn('c2_prediction_runs', sql)
        self.assertNotIn('discharge_guides', sql)

    def test_current_roster_empty(self):
        self.database([])
        result = self.client.get('/patients/current')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {'items':[], 'total':0})

    def test_detail_serializes_date_and_null(self):
        self.database(PATIENT, [ADMISSION])
        result = self.client.get('/patients/DEMO-001')
        self.assertEqual(result.status_code, 200)
        admission = result.json()['current_admissions'][0]
        self.assertEqual(admission['hadm_id'], 'ADM-001')
        self.assertEqual(admission['admittime'], '2026-11-04T10:00:00')
        self.assertIsNone(admission['expected_discharge'])
        self.assertEqual(admission['prior_admission_count'], 2)
        self.assertEqual(admission['prior_admission_count_365d'], 1)
        self.assertEqual(admission['has_prior_admission'], 1)

    def test_multiple_admissions_are_not_silently_dropped(self):
        second = {**ADMISSION, 'hadm_id':'ADM-004'}
        self.database(PATIENT, [ADMISSION, second])
        result = self.client.get('/patients/DEMO-001')
        self.assertEqual(len(result.json()['current_admissions']), 2)

    def test_patient_without_current_admission(self):
        self.database(PATIENT, [])
        result = self.client.get('/patients/DEMO-001')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['current_admissions'], [])

    def test_unknown_detail_is_404(self):
        self.database(None)
        self.assertEqual(self.client.get('/patients/DEMO-999').status_code, 404)

    def test_search_requires_nonempty_id(self):
        self.database([])
        self.assertEqual(self.client.get('/patients').status_code, 422)
        self.assertEqual(self.client.get('/patients', params={'subject_id':''}).status_code, 422)

    def test_query_value_is_bound_not_interpolated(self):
        fake = self.database([])
        value = "x' OR '1'='1"
        result = self.client.get('/patients', params={'subject_id':value})
        self.assertEqual(result.status_code, 200)
        sql, params = fake.calls[0]
        self.assertNotIn(value, sql)
        self.assertEqual(params, (value,))

    def test_database_error_is_sanitized(self):
        app.dependency_overrides.clear()
        with patch.dict(os.environ, {'PGDATABASE':'demo', 'PGUSER':'demo'}):
            with patch('app.database.psycopg.connect', side_effect=psycopg.OperationalError('secret-password')):
                result = self.client.get('/health/db')
        self.assertEqual(result.status_code, 503)
        self.assertNotIn('secret-password', result.text)

    def test_health_does_not_require_database(self):
        self.assertEqual(self.client.get('/health').json()['status'], 'ok')

    def test_allowed_frontend_origin(self):
        result = self.client.options('/patients', headers={
            'Origin':'http://localhost:5173', 'Access-Control-Request-Method':'GET',
        })
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers['access-control-allow-origin'], 'http://localhost:5173')


if __name__ == '__main__':
    unittest.main()
