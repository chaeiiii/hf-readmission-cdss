"""Approved synthetic S5 cases shared by the DB seed, API and Mock server."""

import json
from pathlib import Path


MOCK_VERSION = "MOCK_UI_TEST_NOT_CLINICAL"
MOCK_URL = "http://127.0.0.1:8010"
CASES = {
    (case["result"]["subject_id"], case["result"]["hadm_id"]): case
    for case in json.loads(Path(__file__).with_name("s5_demo_cases.json").read_text(encoding="utf-8"))
}
