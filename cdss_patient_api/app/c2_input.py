"""Read-only C2 input preview. The S5 routes do not use these sources."""
from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from math import isfinite
import json
import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.database import get_connection
from app.prediction_common import KST, local_time


router = APIRouter(prefix="/patients", tags=["C2 입력 미리보기"])
DEMO_PATH = Path(__file__).resolve().parents[1] / "demo"
C2_LOCK = "hashtext('heartlink-c2-demo')"
LAB_CODES = ("creatinine", "bun", "sodium", "potassium", "hemoglobin", "wbc", "bicarbonate", "glucose")
ECHO_FIELDS = ("echo_lvef", "echo_lvedd", "echo_la_dimen")
RX_NAMES = {
    "loop_diuretic": "furosemide|furosemide (latex free)|furosemide-heart failure|torsemide|bumetanide|bumetan|bumetanid",
    "beta_blocker": (
        "acebutolol|acebutolol hcl|atenolol|bisoprolol fumarate|carvedilol|coreg|labetalol|metoprolol|"
        "metoprolol succinate|metoprolol succinate xl|metoprolol tartrate|metoprolol xl (toprol xl)|"
        "nadolol|nebivolol|nebivolol (bystolic)|bystolic|propranolol|propranolol la|sotalol"
    ),
    "acei": "benazepril|captopril|enalapril|enalapril maleate|enalaprilat|lisinopril|moexipril|quinapril|ramipril|trandolapril",
    "arb": "atacand|avapro|benicar|candesartan|candesartan 8 mg tab|irbesartan|irbesartan-hydrochlorothiazide|losartan potassium|olmesartan|valsartan",
    "mra": "spironolactone|eplerenone",
}
DRUG_GROUPS = {name: group for group, names in RX_NAMES.items() for name in names.split("|")}
ENTERAL = {"PO", "PO/NG", "ORAL", "NG", "OG", "ND", "G TUBE", "J TUBE"}
NON_ENTERAL = {"IV", "IV DRIP", "IV BOLUS", "PB", "IM", "SC", "SUBCUT"}

RxStatus = Literal["0", "1", "Unknown"]
EcgStatus = Literal["explicit", "no_ecg", "uncertain", "unmentioned"]
EchoField = Literal["echo_lvef", "echo_lvedd", "echo_la_dimen"]


class C2Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    subject_id: int = Field(strict=True)
    hadm_id: int = Field(strict=True)
    admittime: AwareDatetime
    prediction_time: AwareDatetime
    age: float = Field(ge=0)
    gender: Literal["F", "M"]
    creatinine_first: float | None
    creatinine_last: float | None
    bun_first: float | None
    bun_last: float | None
    sodium_first: float | None
    sodium_last: float | None
    potassium_first: float | None
    potassium_last: float | None
    hemoglobin_first: float | None
    hemoglobin_last: float | None
    wbc_first: float | None
    wbc_last: float | None
    bicarbonate_first: float | None
    bicarbonate_last: float | None
    glucose_first: float | None
    glucose_last: float | None
    rx_loop_diuretic_pre24h_enteral: RxStatus
    rx_beta_blocker_pre24h_enteral: RxStatus
    rx_acei_pre24h_enteral: RxStatus
    rx_arb_pre24h_enteral: RxStatus
    rx_mra_pre24h_enteral: RxStatus
    heart_rate: float | None
    qrs_duration: float | None
    qtc_bazett: float | None
    ecg_af_status: EcgStatus
    ecg_lbbb_status: Literal["explicit", "no_ecg", "unmentioned"]
    ecg_lvh_status: EcgStatus
    echo_lvef: float | None
    echo_lvedd: float | None
    echo_la_dimen: float | None

    @model_validator(mode="after")
    def check_admission_time(self):
        if self.prediction_time < self.admittime:
            raise ValueError("prediction_time precedes admittime")
        return self


class LabEvent(BaseModel):
    labevent_id: int
    code: str
    charttime: AwareDatetime
    storetime: AwareDatetime | None
    value: float | None


class Prescription(BaseModel):
    drug: str | None = None
    route: str | None = None
    entertime: AwareDatetime | None
    starttime: AwareDatetime | None
    stoptime: AwareDatetime | None
    # This group and route scope are supplied only by the historical synthetic workbook.
    demo_group: str | None = None
    demo_route_scope: Literal["enteral", "iv"] | None = None


class EcgStudy(BaseModel):
    study_id: int
    exam_at: AwareDatetime
    available_at: AwareDatetime | None
    heart_rate: float | None
    qrs_duration: float | None
    qtc_bazett: float | None
    ecg_af_status: str
    ecg_lbbb_status: str
    ecg_lvh_status: str


class EchoMeasurement(BaseModel):
    measurement_id: int
    measured_at: AwareDatetime
    available_at: AwareDatetime | None
    test_type: str | None
    field: EchoField
    value: float | None


class DemoCase(BaseModel):
    subject_id: int
    hadm_id: int
    admission_id: str
    admittime: AwareDatetime
    prediction_time: AwareDatetime
    original_expected_discharge_at: AwareDatetime | None = None
    prescription_inventory_available_at: AwareDatetime | None
    prescription_inventory_complete: bool
    labs: list[LabEvent]
    prescriptions: list[Prescription]
    ecg: list[EcgStudy]
    echo: list[EchoMeasurement]


def finite(value: float | None) -> bool:
    return value is not None and isfinite(value)


def lab_features(events: list[LabEvent], admitted: datetime, cutoff: datetime) -> dict:
    groups = defaultdict(list)
    for event in events:
        if (admitted <= event.charttime <= cutoff and event.storetime is not None
                and event.storetime <= cutoff and finite(event.value)
                and (event.code != "creatinine" or event.value != 0)):
            groups[event.code].append(event)
    first_end = min(admitted + timedelta(hours=24), cutoff)
    last_start = max(admitted, cutoff - timedelta(hours=48))
    values = {}
    for code in LAB_CODES:
        ordered = sorted(groups[code], key=lambda e: (e.charttime, e.storetime, e.labevent_id))
        values[f"{code}_first"] = next((e.value for e in ordered if e.charttime <= first_end), None)
        values[f"{code}_last"] = next((e.value for e in reversed(ordered) if e.charttime >= last_start), None)
    return values


def prescription_features(
    events: list[Prescription], admitted: datetime, cutoff: datetime,
    *, inventory_available_at: datetime | None, inventory_complete: bool,
) -> dict[str, RxStatus]:
    start = max(admitted, cutoff - timedelta(hours=24))
    present, uncertain = set(), set()
    observed = False
    unknown_identity = False
    if start < cutoff and (inventory_available_at is None or inventory_available_at <= cutoff):
        for event in events:
            if event.entertime is None or event.entertime > cutoff:
                continue
            drug = (event.drug or "").strip().lower()
            group = "acei" if drug == "inv-enalapril" else DRUG_GROUPS.get(drug, event.demo_group)
            route = (event.route or "").strip().upper()
            enteral = route in ENTERAL or event.demo_route_scope == "enteral"
            non_enteral = route in NON_ENTERAL or event.demo_route_scope == "iv"
            begin, end = event.starttime, event.stoptime
            if (begin is not None and begin >= cutoff) or (end is not None and end <= start):
                continue
            if not drug and group is None and not non_enteral:
                unknown_identity = True
            if begin is None or end is None or begin >= end or not (enteral or non_enteral):
                if not non_enteral:
                    uncertain.add(group)
                continue
            observed = True
            if enteral and drug == "inv-enalapril":
                uncertain.add(group)
            elif enteral:
                present.add(group)
    return {
        f"rx_{group}_pre24h_enteral": (
            "1" if group in present else (
                "0" if inventory_complete and observed and not unknown_identity and group not in uncertain else "Unknown"
            )
        )
        for group in RX_NAMES
    }


def ecg_features(studies: list[EcgStudy], admitted: datetime, cutoff: datetime) -> dict:
    study = max(
        (s for s in studies if s.available_at is not None and admitted <= s.exam_at <= cutoff and s.available_at <= cutoff),
        key=lambda s: (s.exam_at, s.study_id), default=None,
    )
    values = {}
    for field in ("heart_rate", "qrs_duration", "qtc_bazett"):
        value = getattr(study, field, None)
        values[field] = value if finite(value) else None
    for field in ("ecg_af_status", "ecg_lbbb_status", "ecg_lvh_status"):
        values[field] = getattr(study, field) if study else "no_ecg"
    return values


def echo_features(measurements: list[EchoMeasurement], admitted: datetime, cutoff: datetime) -> dict:
    eligible = [
        m for m in measurements
        if m.test_type == "tte" and m.available_at is not None
        and admitted <= m.measured_at <= cutoff and m.available_at <= cutoff and finite(m.value)
    ]
    values = {}
    for field in ECHO_FIELDS:
        measurement = max(
            (m for m in eligible if m.field == field), key=lambda m: (m.measured_at, m.measurement_id), default=None,
        )
        value = measurement.value if measurement else None
        values[field] = None if field == "echo_lvef" and value == 0 else value
    return values


def assemble_request(case: DemoCase, admitted: datetime, cutoff: datetime, *, age: int, gender: str) -> C2Request:
    return C2Request.model_validate({
        "subject_id": case.subject_id, "hadm_id": case.hadm_id,
        "admittime": admitted, "prediction_time": cutoff, "age": age, "gender": gender,
        **lab_features(case.labs, admitted, cutoff),
        **prescription_features(
            case.prescriptions, admitted, cutoff,
            inventory_available_at=case.prescription_inventory_available_at,
            inventory_complete=case.prescription_inventory_complete,
        ),
        **ecg_features(case.ecg, admitted, cutoff),
        **echo_features(case.echo, admitted, cutoff),
    })


@lru_cache(maxsize=1)
def load_demo_cases() -> dict[str, DemoCase]:
    configured_path = os.getenv("HEARTLINK_C2_DEMO_DIR", "").strip()
    demo_path = Path(configured_path) if configured_path else DEMO_PATH
    retained = json.loads((demo_path / "c2_retained.json").read_text(encoding="utf-8"))
    additions = json.loads((demo_path / "c2_supplements.json").read_text(encoding="utf-8"))
    cases = {}
    for subject, original in retained["cases"].items():
        supplemental = additions["cases"].get(subject, {})
        source = {**original}
        for key in ("labs", "prescriptions"):
            source[key] = [*original[key], *supplemental.get(key, [])]
        source["ecg"] = [{**e, **additions["ecg_metadata"][subject]} for e in original["ecg"]]
        source["echo"] = [
            {**e, **additions["echo_metadata"][subject], "measurement_id": index}
            for index, e in enumerate(original["echo"], 1)
        ]
        cases[subject] = DemoCase.model_validate(source)
    return cases


# Explicit offsets applied to the isolated synthetic admissions on 2026-12-16.
# Keep archived source files unchanged and never accept arbitrary date mismatches.
DEMO_DATE_SHIFTS = dict(zip((f"D{i:03}" for i in range(1, 14)),
                             (6, 5, 2, 3, 2, 0, 0, -1, -2, -4, -12, -13, -15)))


def align_demo_case(subject: str, case: DemoCase, admitted: datetime) -> DemoCase | None:
    if case.admittime == admitted:
        return case
    days = DEMO_DATE_SHIFTS.get(subject)
    if days is None or case.admittime + timedelta(days=days) != admitted:
        return None
    delta = timedelta(days=days)

    def shift(value):
        if isinstance(value, datetime):
            return value + delta
        if isinstance(value, list):
            return [shift(item) for item in value]
        if isinstance(value, dict):
            return {key: shift(item) for key, item in value.items()}
        return value

    return DemoCase.model_validate(shift(case.model_dump()))


def evaluation_window(expected_discharge: date, admitted: datetime) -> tuple[datetime, datetime]:
    discharge_at = datetime.combine(expected_discharge, time(6), tzinfo=KST)
    return max(admitted, discharge_at - timedelta(hours=48)), discharge_at


def verify_window(expected_discharge: date | None, admitted: datetime, cutoff: datetime) -> None:
    if expected_discharge is None:
        raise HTTPException(409, "C2 입력을 조회하려면 퇴원 예정일이 필요합니다.")
    opens_at, closes_at = evaluation_window(expected_discharge, admitted)
    if cutoff < opens_at:
        raise HTTPException(409, f"입원 이후이며 퇴원 예정일 {closes_at:%H:%M} KST까지 48시간 이내인 시각이 필요합니다.")
    if cutoff > closes_at:
        raise HTTPException(409, f"퇴원 예정일 {closes_at:%H:%M} KST 이후에는 평가할 수 없습니다.")


def is_isolated_c2_database(conn) -> bool:
    identity = conn.execute(
        "SELECT current_database() AS db, inet_server_port() AS port, host(inet_server_addr()) AS address"
    ).fetchone()
    return identity == {"db": "heartlink_history_demo", "port": 56217, "address": "127.0.0.1"}


def configured_c2_api_url() -> str | None:
    if os.getenv("HEARTLINK_C2_DEMO") != "1":
        return None
    address = os.getenv("HEARTLINK_C2_API_URL", "").strip().rstrip("/")
    try:
        url = urlsplit(address)
        if (url.scheme == "http" and url.hostname == "127.0.0.1" and url.port is not None
                and not (url.path or url.query or url.fragment or url.username is not None)):
            return address
    except ValueError:
        pass
    return None


def read_c2_admission(conn, subject_id: str, hadm_id: str, *, lock=False) -> dict:
    query = """
        SELECT a.admittime, a.expected_discharge, p.age, p.gender
        FROM cdss_demo.admissions a
        JOIN cdss_demo.patients p USING (subject_id)
        WHERE a.subject_id = %s AND a.hadm_id = %s AND a.dischtime IS NULL
    """
    if lock:
        query += " FOR SHARE OF a"
    admission = conn.execute(query, (subject_id, hadm_id)).fetchone()
    if admission is None:
        raise HTTPException(404, "선택한 환자의 현재 입원 정보를 찾을 수 없습니다.")
    return admission


def matching_demo_case(subject_id: str, hadm_id: str, admitted: datetime) -> DemoCase:
    try:
        case = load_demo_cases().get(subject_id)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise HTTPException(503, "격리 C2 시연 원천 파일을 확인해 주세요.") from None
    aligned = align_demo_case(subject_id, case, admitted) if case and case.admission_id == hadm_id else None
    if aligned is None:
        raise HTTPException(409, "선택한 현재 입원과 C2 시연 원천 기록이 일치하지 않습니다.")
    return aligned


def build_demo_payload(
    subject_id: str, hadm_id: str, admission: dict, demo_time: datetime | None = None,
) -> C2Request:
    admitted = local_time(admission["admittime"])
    case = matching_demo_case(subject_id, hadm_id, admitted)
    cutoff = local_time(demo_time or case.prediction_time)
    verify_window(admission["expected_discharge"], admitted, cutoff)
    try:
        return assemble_request(case, admitted, cutoff, age=admission["age"], gender=admission["gender"])
    except ValidationError:
        raise HTTPException(422, "C2 입력 형식 또는 ECG 판독 범주를 확인해 주세요.") from None


@router.get("/{subject_id}/admissions/{hadm_id}/c2-prediction-request")
def preview_c2_request(
    subject_id: str, hadm_id: str, request: Request, response: Response,
    demo_prediction_time: Annotated[AwareDatetime | None, Query()] = None,
):
    actual_time = datetime.now(KST)
    demo_mode = os.getenv("HEARTLINK_C2_DEMO") == "1"
    response.headers["Cache-Control"] = "no-store"
    if demo_prediction_time is not None and not demo_mode:
        raise HTTPException(403, "가상 예측 시각은 격리 시연 환경에서만 사용할 수 있습니다.")
    with contextmanager(get_connection)() as conn:
        if demo_mode and (request.client is None or request.client.host not in {"127.0.0.1", "::1"}
                          or not is_isolated_c2_database(conn)):
            raise HTTPException(403, "C2 시연 자료에는 격리 로컬 환경에서만 접근할 수 있습니다.")
        admission = read_c2_admission(conn, subject_id, hadm_id)
    if not demo_mode:
        verify_window(admission["expected_discharge"], local_time(admission["admittime"]), actual_time)
        raise HTTPException(503, "운영 C2 원천 데이터 조회가 아직 구성되지 않았습니다.")
    payload = build_demo_payload(subject_id, hadm_id, admission, demo_prediction_time)
    return {"payload": payload, "prediction_time_source": "demo_override" if demo_prediction_time else "demo_case"}
