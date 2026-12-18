"""Generate clinician-review drafts for verified synthetic patients."""
from contextlib import contextmanager
from datetime import datetime
from http.client import HTTPConnection, HTTPSConnection, HTTPException as HTTPClientError
from ipaddress import ip_address
import json
import os
import logging
import re
from time import perf_counter
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from app.c2_education import generation_identity_matches, load_c2_education_payload, lock_c2_education_basis
from app.c2_results import MODEL_VERSION as C2_MODEL_VERSION
from app.database import get_connection, get_write_connection
from app.discharge_guides import (
    Confirm, 
    Edit, 
    RevisionTarget, 
    STALE_EVALUATION_MESSAGE,
    check_admission, 
    check_revision_target, 
    protected_revision_line,
    read_editable_targets,
    read_guide_version,
    nonblank, 
    read_guides, 
    store_generated, 
    write_review, 
    load_revision_base,
    store_revision_candidate,
    Review,
    apply_revision_candidate,
    cancel_revision_candidate,
)


from app.readmission_prediction import (
    S5Explanation,
    S5Prediction,
    checked_prediction_payload,
    live_s5_request_file,
    reject_invalid_constant,
    validated_live_s5_request,
)

router = APIRouter(prefix="/patients", tags=["가상 환자 퇴원교육 초안"])

class AIRevisionEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["ai"]
    instruction: nonblank


class DirectRevisionEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["direct"]
    replacement_body: nonblank


class DeleteRevisionEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["delete"]


class RevisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version_no: int = Field(gt=0, strict=True)
    target: RevisionTarget
    edit: Annotated[AIRevisionEdit | DirectRevisionEdit | DeleteRevisionEdit, Field(discriminator="mode")]


REVISION_REJECTIONS = {
    "revision_target_locked": "이 문구는 확정 임상정보 또는 보호된 교육 내용에 연결되어 수정할 수 없습니다.",
    "revision_manual_source_content_changed": "출처에 근거한 문구는 직접 수정에서 허용된 표기만 바꿀 수 있습니다. 표현을 바꾸려면 AI 수정으로 검토 후보를 만들 수 있습니다.",
    "manual_medication_instruction_blocked": "약물 복용 지시가 포함되어 수정이 차단됐습니다.",
    "manual_medication_instruction_needs_review": "약물 복용 지시로 해석될 수 있어 의료진 확인이 필요합니다.",
    "revision_protected_education_content": "환자 안전을 위해 보호된 교육 내용은 변경할 수 없습니다.",
    "revision_unchanged": "기존 문구와 차이가 없습니다. 수정할 내용을 확인해 주세요.",
    "empty_revision_body": "수정할 교육 문구를 입력해 주세요.",
    "empty_revision_instruction": "AI 수정 지시를 입력해 주세요.",
    "invalid_revision_target": "최신 안내문을 다시 조회하고 수정할 문구를 선택해 주세요.",
    "revision_base_version_mismatch": "수정 기준 버전이 변경됐습니다. 최신 안내문을 다시 조회해 주세요.",
    "revision_context_mismatch": "수정 대상과 검증 기준 정보가 일치하지 않습니다. 저장 안내문을 다시 조회해 주세요.",
    "revision_artifact_or_scope_changed": "교육 근거 또는 검증 범위가 변경됐습니다. 저장 안내문을 다시 조회해 주세요.",
    "revision_artifact_hashes_mismatch": "이 안내문에 사용된 의료 지식이나 근거 자료 버전이 변경되어 수정할 수 없습니다. 기존 안내문은 보존됩니다. 최신 근거가 필요하면 초안을 다시 생성해 주세요.",
    "invalid_revision_signature": "안내문의 검증 서명을 확인할 수 없습니다. 저장 안내문을 다시 조회해 주세요.",
    "revision_rule_validation_failed": "수정 문구가 안전 규칙 검증을 통과하지 못했습니다. 환자 지시와 확정 정보를 확인해 주세요.",
    "revision_semantic_validation_failed": "수정 문구가 기존 의미와 참고 근거를 유지하는지 확인되지 않았습니다.",
    "revision_source_preservation_not_verified": "수정 문구에 기존 참고 근거가 유지되는지 확인되지 않았습니다.",
    "revision_required_objective_regressed": "수정 후 필수 교육 내용이 누락되거나 확인되지 않았습니다.",
    "revision_objective_inclusion_not_verified": "수정 문구에 필수 교육 내용이 반영됐는지 확인되지 않았습니다.",
    "revision_baseline_rules_or_evidence_failed": "기존 안내문의 안전 규칙 또는 근거를 확인할 수 없어 수정할 수 없습니다.",
    "revision_baseline_semantic_validation_failed": "기존 안내문의 문구와 근거가 일치하는지 확인할 수 없어 수정할 수 없습니다.",
    "revision_target_removed": "수정 후 선택한 교육 문구가 누락됐습니다. 삭제 없이 내용을 수정해 주세요.",
    "revision_delete_required_objective": "이 문장을 삭제하면 필수 교육 내용이 빠지므로 삭제할 수 없습니다.",
    "non_target_content_withheld": "수정 대상 외의 교육 내용이 보류됐습니다. 선택한 문구만 변경해 주세요.",
    "confirmed_clinical_plan_changed": "수정 내용이 이미 확정된 퇴원 계획과 일치하지 않습니다.",
    "confirmed_test_binding_mismatch": "검사 안내가 확정된 검사 계획과 일치하지 않습니다.",
    "prohibited_instruction": "환자 안전에 영향을 줄 수 있는 지시가 포함되어 수정이 차단됐습니다.",
    "invalid_revision_edit": "수정 방법과 입력한 문구 또는 AI 지시를 확인해 주세요.",
    "invalid_generation_request": "초안 생성 당시의 임상정보 또는 퇴원 계획을 확인할 수 없습니다. 저장 안내문을 다시 조회해 주세요.",
    "education_generation_busy": "교육 API가 다른 요청을 처리 중입니다. 처리가 끝나면 다시 시도해 주세요.",
    "revision_disabled": "교육 API의 수정 기능이 현재 사용 불가 상태입니다.",
    "revision_authentication_failed": "교육 API의 수정 권한을 확인할 수 없습니다. 연결 설정을 확인해 주세요.",
    "revision_llm_unavailable": "AI 수정 서비스를 사용할 수 없습니다. 잠시 뒤 다시 시도해 주세요.",
    "revision_llm_failed": "AI가 수정 문구를 생성하지 못했습니다. 잠시 뒤 다시 시도해 주세요.",
}


def call_b_revision(guide_id: int, base, request: RevisionRequest):
    line = check_revision_target(base, request.target, delete=request.edit.mode == "delete")
    state = base["revision_state"]
    signed = state["payload"]
    b_version = base["b_version_no"]

    initial_state_id = None
    if signed.get("guide_id") in (None, ""):
        initial_state_id = signed.get("state_id")
        if b_version != 1 or not isinstance(initial_state_id, str) or not initial_state_id.strip():
            raise HTTPException(409, "최초 B 수정 상태의 연결 정보를 확인할 수 없습니다.")
    elif str(signed["guide_id"]) != str(guide_id):
        raise HTTPException(409, "B 수정 상태와 안내문 ID가 일치하지 않습니다.")

    payload = {
        "base_version": b_version,
        "generation_request": base["generation_request"],
        "revision_state": state,
        "target": line["delete_target"] if request.edit.mode == "delete" else request.target.model_dump(),
        "edit": request.edit.model_dump(),
    }

    started_at = perf_counter()

    try:
        with post_to_b(
            f"/patient-education/{guide_id}/revisions",
            payload,
            require_token=True,
            initial_state_id=initial_state_id,
        ) as upstream:
            status = upstream.status
            try:
                result = json.loads(upstream.read(), parse_constant=reject_invalid_constant)
            except ValueError:
                if status == 200:
                    raise
                result = {}
    except ValueError:
        raise HTTPException(502, "B 수정 응답의 형식을 확인해 주세요.") from None

    if not isinstance(result, dict):
        if status == 200:
            raise HTTPException(502, "B 수정 응답이 올바른 객체가 아닙니다.")
        result = {}

    elapsed_seconds = perf_counter() - started_at

    raw_detail = result.get("detail")
    raw_reason = result.get("reason") or (
        raw_detail.get("reason")
        if isinstance(raw_detail, dict)
        else raw_detail
    )

    safe_reason = (
        raw_reason
        if isinstance(raw_reason, str)
        and len(raw_reason) <= 80
        and re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+", raw_reason)
        else "unavailable_or_unstructured"
    )

    rejected = status != 200 or result.get("status") == "rejected"

    logging.getLogger("uvicorn.error").log(
        logging.WARNING if rejected else logging.INFO,
        "[B_REVISION] guide_id=%s c_version=%s b_version=%s "
        "mode=%s category_id=%s block_id=%s line_index=%s "
        "http_status=%s elapsed_seconds=%.3f "
        "raw_reason=%s detail_type=%s",
        guide_id,
        request.expected_version_no,
        b_version,
        request.edit.mode,
        request.target.category_id,
        request.target.block_id,
        request.target.line_index,
        status,
        elapsed_seconds,
        safe_reason,
        type(raw_detail).__name__,
    )


    
    if rejected:
        client_status = 409 if status in (200, 409) else status if status in (422, 503) else 502
        fallback = {
            409: "수정 문구의 근거 또는 검증 상태를 확인할 수 없습니다. 최신 안내문과 수정 내용을 확인해 주세요.",
            422: "수정 요청의 형식이나 기준 안내문을 확인할 수 없습니다. 수정 대상과 입력 내용을 확인해 주세요.",
            503: "교육 수정 서비스가 사용 중이거나 준비되지 않았습니다. 잠시 뒤 다시 시도해 주세요.",
            502: "교육 수정 서비스 응답을 확인할 수 없습니다. 잠시 뒤 다시 시도해 주세요.",
        }
        message = REVISION_REJECTIONS.get(safe_reason)
        if not message and request.edit.mode == "delete" and client_status in {409, 422}:
            fallback[client_status] = "이 문장을 삭제할 수 없습니다. 교육 검증 결과와 최신 안내문을 확인해 주세요."
        raise HTTPException(client_status, {
            "reason": safe_reason if message else "revision_reason_unavailable",
            "message": message or fallback[client_status],
        })

    return validate_revision_candidate(guide_id, base, request.edit.mode, result, request.target)


def validate_revision_candidate(guide_id, base, mode, result, target=None):
    b_version = base["b_version_no"]
    if (
        result.get("status") != "accepted"
        or type(result.get("base_version")) is not int
        or result["base_version"] != b_version
        or result.get("version") != b_version + 1
        or result.get("requires_clinician_review") is not True
        or result.get("patient_release_enabled") is not False
    ):
        raise HTTPException(502, "B 수정 후보의 버전 또는 검토 상태가 올바르지 않습니다.")

    guide = result.get("guide_content")
    state = result.get("revision_state")
    validation = result.get("validation")
    expected_scope = {"ai": "rules_semantic_objectives", "direct": "rules_only", "delete": "rules_signed_objectives"}[mode]
    if (
        not isinstance(guide, dict) or not isinstance(state, dict)
        or not isinstance(validation, dict)
        or validation.get("validation_scope") != expected_scope
        or guide.get("validation") != validation
    ):
        raise HTTPException(502, "B 수정 후보의 안내문, 상태 또는 검증 범위가 올바르지 않습니다.")

    signed = state.get("payload")
    signature = state.get("signature")
    if (
        not isinstance(signed, dict)
        or str(signed.get("guide_id")) != str(guide_id)
        or signed.get("base_version") != b_version + 1
        or not isinstance(signature, str) or not signature.strip()
    ):
        raise HTTPException(502, "새 B 서명 상태의 안내문 ID 또는 버전이 일치하지 않습니다.")

    content = dict(guide)
    status = content.get("status")
    if not isinstance(status, str) or not status.strip():
        raise HTTPException(502, "B 수정 후보의 안내문 상태가 비어 있거나 올바르지 않습니다.")

    if status not in {"internal_draft", "partial_internal_draft", "clinician_confirmation_required"}:
        content["status"] = "clinician_confirmation_required"

    original = base["guide_content"]
    generation = base.get("generation_request", {})
    if generation.get("model_result", {}).get("model_version") == C2_MODEL_VERSION:
        if any(str(guide.get(key)) != str(generation[key]) for key in ("subject_id", "hadm_id")):
            raise HTTPException(502, "B 수정 후보의 환자·입원 정보가 일치하지 않습니다.")
        content.update(subject_id=original["subject_id"], hadm_id=original["hadm_id"])

    try:
        draft = EducationDraft.model_validate(content)
    except ValueError:
        raise HTTPException(502, "B 수정 후보의 안내문 형식을 확인해 주세요.") from None

    if (
        (draft.subject_id, draft.hadm_id) != (original["subject_id"], original["hadm_id"])
        or guide["confirmed_clinical_plan"] != original["confirmed_clinical_plan"]
        or protected_revision_lines(content) != protected_revision_lines(original)
    ):
        raise HTTPException(502, "B 수정 후보의 환자·입원 또는 확정 임상정보가 변경됐습니다.")

    if mode == "delete":
        before = revision_line_texts(original)
        after = revision_line_texts(content)
        key = (target.category_id, target.block_id) if target else None
        lines = before.get(key, [])
        if not target or target.line_index >= len(lines):
            raise HTTPException(502, "B 삭제 후보의 기준 문장을 확인할 수 없습니다.")
        del lines[target.line_index]
        if not lines:
            del before[key]
        if before != after:
            raise HTTPException(502, "B 삭제 후보에 요청한 문장 외의 변경이 있습니다.")

   
    content.pop("c_final_review", None)
    previous_state = base["revision_state"]
    private_values = (
        os.getenv("HEARTLINK_C_BACKEND_TOKEN", "").strip(),
        previous_state.get("signature"),
        previous_state["payload"].get("state_id"),
        signature,
        signed.get("state_id"),
    )
    text = json.dumps(content, ensure_ascii=False)
    if '"revision_state"' in text or any(
        isinstance(value, str) and value and value in text for value in private_values
    ):
        raise HTTPException(502, "B 수정 후보에 공개할 수 없는 정보가 포함되어 있습니다.")

    return {
        "guide_content": content,
        "revision_state": state,
        "b_version_no": result["version"],
    }


def revision_line_texts(guide):
    return {
        (category["category_id"], block["block_id"]): [line["text"] for line in block["lines"]]
        for category in guide["composed_guide"]["categories"]
        for block in category["blocks"]
        if block["lines"]
    }


def protected_revision_lines(guide):
    return [
        (category["category_id"], block.get("kind"), block.get("heading"), block.get("clinical_refs"), line)
        for category in guide["composed_guide"]["categories"]
        for block in category["blocks"]
        for line in block["lines"]
        if protected_revision_line(block, line)
    ]


CATALOG_PATH = (
    Path(__file__).resolve().parents[2]
    / "outputs/heartlink-b-s5-live/HEARTLINK_B_가상환자_10명_실제S5_예측결과.json"
)
CONNECT_TIMEOUT = 5
GENERATION_TIMEOUT = 600
generation_lock = Lock()
logger = logging.getLogger("uvicorn.error")
GROUP_LABELS = {"표준관리군": "일반관리군", "일반관리군": "일반관리군", "집중관리군": "집중관리군"}


class GuideLine(BaseModel):
    text: str = Field(min_length=1)
    evidence_ids: list[str]


class GuideBlock(BaseModel):
    block_id: str
    heading: str | None
    lines: list[GuideLine]


class GuideCategory(BaseModel):
    category_id: str
    title: str
    blocks: list[GuideBlock]


class ComposedGuide(BaseModel):
    categories: list[GuideCategory] = Field(min_length=1)
    priority_block_ids: list[str]
    requires_clinician_review: Literal[True]
    patient_release_enabled: Literal[False]


class EvidenceLocator(BaseModel):
    pdf_pages: list[int] | None = None
    section: str | None = None


class EvidenceSource(BaseModel):
    knowledge_id: str
    source_id: str
    document: str
    official_url: str | None = None
    locator: EvidenceLocator | None = None


class RiskPolicy(BaseModel):
    assigned_group: Literal["표준관리군", "일반관리군", "집중관리군"]
    additional_followup_required: bool


class ConfirmedPlan(BaseModel):
    discharge_medications: list[dict] | None
    followup_appointments: list[dict] | None
    followup_tests: list[dict] | None
    other_confirmed_instructions: dict


class WithheldModule(BaseModel):
    module_id: str
    reason: str
    uncovered_test_codes: list[str] = Field(default_factory=list)


class EducationDraft(BaseModel):
    subject_id: str
    hadm_id: str
    status: Literal["internal_draft", "partial_internal_draft", "clinician_confirmation_required"]
    risk_policy: RiskPolicy
    composed_guide: ComposedGuide
    evidence_sources: list[EvidenceSource]
    confirmed_clinical_plan: ConfirmedPlan
    withheld_modules: list[WithheldModule]
    requires_clinician_review: Literal[True]
    patient_release_enabled: Literal[False]


def load_education_payload(subject_id: str, hadm_id: str, s5_request: dict) -> dict:
    try:
        rows = json.loads(CATALOG_PATH.read_text(encoding="utf-8"), parse_constant=reject_invalid_constant)
        matches = [row for row in rows if (row["subject_id"], row["hadm_id"]) == (subject_id, hadm_id)]
        if len(matches) != 1:
            raise ValueError("Expected one matching case")
        row = matches[0]
        model = row["model_result"]
        original = model["api_raw_responses"]["/predict"]
        explained = model["api_raw_responses"]["/predict-with-explanation"]
        prediction = S5Prediction.model_validate(original)
        explanation = explained["explanation"]
        S5Explanation.model_validate(explanation)
        expected_id = (subject_id, hadm_id)
        expected_group = "집중관리군" if prediction.risk_probability >= prediction.threshold else "일반관리군"
        if (
            row["is_synthetic"] is not True
            or not isinstance(row["clinical_context"], dict)
            or not isinstance(row["discharge_plan"], dict)
            or (model["subject_id"], model["hadm_id"]) != expected_id
            or (prediction.subject_id, prediction.hadm_id) != (s5_request["subject_id"], s5_request["hadm_id"])
            or prediction.prediction_time != datetime.fromisoformat(s5_request["prediction_time"])
            or prediction.prediction_time != datetime.fromisoformat(model["prediction_time"])
            or model["model_version"] != prediction.model_version
            or model["readmission_probability"] != prediction.risk_probability
            or model["threshold"] != prediction.threshold
            or GROUP_LABELS[prediction.management_group] != expected_group
            or GROUP_LABELS[model["management_group"]] != expected_group
        ):
            raise ValueError("Synthetic education record differs from S5 prediction")

        factors = model["top_features"]
        recorded_factors = explanation["risk_increasing_factors"]
        if not factors or len(factors) != len(recorded_factors):
            raise ValueError("Missing SHAP factors")
        for item, recorded in zip(factors, recorded_factors, strict=True):
            value = recorded["value"]
            if value is not None and not isinstance(value, str):
                value = json.dumps(value)
            if (
                item["feature"] != recorded["feature"]
                or item["shap_value_pp"] != recorded["shap_pp"]
                or item["direction"] != recorded["direction"]
                or item["feature_value"] != value
            ):
                raise ValueError("SHAP factor differs from the API response")
        # B's validated requests use the same object with only the original API bodies removed.
        return {
            **row,
            "model_result": {key: value for key, value in model.items() if key != "api_raw_responses"},
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        raise HTTPException(503, "검증된 가상 환자 교육 요청 파일과 실제 S5 결과를 확인해 주세요.") from None


@contextmanager
def post_to_b(path, payload, *, require_token=False, initial_state_id=None):
    base_url = os.getenv("HEARTLINK_EDUCATION_API_URL", "").strip()
    if not base_url:
        raise HTTPException(503, "B API 주소를 설정해 주세요. HEARTLINK_EDUCATION_API_URL이 비어 있습니다.")

    try:
        url = urlsplit(base_url.rstrip("/"))
        port = url.port
    except ValueError:
        raise HTTPException(503, "B API 주소 설정을 확인해 주세요.") from None

    if (
        url.scheme not in {"http", "https"}
        or not url.hostname or url.username is not None
        or url.path or url.query or url.fragment
    ):
        raise HTTPException(503, "B API 기본 주소 설정을 확인해 주세요.")

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token = os.getenv("HEARTLINK_C_BACKEND_TOKEN", "").strip()
    if require_token and token in {"", "isolated-demo-not-a-credential"}:
        raise HTTPException(503, "B API의 기존 인증 토큰을 설정해 주세요.")
    if initial_state_id is not None:
        headers["X-HeartLink-Initial-State-Id"] = initial_state_id

    connection_type = HTTPSConnection if url.scheme == "https" else HTTPConnection
    connection = connection_type(url.hostname, port, timeout=CONNECT_TIMEOUT)
    try:
        connection.connect()
        if token and url.scheme == "http":
            local_ip = connection.sock.getsockname()[0]
            peer_ip = connection.sock.getpeername()[0]
            if local_ip != peer_ip and not ip_address(peer_ip).is_loopback:
                raise HTTPException(503, "B API 인증에는 HTTPS 또는 동일 서버 내부 연결이 필요합니다.")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        connection.sock.settimeout(GENERATION_TIMEOUT)
        connection.request(
            "POST", path,
            json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers,
        )
        yield connection.getresponse()
    except TimeoutError:
        raise HTTPException(504, "B API 응답 시간이 초과되었습니다. 잠시 뒤 다시 시도해 주세요.") from None
    except (OSError, HTTPClientError):
        raise HTTPException(502, "B API에 연결할 수 없습니다. 서버 상태와 PC 연결을 확인해 주세요.") from None
    finally:
        connection.close()


def post_education(payload: dict) -> dict:
    model = payload["model_result"]
    is_c2 = model["model_version"] == C2_MODEL_VERSION
    started = perf_counter()
    status = None
    try:
        with post_to_b("/patient-education", payload, require_token=is_c2) as upstream:
            status = upstream.status
            if upstream.status == 503:
                raise HTTPException(503, "B API가 생성 중이거나 준비되지 않았습니다. 잠시 뒤 다시 시도해 주세요.")
            if upstream.status == 403:
                raise HTTPException(502, "B API가 이 PC의 접속을 거부했습니다. 접근 허용 상태를 확인해 주세요.")
            if upstream.status == 422:
                raise HTTPException(422, "B API가 가상 환자 요청의 형식을 확인하지 못했습니다.")
            if upstream.status != 200:
                raise HTTPException(502, f"B API가 초안 생성에 실패했습니다. (HTTP {upstream.status})")

            body = json.loads(upstream.read(), parse_constant=reject_invalid_constant)
            if not isinstance(body, dict):
                raise ValueError("Unexpected response type")
            keys = ("subject_id", "hadm_id")
            if any(str(body.get(key)) != str(payload[key]) if is_c2 else body.get(key) != payload[key]
                   for key in keys):
                raise HTTPException(502, "B API가 다른 환자 또는 입원의 초안을 반환했습니다.")
            draft = EducationDraft.model_validate({**body, **{key: str(body[key]) for key in keys}})
            if any(item.get("requires_clinician_review") is not True or item.get("patient_release_enabled") is not False
                   for item in (body, body["composed_guide"])):
                raise ValueError("Unexpected release policy")
            if GROUP_LABELS[draft.risk_policy.assigned_group] != GROUP_LABELS[model["management_group"]]:
                raise HTTPException(502, "B 응답의 관리군이 저장된 예측 결과와 일치하지 않습니다.")
            if not any(block.lines for category in draft.composed_guide.categories for block in category.blocks):
                raise ValueError("Empty guide")
            return body
    except ValueError:
        raise HTTPException(502, "B API의 초안 응답 형식을 확인해 주세요.") from None
    finally:
        if is_c2:
            logger.info("B C2 generation: HTTP %s, %.2fs", status, perf_counter() - started)




GUIDE_PATH = "/{subject_id}/admissions/{hadm_id}/patient-education"


def prepare_generation(connection, subject_id, hadm_id):
    if os.getenv("HEARTLINK_C2_DEMO") == "1":
        if os.getenv("HEARTLINK_C2_EDUCATION") != "1":
            raise HTTPException(403, "격리 시연 환경의 B API 초안 생성 설정을 확인해 주세요.")
        return load_c2_education_payload(connection, subject_id, hadm_id)
    request_file = live_s5_request_file()
    if not request_file:
        raise HTTPException(404, "실제 S5 가상 환자 화면에서 초안을 생성할 수 있습니다.")
    payload = checked_prediction_payload(subject_id, hadm_id, connection)
    return load_education_payload(subject_id, hadm_id, validated_live_s5_request(payload, request_file))


@router.post(GUIDE_PATH)
def generate_patient_education(subject_id: str, hadm_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_connection)() as connection:
        education_payload = prepare_generation(connection, subject_id, hadm_id)
    is_c2 = education_payload["model_result"]["model_version"] == C2_MODEL_VERSION
    if not generation_lock.acquire(blocking=False):
        raise HTTPException(503, "다른 초안을 생성 중입니다. 생성이 끝나면 다시 시도해 주세요.")
    try:
        raw_response = dict(post_education(education_payload))
        revision_state = raw_response.pop("revision_state", None)
        original = {**raw_response, "subject_id": subject_id, "hadm_id": hadm_id} if is_c2 else raw_response
        with contextmanager(get_write_connection)() as connection:
            if is_c2:
                lock_c2_education_basis(connection, subject_id, hadm_id)
            if prepare_generation(connection, subject_id, hadm_id) != education_payload:
                raise HTTPException(409, "생성 중 예측 결과 또는 퇴원 계획이 변경되었습니다. 다시 확인해 주세요.")
            saved = store_generated(
                connection,
                subject_id,
                hadm_id,
                education_payload,
                original,
                revision_state=revision_state,
                raw_response=raw_response if is_c2 else None,
            )
            connection.commit()
        return {**original, "saved": saved}
    finally:
        generation_lock.release()


def saved_guides(subject_id, hadm_id, response, *, history=False):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_connection)() as connection:
        check_admission(connection, subject_id, hadm_id)
        return read_guides(connection, hadm_id, history=history)


@router.get(GUIDE_PATH)
def get_saved_guide(subject_id: str, hadm_id: str, response: Response):
    return saved_guides(subject_id, hadm_id, response)


@router.get(GUIDE_PATH + "/history")
def get_guide_history(subject_id: str, hadm_id: str, response: Response):
    return saved_guides(subject_id, hadm_id, response, history=True)


@router.get(GUIDE_PATH + "/{guide_id}/versions/{version_no}/print-access")
def check_guide_print_access(subject_id: str, hadm_id: str, guide_id: int, version_no: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_connection)() as connection:
        check_admission(connection, subject_id, hadm_id)
        version = read_guide_version(connection, hadm_id, guide_id, version_no)
    if version is None:
        raise HTTPException(404, "선택한 안내문 버전을 찾을 수 없습니다.")
    basis = version["evaluation_basis"]
    if basis is not None and not basis["current"]:
        raise HTTPException(409, STALE_EVALUATION_MESSAGE)
    if (version["review_status"], version["change_type"]) != ("confirmed", "confirmed"):
        raise HTTPException(409, "최종 검토를 마친 시연용 확정본만 인쇄할 수 있습니다.")
    return {"allowed": True}


@router.post(GUIDE_PATH + "/{guide_id}/revisions", status_code=201)
def create_revision_candidate(
    subject_id: str,
    hadm_id: str,
    guide_id: int,
    request: RevisionRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_connection)() as connection:
        base = load_revision_base(
            connection, subject_id, hadm_id, guide_id, request.expected_version_no,
        )
        generation = base["generation_request"]
        if not generation_identity_matches(generation, subject_id, hadm_id):
            raise HTTPException(409, "저장된 생성 요청의 가상 환자 또는 입원 정보가 일치하지 않습니다.")

        pending = connection.execute("""
            SELECT 1
            FROM cdss_demo.discharge_guide_revision_candidates
            WHERE guide_id = %s AND base_c_version_no = %s AND status = 'pending'
        """, (guide_id, base["c_version_no"])).fetchone()
        if pending:
            raise HTTPException(409, "이 버전에 이미 반영 또는 취소를 기다리는 수정 후보가 있습니다.")

    candidate = call_b_revision(guide_id, base, request)

    with contextmanager(get_write_connection)() as connection:
        preview = store_revision_candidate(
            connection, subject_id, hadm_id, guide_id, base,
            request.target, request.edit.model_dump(), candidate,
        )
        connection.commit()
    return preview

@router.get(GUIDE_PATH + "/{guide_id}/revisions/editable-targets")
def get_editable_guide_targets(
    subject_id: str,
    hadm_id: str,
    guide_id: int,
    expected_version_no: int,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"

    with contextmanager(get_connection)() as connection:
        return read_editable_targets(
            connection,
            subject_id,
            hadm_id,
            guide_id,
            expected_version_no,
        )




@router.get(GUIDE_PATH + "/{guide_id}/revisions/pending")
def get_pending_guide_revision(
    subject_id: str,
    hadm_id: str,
    guide_id: int,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_connection)() as connection:
        check_admission(connection, subject_id, hadm_id)
        row = connection.execute("""
            SELECT c.candidate_id, c.guide_id, c.base_c_version_no,
                   c.base_b_version_no, c.b_version_no, c.mode, c.status,
                   c.guide_content, c.target,
                   c.base_c_version_no <> (
                       SELECT max(v.version_no)
                       FROM cdss_demo.discharge_guide_versions AS v
                       WHERE v.guide_id = g.guide_id
                   ) AS stale
            FROM cdss_demo.discharge_guides AS g
            LEFT JOIN LATERAL (
                SELECT candidate_id, guide_id, base_c_version_no,
                       base_b_version_no, b_version_no, mode, status, guide_content, target
                FROM cdss_demo.discharge_guide_revision_candidates
                WHERE guide_id = g.guide_id AND status = 'pending'
                ORDER BY base_c_version_no DESC
                LIMIT 1
            ) AS c ON true
            WHERE g.hadm_id = %s AND g.guide_id = %s
        """, (hadm_id, guide_id)).fetchone()

    if row is None:
        raise HTTPException(404, "선택한 입원의 안내문을 찾을 수 없습니다.")
    return {"candidate": row if row["candidate_id"] is not None else None}




@router.post(GUIDE_PATH + "/{guide_id}/revisions/{candidate_id}/apply")
def apply_guide_revision(
    subject_id: str,
    hadm_id: str,
    guide_id: int,
    candidate_id: UUID,
    request: Review,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_write_connection)() as connection:
        version = apply_revision_candidate(
            connection, subject_id, hadm_id, guide_id, candidate_id, request,
        )
        connection.commit()
    return version


@router.post(GUIDE_PATH + "/{guide_id}/revisions/{candidate_id}/cancel")
def cancel_guide_revision(
    subject_id: str,
    hadm_id: str,
    guide_id: int,
    candidate_id: UUID,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_write_connection)() as connection:
        cancelled = cancel_revision_candidate(
            connection, subject_id, hadm_id, guide_id, candidate_id,
        )
        connection.commit()
    return cancelled




def save_review(subject_id, hadm_id, guide_id, request, response, *, confirm=False):
    response.headers["Cache-Control"] = "no-store"
    with contextmanager(get_write_connection)() as connection:
        result = write_review(connection, subject_id, hadm_id, guide_id, request, confirm=confirm)
        connection.commit()
    return result


@router.patch(GUIDE_PATH + "/{guide_id}")
def edit_guide(subject_id: str, hadm_id: str, guide_id: int, request: Edit, response: Response):
    return save_review(subject_id, hadm_id, guide_id, request, response)


@router.post(GUIDE_PATH + "/{guide_id}/confirm")
def confirm_guide(subject_id: str, hadm_id: str, guide_id: int, request: Confirm, response: Response):
    return save_review(subject_id, hadm_id, guide_id, request, response, confirm=True)
