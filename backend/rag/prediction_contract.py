"""C2 feature meanings and additive, non-authoritative SHAP context for B.

Definitions follow docs/c2_reference/PREPROCESSING_SPEC.md. Units and extraction
details not supplied there are deliberately unspecified. This module selects no
education, establishes no diagnosis and creates no prescriptions or schedules.
"""

from copy import deepcopy
from math import fsum, isclose, isfinite


C2_MODEL_VERSION = "C2_48H_FP32_V1"
C2_RISK_THRESHOLD = 0.33
# B-side numerical consistency tolerance, in probability units, not a SHAP
# contribution cutoff or a claim about A's undocumented verification tolerance.
SHAP_ADDITIVITY_TOLERANCE = 1e-6


def _feature_definitions():
    definitions = {}

    def add(name, label, data_type, time_scope=None, **extra):
        definitions[name] = dict(label=label, data_type=data_type, time_scope=time_scope,
                                 definition_status="defined_in_c2_contract", **extra)

    add("age", "나이", "number >= 0")
    add("los_days", "입원부터 예측 요청까지 경과 일수", "number",
        formula="(prediction_time - admittime) / 86400 seconds")
    labs = {"creatinine": "크레아티닌", "bun": "혈액요소질소", "sodium": "나트륨",
            "potassium": "칼륨", "hemoglobin": "헤모글로빈", "wbc": "백혈구",
            "bicarbonate": "중탄산염", "glucose": "혈당"}
    scopes = {
        "first": "현재 입원부터 min(입원 후 24시간, 예측 요청 시각)까지의 최초 적격값",
        "last": "max(입원 시각, 예측 요청 48시간 전)부터 요청 시각까지의 최종 적격값",
    }
    for lab, label in labs.items():
        for position, scope in scopes.items():
            add(f"{lab}_{position}", label, "number/null", scope,
                availability="charttime과 storetime이 모두 예측 요청 시각 이하")
    add("gender", "성별", "category", allowed_values=["F", "M"])
    for drug, label in (("loop_diuretic", "루프이뇨제"), ("beta_blocker", "베타차단제"),
                        ("acei", "ACE 억제제"), ("arb", "ARB"), ("mra", "MRA")):
        add(f"rx_{drug}_pre24h_enteral", f"{label} 처방 플래그", "category",
            "현재 입원의 예측 요청 직전 24시간과 겹치는 경구·경장 처방",
            allowed_values=["0", "1", "Unknown"],
            value_meanings={"0": "해당 집계 범위의 처방 플래그 0", "1": "해당 집계 범위의 처방 플래그 1",
                            "Unknown": "미확인 범주"},
            limitation="확정 퇴원 처방 또는 실제 복용 여부가 아님")
    for lab in labs:
        for position in scopes:
            source = f"{lab}_{position}"
            add(f"{source}_missing", f"{source} 결측 지시자", "integer 0/1",
                source_feature=source, formula="요청값이 null이면 1, 아니면 0")
    ecg_scope = "현재 입원부터 예측 요청 시각까지의 최신 적격 ECG 1건"
    for name, label in (("heart_rate", "ECG 심박수"), ("qrs_duration", "ECG QRS 기간"),
                        ("qtc_bazett", "Bazett 보정 QT 간격")):
        add(name, label, "number/null", ecg_scope)
    for name, label in (("ecg_af_status", "ECG 심방세동 판독 상태"),
                        ("ecg_lbbb_status", "ECG 좌각차단 판독 상태"),
                        ("ecg_lvh_status", "ECG 좌심실비대 판독 상태")):
        allowed = ["explicit", "no_ecg", "unmentioned"]
        if name != "ecg_lbbb_status":
            allowed.insert(2, "uncertain")
        add(name, label, "category", ecg_scope, allowed_values=allowed,
            value_meanings={value: meaning for value, meaning in {
                "explicit": "판독상 명시", "uncertain": "불확실 판독",
                "unmentioned": "판독상 언급 없음", "no_ecg": "적격 ECG 없음",
            }.items() if value in allowed}, limitation="확정 진단 또는 명시적 음성 진단으로 해석하지 않음")
    for name, label in (("echo_lvef", "좌심실 박출률"), ("echo_lvedd", "좌심실 이완기말 직경"),
                        ("echo_la_dimen", "좌심방 치수")):
        add(name, label, "number/null", "현재 입원부터 예측 요청 시각까지 항목별 최신 적격 TTE 수치")
    return definitions


C2_FEATURE_DEFINITIONS = _feature_definitions()


def validate_additivity(explanation, features, probability, *, required=False):
    """Validate the unfiltered response, including its residual contribution."""
    fields = ("other_contribution_pp", "reconstructed_probability", "additivity_error")
    if explanation is None:
        return {"status": "not_provided" if features else "not_computed"}
    if not all(field in explanation for field in fields):
        if required:
            raise ValueError("Missing C2 SHAP additivity fields")
        return {"status": "not_provided"}
    values = {field: explanation[field] for field in (*fields, "base_probability")}
    if any(type(value) not in (int, float) or not isfinite(value) for value in values.values()):
        raise ValueError("Invalid SHAP additivity value")
    reconstructed = values["base_probability"] + fsum([
        *(row["shap_value_pp"] for row in features), values["other_contribution_pp"],
    ]) / 100
    error = abs(reconstructed - probability)
    if not isclose(reconstructed, values["reconstructed_probability"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("SHAP reconstruction mismatch")
    if not isclose(error, values["additivity_error"], rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError("SHAP additivity error mismatch")
    if error > SHAP_ADDITIVITY_TOLERANCE:
        raise ValueError("SHAP additivity tolerance exceeded")
    return dict(values, status="verified", calculated_probability=reconstructed,
                calculated_error=error, tolerance=SHAP_ADDITIVITY_TOLERANCE,
                basis="all_unfiltered_factors_plus_other_contribution_pp")


def build_shap_context(features, model_version, additivity, *, source_features):
    """Preserve every factor; apply only the four requested usability exclusions."""
    structured, usable, excluded = [], [], []
    for index, feature in enumerate(features):
        row = deepcopy(feature)
        # S5's legacy top_features alias remains available separately. Structured
        # consumers retain the original time window and first/last feature name.
        row["planner_feature"] = row["feature"]
        row["feature"] = source_features[index]["feature"]
        definition = C2_FEATURE_DEFINITIONS.get(row["feature"]) if model_version == C2_MODEL_VERSION else None
        row["meaning"] = deepcopy(definition) if definition is not None else {
            "definition_status": "not_defined_in_c2_contract", "label": None,
        }
        row["clinical_authority"] = "prediction_context_only_not_confirmed_facts"
        structured.append(row)
        value = row["value"]
        reason = ("missing_indicator" if row["feature"].endswith("_missing") else
                  "null_value" if value is None else
                  "unknown_value" if isinstance(value, str) and value == "Unknown" else
                  "no_ecg" if isinstance(value, str) and value == "no_ecg" else None)
        if reason:
            excluded.append({"feature": row["feature"], "original_feature": row["original_feature"], "reason": reason})
        else:
            usable.append(deepcopy(row))
    return {"schema_version": 1, "features": structured, "education_management_features": usable,
            "excluded_features": excluded, "additivity_validation": deepcopy(additivity),
            "clinical_authority": "prediction_context_only_not_confirmed_facts"}
