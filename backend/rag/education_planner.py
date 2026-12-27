"""Offline HeartLink education selection from clinician-confirmed inputs.

Pass confirmed_facts as v4 condition names mapped to True, False or None.
Pass confirmed_data as confirmed slots only. Supported structured inputs include
confirmed_hf_type (HFrEF/HFmrEF/HFpEF/HFimpEF), confirmed_discharge_medications
(name, optional formulation and drug_class), and confirmed_followup_tests (code).
Drug classes and test codes are normalized by the caller. Unstructured chart
text, inpatient drugs and raw lab values do not establish eligibility.
"""

from copy import deepcopy
import json
from math import isfinite
import os
from pathlib import Path

if __package__:
    from .prediction_contract import C2_MODEL_VERSION, C2_RISK_THRESHOLD
else:
    from prediction_contract import C2_MODEL_VERSION, C2_RISK_THRESHOLD


DEFAULT_MODULES = Path(__file__).resolve().parent / Path(
    os.environ.get("HEARTLINK_EDUCATION_MODULES_PATH") or "data/education_modules_v4.json"
).expanduser()

# Each tuple corresponds to one of the module's Korean confirmation labels.
# A group is satisfied by at least one of its listed confirmed conditions.
MODULE_CONFIRMATIONS = {
    "EDU_01c": (("confirmed_supported_hf_type",),),
    "EDU_02b": (("confirmed_discharge_medications",),),
    "EDU_02c": (("confirmed_discharge_medications",), ("confirmed_prescription_education_context",)),
    "EDU_04b": (("confirmed_worsening_response_plan",),),
    "EDU_04c": (("confirmed_emergency_response_plan",),),
    "EDU_05b": (("confirmed_diet_instructions_and_comorbidities_review",),),
    "EDU_06b": (("clinician_confirmed_fluid_tracking_need",),),
    "EDU_07a": (("confirmed_activity_instructions_and_current_status",),),
    "EDU_07b": (("confirmed_activity_symptom_response_plan",),),
    "EDU_07c": (("confirmed_cardiac_rehabilitation_plan",),),
    "EDU_08c": (("confirmed_explainable_test_plan", "confirmed_performed_test_education_context"),),
    "EDU_09a": (("confirmed_renal_followup_plan",),),
    "EDU_09b": (("confirmed_ckd",),),
    "EDU_10a": (("confirmed_discharge_medications", "clinician_confirmed_electrolyte_management_need"),),
    "EDU_11a": (("confirmed_prior_admission_history",),),
    "EDU_11b": (("confirmed_execution_barrier_or_support_need",),),
    "EDU_SHARED_LAB_01": (("confirmed_renal_followup_plan",),),
}

TEST_CONDITIONS = {
    "serum_creatinine": "confirmed_serum_creatinine_test",
    "bun": "confirmed_bun_test",
    "egfr": "confirmed_egfr_result_or_test_plan",
    "serum_sodium": "confirmed_serum_sodium_test",
    "serum_potassium": "confirmed_serum_potassium_test",
    "serum_albumin": "confirmed_serum_albumin_test",
    "uacr": "confirmed_uacr_test",
}

EXECUTION_BARRIERS = (
    "confirmed_medication_management_barrier", "confirmed_visit_access_barrier",
    "confirmed_weight_recording_barrier", "confirmed_caregiver_support_need",
    "confirmed_education_access_need", "confirmed_food_preparation_barrier",
)

REQUIRED_DATA_SLOTS = {
    "EDU_02b": "confirmed_discharge_medications",
    "EDU_05b": "confirmed_diet_instructions",
    "EDU_07a": "confirmed_activity_instructions",
    "EDU_07c": "confirmed_cardiac_rehabilitation_plan",
}

SHAP_TEST_CODES = {
    "creatinine": "serum_creatinine",
    "bun": "bun",
    "sodium": "serum_sodium",
    "potassium": "serum_potassium",
}
# Map model inputs to existing curriculum only; these never establish facts.
SHAP_EMPHASIS = {
    **dict.fromkeys(SHAP_TEST_CODES, ("EDU_08c",)),
    "albumin": ("EDU_08c",),
    "prior_admission_count": ("EDU_11a",),
    "has_ckd_prior": ("EDU_09a", "EDU_09b", "EDU_SHARED_LAB_01"),
    "has_dm_prior": ("EDU_02c",),
    "echo_lvef": ("EDU_01c",),
    **dict.fromkeys(("rx_acei", "rx_arb", "rx_arni", "rx_beta_blocker", "rx_mra",
                     "rx_sglt2i", "rx_loop_diuretic"), ("EDU_02c",)),
}
FEATURE_KNOWLEDGE = {
    "creatinine": {"KN_059"}, "bun": {"KN_060"}, "sodium": {"KN_062"},
    "potassium": {"KN_063"}, "albumin": {"KN_064"}, "has_dm_prior": {"KN_050"},
    "rx_acei": {"KN_007", "KN_046", "KN_047", "KN_048"},
    "rx_arb": {"KN_007", "KN_047", "KN_048"},
    "rx_arni": {"KN_008", "KN_047", "KN_048"},
    "rx_beta_blocker": {"KN_009", "KN_048", "KN_051"},
    "rx_mra": {"KN_010"}, "rx_sglt2i": {"KN_011", "KN_050", "KN_052", "KN_069", "KN_070"},
    "rx_loop_diuretic": {"KN_012", "KN_014", "KN_049"},
}


def _normalized(value):
    return value.strip().casefold() if isinstance(value, str) else ""


def _shap_concept(feature):
    name = _normalized(feature)
    if name in SHAP_EMPHASIS:
        return name
    if name in {f"prior_admission_count_{days}d" for days in (30, 90, 365)}:
        return "prior_admission_count"
    for suffix in ("_first", "_last", "_pre24h_enteral", "_pre48h_enteral"):
        if name.endswith(suffix) and name[:-len(suffix)] in SHAP_EMPHASIS:
            return name[:-len(suffix)]
    return None


def _clinical_features(patient):
    """Read observed fields without deriving diagnoses, prescriptions or test plans."""
    features = []
    def add(name, value, *, flag=False):
        if type(value) in (int, float) and isfinite(value) and (not flag or value > 0):
            features.append(name)
    for name, value in patient.items():
        if _shap_concept(name):
            add(name, value, flag=name.startswith(("has_", "rx_", "prior_admission_count")))
    for field in ("comorbidities", "echo", "ecg", "cxr"):
        rows = patient.get(field)
        if isinstance(rows, dict):
            for name, value in rows.items():
                add(name, value, flag=field == "comorbidities")
    medications = patient.get("medications")
    if isinstance(medications, dict) and isinstance(medications.get("flags"), dict):
        for name, value in medications["flags"].items():
            add(name, value, flag=True)
    labs = patient.get("labs")
    if isinstance(labs, dict) and isinstance(labs.get("items"), list):
        for row in labs["items"]:
            if isinstance(row, dict) and _normalized(row.get("lab_code")):
                for time in ("first", "last"):
                    add(f"{_normalized(row['lab_code'])}_{time}", row.get(f"{time}_value"))
    prior = patient.get("prior_admissions")
    if isinstance(prior, dict):
        add("prior_admission_count", prior.get("count"), flag=True)
    return list(dict.fromkeys(features))


def _personalization(patient, shap_features, policy, selected, excluded):
    by_id = {row["module_id"]: row for row in selected}
    exclusions = {row["module_id"]: row for row in excluded}
    result = {"clinical_candidates": [], "shap_candidates": [], "withheld": []}
    sources = [("clinical", _clinical_features(patient or {}))]
    # Missing or conflicting risk metadata must not enable SHAP personalization.
    if policy["intensive"]["active"]:
        sources.append(("shap", list(dict.fromkeys(shap_features or ()))))
    for source, features in sources:
        for feature in features:
            concept = _shap_concept(feature)
            modules = SHAP_EMPHASIS.get(concept, ())
            if not modules:
                result["withheld"].append({"source": source, "feature": feature,
                                           "reason": "no_existing_education_mapping"})
            for mid in modules:
                entry = {"source": source, "feature": feature, "module_id": mid}
                if mid not in by_id:
                    missing = exclusions[mid]
                    result["withheld"].append(dict(entry, reason=missing["reason"],
                        unmet_condition_groups=missing["unmet_condition_groups"],
                        missing_confirmations=missing["missing_confirmations"], missing_slots=missing["missing_slots"]))
                    continue
                row = by_id[mid]
                ids = row["direct_candidate_ids"] + row["rag_candidate_ids"]
                if "evidence_objectives" in row:
                    applicable = {link["knowledge_id"] for objective in row["evidence_objectives"]
                                  for link in objective["candidates"] if link["applicable"]
                                  and not link.get("review_hold_reason") and link.get("render_mode") != "withheld"}
                    ids = [kid for kid in ids if kid in applicable]
                ids = [kid for kid in ids if concept not in FEATURE_KNOWLEDGE or kid in FEATURE_KNOWLEDGE[concept]]
                if ids:
                    result[f"{source}_candidates"].append(dict(entry, knowledge_ids=ids))
                else:
                    result["withheld"].append(dict(entry, reason="no_applicable_existing_knowledge"))
    return result


def _available(value):
    if isinstance(value, str):
        return bool(value.strip())
    return value is not None and value is not False and value != {} and value != []


def _records(value, key):
    if isinstance(value, list) and all(isinstance(row, dict) and _normalized(row.get(key)) for row in value):
        return value
    return None


def _available_slots(data, slots):
    present = {slot for slot in slots if _available(data.get(slot))}
    for slot, key in (("confirmed_discharge_medications", "name"), ("confirmed_followup_tests", "code")):
        if _records(data.get(slot), key) is None:
            present.discard(slot)
        else:
            present.add(slot)
    return present


def _conditions(confirmed_facts, data, slots):
    if any(value is not None and type(value) is not bool for value in confirmed_facts.values()):
        raise ValueError("Confirmed facts must be True, False or None")
    facts = dict(confirmed_facts)
    if facts.get("confirmed_ckd") is False and facts.get("ckd_history_counseling") is True:
        facts["ckd_history_counseling"] = False

    def record(name, value=True):
        if facts.get(name) is None:
            facts[name] = value

    medications = _records(data.get("confirmed_discharge_medications"), "name")
    tests = _records(data.get("confirmed_followup_tests"), "code")
    for slot in slots:
        record(slot)

    if medications is not None and facts.get("confirmed_discharge_medications") is True:
        names = {_normalized(row["name"]) for row in medications}
        classes = {_normalized(row.get("drug_class")) for row in medications}
        for group, condition in {
            "acei": "ACEi", "arni": "ARNI", "beta_blocker": "beta_blocker",
            "mra": "MRA", "sglt2i": "SGLT2i", "diuretic": "diuretic",
        }.items():
            if group in classes:
                record(f"confirmed_discharge_medication_matches_{condition}")
        ace_arb = bool(classes & {"acei", "arb"})
        arni_ace_arb = ace_arb or "arni" in classes
        if ace_arb:
            record("confirmed_discharge_medication_matches_ACEi_or_ARB")
        if arni_ace_arb:
            record("confirmed_discharge_medication_matches_ARNI_ACEi_or_ARB")
        if arni_ace_arb or "mra" in classes:
            record("confirmed_discharge_acei_arni_arb_or_mra")
        if arni_ace_arb or "beta_blocker" in classes:
            record("confirmed_discharge_medication_matches_listed_BP_lowering_class")
        for name in ("furosemide", "empagliflozin"):
            if name in names:
                record(f"confirmed_discharge_{name}")
        if "digoxin" in names:
            record("confirmed_discharge_medication_is_digoxin")
        if "digoxin" in names or "beta_blocker" in classes:
            record("confirmed_discharge_medication_matches_beta_blocker_or_digoxin")
        eligible = [row for row in medications if row.get("education_applicability_confirmed") is not False]
        if facts.get("confirmed_prescription_education_context") is not False:
            facts["confirmed_prescription_education_context"] = any(
                _normalized(row.get("drug_class")) in {"acei", "arb", "arni", "beta_blocker", "mra", "sglt2i", "diuretic"}
                or _normalized(row["name"]) in {"digoxin", "furosemide", "empagliflozin"} for row in eligible
            )
    elif facts.get("confirmed_prescription_education_context") is True:
        facts["confirmed_prescription_education_context"] = None
    if tests is not None and facts.get("confirmed_followup_tests") is True:
        codes = {_normalized(row["code"]) for row in tests}
        if codes:
            record("confirmed_explainable_test_plan")
        if codes & {"bun", "egfr", "serum_creatinine", "uacr"}:
            record("confirmed_renal_followup_plan")
        if codes & {"serum_sodium", "serum_potassium", "electrolyte_panel"}:
            record("confirmed_electrolyte_followup_plan")
        for code in codes & TEST_CONDITIONS.keys():
            record(TEST_CONDITIONS[code])
        if "cmp" in codes or (codes & {"bun", "serum_creatinine"} and codes & {"serum_sodium", "serum_potassium"}):
            record("confirmed_relevant_tests_or_cmp")

    hf_type = _normalized(data.get("confirmed_hf_type"))
    if hf_type in {"hfref", "hfmref", "hfpef", "hfimpef"}:
        record("confirmed_supported_hf_type")
        record("confirmed_LVEF_or_clinician_confirmed_HF_type")
        for suffix in ("hfref", "hfmref", "hfpef", "hfimpef"):
            facts[f"confirmed_hf_type_{suffix}"] = hf_type == suffix
    if facts.get("confirmed_ckd") is True or facts.get("clinician_confirmed_renal_diet_need") is True:
        record("confirmed_ckd_or_clinician_confirmed_renal_diet_need")
    if any(facts.get(name) is True for name in EXECUTION_BARRIERS):
        record("confirmed_execution_barrier_or_support_need")
    if type(data.get("confirmed_dialysis_status")) is bool:
        record("confirmed_dialysis_status")
    return facts


def _unmet_groups(facts, groups):
    return [list(group) for group in groups if not any(facts.get(key) is True for key in group)]


def _requirements(applicability):
    for condition in applicability.get("all_of", ()):
        yield (condition,)
    if applicability.get("any_of"):
        yield tuple(applicability["any_of"])



def _medication_condition(key):
    return key.startswith(("confirmed_discharge_medication_matches_", "confirmed_discharge_medication_is_",
                           "confirmed_discharge_acei_", "confirmed_discharge_empagliflozin",
                           "confirmed_discharge_furosemide"))


def _matching_medications(medications, groups, facts, *, required_formulations=None):
    """Match all conditions, including any formulation requirement, on the same prescription."""
    forms = None
    if required_formulations is not None:
        if not isinstance(required_formulations, list) or not required_formulations or not all(
                _normalized(value) for value in required_formulations):
            return []
        forms = {_normalized(value) for value in required_formulations}
    names = {}
    for row in _records(medications, "name") or ():
        if (row.get("education_applicability_confirmed") is False
                or (forms is not None and _normalized(row.get("formulation")) not in forms)):
            continue
        derived = _conditions({}, {"confirmed_discharge_medications": [row]},
                              {"confirmed_discharge_medications"})
        if all(any(facts.get(key) is True and (not _medication_condition(key) or derived.get(key) is True)
                   for key in group) for group in groups):
            names.setdefault(_normalized(row["name"]), row["name"].strip())
    return list(names.values())


def _apply_lifestyle_policy(document):
    """Apply selection policy to the authorized internal catalog without changing its artifact hash."""
    if document.get("internal_synthetic_revision", {}).get("revision") != 4:
        return
    modules = {row["id"]: row for row in document["modules"]}
    knowledge = {row["id"]: row for row in document["knowledge_items"]}

    def link(kid, **conditions):
        return {"knowledge_id": kid, "lookup_mode": knowledge[kid]["intended_use_after_approval"],
                "render_mode": "inline", "additional_applicability": conditions}

    def objective(mid, key, kind, *candidates, first_applicable=False):
        return {"objective_id": f"{mid}.{key}", "kind": kind, "candidates": list(candidates),
                "include_without_goal_focus": kind == "optional", "first_applicable": first_applicable}

    support = modules["EDU_11b"]
    support["specialized_knowledge_confirmation"] = {
        "condition": "confirmed_execution_barrier_or_support_need",
        "general_counseling_knowledge_ids": ["KN_077", "KN_078", "KN_079"],
    }
    support["applicability"]["any_of"] = []
    support["applicability"]["required_confirmations"] = []
    for kid in ("KN_077", "KN_078", "KN_079"):
        knowledge[kid]["applicability"]["all_of"] = ["confirmed_heart_failure"]
    knowledge["KN_079"]["applicability"]["any_of"] = ["confirmed_diet_plan", "confirmed_diet_instructions"]
    knowledge["KN_079"]["conditional_food_preparation"] = True
    reminder = ("복용할 약이 있다면 남은 양을 미리 확인하고, 약이 떨어지기 전에 "
                "재처방이나 조제를 어디에 문의하면 되는지 알아두세요.")
    knowledge["KN_078"]["candidate_patient_education_text"] = reminder
    knowledge["KN_078"]["candidate_knowledge_summary_ko"] = reminder
    support["v4_knowledge_linkage"]["evidence_objectives"] = [
        objective("EDU_11b", kid, kind, link(kid))
        for kind, kids in (("fixed_required", ("KN_032", "KN_033", "KN_034", "KN_054")),
                           ("optional", ("KN_077", "KN_078", "KN_079")))
        for kid in kids
    ]

    diets = modules["EDU_05a"]["v4_knowledge_linkage"]["evidence_objectives"]
    diets.append(objective("EDU_05a", "KN_053", "optional", link("KN_053")))
    knowledge["KN_040"]["limitations"].append(
        "확정 식이 지침에서 허용하는 경우라는 조건을 붙여 조리 또는 외식 예시를 한 가지만 제시한다. "
        "기존 김치·된장 예시와 반복하지 않으며 지침과 상충하거나 안전 여부가 불확실한 식품은 권하지 않는다.")
    knowledge["KN_053"]["limitations"].append(
        "확인된 개별 식이 지침과 양립하는 김치 또는 된장 조리 예시를 한 가지만 제시한다.")
    knowledge["KN_079"]["limitations"].append(
        "조리가 어렵다고 단정하지 말고 조건부로 안내한다. 새 식재료나 섭취량을 제시하지 않는다.")
    for kid in ("KN_043", "KN_080"):
        knowledge[kid]["limitations"].append(
            "이미 의료진이 허용한 활동에 한해 실천 방법을 한 가지만 안내한다. "
            "활동량·강도·시간을 새로 정하지 않는다.")
    modules["EDU_07a"]["v4_knowledge_linkage"]["evidence_objectives"] = [
        objective("EDU_07a", "KN_028", "fixed_required", link("KN_028")),
        objective("EDU_07a", "activity_detail", "optional", link("KN_080"), link("KN_043"),
                  first_applicable=True),
    ]
    modules["EDU_01c"]["v4_knowledge_linkage"]["evidence_objectives"] = [
        objective("EDU_01c", kid, "fixed_required", link(kid))
        for kid in ("KN_055", "KN_056", "KN_057", "KN_058")
    ] + [
        objective("EDU_01c", "KN_038", "optional", link("KN_038", all_of=["confirmed_hf_type_hfref"]))
    ]


def _module_confirmation_groups(module):
    if module["id"] == "EDU_09b" and _allows_ckd_history(module["applicability"]):
        return (("confirmed_ckd", "ckd_history_counseling"),)
    specialized = module.get("specialized_knowledge_confirmation", {})
    return tuple(group for group in MODULE_CONFIRMATIONS.get(module["id"], ())
                 if group != (specialized.get("condition"),))


def _allows_ckd_history(applicability):
    return any("ckd_history_counseling" in group for group in _requirements(applicability))


def _module_knowledge_requirements(module, kid, item):
    requirements = []
    if module["id"] == "EDU_09b" and not _allows_ckd_history(item["applicability"]):
        requirements.append(("confirmed_ckd",))
    scope = module.get("specialized_knowledge_confirmation", {})
    if scope and kid not in scope["general_counseling_knowledge_ids"]:
        requirements.append((scope["condition"],))
    return requirements


def _education_module_allowed(module_id):
    """Exclude individual medication education from the current service."""
    return module_id != "EDU_02c"


def _education_knowledge_allowed(item):
    """Keep general medication counseling, not drug-specific education."""
    if item["id"] in {"KN_067", "KN_068"}:
        return False

    topic = item.get("medication_education_topic")
    return not topic or topic == "general_side_effect_counseling"


def _objective_plan(module, knowledge, facts, data):
    definitions = module["v4_knowledge_linkage"]["evidence_objectives"]
    raw_tests = _records(data.get("confirmed_followup_tests"), "code") or ()
    tests = ({_normalized(row["code"]) for row in raw_tests}
             if facts.get("confirmed_followup_tests") is True else set())
    raw_medications = _records(data.get("confirmed_discharge_medications"), "name") or ()
    medications = ([row for row in raw_medications if row.get("education_applicability_confirmed") is not False]
                   if facts.get("confirmed_discharge_medications") is True else [])
    prescription_facts = _conditions({}, {"confirmed_discharge_medications": medications},
                                     {"confirmed_discharge_medications"})
    # Affirmative flags cannot substitute for the actual medication on an objective path.
    confirmed = dict(facts)
    applicable = module["applicability"]
    module_applies = not _unmet_groups(facts, (*_requirements(applicable),
                                               *_module_confirmation_groups(module)))
    objectives = []
    for definition in definitions:
        candidates = []
        for link in definition["candidates"]:
            kid = link["knowledge_id"]
            item = knowledge[kid]
            if not _education_knowledge_allowed(item):
                continue
            groups = [*_requirements(item["applicability"]),
                      *_requirements(link.get("additional_applicability", {})),
                      *_module_knowledge_requirements(module, kid, item)]
            for group in groups:
                for key in group:
                    if _medication_condition(key):
                        confirmed[key] = facts.get(key) is True and prescription_facts.get(key) is True
            codes = link.get("confirmed_test_codes_any_of", [])
            if kid == "KN_013":
                codes = ["digoxin_level"]
            matching_codes = [code for code in codes if code in tests]
            performed = item.get("performed_test_education", {})
            observed_purpose = facts.get(performed.get("condition")) is True
            if kid == "KN_065":
                has_combination = bool(tests & {"bun", "serum_creatinine"}
                                       and tests & {"serum_sodium", "serum_potassium"})
                confirmed["confirmed_relevant_tests_or_cmp"] = (
                    facts.get("confirmed_relevant_tests_or_cmp") is True
                    and ("cmp" in tests or has_combination)
                )
            medication_matches = module["id"] != "EDU_02c" or bool(_matching_medications(
                medications, groups, confirmed, required_formulations=link.get("required_formulations")))
            applies = (module_applies and medication_matches
                       and not _unmet_groups(confirmed, groups) and (not codes or bool(matching_codes) or observed_purpose))
            candidates.append(dict(link, lookup_mode=link.get("lookup_mode", item["intended_use_after_approval"]),
                                   applicable=applies, confirmed_test_codes=matching_codes))
            if applies and definition.get("first_applicable"):
                break
        if candidates:
            objectives.append(dict(definition, candidates=candidates))
    return objectives

def _performed_test_facts(inputs, knowledge):
    """Derive education scope, never a prescription, diagnosis or future test plan."""
    patient, prediction = inputs.get("patient", {}), inputs.get("prediction", {})
    if not _risk_policy(prediction)["intensive"]["active"] or prediction.get("shap_status") != "computed":
        return {}
    lab_data = patient.get("labs", {})
    labs = lab_data.get("items", []) if isinstance(lab_data, dict) else []
    features = prediction.get("top_features", [])
    if not isinstance(labs, list) or not isinstance(features, list):
        return {}
    result = {}
    for item in knowledge.values():
        rule = item.get("performed_test_education")
        if not rule:
            continue
        for row in features:
            if not isinstance(row, dict):
                continue
            feature, contribution = _normalized(row.get("feature")), row.get("shap_value_pp")
            if (feature not in rule["model_features"] or row.get("direction") != "increase"
                    or type(contribution) not in (int, float) or not isfinite(contribution) or contribution <= 0):
                continue
            if "feature_value" in row and _normalized(str(row["feature_value"])) in {"none", "nan", "null", "", "missing", "inf", "-inf", "infinity", "-infinity", "true", "false"}:
                continue
            time = feature.rsplit("_", 1)[-1]
            if any(isinstance(lab, dict) and _normalized(lab.get("lab_code")) in rule["lab_codes"]
                   and type(lab.get(f"{time}_value")) in (int, float)
                   and isfinite(lab[f"{time}_value"]) for lab in labs):
                result[rule["condition"]] = True
    if result:
        result["confirmed_performed_test_education_context"] = True
    return result


def _goal_objectives(objectives, focus):
    """Select optional education from existing goals; retain every required objective."""
    if not focus:
        return objectives
    rank = {kid: index for index, kid in enumerate(focus)}
    result = []
    for objective in objectives:
        candidates = objective["candidates"]
        if objective["kind"] == "optional" and not objective.get("include_without_goal_focus"):
            candidates = [link for link in candidates if link["knowledge_id"] in rank]
            if not candidates:
                continue
        result.append(dict(objective, candidates=sorted(candidates,
            key=lambda link: rank.get(link["knowledge_id"], len(rank)))))
    return result

S5_RISK_THRESHOLD = 0.3294966258804802
_STANDARD_GROUP = "\ud45c\uc900\uad00\ub9ac\uad70"
_INTENSIVE_GROUP = "\uc9d1\uc911\uad00\ub9ac\uad70"


def _risk_policy(prediction=None):
    """Resolve a group from the internal probability and check supplied metadata."""
    threshold = (C2_RISK_THRESHOLD if isinstance(prediction, dict)
                 and prediction.get("model_version") == C2_MODEL_VERSION else S5_RISK_THRESHOLD)
    policy = {"status": "pending_confirmation", "threshold": threshold,
              "general": {"active": False}, "intensive": {"active": False},
              "assigned_group": None, "additional_followup_required": None}
    if prediction is None:
        return dict(policy, reason="missing_prediction")
    if not isinstance(prediction, dict):
        return dict(policy, reason="invalid_prediction")
    if prediction.get("readmission_probability") is None:
        return dict(policy, reason="missing_probability")
    probability = prediction["readmission_probability"]
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        return dict(policy, reason="invalid_probability")
    if "threshold" in prediction and prediction["threshold"] != threshold:
        return dict(policy, reason="threshold_mismatch")
    intensive = probability >= threshold
    group = _INTENSIVE_GROUP if intensive else _STANDARD_GROUP
    if "management_group" in prediction and prediction["management_group"] != group:
        return dict(policy, reason="management_group_mismatch")
    return dict(policy, status="assigned", assigned_group=group, additional_followup_required=intensive,
                general={"active": not intensive}, intensive={"active": intensive})


class EducationPlanner:
    """Select module and candidate IDs; this planner has no delivery or search path."""

    def __init__(self, modules_path=DEFAULT_MODULES):
        document = json.loads(Path(modules_path).read_text(encoding="utf-8-sig"))
        if document.get("version") != "v4":
            raise ValueError("Expected education modules v4")
        _apply_lifestyle_policy(document)
        self.modules = document["modules"]
        self.knowledge = {item["id"]: item for item in document["knowledge_items"]}
        self.slots = {slot for module in self.modules for slot in module["confirmed_data_slots"]}
        # Import after this module is initialized; the goal planner reuses its safety helpers.
        if __package__:
            from .education_goal_planner import EducationGoalPlanner
        else:
            from education_goal_planner import EducationGoalPlanner
        self.goal_planner = EducationGoalPlanner(modules=self.modules, knowledge=self.knowledge)

    def plan(self, confirmed_facts=None, confirmed_data=None, *, shap_top_features=(), prediction=None, patient=None):
        if patient is not None and not isinstance(patient, dict):
            raise ValueError("Expected a patient object")
        data = confirmed_data if confirmed_data is not None else {}
        present = _available_slots(data, self.slots)
        facts = _conditions(confirmed_facts if confirmed_facts is not None else {}, data, present)
        policy = _risk_policy(prediction)
        # Keep only lab/SHAP inputs needed to recheck the educational scope downstream.
        performed_inputs = deepcopy({"patient": {"labs": (patient or {}).get("labs", {})},
            "prediction": {key: prediction[key] for key in (
                "model_version", "readmission_probability", "threshold", "management_group",
                "shap_status", "top_features") if key in prediction} if isinstance(prediction, dict) else {}})
        performed_facts = _performed_test_facts(performed_inputs, self.knowledge)
        facts.update({key: value for key, value in performed_facts.items() if facts.get(key) is not False})
        goal_plan = self.goal_planner.plan(facts, data, patient=patient,
                                          shap_top_features=shap_top_features, risk_policy=policy)
        goal_modules = {goal["module_id"] for goal in goal_plan["goals"]
                        if goal["path"] == "confirmed_context" or (
                            goal["path"] == "performed_test_explanation" and performed_facts)}
        selected, excluded, shared = [], [], set()
        by_id, matches = {}, {}
        for module in self.modules:
            mid = module["id"]
            applicability = module["applicability"]
            labels = applicability["required_confirmations"]
            gates = _module_confirmation_groups(module)
            if len(labels) != len(gates):
                raise ValueError(f"Unmapped required confirmation: {mid}")
            missing_conditions = _unmet_groups(facts, _requirements(applicability))
            missing_confirmations = [
                label for label, group in zip(labels, gates) if _unmet_groups(facts, [group])
            ]
            slots = module["confirmed_data_slots"]
            available_slots = [slot for slot in slots if slot in present and facts.get(slot) is True]
            entry = {"module_id": mid, "baseline": module["required_in_baseline_plan"],
                     "available_slots": available_slots,
                     "missing_slots": [slot for slot in slots if slot not in available_slots]}
            if not _education_module_allowed(mid):
                excluded.append(dict(entry, reason="service_scope_excluded",
                                     unmet_condition_groups=[], missing_confirmations=[]))
                continue

            required_slot = REQUIRED_DATA_SLOTS.get(mid)
            if missing_conditions or missing_confirmations or required_slot in entry["missing_slots"]:
                excluded.append(dict(entry, reason="applicability_not_met" if any(
                    all(facts.get(key) is False for key in group) for group in missing_conditions
                ) else "confirmation_required", unmet_condition_groups=missing_conditions,
                    missing_confirmations=missing_confirmations))
                continue

            if mid not in goal_modules:
                excluded.append(dict(entry, reason="no_selected_education_goal",
                                     unmet_condition_groups=[], missing_confirmations=[]))
                continue

            retrieval = module["retrieval"]
            entry.update(reason="baseline_applicable" if entry["baseline"] else "confirmed_context_matches",
                         planned_retrieval_mode=retrieval["planned_mode"],
                         rag_allowed_by_module_policy=retrieval["rag_allowed_after_approval"],
                         direct_candidate_ids=[], rag_candidate_ids=[], excluded_candidates=[])
            selected.append(entry)
            by_id[mid] = entry
            shared.update(module["shared_module_ids"])
            linkage = module["v4_knowledge_linkage"]
            entry["goal_evidence_ids"] = [kid for kid in linkage.get("goal_candidate_knowledge_ids", [])
                if _education_knowledge_allowed(self.knowledge[kid])
                and not _unmet_groups(facts, (*_requirements(self.knowledge[kid]["applicability"]),
                                             *_module_knowledge_requirements(module, kid, self.knowledge[kid])))]
            if "evidence_objectives" in linkage:
                entry["evidence_objectives"] = _objective_plan(module, self.knowledge, facts, data)
            for kind, field in (("direct", "direct_lookup_candidate_knowledge_ids"),
                                ("rag", "rag_detail_candidate_knowledge_ids")):
                for kid in dict.fromkeys(linkage[field]):
                    item = self.knowledge[kid]
                    if not _education_knowledge_allowed(item):
                        entry["excluded_candidates"].append(
                            {"id": kid, "reason": "service_scope_excluded"})
                        continue
                    if (kid == "KN_042" or item.get("review_only_conflict_record") is True
                            or item.get("patient_generation_allowed_after_review") is False
                            or item.get("intended_retrieval_audience") == "clinician_review_only"):
                        entry["excluded_candidates"].append({"id": kid, "reason": "review_only"})
                        continue
                    missing = _unmet_groups(facts, (*_requirements(item["applicability"]),
                        *_module_knowledge_requirements(module, kid, item)))
                    if missing:
                        entry["excluded_candidates"].append(
                            {"id": kid, "reason": "conditions_unmet", "condition_groups": missing})
                        continue
                    key = item["deduplication"]["canonical_render_key"]
                    matches.setdefault(key, []).append((mid, kid, kind, item["canonical_owner_module_id"]))

        for alternatives in matches.values():
            # Assign a shared item once, independent of its later emphasis rank.
            def ownership(match):
                mid, _, kind, owner = match
                return (kind == "rag" and not by_id[mid]["rag_allowed_by_module_policy"],
                        mid not in shared, mid != owner)

            best = min(alternatives, key=ownership)
            mid, kid, kind, _ = best
            by_id[mid][f"{kind}_candidate_ids"].append(kid)
            for alternate in alternatives:
                if alternate != best:
                    by_id[alternate[0]]["excluded_candidates"].append(
                        {"id": alternate[1], "reason": "shared_candidate", "assigned_module_id": mid})

        self.goal_planner.resolve(goal_plan, facts, selected, excluded)
        personalization = _personalization(patient, shap_top_features, policy, selected, excluded)
        # Reuse gated personalization; raw observations and SHAP cannot grant eligibility.
        focus = {}
        for row in personalization["shap_candidates"] + personalization["clinical_candidates"]:
            ids = focus.setdefault(row["module_id"], [])
            ids.extend(kid for kid in row["knowledge_ids"] if kid not in ids)
        for row in selected:
            ids = focus.setdefault(row["module_id"], [])
            eligible = row["direct_candidate_ids"] + row["rag_candidate_ids"]
            ids.extend(kid for kid in row.get("goal_evidence_ids", []) if kid in eligible and kid not in ids)
        for goal in goal_plan["goals"]:
            if goal["path"] == "performed_test_explanation" and goal["status"] == "candidate":
                ids = focus.setdefault(goal["module_id"], [])
                ids.extend(kid for kid in goal["knowledge_ids"] if kid not in ids)
        goal_plan["focus_knowledge_ids"] = focus
        emphasis = {}
        for row in personalization["shap_candidates"] + personalization["clinical_candidates"]:
            emphasis.setdefault(row["module_id"], len(emphasis))
        order = sorted(by_id, key=lambda mid: emphasis.get(mid, len(emphasis)))
        return {
            "selected": selected, "excluded": excluded, "emphasis_order": order,
            "shared_module_ids": [mid for mid in by_id if mid in shared],
            "risk_policy": policy, "personalization": personalization, "goal_plan": goal_plan,
            "performed_test_inputs": performed_inputs if performed_facts else {},
            "status": "offline_candidates_only",
            "direct_lookup_enabled": False, "rag_search_enabled": False,
            "runtime_use_enabled": False, "patient_release_enabled": False,
        }
