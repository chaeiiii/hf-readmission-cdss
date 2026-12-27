"""Convert one C discharge-education payload into the existing B input objects."""

from copy import deepcopy
from datetime import datetime


_HF_TYPES = {label.casefold(): label for label in ("HFrEF", "HFmrEF", "HFpEF", "HFimpEF")}
_LAB_CODES = {"creatinine": "serum_creatinine", "sodium": "serum_sodium", "potassium": "serum_potassium"}
_UNCODED_TEST = "uncoded_confirmed_test"


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {field}")
    return value


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty text for {field}")
    return value.strip()


def _instant(value, field, *, cutoff=None):
    try:
        timestamp = datetime.fromisoformat(_text(value, field))
        if timestamp.utcoffset() is None:
            raise ValueError
    except (ValueError, OverflowError):
        raise ValueError(f"{field} must be a timezone-aware ISO timestamp") from None
    if cutoff is not None and timestamp > cutoff:
        raise ValueError(f"{field} is later than its confirmation cutoff")
    return timestamp


def _copy_fields(row, fields):
    return {key: deepcopy(row[key]) for key in fields if key in row}


def _confirmed_rows(plan, field, confirmations, cutoff, convert):
    value = plan.get(field)
    stamp = confirmations.get(f"{field}_confirmed_at")
    confirmed_at = _instant(stamp, f"{field}_confirmed_at", cutoff=cutoff) if stamp is not None else None
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"Expected a list or null for {field}")
    if confirmed_at is None:
        return None
    result = []
    for row in value:
        row = _object(row, field)
        if row.get("confirmed_at") is None:
            continue
        _instant(row["confirmed_at"], f"{field}.confirmed_at", cutoff=confirmed_at)
        result.append(convert(row))
    return result if result or not value else None


def _confirmed_item(plan, field, cutoff):
    item = plan.get(field)
    if item is None:
        return None
    item = _object(item, field)
    if item.get("confirmed_at") is None:
        return None
    _instant(item["confirmed_at"], f"{field}.confirmed_at", cutoff=cutoff)
    return item


def _medication(row):
    name = _text(row.get("name"), "medications.name")
    result = _copy_fields(row, ("drug_class", "formulation", "dose_value", "dose_unit", "frequency_per_day",
                                "frequency_text", "route", "administration_instructions", "confirmed_at"))
    result["name"] = name
    if row.get("display_name") is not None:
        result["display_name"] = _text(row["display_name"], "medications.display_name")
    return result


def _appointment(row):
    result = _copy_fields(row, ("appointment_time", "department", "facility_name", "confirmed_at"))
    result["date"] = _text(row.get("appointment_date"), "appointments.appointment_date")
    return result


def _followup_test(row):
    result = _copy_fields(row, ("scheduled_date", "confirmed_at", "test_code", "code_system"))
    result["test_name"] = _text(row.get("test_name"), "followup_tests.test_name")
    source_code = row.get("test_code")
    system = row.get("code_system")
    result["code"] = _UNCODED_TEST
    if source_code is not None:
        code = _text(source_code, "followup_tests.test_code").casefold()
        result["code"] = (_LAB_CODES.get(code, code) if system == "HEARTLINK_LAB_ITEMS"
                          else f"unmapped:{code}")
    return result


def adapt_education_input(payload: dict) -> tuple[dict, dict, dict]:
    """Convert a C payload from the confirmed HF cohort without authorizing execution."""
    payload = _object(payload, "payload")
    encounter = {key: _text(payload.get(key), key) for key in ("subject_id", "hadm_id")}
    clinical = _object(payload.get("clinical_context"), "clinical_context")
    prediction = deepcopy(_object(payload.get("model_result"), "model_result"))
    if any(prediction.get(key) != value for key, value in encounter.items()):
        raise ValueError("Patient and model encounter IDs do not match")
    plan = _object(payload.get("discharge_plan"), "discharge_plan")
    cutoff = _instant(plan.get("education_as_of"), "education_as_of")
    confirmations = _object(plan.get("confirmations"), "confirmations")

    meds = _confirmed_rows(plan, "medications", confirmations, cutoff, _medication)
    appointments = _confirmed_rows(plan, "appointments", confirmations, cutoff, _appointment)
    tests = _confirmed_rows(plan, "followup_tests", confirmations, cutoff, _followup_test)
    diet = _confirmed_item(plan, "diet", cutoff)
    fluid = _confirmed_item(plan, "fluid", cutoff)
    activity = _confirmed_item(plan, "activity", cutoff)
    weight = _confirmed_item(plan, "weight", cutoff)
    contact = _confirmed_item(plan, "contact", cutoff)
    hf_type = clinical.get("hf_type")
    ckd = clinical.get("has_ckd_confirmed")
    if ckd is not None and type(ckd) is not bool:
        raise ValueError("has_ckd_confirmed must be true, false or null")
    comorbidities = clinical.get("comorbidities")
    ckd_prior = comorbidities.get("has_ckd_prior") if isinstance(comorbidities, dict) else None
    prior = clinical.get("prior_admissions")
    count = _object(prior, "prior_admissions").get("count") if prior is not None else None
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("prior_admissions.count must be a nonnegative integer or null")

    data = {
        "confirmed_hf_type": _HF_TYPES.get(hf_type.strip().casefold()) if isinstance(hf_type, str) else None,
        "confirmed_discharge_medications": meds,
        "confirmed_followup_appointments": appointments,
        "confirmed_followup_tests": tests,
        "confirmed_diet_instructions": deepcopy(diet.get("instructions")) if diet is not None else None,
        "confirmed_fluid_instructions": _copy_fields(fluid, ("daily_limit_ml", "instructions")) if fluid is not None else None,
        "confirmed_activity_instructions": deepcopy(activity.get("instructions")) if activity is not None else None,
        "confirmed_discharge_reference_weight": deepcopy(weight.get("reference_weight_kg")) if weight is not None else None,
        "confirmed_weight_contact_criteria": deepcopy(weight.get("contact_rule")) if weight is not None else None,
        "confirmed_contact_information": _copy_fields(contact, ("facility_name", "contact_desk", "contact_phone",
                                                                "contact_hours")) if contact is not None else None,
        "confirmed_prior_admission_count": count,
    }
    facts = {
        "confirmed_heart_failure": True,
        "confirmed_ckd": ckd,
        "ckd_history_counseling": ckd is not False and (ckd_prior is True or type(ckd_prior) is int and ckd_prior == 1),
        "confirmed_prior_admission_history": count > 0 if count is not None else None,
        "confirmed_discharge_medications": True if meds is not None else None,
        "confirmed_followup_appointments": True if appointments is not None else None,
        "confirmed_followup_tests": True if tests is not None else None,
    }
    patient = deepcopy(clinical)
    patient.update(encounter, admittime=clinical.get("admitted_at"), dischtime=clinical.get("discharged_at"))
    return patient, prediction, {
        **encounter, "synthetic_test_only": payload.get("is_synthetic") is True, "patient_release_enabled": False,
        "confirmed_facts": facts, "confirmed_data": data,
    }
