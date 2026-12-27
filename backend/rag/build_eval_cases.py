
import copy
import json
from pathlib import Path

base_patient = {
    "age": 72,
    "diagnosis": "Heart Failure",
    "labs": {
        "creatinine_first": 1.5,
        "creatinine_last": 1.8,
        "bun_first": 26,
        "bun_last": 32,
        "sodium_last": 138,
        "potassium_last": 4.8,
    },
    "has_ckd_prior": 1,
    "prior_admission_count": 3,
    "prior_admission_count_365d": 2,
    "has_prior_admission": 1,
    "discharge_medications": [
        {"name": "Furosemide", "dose": "40 mg", "frequency": "하루 1회"}
    ],
    "weight_kg": 68.5,
    "symptoms": ["다리 부종"],
    "fluid_limit_ml": None,
    "diet_instructions": None,
    "activity_instructions": "무리하지 않는 범위에서 걷기",
    "follow_up": "퇴원 7일 후 심장내과 외래",
    "lab_follow_up": None,
}

base_prediction = {
    "risk_group": "high",
    "shap_top_features": [
        {"feature": "creatinine_last", "shap_value": 0.25},
        {"feature": "potassium_last", "shap_value": 0.15},
        {"feature": "prior_admission_count_365d", "shap_value": 0.10},
    ],
}

cases = []

def add_case(case_id, description, changes=None, lab_changes=None):
    patient = copy.deepcopy(base_patient)
    prediction = copy.deepcopy(base_prediction)

    patient.update(changes or {})
    patient["labs"].update(lab_changes or {})

    cases.append({
        "case_id": case_id,
        "description": description,
        "patient": patient,
        "prediction": prediction,
    })

add_case("A", "CKD 과거력과 다리 부종이 있는 환자")

add_case(
    "B", "CKD 없이 칼륨 수치가 높은 환자",
    changes={"has_ckd_prior": 0, "symptoms": []},
    lab_changes={"potassium_last": 5.3},
)

add_case(
    "C", "CKD 및 전해질 이상이 없는 환자",
    changes={"has_ckd_prior": 0, "symptoms": []},
    lab_changes={"sodium_last": 139, "potassium_last": 4.1},
)

add_case(
    "D", "퇴원 처방 정보가 없는 환자",
    changes={"discharge_medications": []},
)

add_case(
    "E", "외래 및 검사 일정이 미확인된 환자",
    changes={"follow_up": None, "lab_follow_up": None},
)

output_path = Path("eval_cases.json")
output_path.write_text(
    json.dumps(cases, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"평가용 가상 환자 {len(cases)}명 저장 완료")
print(f"저장 파일: {output_path}")
