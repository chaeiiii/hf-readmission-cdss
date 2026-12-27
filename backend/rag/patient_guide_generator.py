"""HeartLink: 환자별 퇴원 안내문 전체 문장 생성(V2, 의료진 승인 전용)."""

import json

from pathlib import Path

from retriever import GuidelineRetriever

from llm_client import OllamaClient

from patient_guide_validator import validate_patient_guide

BASE = Path(__file__).resolve().parent

EDUCATION_INPUT_FIELDS = {

    "EDU_01": ["diagnosis"],

    "EDU_02": ["discharge_medications"],

    "EDU_03": ["weight_kg", "symptoms"],

    "EDU_04": ["symptoms", "prior_admission_count", "prior_admission_count_365d", "has_prior_admission"],

    "EDU_05": ["has_dm_prior", "has_ckd_prior", "has_htn_prior", "diet_instructions"],

    "EDU_06": ["fluid_limit_ml"],

    "EDU_07": ["activity_instructions"],

    "EDU_08": ["follow_up", "lab_follow_up", "prior_admission_count", "prior_admission_count_365d", "has_prior_admission"],

    "EDU_09": ["creatinine_first", "creatinine_last", "bun_first", "bun_last", "has_ckd_prior", "lab_follow_up", "renal_follow_up"],

    "EDU_10": ["sodium_first", "sodium_last", "potassium_first", "potassium_last", "creatinine_last", "discharge_medications", "lab_follow_up", "electrolyte_follow_up"],

    "EDU_11": ["prior_admission_count", "prior_admission_count_365d", "has_prior_admission"],

}

def select_education_inputs(patient, education_id):

    """교육 영역에 관련된 관측 환자정보만 추출한다. 결측 대체값은 넣지 않는다."""

    fields = EDUCATION_INPUT_FIELDS.get(education_id, [])

    labs = patient.get("labs") or {}

    aliases = {"weight_kg": ["weight_kg", "discharge_weight"]}

    selected = {}

    for field in fields:

        for name in aliases.get(field, [field]):

            if name in patient and patient[name] is not None:

                selected[field] = patient[name]

                break

        if field not in selected and field in labs and labs[field] is not None:

            selected[field] = labs[field]

    return selected

def needs_electrolyte_education(patient):
    """개발용 임시 참고범위를 이용해 전해질 추가 교육 후보를 고른다."""
    labs = patient.get("labs") or {}

    for field, low, high in [
        ("sodium_last", 135, 145),
        ("potassium_last", 3.5, 5.0),
    ]:
        value = patient.get(field)
        if value is None or value == "":
            value = labs.get(field)
        if value is None or value == "":
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number != number:  # NaN은 측정값으로 취급하지 않는다.
            continue
        if not low <= number <= high:
            return True

    return patient.get("electrolyte_follow_up") is True

def select_education_topics(patient, prediction=None):
    """기본 8개 + 임상정보 기반 EDU_09/10. 입원 이력은 EDU_04/08에 반영."""
    selected = [f"EDU_{i:02d}" for i in range(1, 9)]

    # EDU_09: 확인된 CKD 과거력 또는 신장기능 추적 계획
    renal_data = select_education_inputs(patient, "EDU_09")
    ckd = renal_data.get("has_ckd_prior")
    if ckd in (1, 1.0, True, "1", "1.0") or patient.get("renal_follow_up") is True:
        selected.append("EDU_09")

    # EDU_10: 개발용 임시 전해질 참고범위 또는 확인된 추적 계획
    if needs_electrolyte_education(patient):
        selected.append("EDU_10")

    # EDU_11은 별도 출력하지 않음. EDU_04/08의 입력값으로 입원 이력 활용.
    return selected


class PatientGuideGenerator:

    def __init__(self):

        self.retriever = GuidelineRetriever()

        self.llm = OllamaClient()

        path = BASE / "data" / "heartlink_patient_education_evidence.json"

        data = json.loads(path.read_text(encoding="utf-8"))

        self.education = data["education"]

        ids = [item["id"] for item in self.education]

        if len(ids) != len(set(ids)):

            raise ValueError("환자교육 JSON에 중복 ID가 있습니다.")

        if not set(EDUCATION_INPUT_FIELDS).issubset(set(ids)):

            raise ValueError("환자교육 JSON에 EDU_01~11 중 누락된 항목이 있습니다.")

    def generate(self, patient, prediction=None):

        prediction = prediction or {}

        selected_ids = select_education_topics(patient, prediction)

        selected_education = [item for item in self.education if item["id"] in selected_ids]

        if [item["id"] for item in selected_education] != selected_ids:

            raise ValueError("교육 자료의 ID 순서가 EDU_01~11과 다릅니다.")

        queries = [

            "심부전 환자 퇴원교육 약물 체중 증상 식이 운동",

            "심부전 환자 퇴원 후 추적 진료 신기능 전해질 검사",

        ]

        additional_queries = {

            "EDU_09": "심부전 환자 퇴원 후 신장기능 크레아티닌 BUN 추적 검사",

            "EDU_10": "심부전 환자 전해질 나트륨 칼륨 약물 추적 관리",


        }

        queries.extend(additional_queries[edu_id] for edu_id in selected_ids if edu_id in additional_queries)

        evidence = []

        seen = set()

        for query in queries:

            for doc in self.retriever.search(query, top_k=3):

                if doc["id"] not in seen:

                    evidence.append(doc)

                    seen.add(doc["id"])

        if not evidence:

            return {"status": "no_evidence", "sections": []}

        # 기존 PDF에서 검토한 원문은 '복사할 문장'이 아니라 핵심 원칙을
        # 보존하기 위한 참고 자료로 전달한다. PDF 원문 재검증은 별도 필요.
        education_context = []

        for item in selected_education:
            edu_id = item["id"]

            patient_data = select_education_inputs(patient, edu_id)

            information_status = {
                "discharge_medications": (
                    "provided"
                    if patient.get("discharge_medications")
                    else "not_confirmed"
                ),
                "follow_up": (
                    "provided"
                    if patient.get("follow_up")
                    else "not_confirmed"
                ),
                "lab_follow_up": (
                    "provided"
                    if patient.get("lab_follow_up")
                    else "not_confirmed"
                ),
                "fluid_limit_ml": (
                    "provided"
                    if patient.get("fluid_limit_ml") is not None
                    else "not_confirmed"
                ),
                "diet_instructions": (
                    "provided"
                    if patient.get("diet_instructions")
                    else "not_confirmed"
                ),
            }

            education_context.append({
                "id": edu_id,
                "topic": item["topic"],
                "core_message_reference": item["draft_education_text"],
                "patient_data": patient_data,
                "information_status": information_status,
                "confirmation_required": item.get(
                    "patient_specific_confirmation_required", []
                ),
            })

        guideline_context = [
            {"id": doc["id"], "source": doc["source"], "text": doc["text"]}
            for doc in evidence
        ]
        education_ids = [item["id"] for item in selected_education]

        prompt = f"""
당신은 심부전 환자 퇴원 안내문 **초안**을 작성하는 보조 시스템입니다.
환자에게 전달될 각 영역의 **최종 문장 전체**를 작성하세요.

[근거 및 작성 원칙]
1. core_message_reference는 검토된 핵심 교육 원칙입니다. 핵심 내용을 누락하지 말고,
   그대로 복사하여 뒤에 덧붙이는 방식이 아니라 자연스러운 완성 문장으로 재구성하세요.
   환자정보가 없어도 기본적인 심부전 관리 원칙을 알기 쉽게 설명하세요.
2. patient_data의 사실 및 확인된 퇴원 지침만 개인 상황으로 언급하세요.
   null/빈 값은 '없음' 또는 '안내받음'으로 단정할 수 없습니다.
3. discharge_medications는 확정된 퇴원 처방인 경우에만 활용하세요.
   입원 중 투약 내역을 퇴원 처방으로 바꾸지 마세요.
4. 확인되지 않은 식이·수분 제한량, 검사 일정, 외래 날짜, 약물·용량·복용법,
   새로운 진단, 약물 변경·조절 권고를 만들어내지 마세요.
5. 신장기능·전해질 수치나 SHAP을 질병 원인, 치료 필요성, 임상 진단으로 단정하지 마세요.
   검사 결과의 임상적 의미가 불확실하면 의료진 확인이 필요하다는 취지만 설명하세요.
6. 외래 예약, 검사 일정, 개별 식이·활동 지침이 실제 입력에 없으면
   예약·지침이 이미 확정된 것처럼 표현하지 마세요.
7. EDU_04는 현재 확인된 증상과 증상 변화·응급 대응에 집중하세요.
   EDU_08은 확정된 외래 일정 또는 추적 관리 확인에 집중하세요.
   과거 입원 횟수가 있어도 두 영역에서 같은 문장을 반복하지 마세요.
8. EDU_09와 EDU_10이 함께 선정되면 신장기능과 전해질의 관리 요점을 나눠
   중복하지 말고, 임의로 약물 변경이나 검사 일정을 지시하지 마세요.
9. 환자가 이해하기 쉬운 한국어로 영역별 2~4문장 이내로 작성하세요.
   위험점수, SHAP, 내부 근거 ID, 예측모델명은 환자용 문장에 넣지 마세요.
10. RAG 근거 ID는 제공된 검색 결과에 있는 ID만 인용하세요.
   근거가 충분하지 않은 구체적 임상 지시는 생성하지 마세요.
11. 모든 출력은 **의료진 검토·수정·승인이 필요한 초안**입니다.
information_status가 "not_confirmed"인 항목은
실제로 처방·예약·지침이 확정된 것처럼 작성하지 마세요.
특히 lab_follow_up이 "not_confirmed"이면
검사가 예정되어 있다거나 검사 일정을 준수하라는
표현을 사용하지 마세요.

"not_confirmed"는 해당 계획이 없다는 뜻이 아니라
입력된 정보만으로 확인할 수 없다는 뜻입니다.
[환자별 정보 반영 규칙]

1. patient_data에 포함된 정보를 모두 나열할 필요는 없지만,
   실제 교육과 직접 관련된 확인된 정보는 우선 반영하세요.
   단순히 core_message_reference를 바꿔 쓰는 데 그치지 마세요.

2. EDU_02 약물 복용
   - discharge_medications에 확정된 퇴원 처방이 있다면
     약물명, 용량, 복용 횟수를 정확히 반영하세요.
   - 처방에 없는 약물이나 복용법을 추가하지 마세요.


3. EDU_04 증상 관찰
   - symptoms에 실제 증상이 있다면 해당 증상을 구체적으로 명시하세요.
     예를 들어 '다리 부종'이 입력되었다면 단순히 '부종'으로
     일반화하지 말고, 환자에게 확인된 증상임을 구분하여 작성하세요.
   - 입력되지 않은 증상을 환자에게 실제로 발생한 증상처럼
     표현하지 마세요. 다만 일반적인 경고 증상으로 안내할 수 있습니다.
   - 과거 입원 이력은 필요한 경우 증상 관찰의 중요성을
     설명하는 데 활용하되, 입원 횟수를 반드시 나열하지는 마세요.

4. EDU_08 외래 진료
   - follow_up에 확정된 외래 일정이 있으면 정확히 반영하세요.
   - lab_follow_up이 없거나 null이면 검사 일정이
     예약되었거나 확정되었다고 작성하지 마세요.
   - 과거 입원 이력 관련 설명이 EDU_04에 있다면 반복하지 마세요.

5. EDU_09 신장기능
   - has_ckd_prior가 1이면 과거 기록에서 CKD가 확인된
     사실을 필요한 범위에서 반영하세요.
   - Creatinine, BUN 수치만으로 신장기능 악화,
     약물 조절 필요성, 검사 일정을 단정하지 마세요.
   - 추적 검사 계획이 확인되지 않았다면
     의료진에게 계획을 확인하도록 안내하세요.

6. EDU_05 식사 및 EDU_06 수분 관리
   - 확인된 개별 제한 지침이 없으면 일반적인 교육만 제공하세요.
   - 개별 식이·수분 제한이 이미 정해진 것처럼 표현하지 마세요.

7. 중요한 환자정보가 누락되었다는 이유만으로
   새로운 진단, 치료, 검사, 제한량을 만들어 넣지 마세요.
   환자에게 불필요한 검사 수치와 입원 횟수도 나열하지 마세요.


[교육 항목과 환자정보]
{json.dumps(education_context, ensure_ascii=False)}

[검색된 진료지침 근거]
{json.dumps(guideline_context, ensure_ascii=False)}

[출력 규칙]
다음 교육 ID를 순서와 관계없이 각각 정확히 한 번 포함하세요.
{json.dumps(education_ids, ensure_ascii=False)}
JSON 객체 하나만 출력하고, 마크다운이나 설명을 추가하지 마세요.
각 섹션은 반드시 id, final_draft_text(비어 있지 않은 한국어 문장),
guideline_evidence_ids(문자열 배열)를 포함해야 합니다.
예시 구조 (실제로는 모든 ID 출력):
{{"sections":[{{"id":"EDU_01","final_draft_text":"심부전은 ...","guideline_evidence_ids":[]}}]}}
"""
        response = self.llm.generate(prompt)

        try:
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            result = json.loads(cleaned)
            generated = result["sections"]
            if not isinstance(generated, list) or any(not isinstance(x, dict) for x in generated):
                raise ValueError("sections 형식 오류")
            actual_ids = [item["id"] for item in generated]
            if (len(actual_ids) != len(education_ids)
                    or set(actual_ids) != set(education_ids)
                    or len(set(actual_ids)) != len(actual_ids)):
                raise ValueError("교육 ID 불일치 또는 중복")
        except (ValueError, KeyError, TypeError, IndexError):
            return {"status": "invalid_llm_response", "raw_response": response, "sections": []}

        valid_evidence_ids = {doc["id"] for doc in evidence}
        generated_by_id = {item["id"]: item for item in generated}
        sections = []
        for item in selected_education:
            edu_id = item["id"]
            extra = generated_by_id[edu_id]
            final_text = extra.get("final_draft_text")
            if not isinstance(final_text, str) or not final_text.strip():
                return {"status": "invalid_llm_response", "reason": f"{edu_id} 안내문 누락", "sections": []}
            cited_ids = extra.get("guideline_evidence_ids", [])
            if not isinstance(cited_ids, list):
                return {"status": "invalid_llm_response", "reason": f"{edu_id} 근거 ID 형식 오류", "sections": []}
            cited_ids = list(dict.fromkeys(
                eid for eid in cited_ids if isinstance(eid, str) and eid in valid_evidence_ids
            ))
            sections.append({
                "id": edu_id,
                "category": item["topic"],
                "final_draft_text": final_text.strip(),
                "patient_data": select_education_inputs(patient, edu_id),
                "source_pages": item.get("source_pages", []),
                "guideline_evidence_ids": cited_ids,
                "confirmation_required": item.get("patient_specific_confirmation_required", []),
                "review_required": True,
            })

        draft = {
            "status": "draft_review_required",
            "title": "심부전 퇴원 안내문",
            "selected_education_ids": education_ids,
            "total_sections": len(sections),
            "sections": sections,
            "retrieved_evidence": [
                {"id": doc["id"], "source": doc["source"]} for doc in evidence
            ],
        }

        # V2 final_draft_text를 직접 검증한다.
        draft["validation"] = validate_patient_guide(draft)
        return draft


if __name__ == "__main__":

    # 기능 검증 전용 가상 환자 및 SHAP 결과

    patient = {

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

        "discharge_medications": [{"name": "Furosemide", "dose": "40 mg", "frequency": "하루 1회"}],

        "weight_kg": 68.5,

        "symptoms": ["다리 부종"],

        "fluid_limit_ml": None,

        "diet_instructions": None,

        "activity_instructions": "무리하지 않는 범위에서 걷기",

        "follow_up": "퇴원 7일 후 심장내과 외래",

        "lab_follow_up": None,

    }

    prediction = {

        "risk_group": "high",

        "shap_top_features": [

            {"feature": "creatinine_last", "shap_value": 0.25},

            {"feature": "potassium_last", "shap_value": 0.15},

            {"feature": "prior_admission_count_365d", "shap_value": 0.10},

        ],

    }

    generator = PatientGuideGenerator()

    result = generator.generate(patient, prediction)

    print(json.dumps(result, ensure_ascii=False, indent=2))
