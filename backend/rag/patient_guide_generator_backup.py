"""HeartLink: RAG + LLM 기반 심부전 퇴원 안내문 초안 생성."""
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
    "EDU_04": ["symptoms"],
    "EDU_05": ["has_dm_prior", "has_ckd_prior", "has_htn_prior", "diet_instructions"],
    "EDU_06": ["fluid_limit_ml"],
    "EDU_07": ["activity_instructions"],
    "EDU_08": ["follow_up", "lab_follow_up"],
    "EDU_09": ["creatinine_first", "creatinine_last", "bun_first", "bun_last", "has_ckd_prior", "lab_follow_up"],
    "EDU_10": ["sodium_first", "sodium_last", "potassium_first", "potassium_last", "creatinine_last", "discharge_medications", "lab_follow_up"],
    "EDU_11": ["prior_admission_count", "prior_admission_count_365d", "has_prior_admission"],
}

ADDITIONAL_EDUCATION_FEATURES = {
    "EDU_09": {"creatinine_first", "creatinine_last", "bun_first", "bun_last", "has_ckd_prior"},
    "EDU_10": {"sodium_first", "sodium_last", "potassium_first", "potassium_last"},
    "EDU_11": {"prior_admission_count", "prior_admission_count_365d", "has_prior_admission"},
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


def select_education_topics(patient, prediction):
    """기본 8개 + 위험군 및 SHAP 양의 기여 변수에 해당하는 추가교육."""
    selected = [f"EDU_{i:02d}" for i in range(1, 9)]
    if prediction.get("risk_group") != "high":
        return selected

    # 가정: 양의 SHAP 값이 재입원 위험 증가 방향을 뜻함.
    # 실제 ML 출력 형식과 클래스 방향은 연동 전에 반드시 검증해야 함.
    shap_features = {
        item["feature"]
        for item in prediction.get("shap_top_features", [])
        if isinstance(item, dict)
        and isinstance(item.get("feature"), str)
        and isinstance(item.get("shap_value"), (int, float))
        and not isinstance(item.get("shap_value"), bool)
        and item["shap_value"] > 0
    }

    for edu_id, features in ADDITIONAL_EDUCATION_FEATURES.items():
        matched = shap_features & features
        patient_data = select_education_inputs(patient, edu_id)
        if any(patient_data.get(feature) is not None for feature in matched):
            selected.append(edu_id)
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
            "EDU_11": "심부전 퇴원 후 첫 외래 진료 입원 경과 확인 증상 변화 추적 전화",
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

        education_context = [
            {
                "id": item["id"],
                "topic": item["topic"],
                "standard_text": item["draft_education_text"],
                "patient_data": select_education_inputs(patient, item["id"]),
                "confirmation_required": item.get("patient_specific_confirmation_required", []),
            }
            for item in selected_education
        ]
        guideline_context = [
            {"id": doc["id"], "source": doc["source"], "text": doc["text"]}
            for doc in evidence
        ]
        education_ids = [item["id"] for item in selected_education]

        prompt = f"""
당신은 심부전 퇴원 안내문 작성 보조 시스템입니다.
기본교육 문장은 별도로 준비되어 있으므로 환자별 추가 설명만 생성하세요.

[규칙]
1. 각 교육 영역의 patient_data에 있는 사실만 활용하세요.
2. standard_text를 반복하거나 바꿔 쓰지 마세요.
3. 관련 환자정보가 없거나 임상적으로 의미를 단정할 수 없다면 빈 문자열("")을 작성하세요.
4. 입원 중 약물과 확정된 퇴원 처방을 혼동하지 마세요.
5. 새로운 진단, 처방, 약물 용량, 제한량, 검사 일정, 외래 날짜를 만들어내지 마세요.
6. 검사 수치와 SHAP 기여도를 질환 원인 또는 치료 필요성으로 단정하지 마세요.
7. 추가 설명은 항목당 2문장 이내의 쉬운 한국어로 작성하세요.
8. 인용하는 근거 ID는 아래 검색 결과에 실제로 있는 것만 사용하세요.
9. 의료진이 확인할 지침이 없으면 확정된 지시처럼 말하지 마세요.
10. 입력된 환자정보는 개발용 데이터이며 반드시 의료진 검토가 필요합니다.

[교육 영역별 정보]
{json.dumps(education_context, ensure_ascii=False)}

[검색된 근거]
{json.dumps(guideline_context, ensure_ascii=False)}

[출력 규칙]
반드시 다음 {len(education_ids)}개 교육 ID를 각각 정확히 한 번 포함하세요.
{json.dumps(education_ids, ensure_ascii=False)}
유효한 JSON 객체 하나만 반환하세요. 추가 설명, 코드블록은 쓰지 마세요.
구조 예시 (실제 응답에는 모든 ID 포함):
{{"sections": [{{"id":"EDU_01", "patient_specific_text":"", "guideline_evidence_ids":[]}}]}}
"""
        response = self.llm.generate(prompt)
        try:
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            result = json.loads(cleaned)
            generated = result["sections"]
            if not isinstance(generated, list) or any(not isinstance(x, dict) for x in generated):
                raise ValueError("sections 구조 오류")
            actual_ids = [item["id"] for item in generated]
            if len(actual_ids) != len(education_ids) or set(actual_ids) != set(education_ids) or len(set(actual_ids)) != len(actual_ids):
                raise ValueError("생성된 교육 ID가 선택된 교육 ID와 일치하지 않습니다.")
        except (ValueError, KeyError, TypeError, IndexError):
            return {"status": "invalid_llm_response", "raw_response": response, "sections": []}

        generated_by_id = {item["id"]: item for item in generated}
        valid_evidence_ids = {doc["id"] for doc in evidence}
        sections = []
        for item in selected_education:
            edu_id = item["id"]
            extra = generated_by_id[edu_id]
            patient_data = select_education_inputs(patient, edu_id)
            specific_text = extra.get("patient_specific_text", "")
            if not isinstance(specific_text, str):
                return {"status": "invalid_llm_response", "sections": []}
            if not patient_data or specific_text.strip() == item["draft_education_text"].strip():
                specific_text = ""
            cited_ids = extra.get("guideline_evidence_ids", [])
            if not isinstance(cited_ids, list):
                cited_ids = []
            cited_ids = [eid for eid in cited_ids if isinstance(eid, str) and eid in valid_evidence_ids]
            sections.append({
                "id": edu_id,
                "category": item["topic"],
                "standard_text": item["draft_education_text"],
                "patient_specific_text": specific_text,
                "patient_data": patient_data,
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
            "retrieved_evidence": [{"id": doc["id"], "source": doc["source"]} for doc in evidence],
        }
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
