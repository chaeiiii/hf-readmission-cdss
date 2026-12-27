
import json

from retriever import GuidelineRetriever
from llm_client import OllamaClient
from validator import PlanValidator


class PlanGenerator:
    def __init__(self):
        self.retriever = GuidelineRetriever()
        self.llm = OllamaClient()
        self.validator = PlanValidator()

    def generate(self, patient, prediction):

        # 1. 관리 영역별 기본 RAG 검색 질문
        search_questions = [
            "심부전 환자 퇴원 전 GDMT 약물 처방 검토 및 금기사항",
            "심부전 환자 퇴원 후 신기능 및 전해질 검사 관리",
            "심부전 환자 퇴원 후 외래 추적 진료 및 재입원 관리",
            "심부전 환자 동반질환 및 심리사회적 문제 관리",
        ]

        # 2. SHAP 상위 변수에 따른 추가 검색 질문
        shap_features = prediction.get(
            "shap_top_features"
        ) or []

        feature_queries = {
            "creatinine": (
                "심부전 환자 신장기능 크레아티닌 "
                "추적 검사 및 퇴원 관리"
            ),
            "bun": (
                "심부전 환자 BUN 혈액요소질소 "
                "신장기능 추적 관리"
            ),
            "prior_admissions": (
                "심부전 환자 과거 입원 이력 "
                "퇴원 후 추적 관리"
            ),
        }

        for feature in shap_features:
            if feature in feature_queries:
                search_questions.append(
                    feature_queries[feature]
                )

        # 동일한 검색 질문 제거
        search_questions = list(
            dict.fromkeys(search_questions)
        )

        # 검색 질문 확인
        print("\n===== RAG 검색 질문 =====")
        for i, question in enumerate(search_questions, 1):
            print(f"[{i}] {question}")

        # 3. 관리 주제별 개별 검색 및 근거 통합
        evidence = []
        seen_ids = set()

        for question in search_questions:
            results = self.retriever.search(
                question,
                top_k=2
            )

            for doc in results:
                if doc["id"] not in seen_ids:
                    evidence.append(doc)
                    seen_ids.add(doc["id"])

        if not evidence:
            return {
                "status": "no_evidence",
                "management_items": [],
                "retrieved_evidence": []
            }

        # 검색된 근거 확인
        print("\n===== 검색된 가이드라인 =====")

        for i, doc in enumerate(evidence, 1):
            print(
                f"[{i}] {doc['id']} | "
                f"{doc['source']}"
            )

        # 4. LLM에 전달할 근거 구성
        context = "\n\n".join(
            f"[{i}] ID: {doc['id']}\n"
            f"출처: {doc['source']}\n"
            f"내용: {doc['text']}"
            for i, doc in enumerate(evidence, 1)
        )

        # 5. LLM 프롬프트
        prompt = f"""
당신은 심부전 퇴원 관리 CDSS의 의료진용 계획 작성 보조 시스템입니다.

[역할]
환자정보, 재입원 예측 관련 변수, 검색된 진료지침을 바탕으로
의료진이 검토할 퇴원 관리 계획 초안을 작성합니다.

[기본 규칙]
- 제공된 가이드라인의 근거만 활용하세요.
- 근거에 없는 검사 일정, 수치 기준, 약물 용량을 생성하지 마세요.
- 환자의 검사 수치와 처방정보를 임의로 변경하지 마세요.
- SHAP 변수는 모델 예측 기여 요인이며 질병의 원인으로 해석하지 마세요.
- SHAP 상위 변수만으로 치료가 필요하다고 판단하지 마세요.
- 치료 및 처방 변경을 직접 지시하지 마세요.
- 모든 항목은 의료진 검토가 필요합니다.
- 반드시 JSON 객체만 출력하세요.


[환자정보 해석 규칙]
- null은 정보가 제공되지 않았다는 의미이며, 정상이나 문제없음을 뜻하지 않습니다.
- 입력되지 않은 환자정보나 검사 수치를 추정하거나 생성하지 마세요.
- 검사 수치와 단위를 입력값 그대로 사용하세요.
- 참고범위와 임상적 판단 근거가 없으면 정상 또는 비정상으로 단정하지 마세요.

[심부전 유형]
- lvef가 null이면 심박출률이 확인되지 않은 상태입니다.
- hf_phenotype이 null이면 심부전 유형을 임의로 분류하지 마세요.
- hf_phenotype_guideline이 null이면 적용된 분류 기준이 확인되지 않은 상태입니다.
- 서로 다른 가이드라인의 심부전 분류 기준을 혼합하지 마세요.
- 심부전 유형, LVEF 및 금기사항이 확인되지 않았다면 약물치료 적절성을 판단하지 마세요.

[약물정보]
- medications는 입원 중 처방정보이며 퇴원 처방과 다릅니다.
- discharge_medications가 null이면 실제 퇴원 처방을 확인해야 합니다.
- 입원 중 처방된 약물을 퇴원 후에도 복용한다고 가정하지 마세요.
- beta_blocker는 베타차단제입니다.
- loop_diuretic은 루프이뇨제입니다.
- 목록에 없는 약물을 미처방 또는 치료 누락으로 단정하지 마세요.
- 약물의 시작, 중단, 증량, 감량을 직접 지시하지 마세요.

[검사 및 환자 상태]
- BUN은 혈액요소질소이며 BNP와 다른 검사입니다.
- SHAP 상위 변수에 검사명이 있어도 실제 검사값이 없다면 추정하지 마세요.
- weight_kg, blood_pressure, symptoms, volume_status가 null이면 환자 상태를 임의로 판단하지 마세요.

[퇴원 후 관리]
- follow_up이 null이면 외래 예약 정보를 확인해야 합니다.
- lab_follow_up이 null이면 추적 검사 계획을 확인해야 합니다.
- 일정이 제공되지 않았다고 실제 예약이나 검사 계획이 없다고 단정하지 마세요.
- diet_instructions, fluid_limit_ml, activity_instructions가 null이면 환자별 지침이 확정되지 않은 상태입니다.
- 수분 제한량, 운동량, 약물 용량을 임의로 제시하지 마세요.
- comorbidities가 null이면 동반질환 정보 확인이 필요합니다.
- psychosocial이 null이면 심리사회적 정보 확인이 필요합니다.

[SHAP 해석]
- SHAP 변수는 예측 모델의 기여 요인이며 질병의 직접적인 원인이 아닙니다.
- SHAP 결과만으로 치료 필요성이나 검사 이상 여부를 판단하지 마세요.
- SHAP 변수와 실제 환자 검사값을 명확하게 구분하세요.


[환자정보]
{json.dumps(patient, ensure_ascii=False, indent=2)}

[재입원 예측 및 SHAP]
{json.dumps(prediction, ensure_ascii=False, indent=2)}

[검색된 가이드라인]
{context}

[관리 영역]
다음 영역으로 관리 계획을 구분하세요.

1. 약물 관리
2. 검사 및 모니터링
3. 외래 추적 진료
4. 동반질환 관리
5. 심리사회적 지원

[작성 규칙]
- 관리 영역당 최대 1개 항목만 작성하세요.
- 같은 관리 영역을 중복 생성하지 마세요.
- 동일 영역의 확인 사항은 하나로 묶으세요.
- 전체 관리 항목은 최대 5개입니다.
- 근거가 부족한 관리 영역은 생략할 수 있습니다.
- 실제 처방된 약물과 처방 여부가 확인되지 않은 약물을 구분하세요.
- 약물 미처방을 치료 누락으로 판단하지 마세요.
- 약물 처방이나 용량 변경을 지시하지 마세요.
- 근거에 없는 구체적인 검사 일정은 작성하지 마세요.
- 외래 일정이 제공되지 않았다면 일정이 없다고 단정하지 마세요.
- 환자정보에는 입력으로 확인된 사실만 작성하세요.
- SHAP 변수와 환자정보를 구분하여 해석하세요.
- 모든 관리 항목은 의료진이 확인해야 할 사항으로 작성하세요.
- 각 항목의 evidence_id는 해당 내용과 직접 관련된 근거를 선택하세요.
- 근거 번호는 반드시 [1], [2] 형식으로 작성하세요.
- 근거 번호는 검색된 가이드라인의 번호와 일치해야 합니다.

[출력 형식]
{{
  "management_items": [
    {{
      "category": "약물 관리",
      "item": "관리 항목",
      "patient_context": "입력으로 확인된 환자정보",
      "action": "가이드라인에 근거한 의료진 확인 사항",
      "evidence_id": "[1]",
      "review_required": true
    }}
  ]
}}

JSON 이외의 설명이나 마크다운을 출력하지 마세요.
"""

        # 6. Ollama LLM 호출
        response = self.llm.generate(prompt)

        # 7. JSON 파싱
        try:
            result = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            return {
                "status": "invalid_json",
                "raw_response": response,
                "management_items": []
            }

        # 8. 출력 구조 확인
        if not isinstance(result, dict):
            return {
                "status": "invalid_structure",
                "management_items": []
            }

        items = result.get("management_items", [])

        if not isinstance(items, list):
            return {
                "status": "invalid_structure",
                "management_items": []
            }

        # 모든 항목은 의료진 검토 필수
        for item in items:
            if isinstance(item, dict):
                item["review_required"] = True

        # 9. 검증 전 초안 구성
        draft = {
            "status": "draft_review_required",
            "management_items": items,
            "retrieved_evidence": [
                {
                    "id": doc["id"],
                    "source": doc["source"],
                    "page": doc.get("page"),
                    "table": doc.get("table")
                }
                for doc in evidence
            ]
        }

        # 10. Validator 검증
        return self.validator.validate(draft)


# 11. 가상 환자 테스트
if __name__ == "__main__":

    patient = {
        "age": 72,
        "diagnosis": "Heart Failure",

        # 심부전 유형 관련 정보
        "lvef": None,
        "hf_phenotype": None,
        "hf_phenotype_guideline": None,
        "nyha_class": None,

        # 실제 검사값
        "labs": {
            "creatinine": {
                "value": 1.8,
                "unit": "mg/dL"
            },
            "potassium": {
                "value": 4.8,
                "unit": "mEq/L"
            },
            "bun": None
        },

        # 입원 중 처방정보 (테스트용)
        "medications": [
            "beta_blocker",
            "loop_diuretic"
        ],

        # 실제 퇴원 처방은 별도 확인
        "discharge_medications": None,

        # 퇴원 전 환자 상태
        "weight_kg": None,
        "blood_pressure": None,
        "symptoms": None,
        "volume_status": None,

        # 동반질환
        "comorbidities": None,

        # 퇴원 후 관리
        "follow_up": None,
        "lab_follow_up": None,

        # 환자용 생활관리 지침
        "diet_instructions": None,
        "fluid_limit_ml": None,
        "activity_instructions": None,

        # 심리사회적 정보
        "psychosocial": None
    }


    prediction = {
        "readmission_risk": 0.72,
        "shap_top_features": [
            "creatinine",
            "bun",
            "prior_admissions"
        ]
    }

    generator = PlanGenerator()
    plan = generator.generate(patient, prediction)

    print("\n===== 최종 계획 생성 결과 =====")
    print(json.dumps(plan, ensure_ascii=False, indent=2))
