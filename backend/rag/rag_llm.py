
import json
from pathlib import Path

import faiss
import numpy as np
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder

# 1. 통합 RAG 인덱스 불러오기
BASE = Path(__file__).resolve().parent / "vectorstore/combined_v2"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

index = faiss.read_index(str(BASE / "documents.faiss"))
docs = json.loads(
    (BASE / "metadata.json").read_text(encoding="utf-8")
)

embedder = SentenceTransformer("intfloat/multilingual-e5-small")
reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    max_length=512
)

# 2. 질문에 관련된 근거 검색

# 테스트용 가상 환자정보 (실제 환자 데이터 아님)
patient = {
    "age": 72,
    "diagnosis": "Heart Failure",
    "labs": {
        "creatinine": 1.8,
        "potassium": 4.8
    },
    "medications": [
        "beta_blocker",
        "loop_diuretic"
    ]
}

# 테스트용 ML 예측 및 SHAP 결과
prediction = {
    "readmission_risk": 0.72,
    "shap_top_features": [
        "creatinine",
        "bun",
        "prior_admissions"
    ]
}

# 이번 테스트에서는 기존 검색 질문 유지
question = "심부전 환자 퇴원 후 신장기능과 전해질은 어떻게 관리해야 하나요?"


vector = embedder.encode(
    ["query: " + question],
    normalize_embeddings=True,
    convert_to_numpy=True
).astype("float32")

_, indices = index.search(vector, min(10, len(docs)))
candidates = [docs[int(i)] for i in indices[0] if i >= 0]

# 3. Reranker 재정렬
pairs = [(question, d["text"]) for d in candidates]
scores = reranker.predict(pairs)
order = np.argsort(-np.asarray(scores))
selected = [candidates[int(i)] for i in order[:3]]

# 4. LLM에 전달할 근거 생성
context = "\n\n".join(
    f"[{i}] 출처: {d['source']}, "
    f"페이지: {d.get('page')}, 표: {d.get('table')}\n"
    f"{d['text']}"
    for i, d in enumerate(selected, 1)
)



prompt = f"""
당신은 심부전 퇴원 관리 CDSS의 의료진용 문서 정리 시스템입니다.

[목표]
제공된 가이드라인에서 확인되는 관리 항목만 JSON으로 정리합니다.

[필수 규칙]
1. 제공된 근거에 명시된 내용만 사용하세요.
2. 근거에 없는 검사 시점, 주기, 수치, 약물 용량을 생성하지 마세요.
3. 약물 증량, 감량, 중단을 지시하지 마세요.
4. 환자의 검사 결과나 처방 정보를 임의로 가정하지 마세요.
5. 근거가 부족하면 "의료진 확인 필요"라고 작성하세요.
6. 반드시 JSON 객체만 출력하세요. 설명이나 마크다운은 출력하지 마세요.

[출력 형식]
{{
  "management_items": [
    {{
      "item": "관리 항목",
      "action": "근거에 명시된 확인 사항",
      "evidence_id": "근거 번호",
      "review_required": true
    }}
  ]
}}
[환자 임상정보 - 테스트용 가상 데이터]
{json.dumps(patient, ensure_ascii=False, indent=2)}

[ML 예측 및 SHAP 결과 - 테스트용 가상 데이터]
{json.dumps(prediction, ensure_ascii=False, indent=2)}

[질문]
{question}

[가이드라인 근거]
{context}
"""


# 5. Ollama LLM 호출
response = requests.post(
    OLLAMA_URL,
    json={
        "model": "qwen2.5vl:7b",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "keep_alive": "1m",
        "options": {
            "num_ctx": 4096,
            "num_predict": 1200,
            "temperature": 0
        }
    },
    timeout=300
)

response.raise_for_status()
result = response.json()

print("\n===== 검색된 근거 =====")
for i, doc in enumerate(selected, 1):
    print(
        f"[{i}] {doc['source']} | "
        f"page: {doc.get('page')} | id: {doc['id']}"
    )
    print(doc["text"][:500])
    print()

print("\n===== LLM 답변 =====")
print(result["message"]["content"])
print("\n종료 이유:", result.get("done_reason"))

# 6. JSON 형식 및 필수 필드 검증
print("\n===== JSON 검증 =====")

try:
    output = json.loads(result["message"]["content"])

    items = output["management_items"]
    if not isinstance(items, list):
        raise ValueError("management_items는 리스트여야 합니다.")

    required_fields = {
        "item", "action", "evidence_id", "review_required"
    }

    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"{i}번 항목이 객체가 아닙니다.")

        missing = required_fields - set(item.keys())
        if missing:
            raise ValueError(f"{i}번 항목 필드 누락: {missing}")

        if not isinstance(item["review_required"], bool):
            raise ValueError(f"{i}번 review_required는 boolean이어야 합니다.")

    print("JSON 구조 검증 통과")
    print("관리 항목 수:", len(items))

except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
    print("JSON 구조 검증 실패:", e)

# 7. 근거 ID 검증
import re

print("\n===== 근거 ID 검증 =====")

if "items" in locals() and isinstance(items, list):
    for i, item in enumerate(items, 1):
        evidence = item["evidence_id"]

        # [1], [2] 등의 근거 번호 추출
        numbers = [
            int(n) for n in re.findall(r"\[(\d+)\]", evidence)
        ]

        if not numbers:
            print(f"{i}번 항목: 근거 번호 없음")
            continue

        # 존재하지 않는 근거 번호 확인
        invalid = [
            n for n in numbers
            if n < 1 or n > len(selected)
        ]

        if invalid:
            print(f"{i}번 항목: 존재하지 않는 근거 {invalid}")
            continue

        # 실제 가이드라인 청크 ID로 변환
        evidence_ids = [
            selected[n - 1]["id"] for n in numbers
        ]

        item["source_ids"] = evidence_ids

        print(f"{i}번 항목: {item['item']}")
        print(f"  근거 번호: {evidence}")
        print(f"  실제 문서 ID: {evidence_ids}")

# 8. 근거 내용 일치 여부 1차 검증
print("\n===== 근거 내용 검증 =====")

# 관리 항목별로 근거에 포함되어야 할 핵심 표현
required_terms = {
    "전해질 및 신기능 검사": [
        ["전해질"],
        ["신기능", "신장기능", "신장 기능"]
    ],
    "약물 최적화": [
        ["약물", "GDMT"]
    ],
    "동반질환 관리": [
        ["동반질환"]
    ],
    "심리사회적 문제": [
        ["심리사회"]
    ]
}

doc_lookup = {doc["id"]: doc for doc in selected}


for i, item in enumerate(items, 1):
    name = item["item"]
    source_ids = item.get("source_ids", [])

    # 모든 LLM 생성 항목은 의료진 검토 필수
    item["review_required"] = True

    # 검증되지 않은 항목은 기본적으로 보류
    item["keyword_check_pass"] = False
    item["validation_status"] = "review_required"


    if not source_ids:
        print(f"{i}. {name}: 근거 없음 - 검토 필요")
        continue

    evidence_text = " ".join(
        doc_lookup[source_id]["text"]
        for source_id in source_ids
        if source_id in doc_lookup
    )

    terms = required_terms.get(name)

    if terms is None:
        print(f"{i}. {name}: 검증 규칙 없음 - 검토 필요")
        continue

    matched = all(
        any(term in evidence_text for term in alternatives)
        for alternatives in terms
    )

    
    item["keyword_check_pass"] = bool(matched)
    item["review_required"] = True

    if matched:
        item["validation_status"] = "keyword_pass_review_required"
        print(f"{i}. {name}: 핵심 표현 확인 (추가 검토 필요)")
    else:
        item["validation_status"] = "evidence_mismatch_suspected"
        print(f"{i}. {name}: 근거 내용 불일치 의심")
        print(f"   연결된 근거: {source_ids}")

# 검증 결과 저장
output_path = Path(__file__).resolve().parent / "data" / "rag_llm_validation.json"
output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

# 9. 근거에 없는 구체적 일정 탐지
import re

print("\n===== 검사 및 추적 일정 검증 =====")

time_pattern = re.compile(
    r"(?:퇴원\s*후\s*)?"
    r"\d+\s*(?:시간|일|주일|주|개월|달|년)"
    r"(?:\s*(?:이내|이후|마다|간격))?"
)

for i, item in enumerate(items, 1):
    action = item["action"]
    source_ids = item.get("source_ids", [])

    evidence_text = " ".join(
        doc_lookup[sid]["text"]
        for sid in source_ids
        if sid in doc_lookup
    )

    time_mentions = time_pattern.findall(action)
    unsupported = [
        t for t in time_mentions
        if t.strip() not in evidence_text
    ]

    item["unsupported_time_mentions"] = unsupported

    if unsupported:
        item["validation_status"] = "unsupported_timing_suspected"
        item["review_required"] = True
        print(f"{i}. {item['item']}: 근거 없는 일정 의심 {unsupported}")
    else:
        print(f"{i}. {item['item']}: 추가 일정 표현 미발견")


print("\n검증 결과 저장:", output_path)

# 10. 검증 결과에 따른 관리 항목 분류
print("\n===== 관리 항목 최종 분류 =====")

ready_items = []
flagged_items = []

for item in items:
    status = item.get("validation_status")
    timing_issues = item.get("unsupported_time_mentions", [])

    # 근거 불일치 또는 일정 문제가 없는 항목만 분리
    if (
        status == "keyword_pass_review_required"
        and not timing_issues
        and item.get("source_ids")
    ):
        ready_items.append(item)
    else:
        flagged_items.append(item)

print("1차 검증 통과 (의료진 검토 필요):", len(ready_items))
print("검증 보류:", len(flagged_items))

for item in flagged_items:
    print(f"- {item['item']}: {item.get('validation_status')}")

# 분류 결과 저장
classified = {
    "ready_for_clinician_review": ready_items,
    "flagged_for_revision": flagged_items
}

classified_path = (
    Path(__file__).resolve().parent
    / "data"
    / "rag_llm_classified.json"
)

classified_path.write_text(
    json.dumps(classified, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("분류 결과 저장:", classified_path)

