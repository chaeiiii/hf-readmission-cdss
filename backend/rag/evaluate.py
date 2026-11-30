import json
import faiss
from sentence_transformers import SentenceTransformer

# 1. 평가 질문과 정답 불러오기
with open("data/eval_questions.json", encoding="utf-8") as f:
    tests = json.load(f)

# 2. FAISS 인덱스와 문서 정보 불러오기
index = faiss.read_index("vectorstore/documents.faiss")

with open("vectorstore/metadata.json", encoding="utf-8") as f:
    documents = json.load(f)

# 3. 임베딩 모델 불러오기
model = SentenceTransformer("intfloat/multilingual-e5-small")

top1_correct = 0
top3_correct = 0

# 4. 질문별 검색 및 평가
for test in tests:
    question = test["question"]
    expected_id = test["expected_id"]

    vector = model.encode(
        ["query: " + question],
        normalize_embeddings=True
    )

    scores, indices = index.search(vector, 3)
    retrieved_ids = [documents[int(i)]["id"] for i in indices[0]]

    top1_correct += expected_id == retrieved_ids[0]
    top3_correct += expected_id in retrieved_ids

    print(f"\n질문: {question}")
    print(f"정답: {expected_id}")
    print(f"검색: {retrieved_ids}")

# 5. 최종 결과
total = len(tests)

print("\n===== RAG 검색 평가 =====")
print(f"Top-1 정확도: {top1_correct / total:.1%}")
print(f"Recall@3: {top3_correct / total:.1%}")
