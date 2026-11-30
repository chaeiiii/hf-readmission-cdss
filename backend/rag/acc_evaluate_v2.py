import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

base = Path("vectorstore/acc2024_v2")
index = faiss.read_index(str(base / "documents.faiss"))
chunks = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
cases = json.loads(Path("data/acc_eval_questions.json").read_text(encoding="utf-8"))

# 평가용 영어 질문: 한국어 질문과 같은 의미로 작성
english = {
    "Q01": "How should follow-up appointments and contact information be arranged after discharge for heart failure patients?",
    "Q02": "What education should heart failure patients receive before discharge?",
    "Q03": "How should kidney function and electrolytes be monitored after discharge?",
    "Q04": "During a follow-up phone call, how should appointments and transportation be checked?",
    "Q05": "What patient education topics should be reviewed at a heart failure follow-up visit?",
    "Q06": "Why should heart failure patients monitor their daily weight after discharge, and what should be checked if their weight increases?",
    "Q07": "What should be assessed and taught to heart failure patients who have been prescribed fluid restriction?"
}

embedder = SentenceTransformer("intfloat/multilingual-e5-small")
reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    max_length=512
)

def search(question, k=50):
    vector = embedder.encode(
        ["query: " + question],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    _, indices = index.search(vector, k)
    return [int(i) for i in indices[0] if i >= 0]

def evaluate(ranked, relevant_ids):
    ranks = [
        rank for rank, idx in enumerate(ranked, 1)
        if chunks[idx]["id"] in relevant_ids
    ]
    first = min(ranks) if ranks else None
    return {
        "rank": first,
        "hit5": int(first is not None and first <= 5),
        "rr": 1 / first if first else 0
    }

results = []

for case in cases:
    question = case["question"]
    gold = set(case["relevant_ids"])

    ko = search(question)
    en = search(english[case["id"]])

    # 한국어+영어 검색 결과 통합 (RRF)
    rrf = {}
    for ranked in [ko, en]:
        for rank, idx in enumerate(ranked, 1):
            rrf[idx] = rrf.get(idx, 0) + 1 / (60 + rank)

    fused = sorted(rrf, key=lambda i: rrf[i], reverse=True)

    # 동일한 후보를 한국어 질문 기준으로 재정렬
    candidates = list(rrf)
    pairs = [
        (question, (chunks[i].get("heading") or "") + "\n" + chunks[i]["text"])
        for i in candidates
    ]

    scores = reranker.predict(pairs, batch_size=8)
    reranked = [
        candidates[j]
        for j in np.argsort(-np.asarray(scores))
    ]

    metrics = {
        "FAISS_KO": evaluate(ko, gold),
        "RRF": evaluate(fused, gold),
        "RERANK": evaluate(reranked, gold)
    }

    results.append({"id": case["id"], "metrics": metrics})

    print(f"\n{case['id']}: {question}")
    for method, metric in metrics.items():
        print(f"  {method}: 정답 {metric['rank']}위")

print("\n===== 전체 평가 =====")

for method in ["FAISS_KO", "RRF", "RERANK"]:
    hit5 = np.mean([r["metrics"][method]["hit5"] for r in results])
    mrr = np.mean([r["metrics"][method]["rr"] for r in results])
    print(f"{method}: Hit@5={hit5:.3f}, MRR={mrr:.3f}")

out = Path("data/acc_eval_results.json")
out.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8"
)
print("\n저장:", out)
PY

