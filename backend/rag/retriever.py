
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

# 통합 가이드라인 인덱스 경로
BASE = Path(__file__).resolve().parent / "vectorstore/combined_v2"


class GuidelineRetriever:
    def __init__(self):
        # FAISS 인덱스와 문서 불러오기
        self.index = faiss.read_index(
            str(BASE / "documents.faiss")
        )
        self.docs = json.loads(
            (BASE / "metadata.json").read_text(encoding="utf-8")
        )

        # 임베딩 모델과 Reranker
        self.embedder = SentenceTransformer(
            "intfloat/multilingual-e5-small"
        )
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            device="cuda",
            max_length=512
        )

    def search(self, question, top_k=3):
        # 질문을 벡터로 변환
        vector = self.embedder.encode(
            ["query: " + question],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        # FAISS 후보 검색
        _, indices = self.index.search(
            vector, min(10, len(self.docs))
        )

        candidates = [
            self.docs[int(i)]
            for i in indices[0]
            if i >= 0
        ]

        if not candidates:
            return []

        # Reranker 재정렬
        pairs = [
            (question, doc["text"])
            for doc in candidates
        ]

        scores = self.reranker.predict(pairs)
        order = np.argsort(-np.asarray(scores))

        # 상위 근거 반환
        return [
            candidates[int(i)]
            for i in order[:top_k]
        ]


# 단독 실행 테스트
if __name__ == "__main__":
    retriever = GuidelineRetriever()

    question = "심부전 환자 퇴원 후 신장기능과 전해질 관리"

    results = retriever.search(question, top_k=3)

    print("\n===== RAG 검색 결과 =====")
    for i, doc in enumerate(results, 1):
        print(f"\n[{i}] {doc['id']}")
        print("출처:", doc["source"])
        print("내용:", doc["text"])
