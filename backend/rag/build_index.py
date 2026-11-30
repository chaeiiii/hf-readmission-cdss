import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 테스트 문서 불러오기
with open("data/combined_chunks.json", encoding="utf-8") as f:
	documents = json.load(f)

# 임베딩 모델 불러오기
model = SentenceTransformer("intfloat/multilingual-e5-small")

# 문서를 숫자 벡터로 변환
texts = ["passage: " + doc["text"] for doc in documents]
vectors = model.encode(texts, normalize_embeddings=True)
vectors = np.asarray(vectors, dtype="float32")

# FAISS 인덱스 생성 및 저장
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
faiss.write_index(index, "vectorstore/documents.faiss")

# 문서 원본 저장
with open("vectorstore/metadata.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)

print(f"완료: {index.ntotal}개 문서 저장")
