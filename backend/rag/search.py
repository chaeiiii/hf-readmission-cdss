import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 저장한 문서와 FAISS 인덱스 불러오기
index = faiss.read_index("vectorstore/documents.faiss")

with open("vectorstore/metadata.json", encoding="utf-8") as f:
    documents = json.load(f)

model = SentenceTransformer("intfloat/multilingual-e5-small")

# 검색할 질문
query = "What laboratory monitoring is needed to ensure medication safety after initiating heart failure treatment?"

# 질문을 벡터로 변환
vector = model.encode(
    ["query: " + query],
    normalize_embeddings=True
)
vector = np.asarray(vector, dtype="float32")

# 가장 관련 있는 문서 검색
scores, indices = index.search(vector, k=5)

for score, idx in zip(scores[0], indices[0]):
    doc = documents[int(idx)]
    print(doc["id"], round(float(score), 4), doc["text"])
    print("출처:", doc["source"])


