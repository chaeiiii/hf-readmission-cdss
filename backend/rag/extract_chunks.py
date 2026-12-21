import pymupdf
import json

doc = pymupdf.open("data/pdfs/aha_hf_2022.pdf")
blocks = doc[155].get_text("blocks")

# Table 25의 항목별 블록 묶음
groups = [
    [4], [5], [6],
    [7, 8, 9, 10],
    [11, 12],
    [13, 14, 15, 16],
    [17], [18]
]

chunks = []

for i, group in enumerate(groups, 1):
    text = " ".join(
        blocks[j][4].strip().replace("\n", " ")
        for j in group
    )

    chunks.append({
        "id": f"AHA2022_T25_{i:02d}",
        "source": "2022 AHA/ACC/HFSA HF Guideline",
        "page": 156,
        "table": 25,
        "text": text
    })

with open("data/auto_chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"생성된 Chunk: {len(chunks)}개")
