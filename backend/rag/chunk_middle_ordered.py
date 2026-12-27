import json
import re
from io import StringIO
from pathlib import Path

import pandas as pd

INPUT = Path("data/acc_ordered_middle.json")
OUTPUT = Path("data/acc_ordered_chunks.json")

SOURCE = "2024 ACC Expert Consensus Decision Pathway"
MAX_CHARS = 1500

data = json.loads(INPUT.read_text(encoding="utf-8"))
chunks = []

section = None
heading = None


def get_text(block):
    """MinerU 블록에서 텍스트 추출"""
    parts = []

    for item in block.get("content", []):
        if isinstance(item, dict):
            value = item.get("content", "")
            if isinstance(value, str):
                parts.append(value)

    return "\n".join(parts).strip()


def is_excluded_section(title):
    normalized = re.sub(r"\s+", "", title).upper()
    return normalized.startswith((
        "REFERENCES",
        "APPENDIX",
        "ACKNOWLEDGMENTS",
    ))


def is_numbered_section(title):
    return bool(
        re.match(r"^\d+(?:\.\d+)*\.\s+\S", title)
    )


def split_text(text):
    """인용 태그를 앞 문장에 유지하며 분할"""
    pattern = r'[.!?](?:<sup>[^<]*</sup>)*\s+(?=[A-Z])'

    boundaries = [0]
    for match in re.finditer(pattern, text):
        boundaries.append(match.end())
    boundaries.append(len(text))

    sentences = [
        text[boundaries[i]:boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]

    groups = []
    current = ""

    for sentence in sentences:
        if current and len(current) + len(sentence) > MAX_CHARS:
            groups.append(current)
            current = ""
        current += sentence

    if current:
        groups.append(current)

    return groups


def add_chunk(text, page, kind, bbox=None, table=None, footnotes=None):
    if not text.strip():
        return

    for part in split_text(text) if kind == "text" else [text]:
        chunks.append({
            "id": f"ACC2024_MID_{len(chunks) + 1:04d}",
            "source": SOURCE,
            "page": page,
            "section": section,
            "heading": heading,
            "figure": None,
            "table": table,
            "footnotes": footnotes or [],
            "type": kind,
            "bbox": bbox,
            "text": part,
            "needs_review": (
                len(part) > MAX_CHARS
                or bool(re.search(r"[a-z][A-Z]", part))
                or "nan" in part.lower()
            ),
        })


def process_table(block, page):
    """HTML 병합 셀을 펼친 뒤 행별 Chunk 생성"""
    contents = block.get("content", [])
    html_parts = [
        item.get("content", "")
        for item in contents
        if isinstance(item, dict)
        and item.get("type") == "table_body"
    ]

    footnotes = []

    for item in contents:
        if item.get("type") == "table_footnote":
            for part in item.get("content", []):
                if isinstance(part, dict):
                    note = part.get("content", "").strip()
                    if note:
                        footnotes.append(note)

    for html in html_parts:
        if not html:
            continue

        try:
            df = pd.read_html(StringIO(html), header=None)[0]
        except (ValueError, ImportError):
            add_chunk(
                html, page, "table_unparsed",
                bbox=block.get("bbox")
            )
            continue

        df = df.fillna("")

        # 첫 행이 병합된 표 제목인지 확인
        first_row = [str(x).strip() for x in df.iloc[0]]
        has_title = (
            len(df) >= 3
            and len(set(first_row)) == 1
        )

        table_title = first_row[0] if has_title else None
        header_idx = 1 if has_title else 0

        # Table 7A: 임상시험명 + 세부 그룹으로 구성된 2단 헤더
        is_table7a = (
            page == 14
            and len(df.columns) == 5
            and "PARADIGM" in str(df.iloc[0, 1])
            and "PIONEER-HF" in str(df.iloc[0, 2])
        )

        if is_table7a:
            caption = next(
                (
                    item.get("content", [{}])[0].get("content", "")
                    for item in contents
                    if item.get("type") == "table_caption"
                ),
                ""
            )
            table_title = caption
            header_idx = 1
            headers = ["Comparison item"] + [
                f"{df.iloc[0, col]} ({df.iloc[1, col]})"
                for col in range(1, len(df.columns))
            ]
        else:
            headers = [
                str(x).strip()
                for x in df.iloc[header_idx]
            ]

        for _, row in df.iloc[header_idx + 1:].iterrows():
            fields = []

            for column, value in zip(headers, row):
                value = str(value).strip()
                if value:
                    fields.append(f"{column}: {value}")

            text = "\n".join(fields)

            if table_title:
                text = f"Table: {table_title}\n" + text

            add_chunk(
                text,
                page,
                "table_row",
                bbox=block.get("bbox"),
                table=table_title,
                footnotes=footnotes,
            )


for page_data in data["pages"]:
    page = page_data["page_idx"] + 1

    for block in page_data["blocks"]:
        kind = block.get("type")
        text = get_text(block)

        # 검색에 불필요한 블록 제외
        if kind in {
            "header", "footer", "page_number",
            "page_footnote", "ref_text",
            "image", "chart", "index"
        }:
            continue

        # 제목 처리
        if kind in {"doc_title", "paragraph_title"}:
            if is_excluded_section(text):
                section = text
                heading = text
                continue

            if is_numbered_section(text):
                section = text

            heading = text
            continue

        # 참고문헌·부록 및 본문 이전 내용 제외
        if not section or is_excluded_section(section):
            continue

        if kind == "table":
            process_table(block, page)

        elif kind == "text":
            add_chunk(
                text,
                page,
                "text",
                bbox=block.get("bbox"),
            )


OUTPUT.write_text(
    json.dumps(chunks, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("생성된 Chunk:", len(chunks))
print("텍스트:", sum(c["type"] == "text" for c in chunks))
print("표 행:", sum(c["type"] == "table_row" for c in chunks))
print("검토 필요:", sum(c["needs_review"] for c in chunks))
print("1500자 초과:", sum(len(c["text"]) > MAX_CHARS for c in chunks))
print("페이지 누락:", sum(not c["page"] for c in chunks))
print("저장:", OUTPUT)
