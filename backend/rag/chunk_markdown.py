import json
import re
from pathlib import Path

INPUT = Path("data/acc_mineru.md")
OUTPUT = Path("data/acc_auto_chunks.json")
SOURCE = "2024 ACC Expert Consensus Decision Pathway"
MAX_CHARS = 1500

lines = INPUT.read_text(encoding="utf-8").splitlines()

chunks = []
section = ""
heading = ""
figure = None
buffer = []
table_lines = []


def save_chunk(text, kind):
    text = text.strip()
    if not text:
        return

    chunks.append({
        "id": f"ACC2024_AUTO_{len(chunks) + 1:04d}",
        "source": SOURCE,
        "section": section,
        "heading": heading,
        "figure": figure,
        "type": kind,
        "text": text,
        "needs_review": True
    })


def flush_text():
    global buffer

    if buffer:
        current = ""

        for line in buffer:
            if current and len(current) + len(line) + 1 > MAX_CHARS:
                save_chunk(current, "text")
                current = ""

            current += ("\n" if current else "") + line

        save_chunk(current, "text")
        buffer = []


def flush_table():
    global table_lines

    if len(table_lines) >= 3:
        header = table_lines[0]

        for row in table_lines[2:]:
            save_chunk(header + "\n" + row, "table_row")

    elif table_lines:
        save_chunk("\n".join(table_lines), "table")

    table_lines = []


for line in lines + [""]:
    stripped = line.strip()

    if stripped.startswith("|") and stripped.endswith("|"):
        flush_text()
        table_lines.append(stripped)
        continue

    flush_table()

    figure_match = re.match(
        r"^(?:#{1,6}\s+)?FIGURE\s+(\d+)\b",
        stripped,
    )

    if figure_match:
        flush_text()
        figure = int(figure_match.group(1))
        heading = stripped.lstrip("# ").strip()
        continue

    heading_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)

    if heading_match:
        flush_text()

        level = len(heading_match.group(1))
        title = heading_match.group(2).strip()

        if re.match(r"^\d+(?:\.\d+)*\.\s+", title):
            section = title
            if level <= 2:
                figure = None

        # 부록 및 참고문헌 시작 시 이전 Section/Figure 연결 해제
        if re.match(r"^(APPENDIX|REFERENCES|R E F E R E N C E S|ACKNOWLEDGMENTS)\b", title, re.I):
            section = title
            figure = None

        heading = title
        continue

    # Figure 14 종료 후 일반 설명문으로 전환
    if figure == 14 and stripped.startswith("Figure 11 has been revised"):
        flush_text()
        figure = None

    if not stripped:
        flush_text()
        continue

    # Base64 인라인 이미지 데이터는 텍스트 청킹에서 제외
    if re.match(r"^!\[.*?\]\(data:image/[^;]+;base64,", stripped):
        flush_text()
        continue

    buffer.append(stripped)


OUTPUT.write_text(
    json.dumps(chunks, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(f"생성된 Chunk: {len(chunks)}개")
print(f"저장 위치: {OUTPUT}")

for kind in sorted(set(c["type"] for c in chunks)):
    count = sum(c["type"] == kind for c in chunks)
    print(f"{kind}: {count}개")
