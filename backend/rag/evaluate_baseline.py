
import json
import time
from pathlib import Path

from patient_guide_generator import PatientGuideGenerator

cases = json.loads(
    Path("eval_cases.json").read_text(encoding="utf-8")
)

output_dir = Path("experiments/baseline_v2/results")
output_dir.mkdir(parents=True, exist_ok=True)

generator = PatientGuideGenerator()
summary = []

for case in cases:
    case_id = case["case_id"]
    print(f"[{case_id}] 안내문 생성 시작...", flush=True)

    start = time.perf_counter()

    try:
        result = generator.generate(
            case["patient"],
            case["prediction"]
        )

        elapsed = round(time.perf_counter() - start, 2)

        (output_dir / f"{case_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        validation = result.get("validation") or {}

        row = {
            "case_id": case_id,
            "status": result.get("status"),
            "sections": result.get("total_sections"),
            "education_ids": result.get("selected_education_ids"),
            "errors": validation.get("error_count"),
            "warnings": validation.get("warning_count"),
            "notices": validation.get("notice_count"),
            "elapsed_sec": elapsed,
        }

    except Exception as exc:
        row = {
            "case_id": case_id,
            "status": "execution_failed",
            "error_message": str(exc),
            "elapsed_sec": round(
                time.perf_counter() - start, 2
            ),
        }

    summary.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)

(output_dir / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\nBaseline 평가 실행 완료")
print("결과 저장 위치:", output_dir)
