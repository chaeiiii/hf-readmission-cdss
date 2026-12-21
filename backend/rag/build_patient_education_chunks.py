"""Export knowledge-level review chunks without indexing or enabling runtime use.

Run with Python's standard library only. Existing output files are never overwritten.
V2 adds a separate embedding text field. V3 preserves the v2 records and adds
patient-facing wording for the new education modules v4 RAG candidates.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re


DEFAULT_DATA = Path(__file__).resolve().parent / "data"
OFFLINE_FLAGS = {
    "embedding_enabled": False,
    "embedding_created": False,
    "ingestion_enabled": False,
    "runtime_use_enabled": False,
    "patient_release_enabled": False,
}


# These edits apply to the reviewed v3 knowledge and its existing source locators.
V2_EDUCATION_REVISIONS = {
    "KN_006": ("심부전 약의 역할이 다른 이유",
               "심부전 약은 종류에 따라 역할이 다릅니다. 일부는 숨이 차거나 몸에 물이 쌓이는 증상을 줄이는 데 도움이 되고, "
               "일부는 심부전이 악화되는 속도를 늦추는 데 쓰입니다."),
    "KN_007": ("ACE 억제제와 ARB의 역할",
               "ACE 억제제와 ARB는 혈관을 넓혀 혈압을 낮추고 심장이 혈액을 내보낼 때 받는 부담을 줄이는 데 도움을 줍니다."),
    "KN_008": ("사쿠비트릴·발사르탄 복합제의 역할",
               "이 약은 사쿠비트릴과 발사르탄을 함께 넣은 약입니다. 사쿠비트릴은 네프릴리신이라는 효소의 작용을 막고, "
               "발사르탄은 혈관을 넓히는 데 도움을 주는 ARB입니다. 두 성분은 몸에 나트륨이 쌓이는 것을 줄이고 심장의 부담을 덜어주는 데 도움을 줍니다."),
    "KN_009": ("베타차단제의 역할",
               "베타차단제는 심장이 너무 빠르고 강하게 뛰는 것을 줄여 줍니다."),
    "KN_010": ("MRA의 역할",
               "MRA는 몸에 나트륨과 물을 머물게 하는 알도스테론이라는 호르몬의 작용을 막습니다. "
               "이 작용은 심장이 제 기능을 하는 데 도움을 줍니다."),
    "KN_011": ("SGLT2 억제제의 역할",
               "SGLT2 억제제는 혈당 조절에 도움을 줍니다. 심부전 환자에게는 심장 기능을 개선하고 심부전 증상을 줄이는 데도 도움이 될 수 있습니다."),
    "KN_013": ("디곡신 혈중 농도와 이상 증상",
               "혈액검사로 혈액 속 디곡신 농도를 확인할 수 있습니다. 농도가 너무 높으면 식욕이 떨어지거나 속이 메스껍고, "
               "구토나 두통이 생기거나 심장이 너무 빠르거나 느리게 뛸 수 있습니다. 복용 중 이런 증상이 생기면 바로 의료진에게 알리세요."),
    "KN_014": ("이뇨제와 칼륨·마그네슘",
               "일부 이뇨제를 복용하면 몸에서 칼륨과 마그네슘이 빠져나갈 수 있습니다."),
    "KN_017": ("날짜별 체중·증상 기록",
               "달력에 날짜별로 체중과 그날 몸 상태나 느낀 증상을 적으세요. 혈압을 이미 측정하고 있다면 측정한 값도 함께 기록할 수 있습니다."),
    "KN_021": ("의료진 연락과 진료 장소 이동 준비",
               "담당 의료진과 병원, 이동을 도와줄 사람의 연락처를 적어 두세요. 진료 장소로 가는 방법과 현재 복용하는 약 목록도 함께 준비해 두세요."),
    "KN_023": ("만성콩팥병에 맞는 식사 준비",
               "영양사와 함께 본인에게 맞는 식사 계획을 세울 수 있습니다. 집에서 재료를 직접 준비해 요리하는 것도 건강한 식사에 도움이 될 수 있습니다."),
    "KN_025": ("GFR·소변 알부민 결과를 물어보기",
               "GFR이나 소변 알부민 검사를 받았다면 결과를 가져가세요. "
               "진료 때 ‘이 결과는 무슨 뜻인가요? 지난 검사 결과와 비교해 달라진 게 있나요?’라고 물어보세요."),
    "KN_030": ("지난 진료 이후 응급 진료·입원 기록",
               "지난 진료 뒤에 응급실이나 긴급 진료를 이용했거나 입원한 일이 있다면 언제, 어떤 이유로 방문했는지 메모해 외래 진료 때 알려주세요."),
    "KN_031": ("증상 악화 전 있었던 일 기록",
               "증상이 심해지기 전에 짠 음식을 먹었거나 약을 빠뜨렸던 일처럼 떠오르는 상황이 있다면 적어 두세요. "
               "외래 진료 때 그 상황과, 비슷한 상황을 피하기 위해 시도해 볼 일을 이야기해 보세요."),
    "KN_038": ("좌심실 박출률이란",
               "좌심실 박출률은 심장이 한 번 수축할 때 왼쪽 심실에 들어 있던 혈액 중 몸으로 내보내는 혈액의 비율입니다."),
    "KN_040": ("요리와 외식에서 소금 줄이기",
               "요리할 때 소금 대신 허브나 향신료로 맛을 낼 수 있습니다. 외식할 때는 음식을 싱겁게 해 달라고 하거나 소스를 따로 달라고 요청해 보세요."),
    "KN_041": ("콩팥질환이 있을 때 식품의 칼륨 확인",
               "채소, 과일, 유제품에는 칼륨이 들어 있습니다. 콩팥질환이 있다면 이런 식품을 얼마나 먹어도 되는지 본인의 식사 지침을 확인하세요."),
    "KN_050": ("당뇨병이 있는 SGLT2 억제제 복용자의 감염 상담",
               "당뇨병이 있으면서 SGLT2 억제제를 복용하는 경우 생식기에 곰팡이 감염이 생길 수 있습니다. "
               "감염이 의심되는 증상이 있으면 담당 의사와 상담하세요."),
    "KN_052": ("당뇨병이 없어도 심부전에 쓰는 SGLT2 억제제",
               "SGLT2 억제제는 당뇨병이 없는 사람에게도 심부전 치료를 위해 처방될 수 있습니다."),
    "KN_053": ("김치·된장 음식의 양과 조리법 조정",
               "김치는 먹는 양이나 횟수를 줄이거나 싱겁게 만든 겉절이로 바꿔 볼 수 있습니다. 된장국을 끓일 때는 된장을 적게 넣어 보세요."),
}

V2_ADDITIONAL_LIMITATIONS = {
    "KN_006": ["필요한 약물의 종류·개수나 국내 품목별 적합성을 결정하지 않는다."],
    "KN_023": ["이 절을 국물·가공식품·영양표시의 구체적 안내에 사용하지 않는다."],
}

V3_EDUCATION = {
    "KN_065": "한 번의 혈액검사에서 여러 항목을 함께 살필 수 있습니다. BUN과 크레아티닌은 콩팥이 처리하는 노폐물과 관련된 지표이고, "
              "나트륨과 칼륨은 몸의 균형을 살피는 전해질입니다.",
    "KN_067": "ACE 억제제, ARNI, ARB 또는 MRA를 시작하거나 용량을 바꾼 뒤 검사가 예정되어 있다면, "
              "콩팥 기능과 혈액 속 전해질 수치에 변화가 있는지 확인하는 데 도움이 됩니다.",
    "KN_068": "푸로세미드를 복용하는 동안 검사가 예정되어 있다면, 칼륨 같은 전해질과 크레아티닌·BUN 같은 "
              "콩팥 관련 지표에 변화가 있는지 확인하는 데 쓰일 수 있습니다.",
    "KN_069": "엠파글리플로진을 복용하면 몸속 수분이 줄거나 콩팥 기능을 살피는 혈액검사 수치가 달라질 수 있습니다. "
              "의료진은 콩팥 기능과 이뇨제 복용 여부를 함께 살핍니다.",
    "KN_070": "엠파글리플로진을 복용하는 중에 구토나 설사로 수분을 잃거나 아파서 평소처럼 먹고 마시기 어렵다면, 바로 의료진에게 연락하세요.",
    "KN_073": "저염 대체 소금이나 일부 가공식품에는 염화칼륨이 들어 있을 수 있습니다. 원재료명을 살펴보고, "
              "칼륨 섭취 지침을 받았다면 이 제품을 사용해도 되는지 의료진에게 확인하세요.",
    "KN_074": "칼륨 섭취를 조절하라는 안내를 받았다면, 일부 채소는 삶아서 칼륨을 줄일 수 있습니다. "
              "어떤 채소와 조리법이 본인에게 맞는지 영양사에게 물어보세요.",
    "KN_075": "인 섭취를 관리하라는 안내를 받았다면, 가공식품의 원재료 목록에서 인산염처럼 인이 들어 있는 첨가물을 "
              "어떻게 확인하는지 영양사와 함께 살펴보세요.",
    "KN_076": "콩팥병이 있어도 필요한 단백질의 양은 사람마다 다릅니다. 투석 중에는 치료 과정에서 단백질이 줄어들 수 있으므로, "
              "투석 여부를 알리고 영양사와 어떤 음식을 얼마나 먹을지 상의하세요.",
    "KN_079": "요리가 어렵다면 식사 지침에 맞는 간단한 조리법을 영양사에게 물어보세요. 평소 식사를 준비해 주는 사람이 있다면 지침을 함께 확인해 보세요.",
    "KN_080": "의료진이 허용한 활동을 꾸준히 하기 어렵다면, 평소 생활에서 기억하기 쉬운 때에 해 보세요. "
              "함께할 사람이 있다면 동행이 도움이 될지 상의해 보세요.",
}


def _limitations_suffix(limits):
    if not limits:
        return ""
    return "\n\n적용·생성 제한:\n" + "\n".join("- " + limit for limit in limits)


def _records(value, label, *, id_field="id"):
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    result = {}
    for record in value:
        if not isinstance(record, dict):
            raise ValueError(f"Invalid {label} record")
        key = record.get(id_field)
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f"Missing or duplicate {label} ID: {key}")
        result[key] = record
    return result


def _baseline_chunks(baseline):
    if (
        not isinstance(baseline, dict)
        or baseline.get("version") != "v2"
        or baseline.get("artifact_type") != "patient_education_review_chunks"
    ):
        raise ValueError("A v2 chunk baseline is required for v3")
    rows = _records(baseline.get("chunks"), "baseline chunk", id_field="knowledge_id")
    for record in [baseline, *rows.values()]:
        if (any(record.get(flag) is not False for flag in OFFLINE_FLAGS)
                or record.get("source_licensing_status") != "unverified_for_AI_ingestion"
                or record.get("medical_review_status") != "not_reviewed"
                or record.get("artifact_state") != "offline_review_only"):
            raise ValueError("Baseline must remain unapproved and offline")
    for kid, row in rows.items():
        if (row.get("chunk_id") != f"PE_{kid}_v1"
                or not isinstance(row.get("embedding_text"), str)
                or not row["embedding_text"].strip()):
            raise ValueError(f"Invalid baseline chunk: {kid}")
    return rows


def build_chunks(document, *, version="v1", baseline=None):
    """Pure transformation; every output remains blocked for ingestion/runtime."""
    if not isinstance(document, dict):
        raise ValueError("Input must be an object")
    if version not in {"v1", "v2", "v3"}:
        raise ValueError(f"Unknown chunk version: {version}")
    if version == "v2" and document.get("version") != "v3":
        raise ValueError("The reviewed v2 edits require education modules v3")
    if version == "v3" and document.get("version") != "v4":
        raise ValueError("The v3 export requires education modules v4")
    legacy = _baseline_chunks(baseline) if version == "v3" else {}
    review_records = (
        _records(document.get("v4_source_conflicts"), "review-only record")
        if version == "v3" else {}
    )
    knowledge = _records(document.get("knowledge_items"), "knowledge")
    modules = _records(document.get("modules"), "modules")
    sources = _records(document.get("source_registry"), "sources")
    chunks, excluded = [], []
    new_exported = set()
    legacy_exported = set()
    rag_count = direct_count = 0
    for kid, item in sorted(knowledge.items()):
        if not re.fullmatch(r"KN_\d{3}", kid):
            raise ValueError(f"Invalid knowledge ID: {kid}")
        mode = item.get("intended_use_after_approval")
        if mode not in {"direct_lookup", "rag_detail"}:
            raise ValueError(f"Unknown retrieval mode: {kid}")
        if mode == "direct_lookup":
            direct_count += 1
            excluded.append({"knowledge_id": kid, "reason": "direct_lookup"})
            continue
        rag_count += 1
        if (kid == "KN_042" or kid in review_records or item.get("review_only_conflict_record") is True
                or item.get("patient_generation_allowed_after_review") is False
                or item.get("intended_retrieval_audience") == "clinician_review_only"):
            excluded.append({"knowledge_id": kid, "reason": "review_only_not_for_generation"})
            continue
        body = item.get("candidate_knowledge_summary_ko")
        if not isinstance(body, str) or not body.strip():
            raise ValueError(f"Missing candidate body: {kid}")
        mids = item.get("related_module_ids")
        if not isinstance(mids, list) or not mids or any(
                not isinstance(m, str) or m not in modules for m in mids):
            raise ValueError(f"Invalid module references: {kid}")
        owner = item.get("canonical_owner_module_id")
        if owner not in mids:
            raise ValueError(f"Invalid canonical owner: {kid}")
        applicability = item.get("applicability")
        if not isinstance(applicability, dict):
            raise ValueError(f"Missing applicability: {kid}")
        refs = item.get("evidence_refs")
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"Missing evidence: {kid}")
        for ref in refs:
            if not isinstance(ref, dict) or ref.get("source_id") not in sources:
                raise ValueError(f"Unknown source: {kid}")
            if not isinstance(ref.get("locator"), dict) or not ref["locator"]:
                raise ValueError(f"Missing source locator: {kid}")
        limits = item.get("limitations", [])
        if not isinstance(limits, list) or any(not isinstance(x, str) for x in limits):
            raise ValueError(f"Invalid limitations: {kid}")
        body = body.strip()
        if version == "v3":
            if item.get("introduced_in_version") != "v4":
                if kid not in legacy:
                    raise ValueError(f"Missing baseline chunk: {kid}")
                previous = legacy[kid]
                previous_refs = previous.get("evidence_refs")
                if not isinstance(previous_refs, list) or not previous_refs or any(ref not in refs for ref in previous_refs):
                    raise ValueError(f"Invalid baseline evidence: {kid}")
                previous_sources = previous.get("source_records")
                if not isinstance(previous_sources, list) or previous_sources != [
                        sources[sid] for sid in sorted({ref["source_id"] for ref in previous_refs})]:
                    raise ValueError(f"Invalid baseline source records: {kid}")
                chunks.append(deepcopy(previous))
                legacy_exported.add(kid)
                continue
            if kid in legacy or kid not in V3_EDUCATION:
                raise ValueError(f"Unexpected or unedited v4 RAG candidate: {kid}")
            body = V3_EDUCATION[kid]
            new_exported.add(kid)
        chunk = {
            "chunk_id": f"PE_{kid}_v3" if version == "v3" else f"PE_{kid}_v1",
            "knowledge_id": kid,
            "title": item.get("title"),
            "body": body + _limitations_suffix(limits),
            "body_origin": "existing_candidate_summary_and_limitations_no_new_claims",
            "canonical_owner_module_id": owner,
            "module_ids": deepcopy(mids),
            "related_gap_ids": deepcopy(item.get("related_gap_ids", [])),
            "applicability": deepcopy(applicability),
            "module_applicability": {m: deepcopy(modules[m].get("applicability", {})) for m in mids},
            "applicability_rule": "knowledge_conditions_AND_selected_module_conditions; do_not_merge_all_modules",
            "limitations": deepcopy(limits),
            "generation_constraints": {
                "global": deepcopy(document.get("global_generation_constraints", [])),
                "by_module": {m: deepcopy(modules[m].get("generation_constraints", {})) for m in mids},
            },
            "evidence_refs": deepcopy(refs),
            "source_records": [deepcopy(sources[s]) for s in sorted({r["source_id"] for r in refs})],
            "source_licensing_status": item.get("source_licensing_status", "unverified_for_AI_ingestion"),
            "medical_review_status": item.get("medical_review_status", "not_reviewed"),
            "review_status": item.get("review_status", "candidate_requires_permission_and_clinician_review"),
            "evidence_disposition": item.get("evidence_disposition", "supplement_candidate_only"),
            "artifact_state": "offline_review_only",
            **OFFLINE_FLAGS,
        }
        if version == "v2":
            title, education = V2_EDUCATION_REVISIONS.get(kid, (chunk["title"], body))
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"Missing embedding title: {kid}")
            if kid in V2_EDUCATION_REVISIONS:
                chunk["title"] = title
                chunk["limitations"].extend(V2_ADDITIONAL_LIMITATIONS.get(kid, []))
                chunk["body"] = education + _limitations_suffix(chunk["limitations"])
                chunk["body_origin"] = "selective_revision_checked_against_existing_evidence_refs"
            chunk["embedding_text"] = title.strip() + "\n\n" + education
        if version == "v3":
            title = chunk["title"]
            if not isinstance(title, str) or not title.strip():
                raise ValueError(f"Missing embedding title: {kid}")
            chunk["embedding_text"] = title.strip() + "\n\n" + body
            chunk["body_origin"] = "patient_education_rewording_of_v4_candidate_no_new_claims"
        chunks.append(chunk)
    if version == "v3" and (legacy_exported != set(legacy) or new_exported != set(V3_EDUCATION)):
        raise ValueError("V3 export is missing a baseline or reviewed v4 candidate")
    result = {
        "schema_version": "1.0" if version == "v1" else "2.0",
        "artifact_type": "patient_education_review_chunks",
        "version": version,
        "input_version": document.get("version"),
        "chunk_unit": "one_existing_knowledge_item",
        "source_licensing_status": document.get("source_licensing_status", "unverified_for_AI_ingestion"),
        "medical_review_status": document.get("medical_review_status", "not_reviewed"),
        "artifact_state": "offline_review_only",
        **OFFLINE_FLAGS,
        "counts": {"input_knowledge": len(knowledge), "rag_candidates": rag_count,
                   "direct_lookup_excluded": direct_count, "chunks": len(chunks),
                   "review_only_excluded": len(excluded) - direct_count},
        "excluded_items": excluded,
        "chunks": chunks,
    }
    if version != "v1":
        result["embedding_text_field"] = "embedding_text"
        result["legacy_display_body_includes_limitations"] = True
    if version == "v3":
        result["excluded_review_record_ids"] = sorted(review_records)
        result["counts"].update(retained_chunks=len(legacy_exported), new_chunks=len(new_exported),
                                separate_review_records_excluded=len(review_records))
        for record in [result, *chunks]:
            if (record["source_licensing_status"] != "unverified_for_AI_ingestion"
                    or record["medical_review_status"] != "not_reviewed"):
                raise ValueError("V3 is restricted to the unapproved review export")
    return result


def write_chunks(input_path, output_path, expected_rag=None, expected_direct=None, *, version="v1", baseline_path=None):
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must differ")
    raw = input_path.read_bytes()
    baseline = None
    if version == "v3":
        baseline_path = Path(baseline_path or DEFAULT_DATA / "patient_education_chunks_v2.json")
        baseline_raw = baseline_path.read_bytes()
        baseline = json.loads(baseline_raw.decode("utf-8-sig"))
    document = json.loads(raw.decode("utf-8-sig"))
    result = build_chunks(document, version=version, baseline=baseline)
    if expected_rag is None:
        expected_rag = 43 if version == "v3" else 32
    if expected_direct is None:
        expected_direct = 22  # Direct candidates retained from education modules v3.
        if version == "v3":
            expected_direct += document.get("v4_summary", {}).get("new_direct_lookup_count", 17)
    counts = result["counts"]
    if counts["rag_candidates"] != expected_rag or counts["direct_lookup_excluded"] != expected_direct:
        raise ValueError(f"Unexpected candidate counts: {counts}")
    if version == "v3" and (counts["retained_chunks"], counts["new_chunks"], counts["chunks"]) != (31, 11, 42):
        raise ValueError(f"Unexpected v3 chunk counts: {counts}")
    result["provenance"] = {"input_file": input_path.name,
                            "input_sha256": hashlib.sha256(raw).hexdigest()}
    if version == "v3":
        result["provenance"].update(baseline_file=baseline_path.name,
                                    baseline_sha256=hashlib.sha256(baseline_raw).hexdigest())
    # Exclusive creation preserves all existing JSON, including previous exports.
    with output_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, help="V2 chunk baseline used by the v3 export")
    args = parser.parse_args()
    output = args.output or DEFAULT_DATA / f"patient_education_chunks_{args.version}.json"
    if args.version == "v3":
        if __package__:
            from .education_planner import DEFAULT_MODULES
        else:
            from education_planner import DEFAULT_MODULES

        default_input = DEFAULT_MODULES
    else:
        default_input = DEFAULT_DATA / "education_modules_v3.json"
    result = write_chunks(args.input or default_input, output, version=args.version,
                          baseline_path=args.baseline)
    print(json.dumps(result["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
