"""Prepare versioned internal-synthetic artifacts without building an index."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from run_demo001_education_experiment import RAG, SourcePermissions, SYNTHETIC_SCOPE
from education_planner import _apply_lifestyle_policy


BASE = Path(__file__).resolve().parent
SAFE_015 = {f"KN_{number:03}" for number in (
    *range(6, 15), 26, *range(46, 53), *range(67, 71),
)}
# Each tuple is a separately authorized candidate, with its reviewed source locator.
CANDIDATES = (
    ("KN_085", "EDU_04a", "같은 증상의 심한 정도를 기록하고 비교하기",
     "증상의 심한 정도를 매번 같은 방식으로 적고 이전 기록과 비교해 보세요.",
     "SRC_HFSA_SELF_CARE", {"kind": "markdown_section", "section": "Tracking Your Symptoms",
                           "line_start": 163, "line_end": 175},
     (), "기록을 진단이나 연락 기준으로 쓰거나 의료진 연락을 미루지 않는다."),
    ("KN_086", "EDU_05a", "포장식품의 영양표시와 나트륨 비교",
     "포장식품을 고를 때는 영양표시에서 한 번 먹는 양과 나트륨을 확인하고, 비슷한 식품은 같은 양을 기준으로 비교해 보세요.",
     "SRC_NIDDK_CKD_EATING", {"kind": "markdown_section", "section": "Choose and prepare foods with less salt and sodium"},
     (), "확정 식이 지침을 우선하고 숫자로 제한량이나 목표를 새로 정하지 않는다."),
    ("KN_087", "EDU_05a", "국이나 찌개에서 국물을 덜 먹기",
     "국이나 찌개를 먹는다면 식사 지침에 맞는 범위에서 국물은 덜 먹고 건더기 위주로 드세요.",
     "SRC_KSHF_LIFEBOOK", {"kind": "pdf_page_and_section", "pdf_pages": [16],
                          "section": "나트륨 섭취를 줄이는 방법"},
     (), "확정 식이 지침을 우선하고 특정 건더기나 양을 처방하지 않는다."),
    ("KN_088", "EDU_03a", "체중계 눈금을 읽기 어려울 때 음성 체중계",
     "체중계 숫자를 읽기 어렵다면 체중을 소리로 알려 주는 체중계를 선택할 수 있는지 알아보세요.",
     "SRC_ACC_DAILY_TRACKER", {"kind": "pdf_page_and_section", "pdf_pages": [1],
                             "section": "Helpful Hints When Taking Daily Weights"},
     (), "시력 저하나 체중계 보유를 단정하지 않고 기존 측정 방법을 대체하지 않는다."),
    ("KN_089", "EDU_06b", "확정 수분 제한량을 용기로 확인하기",
     "하루 수분량을 의료진과 정했다면 그 양만큼 물을 담은 용기를 따로 두고, 음식이나 음료로 섭취한 양만큼 용기에서 덜어 남은 양을 확인할 수 있습니다.",
     "SRC_CC_AD_HF_FLUID", {"kind": "markdown_section", "section": "Tracking fluids",
                            "line_start": 27, "line_end": 30},
     ("confirmed_positive_fluid_limit",), "확정된 제한량과 기록 대상을 따르며 예시 숫자나 증상에 따른 임의 증감을 안내하지 않는다."),
    ("KN_090", "EDU_08b", "진료 전에 묻고 싶은 질문 적기",
     "다음 진료에서 궁금하거나 걱정되는 점이 있다면, 질문을 미리 적어 가져가세요.",
     "SRC_ACC_FOLLOWUP_WORKSHEET", {"kind": "pdf_page_and_section", "pdf_pages": [4],
                                  "section": "Managing Your Heart Failure — questions for your care team"},
     (), "예약이나 검사 일정을 추정하지 않는다."),
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build_artifacts(catalog_path, chunks_path, permissions_path):
    grants = SourcePermissions(permissions_path, catalog_path, chunks_path)
    if grants.scope != SYNTHETIC_SCOPE:
        raise ValueError("Internal synthetic source authorization required")
    catalog = json.loads(catalog_path.read_bytes())
    if catalog.get("internal_synthetic_revision", {}).get("revision") != 4:
        raise ValueError("Expected the authorized v4 experimental catalog")
    chunks = json.loads(chunks_path.read_bytes())
    permissions = json.loads(permissions_path.read_bytes())
    _apply_lifestyle_policy(catalog)
    catalog["internal_synthetic_revision"] = {"revision": 5, "parent_catalog_sha256": digest(catalog_path)}
    items = {k["id"]: k for k in catalog["knowledge_items"]}
    modules = {m["id"]: m for m in catalog["modules"]}
    sources = {s["id"]: s for s in catalog["source_registry"]}
    template = deepcopy(next(c for c in chunks["chunks"] if c["knowledge_id"] == "KN_079"))
    chunks["chunks"] = [c for c in chunks["chunks"] if c["knowledge_id"] not in SAFE_015]

    def allowed(sid):
        source = sources.get(sid, {})
        path = RAG.parents[1] / source.get("local_path", "")
        return (grants.source_reason(sid, "rag_detail") is None and path.is_file()
                and digest(path) == source.get("source_sha256"))

    def link(kid):
        return {"knowledge_id": kid, "lookup_mode": items[kid]["intended_use_after_approval"],
                "render_mode": "inline"}

    def add_objective(mid, key, *kids, required=False):
        if kids:
            modules[mid]["v4_knowledge_linkage"].setdefault("evidence_objectives", []).append({
                "objective_id": f"{mid}.{key}", "kind": "fixed_required" if required else "optional",
                "include_without_goal_focus": not required, "candidates": [link(kid) for kid in kids],
            })

    for kid in SAFE_015 & items.keys():
        items[kid]["patient_generation_allowed_after_review"] = False

    added, held = set(), []
    for kid, mid, title, text, sid, locator, conditions, limitation in CANDIDATES:
        if not allowed(sid):
            held.append(kid)
            continue
        ref = {"source_id": sid, "locator": locator, "verification": "checked_against_collected_local_source"}
        applicability = {"all_of": ["confirmed_heart_failure", *conditions],
                         "inherits_module_conditions": True, "shap_cannot_activate": True}
        item = dict(
            id=kid, title=title, canonical_owner_module_id=mid, related_module_ids=[mid],
            related_gap_ids=[], intended_use_after_approval="rag_detail",
            candidate_knowledge_summary_ko=text, candidate_patient_education_text=text,
            candidate_text_status="internal_draft_not_for_runtime", evidence_refs=[ref],
            applicability=applicability, limitations=[limitation, "환자의 어려움과 생활환경을 사실처럼 단정하지 않는다."],
            deduplication={"canonical_render_key": kid, "render_once_per_document": True},
            evidence_disposition="supplement_candidate_only", review_status="candidate_requires_permission_and_clinician_review",
            source_licensing_status="unverified_for_AI_ingestion", medical_review_status="not_reviewed",
            runtime_use_enabled=False, patient_release_enabled=False, ingestion_enabled=False,
            is_retrieval_chunk=True, embedding_created=False)
        items[kid] = item
        catalog["knowledge_items"].append(item)
        linkage = modules[mid]["v4_knowledge_linkage"]
        linkage["rag_detail_candidate_knowledge_ids"].append(kid)
        linkage["new_knowledge_ids"].append(kid)
        chunks["chunks"].append(dict(
            template, chunk_id=f"PE_{kid}_v4", knowledge_id=kid, title=title,
            body=f"{text}\n\n적용·생성 제한: {limitation}", embedding_text=f"{title}\n\n{text}",
            body_origin="internal_synthetic_source_verified_candidate", canonical_owner_module_id=mid,
            module_ids=[mid], related_gap_ids=[], applicability=applicability,
            module_applicability={mid: modules[mid]["applicability"]}, limitations=item["limitations"],
            evidence_refs=[ref], source_records=[deepcopy(sources[sid])]))
        added.add(kid)

    for kid in ("KN_085", "KN_088", "KN_090"):
        if kid in added:
            add_objective(items[kid]["canonical_owner_module_id"], kid, kid)
    add_objective("EDU_05a", "meal_situation", *(kid for kid in ("KN_086", "KN_087") if kid in added))
    for kid in ("KN_071", "KN_072"):
        add_objective("EDU_06b", kid, kid, required=True)
    if "KN_089" in added:
        add_objective("EDU_06b", "KN_089", "KN_089")

    if allowed("SRC_KSHF_LIFEBOOK") and allowed("SRC_HFSA_SELF_CARE"):
        examples = {
            "KN_043": "외부 날씨 때문에 어렵다면 의료진이 이미 허용한 활동을 실내에서 할 수 있는지 확인하세요.",
            "KN_080": "허용된 활동을 잊기 쉽다면 TV 시청 전후처럼 기억하기 쉬운 실내 일과에 배치해 보세요.",
        }
        for kid, example in examples.items():
            item = items[kid]
            item["candidate_knowledge_summary_ko"] += " " + example
            chunk = next(c for c in chunks["chunks"] if c["knowledge_id"] == kid)
            chunk["body"] += "\n\n" + example
            chunk["embedding_text"] += "\n\n" + example
            if kid == "KN_080":
                sid = "SRC_KSHF_LIFEBOOK"
                ref = {"source_id": sid, "locator": {"kind": "pdf_page_and_section", "pdf_pages": [17],
                       "section": "일상생활 속에서 운동하기"}, "verification": "checked_against_collected_local_source"}
                item["evidence_refs"].append(ref)
                chunk["evidence_refs"].append(ref)
                chunk["source_records"].append(deepcopy(sources[sid]))
        activity = next(o for o in modules["EDU_07a"]["v4_knowledge_linkage"]["evidence_objectives"]
                        if o["objective_id"] == "EDU_07a.activity_detail")
        activity["first_applicable"] = False
    else:
        held.extend(("KN_043 indoor example", "KN_080 indoor example"))

    chunks.update(version="v4", counts={"retrieval_chunks": len(chunks["chunks"])},
                  internal_synthetic_revision=5, parent_chunks_sha256=digest(chunks_path))
    catalog["internal_synthetic_revision"]["withheld_candidates"] = held
    return catalog, chunks, permissions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--chunks", required=True, type=Path)
    parser.add_argument("--permissions", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=BASE / "knowledge_v5")
    args = parser.parse_args()
    catalog, chunks, permissions = build_artifacts(args.catalog, args.chunks, args.permissions)
    paths = [args.output / name for name in ("catalog.json", "chunks.json", "permissions.json")]
    if any(path.exists() for path in paths):
        parser.error("Versioned output already exists")
    args.output.mkdir(parents=True, exist_ok=True)
    write_new(paths[0], catalog)
    write_new(paths[1], chunks)
    permissions.update(catalog_sha256=digest(paths[0]), chunks_sha256=digest(paths[1]))
    approved_sources = {sid for kid, _, _, _, sid, _, _, _ in CANDIDATES
                        if kid not in catalog["internal_synthetic_revision"]["withheld_candidates"]}
    for source in permissions["sources"]:
        if source["source_id"] in approved_sources:
            source["permission_reference"] += "; 사용자가 승인한 v5 보강 후보의 내부 합성 실험에 한함"
    write_new(paths[2], permissions)
    SourcePermissions(paths[2], paths[0], paths[1])


if __name__ == "__main__":
    main()
