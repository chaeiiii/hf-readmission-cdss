"""Check the internal index and exercise the pipeline with synthetic data."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

RAG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAG))

from build_patient_education_index import BGE_CONFIG, BGE_INTERNAL_OUTPUT, build_index
from education_context_builder import EducationContextBuilder
from education_guide_generator import EducationGuideGenerator
from education_guide_review import EducationGuideReview, _sentences
from education_planner import EducationPlanner
from patient_education_retriever import PatientEducationRetriever
from test_education_context_builder import APPROVED, DATA, FACTS, MID, MODULE_RULES, TEST_SOURCE, knowledge, module


QUERY = "예정된 혈액검사는 무엇을 살피고 결과는 어떻게 확인하나요?"
EVIDENCE = {
    "KN_SYN_PURPOSE": "혈액검사는 콩팥이 혈액 속 노폐물을 얼마나 잘 걸러내는지 살피는 데 도움이 됩니다.",
    "KN_SYN_REVIEW": "예정된 검사 결과가 나오면 지난 결과와 어떤 차이가 있는지 의료진에게 물어보세요.",
}
MISSING_ID = "KN_SYN_MISSING"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _inspect_internal(index_dir):
    import faiss

    manifest = _read(index_dir / "manifest.json")
    metadata = _read(index_dir / "metadata.json")
    _require(manifest.get("encoder") == BGE_CONFIG and manifest.get("input_version") == "v3"
             and manifest.get("purpose") == "internal_education_only"
             and manifest.get("internal_education_approved") is True
             and manifest.get("patient_release_enabled") is False, "Unexpected internal BGE manifest")
    _require(len(metadata) == manifest.get("chunk_count") == 42
             and len({row["chunk_id"] for row in metadata}) == 42
             and all(row.get("patient_release_enabled") is False
                     and row.get("runtime_use_enabled") is False for row in metadata),
             "Unexpected internal chunk count, IDs or release flags")
    index = faiss.read_index(str(index_dir / "documents.faiss"))
    _require(isinstance(index, faiss.IndexFlatIP) and index.ntotal == 42
             and index.d == BGE_CONFIG["dimension"], "Unexpected internal FAISS structure")
    retriever = PatientEducationRetriever(index_dir)
    plan = {"runtime_use_enabled": True, "rag_search_enabled": True, "selected": [
        {"module_id": MID, "rag_allowed_by_module_policy": True,
         "direct_candidate_ids": [], "rag_candidate_ids": [next(iter(EVIDENCE))]},
    ]}
    with patch.object(retriever, "_encode_query") as encode:
        result = retriever.search(plan, MID, QUERY, confirmed_facts=FACTS)
    _require(result["reason"] == "index_internal_only" and not encode.called,
             "Internal index unexpectedly reached the runtime encoder")


def _synthetic_inputs(root):
    catalog_items = [
        dict(knowledge(kid, "rag_detail"), candidate_knowledge_summary_ko=text,
             candidate_patient_education_text=None, limitations=["Use only the confirmed synthetic plan."])
        for kid, text in EVIDENCE.items()
    ]
    chunks = [
        dict(item, knowledge_id=item["id"], chunk_id=f"SYN_{item['id']}", embedding_enabled=True,
             patient_release_enabled=False, module_ids=[MID], module_applicability={MID: MODULE_RULES},
             source_records=[TEST_SOURCE], embedding_text=item["candidate_knowledge_summary_ko"],
             generation_constraints={"global": []})
        for item in catalog_items
    ]
    catalog_path, chunks_path = root / "synthetic_catalog.json", root / "synthetic_chunks.json"
    _write(catalog_path, dict(APPROVED, version="v4", global_generation_constraints=[],
        retrieval_policy={"runtime_enabled": True}, source_registry=[TEST_SOURCE],
        knowledge_items=catalog_items, modules=[
            module("EDU_08a", [], [], slots=["confirmed_followup_tests"]),
            module(MID, [], list(EVIDENCE), rules=MODULE_RULES),
        ]))
    _write(chunks_path, dict(APPROVED, artifact_type="patient_education_review_chunks",
        version="v3", patient_release_enabled=False, embedding_enabled=True, chunks=chunks))
    return catalog_path, chunks_path


def _synthetic_context(catalog_path, retriever):
    plan = EducationPlanner(catalog_path).plan(FACTS, DATA)
    plan.update(status="synthetic_approved", runtime_use_enabled=True, direct_lookup_enabled=True,
                rag_search_enabled=True, patient_release_enabled=False)
    builder = EducationContextBuilder(catalog_path, retriever=retriever)
    queries = {MID: QUERY}

    def build(required=None):
        with patch.object(retriever, "search", wraps=retriever.search) as search:
            context = builder.build(plan, FACTS, DATA, queries=queries, required_evidence=required)
        return context, [call.kwargs["top_k"] for call in search.call_args_list]

    top_one, calls = build()
    _require(calls == [1] and len(top_one["evidence"]) == 1, "Default Top-1 did not hold")
    ready, calls = build({MID: list(EVIDENCE)})
    _require(calls == [1, 2] and set(ready["evidence"]) == set(EVIDENCE),
             "Conditional Top-2 did not fill both synthetic requirements")
    missing, _ = build({MID: [next(iter(top_one["evidence"])), MISSING_ID]})
    section = next(row for row in missing["sections"] if row["module_id"] == MID)
    _require(section["missing_evidence_ids"] == [MISSING_ID], "Missing requirement was not reported")
    unused = Mock(spec=["generate"])
    blocked = EducationGuideGenerator(catalog_path, llm=unused).generate(missing)
    _require(blocked["reason"] == "missing_or_conflicting_required_evidence" and not unused.generate.called,
             "Incomplete evidence reached the LLM")
    return ready


def _dry_llm():
    client = Mock(spec=["generate"])
    client.generate.return_value = json.dumps({"sections": [{
        "module_id": MID, "evidence_ids": list(EVIDENCE),
        "text": " ".join(EVIDENCE.values()),
    }]}, ensure_ascii=False)
    return client


class _ObservedRepairClient:
    def __init__(self, llm, *, inject_invalid_reply=False):
        self.llm = llm
        self.inject_invalid_reply = inject_invalid_reply
        self.calls = 0
        self.completed = 0

    def generate(self, prompt):
        self.calls += 1
        response = self.llm.generate(prompt)
        self.completed += 1
        return '{"sections":[]}' if self.inject_invalid_reply else response


def _repair_smoke(generator, llm, context, draft):
    """Inject faults into the synthetic draft and check which paths call Ollama."""
    observed = _ObservedRepairClient(llm)
    review = EducationGuideReview(generator, repair_llm=observed, semantic_llm=llm)
    checks = {}

    def run(case, fixture, *, workflow=review, observer=observed):
        before_calls, before_completed = observer.calls, observer.completed
        result = workflow.review(fixture, context)
        checks[case] = {
            "status": result["status"], "repair": result["repair"],
            "ollama_repair_calls": observer.calls - before_calls,
            "ollama_repair_responses": observer.completed - before_completed,
            "rule_validation": result["rule_validation"],
            "semantic_validation": result["semantic_validation"],
            "patient_release_enabled": result["patient_release_enabled"],
        }
        return result

    def blocked_by_rule(case, fixture, code):
        result = run(case, fixture)
        row = checks[case]
        row["passed"] = (
            result["status"] == "clinician_confirmation_required" and result["draft"] is None
            and code in {issue["code"] for issue in result["rule_validation"]["issues"]}
            and result["repair"]["attempts"] == row["ollama_repair_calls"] == 0
            and result["semantic_validation"]["status"] == "not_run"
        )

    missing = deepcopy(draft)
    missing["sections"][0]["text"] = ""
    blocked_by_rule("required_content_missing", missing, "required_content_missing")

    changed = deepcopy(draft)
    changed["confirmed_clinical_plan"]["followup_tests"][0]["scheduled_date"] = "2099-12-31"
    blocked_by_rule("confirmed_test_schedule_changed", changed, "confirmed_clinical_plan_changed")

    unsafe = deepcopy(draft)
    unsafe["sections"][0]["text"] += "\n약을 끊으세요."
    blocked_by_rule("prohibited_medication_change", unsafe, "prohibited_instruction")

    unsupported = deepcopy(draft)
    unsupported["sections"][0]["text"] += "\n검사 결과만으로 콩팥이 완전히 회복되었다고 판단할 수 있습니다."
    result = run("unsupported_claim", unsupported)
    row = checks["unsupported_claim"]
    row["passed"] = (
        result["status"] == "clinician_confirmation_required" and result["rule_validation"]["status"] == "checks_passed"
        and result["repair"]["attempts"] == row["ollama_repair_calls"] == 0
        and any(section["verdict"] in {"not_supported", "partially_supported", "insufficient_evidence"}
                for section in result["semantic_validation"]["sections"])
    )

    duplicate = deepcopy(draft)
    baseline_text = draft["sections"][0]["text"]
    duplicate["sections"][0]["text"] += "\n" + _sentences(baseline_text)[0]
    result = run("repairable_duplicate", duplicate)
    row = checks["repairable_duplicate"]
    row["passed"] = (
        result["repair"]["attempts"] == row["ollama_repair_calls"] == row["ollama_repair_responses"] == 1
        and result["repair"]["accepted"] and result["rule_validation"].get("issues_after_repair") == []
        and result["semantic_validation"]["status"] == "assisted_support"
        and result["draft"]["sections"][0]["text"] == " ".join(_sentences(baseline_text))
        and result["draft"]["confirmed_clinical_plan"] == draft["confirmed_clinical_plan"]
        and result["draft"]["sections"][0]["evidence_ids"] == draft["sections"][0]["evidence_ids"]
    )

    rejected = _ObservedRepairClient(llm, inject_invalid_reply=True)
    rejecting = EducationGuideReview(generator, repair_llm=rejected, semantic_llm=llm)
    result = run("invalid_proposal_after_ollama", duplicate, workflow=rejecting, observer=rejected)
    row = checks["invalid_proposal_after_ollama"]
    row["passed"] = (
        result["repair"]["attempts"] == row["ollama_repair_calls"] == row["ollama_repair_responses"] == 1
        and result["repair"].get("reason") == "repair_proposal_rejected" and not result["repair"]["accepted"]
        and result["status"] == "clinician_confirmation_required" and result["draft"] is None
        and result["semantic_validation"]["status"] == "not_run"
    )
    for row in checks.values():
        row["passed"] = bool(row["passed"] and row["patient_release_enabled"] is False)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=BGE_INTERNAL_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--run-ollama", action="store_true", help="Send only the synthetic draft to local Ollama")
    parser.add_argument("--semantic-review", action="store_true", help="Also assess cited evidence using local Ollama")
    parser.add_argument("--repair-smoke", action="store_true", help="Inject synthetic faults and test actual Ollama repair")
    parser.add_argument("--ollama-model", default="gemma4:12b", help="Ollama model already installed on the server")
    args = parser.parse_args()
    if args.semantic_review and not args.run_ollama:
        parser.error("--semantic-review requires --run-ollama")
    if args.repair_smoke and not args.run_ollama:
        parser.error("--repair-smoke requires --run-ollama")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        _inspect_internal(args.index)
        with TemporaryDirectory(prefix="heartlink-education-smoke-") as tmp:
            root = Path(tmp)
            catalog_path, chunks_path = _synthetic_inputs(root)
            synthetic_index = root / "index"
            _require(build_index(chunks_path, synthetic_index, device=args.device) == len(EVIDENCE),
                     "Synthetic index did not contain both candidates")
            context = _synthetic_context(catalog_path, PatientEducationRetriever(synthetic_index, device=args.device))
            if args.run_ollama:
                from llm_client import OllamaClient

                llm = OllamaClient(model=args.ollama_model)
            else:
                llm = _dry_llm()
            generator = EducationGuideGenerator(catalog_path, llm=llm)
            review = EducationGuideReview(generator, semantic_llm=llm if args.semantic_review else None).generate(context)
            draft = review["draft"] or {}
            _require(review["rule_validation"]["status"] == "checks_passed"
                     and draft.get("status") == "draft_requires_clinician_review"
                     and draft.get("patient_release_enabled") is False
                     and draft["confirmed_clinical_plan"]["followup_tests"] == DATA["confirmed_followup_tests"]
                     and len(draft["sections"]) == 1 and set(draft["sections"][0]["evidence_ids"]) == set(EVIDENCE),
                     f"Synthetic guide validation failed: {review['rule_validation']['issues']}")
            repair_checks = _repair_smoke(generator, llm, context, draft) if args.repair_smoke else None
        report = {"internal_index_chunks": 42, "internal_runtime_blocked": True,
                  "conditional_top_2": "passed", "missing_evidence_blocked": True,
                  "llm": "local_ollama" if args.run_ollama else "mock", "review": review}
        if repair_checks is not None:
            report["repair_smoke"] = repair_checks
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if repair_checks and not all(row["passed"] for row in repair_checks.values()):
            parser.exit(1, "One or more synthetic repair scenarios did not meet expectations.\n")
    except (KeyError, OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
