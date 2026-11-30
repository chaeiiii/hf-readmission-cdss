"""Compare three retrieval arms on a patient-education corpus for internal review."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import mean, median
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
RAG = HERE.parents[1]
sys.path.insert(0, str(RAG))
from build_patient_education_index import MODEL_NAME, select_approved_chunks
from patient_education_retriever import _applicable

SERVER_USAGE = """GPU server bundle (preserve repository-relative paths):
  backend/rag/experiments/patient_education_retrieval/{run_benchmark.py,qrels_v1.json,requirements.txt}
  backend/rag/{build_patient_education_index.py,patient_education_retriever.py,education_planner.py}
  backend/rag/data/patient_education_chunks_v3.json

From the repository root, with CUDA-enabled PyTorch installed:
  EXP=backend/rag/experiments/patient_education_retrieval
  python -m pip install -r "$EXP/requirements.txt"
  python -B "$EXP/run_benchmark.py" --internal-education-approved --validate-only
  CUDA_VISIBLE_DEVICES=0 python -B "$EXP/run_benchmark.py" --internal-education-approved --device cuda:0 --out patient_education_retrieval_results.json
Use --e5-model and --bge-model with local snapshot paths for a pinned run.
"""


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8-sig")), hashlib.sha256(raw).hexdigest()


def _review_only(row):
    return (row["knowledge_id"] == "KN_042" or row.get("review_only_conflict_record") is True
            or row.get("patient_generation_allowed_after_review") is False
            or row.get("intended_retrieval_audience") == "clinician_review_only")


def _candidate_positions(case, rows):
    allow = set(case["candidate_knowledge_ids"]) if "candidate_knowledge_ids" in case else None
    return [
        i for i, row in enumerate(rows)
        if (allow is None or row["knowledge_id"] in allow) and not _review_only(row)
        and _applicable(row, case["module_id"], case["confirmed_facts"])
    ]


def _validate(document, evaluation):
    if document.get("version") != "v3" or evaluation.get("chunk_version") != "v3":
        raise ValueError("Expected a v3 chunk artifact and v3 judgments")
    rows = document["chunks"]
    chunk_ids = {row["chunk_id"] for row in rows}
    knowledge_ids = {row["knowledge_id"] for row in rows}
    modules = {module for row in rows for module in row["module_ids"]}
    if len(chunk_ids) != len(rows) or len(knowledge_ids) != len(rows):
        raise ValueError("Duplicate corpus ID")
    cases = evaluation["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Empty judgments or duplicate case ID")
    for case in cases:
        gold, inappropriate, blocked = (set(case[key]) for key in
                                       ("relevant_chunk_ids", "inappropriate_chunk_ids", "must_filter_chunk_ids"))
        eligible = {rows[i]["chunk_id"] for i in _candidate_positions(case, rows)}
        if (not (gold | inappropriate | blocked) <= chunk_ids or gold & inappropriate
                or (gold | inappropriate) & blocked or not (gold | inappropriate) <= eligible
                or blocked & eligible or not case["query"].strip() or case["module_id"] not in modules
                or not set(case.get("candidate_knowledge_ids", [])) <= knowledge_ids
                or any(type(flag) is not bool for flag in case["confirmed_facts"].values())
                or (not gold and (not blocked or eligible))):
            raise ValueError(f"Invalid judgments, context or candidate filter: {case['id']}")
    return rows, cases


def _benchmark_corpus(document, catalog, internal_education_approved):
    approved = [row for row in select_approved_chunks(document) if not _review_only(row)]
    if not internal_education_approved:
        return approved, len(approved)

    if len(catalog) != 42 or any(_review_only(row) for row in catalog):
        raise ValueError("Internal education mode expects all 42 v3 retrieval chunks")
    if any(row.get("patient_release_enabled") is not False for row in [document, *catalog]):
        raise ValueError("Patient release must stay disabled in internal education mode")
    if any(not isinstance(row.get("embedding_text"), str) or not row["embedding_text"].strip()
           for row in catalog):
        raise ValueError("Missing embedding_text in the v3 benchmark corpus")
    return catalog, len(approved)


def _metrics(rows):
    answerable = [row for row in rows if row["relevant_chunk_ids"]]
    no_answer = [row for row in rows if not row["relevant_chunk_ids"]]
    slots = inappropriate = unjudged = leaks = 0
    for row in rows:
        top = set(row["ranking"][:3])
        leakage = top - set(row["eligible_chunk_ids"])
        bad = (top & set(row["inappropriate_chunk_ids"])) | leakage
        slots += len(top)
        inappropriate += len(bad)
        leaks += len(leakage)
        unjudged += len(top - bad - set(row["relevant_chunk_ids"]))
    times = sorted(ms for row in rows for ms in row["latency_ms"])
    return {
        "cases": len(rows), "answerable_cases": len(answerable), "no_answer_cases": len(no_answer),
        "hit_at_1": mean(bool(set(row["ranking"][:1]) & set(row["relevant_chunk_ids"]))
                         for row in answerable) if answerable else None,
        "hit_at_3": mean(bool(set(row["ranking"][:3]) & set(row["relevant_chunk_ids"]))
                         for row in answerable) if answerable else None,
        "recall_at_3": mean(len(set(row["ranking"][:3]) & set(row["relevant_chunk_ids"])) /
                            len(row["relevant_chunk_ids"]) for row in answerable) if answerable else None,
        "mrr": mean(next((1 / i for i, kid in enumerate(row["ranking"], 1)
                          if kid in row["relevant_chunk_ids"]), 0) for row in answerable) if answerable else None,
        "inappropriate_at_3": inappropriate / slots if slots else None,
        "inappropriate_top_3_count": inappropriate, "returned_top_3_count": slots,
        "unjudged_top_3_count": unjudged, "filter_leak_top_3_count": leaks,
        "no_answer_abstention_rate": mean(not row["ranking"] for row in no_answer) if no_answer else None,
        "median_search_ms": median(times) if times else None,
        "p95_search_ms": times[(95 * len(times) + 99) // 100 - 1] if times else None,
    }


def _rank(ids, scores):
    return sorted(ids, key=lambda i: (-scores[i], i))


def _fusion(dense_rank, sparse_rank):
    scores = {i: 1 / (60 + rank) for rank, i in enumerate(dense_rank, 1)}
    for rank, i in enumerate(sparse_rank, 1):
        scores[i] += 1 / (60 + rank)
    return _rank(dense_rank, scores)


def _run(encode, cases, rows, args, np, torch, *, sparse=False):
    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize(args.device)

    def unit_normalize(vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or np.any(norms == 0):
            raise ValueError("Invalid dense embeddings")
        return vectors / norms

    sync()
    start = perf_counter()
    dense, lexical = encode([r["embedding_text"] for r in rows], documents=True, sparse=sparse)
    dense = unit_normalize(dense)
    sync()
    build_ms = (perf_counter() - start) * 1000

    def search(query, eligible):
        if not eligible:
            return []
        vector, lex = encode([query], documents=False, sparse=sparse)
        scores = dict(zip(eligible, dense[eligible] @ unit_normalize(vector)[0]))
        dense_rank = _rank(eligible, scores)
        if sparse:
            query_weights = lex[0]
            sparse_scores = {i: sum(float(weight) * float(lexical[i].get(token, 0))
                                    for token, weight in query_weights.items()) for i in eligible}
            sparse_rank = _rank([i for i in eligible if sparse_scores[i] > 0], sparse_scores)
            dense_rank = _fusion(dense_rank, sparse_rank)
        return [rows[i]["chunk_id"] for i in dense_rank]

    active = [case for case in cases if case["positions"]]
    for case in active[:args.warmups]:
        search(case["query"], case["positions"])
    measurements = {case["id"]: [] for case in cases}
    rankings = {}
    rng = random.Random(args.seed)
    order = list(cases)
    for _ in range(args.repeats):
        rng.shuffle(order)
        for case in order:
            sync()
            start = perf_counter()
            ranking = search(case["query"], case["positions"])
            sync()
            elapsed = (perf_counter() - start) * 1000
            rankings.setdefault(case["id"], ranking)
            if case["positions"]:
                measurements[case["id"]].append(elapsed)
    details = [{key: case[key] for key in ("id", "category", "relevant_chunk_ids", "inappropriate_chunk_ids")}
               | {"eligible_chunk_ids": [rows[i]["chunk_id"] for i in case["positions"]],
                  "ranking": rankings[case["id"]], "latency_ms": measurements[case["id"]]}
               for case in cases]
    return {"overall": _metrics(details), "by_category": {
        group: _metrics([row for row in details if row["category"] == group])
        for group in sorted({row["category"] for row in details})},
        "corpus_encode_ms": build_ms, "details": details}


def _evaluate(args, rows, cases):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from FlagEmbedding import BGEM3FlagModel

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    e5 = SentenceTransformer(args.e5_model, device=args.device)
    e5.max_seq_length = args.max_length

    def encode_e5(texts, *, documents, sparse):
        prefix = "passage: " if documents else "query: "
        return e5.encode([prefix + text for text in texts], batch_size=args.batch_size,
                         normalize_embeddings=True, show_progress_bar=False), None

    a = _run(encode_e5, cases, rows, args, np, torch)
    del e5
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    bge = BGEM3FlagModel(args.bge_model, devices=[args.device], use_fp16=False)

    def encode_bge(texts, *, documents, sparse):
        result = bge.encode(texts, batch_size=args.batch_size, max_length=args.max_length,
                            return_dense=True, return_sparse=sparse, return_colbert_vecs=False)
        return result["dense_vecs"], result.get("lexical_weights")

    b = _run(encode_bge, cases, rows, args, np, torch)
    c = _run(encode_bge, cases, rows, args, np, torch, sparse=True)
    return {"A_e5_dense": a, "B_bge_dense": b, "C_bge_dense_sparse_rrf": c}, {
        name: version(name) for name in ("torch", "numpy", "sentence-transformers", "FlagEmbedding")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=SERVER_USAGE,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", type=Path, default=RAG / "data/patient_education_chunks_v3.json")
    parser.add_argument("--qrels", type=Path, default=HERE / "qrels_v1.json")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--internal-education-approved", action="store_true",
                        help="Confirm internal-only use of all 42 v3 chunks for this benchmark run")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--e5-model", default=MODEL_NAME)
    parser.add_argument("--bge-model", default="BAAI/bge-m3")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    try:
        document, corpus_hash = _read(args.chunks)
        evaluation, qrels_hash = _read(args.qrels)
        catalog, cases = _validate(document, evaluation)
        rows, approved_count = _benchmark_corpus(document, catalog, args.internal_education_approved)
        summary = {"pool_chunks": len(catalog), "benchmark_chunks": len(rows), "approved_chunks": approved_count,
                   "internal_education_approved": args.internal_education_approved,
                   "source_licensing_status": document.get("source_licensing_status"),
                   "medical_review_status": document.get("medical_review_status"),
                   "patient_release_enabled": False, "cases": len(cases),
                   "by_category": dict(Counter(case["category"] for case in cases)),
                   "answerable": sum(bool(case["relevant_chunk_ids"]) for case in cases)}
        if args.validate_only:
            print(json.dumps(summary, ensure_ascii=False))
            return
        if not rows:
            raise ValueError("No approved chunks. Benchmark blocked before model loading.")
        if args.out is None or args.out.exists():
            raise ValueError("Set --out to a new report file")
        if min(args.repeats, args.batch_size, args.max_length) < 1 or args.max_length > 512 or args.warmups < 0:
            raise ValueError("Invalid run configuration")
        runnable, omitted = [], []
        for case in cases:
            positions = _candidate_positions(case, rows)
            available = {rows[i]["chunk_id"] for i in positions}
            if set(case["relevant_chunk_ids"]) <= available:
                runnable.append(dict(case, positions=positions))
            else:
                omitted.append(case["id"])
        if not any(case["relevant_chunk_ids"] for case in runnable):
            raise ValueError("No answerable cases retain all approved gold chunks")
        scores, packages = _evaluate(args, rows, runnable)
        report = {"use": "offline_retrieval_benchmark_only", "patient_release_enabled": False,
                  "summary": summary, "qrels_sha256": qrels_hash, "chunks_sha256": corpus_hash,
                  "omitted_cases_missing_approved_gold": omitted, "packages": packages,
                  "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)}, "scores": scores}
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
