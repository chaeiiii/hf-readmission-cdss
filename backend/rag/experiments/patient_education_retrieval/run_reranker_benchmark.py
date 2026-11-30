"""Replay saved E5 and BGE-M3 Dense rankings and compare them with reranking."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import mean

from run_benchmark import HERE, RAG, _benchmark_corpus, _candidate_positions, _read, _validate


ARMS = ("A_e5_dense", "B_bge_dense")
CUTOFFS = (1, 2, 3)


def _load_replay(args):
    document, chunks_hash = _read(args.chunks)
    judgments, qrels_hash = _read(args.qrels)
    baseline, baseline_hash = _read(args.baseline)
    if (baseline.get("chunks_sha256") != chunks_hash or baseline.get("qrels_sha256") != qrels_hash
            or baseline.get("use") != "offline_retrieval_benchmark_only"
            or baseline.get("patient_release_enabled") is not False
            or baseline.get("summary", {}).get("internal_education_approved") is not True):
        raise ValueError("Baseline provenance does not match the internal corpus and judgments")
    catalog, cases = _validate(document, judgments)
    rows, approved_count = _benchmark_corpus(document, catalog, args.internal_education_approved)
    if not rows:
        raise ValueError("No approved chunks. Explicit internal education authorization is required.")
    if len(cases) != 37:
        raise ValueError("Expected all 37 original questions")

    rankings = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for detail in baseline["scores"][arm]["details"]:
            case_id = detail["id"]
            if case_id in rankings[arm]:
                raise ValueError(f"Duplicate baseline question: {arm} {case_id}")
            rankings[arm][case_id] = detail
        if set(rankings[arm]) != {case["id"] for case in cases}:
            raise ValueError(f"Unexpected baseline question set: {arm}")

    replay = []
    for case in cases:
        case_id = case["id"]
        eligible = [rows[i]["chunk_id"] for i in _candidate_positions(case, rows)]
        before = {}
        for arm in ARMS:
            detail = rankings[arm][case_id]
            rank = detail["ranking"]
            if (
                detail["eligible_chunk_ids"] != eligible
                or any(detail[key] != case[key] for key in
                       ("category", "relevant_chunk_ids", "inappropriate_chunk_ids"))
                or len(rank) != len(eligible)
                or set(rank) != set(eligible)
            ):
                raise ValueError(f"Baseline rankings or candidate filters differ: {arm} {case_id}")
            before[arm] = rank
        replay.append(dict(case, eligible=eligible, before=before))

    return rows, replay, {
        "chunks_sha256": chunks_hash, "qrels_sha256": qrels_hash, "baseline_sha256": baseline_hash,
        "internal_education_approved": args.internal_education_approved,
        "approved_chunks": approved_count, "benchmark_chunks": len(rows),
        "source_licensing_status": document.get("source_licensing_status"),
        "medical_review_status": document.get("medical_review_status"),
    }


def _metrics(cases, rankings):
    result = {}
    for k in CUTOFFS:
        hits, recalls = [], []
        slots = inappropriate = leaks = unjudged = floor = 0
        for case in cases:
            eligible = set(case["eligible"])
            top = set(rankings[case["id"]][:k])
            gold = set(case["relevant_chunk_ids"])
            negative = set(case["inappropriate_chunk_ids"])
            leakage = top - eligible
            bad = (top & negative) | leakage
            if gold:
                hits.append(bool(top & gold))
                recalls.append(len(top & gold) / len(gold))
            slots += len(top)
            inappropriate += len(bad)
            leaks += len(leakage)
            unjudged += len(top - bad - gold)
            floor += max(0, min(k, len(eligible)) - len(eligible - negative))
        result[f"top_{k}"] = {
            "hit_rate": mean(hits) if hits else None,
            "recall": mean(recalls) if recalls else None,
            "inappropriate_rate": inappropriate / slots if slots else None,
            "inappropriate_count": inappropriate, "returned_count": slots,
            "filter_leak_count": leaks, "unjudged_count": unjudged,
            "minimum_inappropriate_count_without_abstention": floor,
        }
    return result


def _compare(replay, after=None):
    arms = {}
    groups = {case["category"] for case in replay}
    for arm in ARMS:
        before = {case["id"]: case["before"][arm] for case in replay}
        current = {"before": _metrics(replay, before)}
        if after is not None:
            changes = {}
            new = after[arm]
            metrics = _metrics(replay, new)
            for k in metrics:
                changes[k] = {
                    field: metrics[k][field] - current["before"][k][field]
                    for field in ("hit_rate", "recall", "inappropriate_rate")
                    if metrics[k][field] is not None and current["before"][k][field] is not None
                }
            current.update(after=metrics, delta=changes, by_category={
                group: {stage: _metrics([case for case in replay if case["category"] == group], ranks)
                        for stage, ranks in (("before", before), ("after", new))}
                for group in sorted(groups)
            })
        arms[arm] = current
    return arms


def _score_replay(replay, rows, score_pairs):
    text_by_id = {row["chunk_id"]: row["embedding_text"] for row in rows}
    after = {arm: {} for arm in ARMS}
    details = []
    for case in replay:
        eligible = case["eligible"]
        scores = {}
        if eligible:
            pairs = [[case["query"], text_by_id[kid]] for kid in eligible]
            values = score_pairs(pairs)
            if isinstance(values, (int, float)) or getattr(values, "ndim", None) == 0:
                values = [values]
            values = [float(score) for score in values]
            if len(values) != len(eligible) or not all(math.isfinite(score) for score in values):
                raise ValueError(f"Invalid reranker scores: {case['id']}")
            scores = dict(zip(eligible, values))
        for arm in ARMS:
            # Stable sorting only uses Dense order to break exact reranker ties.
            after[arm][case["id"]] = sorted(case["before"][arm], key=lambda kid: -scores[kid])
        details.append({
            "id": case["id"], "eligible_chunk_ids": eligible, "scores": scores, "before": case["before"],
            "after": {arm: after[arm][case["id"]] for arm in ARMS},
        })
    return after, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=RAG / "data/patient_education_chunks_v3.json")
    parser.add_argument("--qrels", type=Path, default=HERE / "qrels_v1.json")
    parser.add_argument("--baseline", type=Path, default=HERE / "patient_education_retrieval_results.json")
    parser.add_argument("--internal-education-approved", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        rows, replay, provenance = _load_replay(args)
        summary = {"cases": len(replay), "candidate_counts": dict(Counter(len(case["eligible"]) for case in replay))}
        if args.validate_only:
            print(json.dumps({"summary": summary, "baseline": _compare(replay)}, ensure_ascii=False))
            return
        if args.out is None or args.out.exists() or args.batch_size < 1 or args.max_length < 1:
            raise ValueError("Set --out to a new report file and use positive batch-size and max-length")

        import torch
        from FlagEmbedding import FlagReranker

        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        model = FlagReranker(args.model, use_fp16=False, devices=[args.device])
        after, details = _score_replay(replay, rows, lambda pairs: model.compute_score(
            pairs, batch_size=args.batch_size, max_length=args.max_length, normalize=False))
        report = {
            "use": "offline_reranker_benchmark_only", "patient_release_enabled": False, "provenance": provenance,
            "summary": summary, "model": args.model, "device": args.device,
            "batch_size": args.batch_size, "max_length": args.max_length,
            "packages": {name: version(name) for name in ("torch", "FlagEmbedding")},
            "scores": _compare(replay, after), "details": details,
        }
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
