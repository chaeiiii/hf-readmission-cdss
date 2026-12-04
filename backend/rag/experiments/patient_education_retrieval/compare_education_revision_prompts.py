"""Compare revision prompts with existing, signed synthetic guide versions."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from backend.rag import education_api as api
from backend.rag.education_revision import _target_origin, apply_education_revision, build_revision_candidate
from backend.rag.education_revision_state import verify_revision_state


VARIANTS = ("legacy", "intent")


class TimedModel:
    def __init__(self, client, *, capture_body=False):
        self.client = client
        self.capture_body = capture_body
        self.body = None
        self.calls = 0
        self.elapsed_ms = 0

    def generate(self, prompt):
        self.calls += 1
        start = perf_counter()
        try:
            raw = self.client.generate(prompt)
        finally:
            self.elapsed_ms += (perf_counter() - start) * 1000
        if self.capture_body:
            try:
                payload = json.loads(raw)
            except (ValueError, TypeError):
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("body"), str):
                self.body = payload["body"]
        return raw


def component_body(draft, origin):
    section = next(row for row in draft["sections"] if row["module_id"] == origin["module_id"])
    return section["components"][origin["component_index"]]["body"]


def compare_variant(variant, client, state, target, origin, *, full_review, instruction, binding, prepared):
    writer = TimedModel(client, capture_body=True)
    reviewer = TimedModel(client)
    generator = api.ExperimentGenerator(prepared["builder"], None)
    args = {"mode": "ai", "prompt_variant": variant, "instruction": instruction, "llm": writer,
            "binding": binding, "context": prepared["ready"], "generator": generator}
    start = perf_counter()
    try:
        if full_review:
            result = apply_education_revision(state, target, semantic_llm=reviewer, plan=prepared["plan"],
                                              withheld_modules=prepared["withheld"], **args)
            draft = result["revision_state"]["payload"]["draft"] if result["status"] == "accepted" else None
        else:
            result = build_revision_candidate(state, target, **args)
            draft = result["draft"]
        status, reason = result["status"], result.get("reason")
        after = component_body(draft, origin) if draft else writer.body
    except ValueError as exc:
        status, reason, after = "rejected", str(exc), writer.body
    except Exception as exc:
        status, reason, after = "rejected", type(exc).__name__, writer.body

    return {"variant": variant, "status": status, "reason": reason, "after": after,
            "validation_status": ("full_passed" if status == "accepted" else "full_not_passed") if full_review else
                                 ("component_checks_passed" if status == "pending_review" else "candidate_rejected"),
            "request_fulfilled": None,
            "llm_calls": writer.calls + reviewer.calls, "generation_calls": writer.calls,
            "reviewer_calls": reviewer.calls, "llm_elapsed_ms": writer.elapsed_ms + reviewer.elapsed_ms,
            "elapsed_ms": (perf_counter() - start) * 1000}


def compare_case(case, folder, client, *, full_review=False, reverse=False):
    state_file = folder / case["request_file"]
    start = perf_counter()
    try:
        request = json.loads(state_file.read_text(encoding="utf-8-sig"))
        state, target = request["revision_state"], request["target"]
        inputs = api.adapt_education_input(api.adapt_s5_payload(request["generation_request"]))
        permissions = api.check_configuration()
        guide_id = state["payload"]["guide_id"]
        if not isinstance(guide_id, str) or not guide_id.strip():
            raise ValueError("revision_guide_binding_required")
        binding = api._revision_binding(inputs, permissions.artifacts, request["base_version"], guide_id)
        payload = verify_revision_state(state, **binding)
        origin = _target_origin(payload["edit_map"], target)
        if origin["method"] != case["method"]:
            raise ValueError("revision_case_method_mismatch")
        before = component_body(payload["draft"], origin)
        prepared = api.prepare_education_inputs(*inputs, modules=api.DEFAULT_MODULES, chunks_path=api.BGE_INPUT,
                                                index=api.BGE_INTERNAL_OUTPUT, permission_path=api.PERMISSION_PATH,
                                                device=api.DEVICE)
        fresh = prepared["permissions"]
        if fresh.scope != permissions.scope or fresh.artifacts != permissions.artifacts:
            raise ValueError("revision_artifact_or_scope_changed")
    except Exception as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        return {"case_id": case["case_id"], "domain": case["domain"], "method": case["method"],
                "instruction": case["instruction"], "before": None,
                "preparation_ms": (perf_counter() - start) * 1000,
                "results": [{"variant": variant, "status": "rejected", "reason": reason, "after": None,
                             "validation_status": "not_run", "request_fulfilled": None, "llm_calls": 0,
                             "generation_calls": 0, "reviewer_calls": 0, "llm_elapsed_ms": 0, "elapsed_ms": 0}
                            for variant in VARIANTS]}
    preparation_ms = (perf_counter() - start) * 1000
    order = reversed(VARIANTS) if reverse else VARIANTS
    rows = [compare_variant(variant, client, state, target, origin, full_review=full_review,
                            instruction=case["instruction"], binding=binding, prepared=prepared) for variant in order]
    return {"case_id": case["case_id"], "domain": case["domain"], "method": case["method"],
            "instruction": case["instruction"], "before": before, "preparation_ms": preparation_ms,
            "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--full-review", action="store_true", help="Also run baseline and candidate Reviewer")
    parser.add_argument("--case", action="append", help="Run selected case IDs only")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new file")
    cases = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.case:
        chosen = set(args.case)
        cases = [case for case in cases if case["case_id"] in chosen]
        if {case["case_id"] for case in cases} != chosen:
            parser.error("Unknown case ID")
    ids = [case["case_id"] for case in cases]
    if not ids or len(ids) != len(set(ids)):
        parser.error("Expected at least one case and unique case IDs")
    client = api.OllamaClient(model=api.MODEL)
    reports = [compare_case(case, args.manifest.parent, client, full_review=args.full_review, reverse=bool(i % 2))
               for i, case in enumerate(cases)]
    by_variant = {variant: [row for case in reports for row in case["results"] if row["variant"] == variant]
                  for variant in VARIANTS}
    summary = {variant: {"statuses": dict(Counter(row["status"] for row in rows)),
                         "rejection_reasons": dict(Counter(row["reason"] for row in rows if row["reason"])),
                         "llm_calls": sum(row["llm_calls"] for row in rows)}
               for variant, rows in by_variant.items()}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump({"model": api.MODEL, "full_review": args.full_review,
                   "summary": summary, "cases": reports}, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
