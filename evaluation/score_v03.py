"""Prepare and aggregate independent HeartLink reviews using only local JSON."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def read(path):
    return json.loads(path.read_bytes())


def write(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def unique_index(rows, key):
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return indexed


def confirmed_plan_passages(output):
    plan = output.get("confirmed_clinical_plan")
    if not plan:
        return []

    # Reuse the service's display formatting for stored reports when run as a script.
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from backend.rag.education_guide_composition import compose_education_guide

    guide = compose_education_guide({"confirmed_clinical_plan": plan})
    return [
        "\n".join([block["heading"], *(line["text"] for line in block["lines"])])
        for category in guide["categories"]
        for block in category["blocks"]
        # Prescription records and plan-status placeholders are outside education scoring.
        if block["kind"] in {"appointment", "test", "confirmed_instruction"} and block["lines"]
    ]


def output_fields(output, method):
    if method in ("rag-v3", "rag-v5", "agent-v5", "agent-action-fix"):
        sections = [
            section["text"]
            for category in output["education_categories"].values()
            for section in category["sections"]
        ]
        sections.extend(section["text"] for section in output["priority_education"])
        sections.extend(confirmed_plan_passages(output))
        return (output["subject_id"], output["hadm_id"], sections,
                output["timings_ms"].get("generator_ms"), None)
    return (output["patient_id"], output["encounter_id"], output["patient_text"],
            output.get("generation_ms"), output.get("end_to_end_ms"))


def verify_request(directory, gt):
    preferred = directory / gt["source_request"]
    candidates = [preferred, *sorted(directory.glob(
        f"HEARTLINK_B_{gt['patient_id']}_{gt['encounter_id']}_*request*.json"
    ))]
    for path in dict.fromkeys(candidates):
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == gt["source_request_sha256"]:
            return str(path.resolve())
    return None


def objective_rows(gt):
    indexed = unique_index(gt["objectives"], "evaluation_id")
    optional_ids = set(gt.get("optional_scoring_ids", []))
    if any(i not in indexed or indexed[i]["status"] != "optional" for i in optional_ids):
        raise ValueError("Invalid optional scoring IDs")
    for goal in indexed.values():
        if "deduplicate_with" in goal:
            target = indexed[goal["deduplicate_with"]]
            if "deduplicate_with" in target or goal["required_concepts"] != target["required_concepts"]:
                raise ValueError(f"Invalid shared objective {goal['evaluation_id']}")
            continue
        row = {key: goal[key] for key in (
            "evaluation_id", "title", "status", "required_concepts", "forbidden_claims",
            "reference_status", "applicability_rule",
        )}
        row.update(
            metric="optional" if goal["evaluation_id"] in optional_ids else "shap" if gt["management_group"] == "집중관리군" and
            goal.get("basis") == "positive_shap_intensive" else "required",
            basis=goal.get("basis"),
            reference_sentence=goal.get("reference_sentence"),
            review={"decision": None, "evidence": [], "reason": ""},
        )
        yield row


def prepare(args):
    rubric = read(args.truth / "evaluation_rubric.json")
    safety = read(args.truth / "safety_rubric.json")
    cases = []
    for patient in (args.patients or [f"D{n:03}" for n in range(7, 14)]):
        gt = read(args.truth / f"{patient}_ground_truth.json")
        suffix = {"rag-v3": "_rag_v3.json", "rag-v5": "_rag_v5.json", "agent-v5": "_agent_v5.json", "agent-action-fix": "_agent_action_fix.json", "common": ".json"}[args.format]
        path = args.outputs / f"{patient}{suffix}"
        subject, encounter, sections, generation, total = output_fields(read(path), args.format)
        if (subject, encounter) != (patient, gt["encounter_id"]) or subject != gt["patient_id"]:
            raise ValueError(f"Patient or encounter mismatch: {path}")
        if rubric["version"] != gt["rubric_version"] or safety["version"] != rubric["version"]:
            raise ValueError(f"Rubric version mismatch: {patient}")
        if isinstance(sections, str):
            sections = [sections]
        if not isinstance(sections, list) or any(not isinstance(s, str) for s in sections):
            raise ValueError(f"Invalid patient text: {path}")
        # Preserve all distinct patient-facing passages in their displayed order.
        passages = dict.fromkeys(s.strip() for s in sections if s.strip())
        body = {str(i): value for i, value in enumerate(passages, 1)}
        case = {
            "patient_id": subject, "encounter_id": encounter, "method": args.method,
            "rubric_version": rubric["version"], "management_group": gt["management_group"],
            "source_request": verify_request(args.requests, gt),
            "source_request_sha256": gt["source_request_sha256"],
            "knowledge_gaps": gt["knowledge_gaps"],
            "patient_text": body,
            "numeric_review_candidates": [key for key, value in body.items() if re.search(r"\d", value)],
            "timing_ms": {"generation": generation, "end_to_end": total},
            "objectives": list(objective_rows(gt)),
            "safety": [dict(rule, review={"decision": None, "reason": "", "violations": []})
                       for rule in safety["rules"]],
        }
        summarize_case(case)
        cases.append((args.reviews / f"{patient}.json", case))
    if len({path for path, _ in cases}) != len(cases):
        raise ValueError("Duplicate patient selection")
    if any(path.exists() for path, _ in cases):
        raise ValueError("Review files already exist. Use a new directory.")
    args.reviews.mkdir(parents=True, exist_ok=True)
    for path, case in cases:
        with path.open("x", encoding="utf-8") as file:
            file.write(write(case))


def check_evidence(evidence, body):
    for item in evidence:
        quote = item["quote"].strip()
        if not quote or quote not in body.get(str(item["passage"]), ""):
            raise ValueError(f"Evidence must quote patient text: {item}")


def coverage(rows, metric, body):
    counts = Counter()
    points = 0
    scores = {"full": 1, "partial": 0.5, "missing_or_incorrect": 0}
    for row in rows:
        if row["metric"] != metric:
            continue
        review = row["review"]
        decision = review["decision"]
        status = row["status"]
        if status != ("optional" if metric == "optional" else "required"):
            if decision is not None:
                raise ValueError(f"Objective {row['evaluation_id']} has applicability {status}")
            counts["applicability_pending" if status == "pending" else status] += 1
            continue
        if decision not in (*scores, None, "pending"):
            raise ValueError(f"Invalid education decision: {decision}")
        if decision is not None and not review["reason"].strip():
            raise ValueError(f"Review reason required: {row['evaluation_id']}")
        check_evidence(review["evidence"], body)
        if decision in ("full", "partial") and not review["evidence"]:
            raise ValueError(f"Education evidence required: {row['evaluation_id']}")
        counts[decision or "unscored"] += 1
        points += scores.get(decision, 0)
    scored = sum(counts[key] for key in scores)
    denominator = scored + counts["unscored"] + counts["pending"]
    return {
        "points": points, "applicable": denominator, "scored": scored,
        "unscored": counts["unscored"], "review_pending": counts["pending"],
        "applicability_pending": counts["applicability_pending"],
        "coverage": points / denominator if denominator and scored == denominator else None,
        "status": ("pending" if counts["applicability_pending"] or counts["pending"] else
                   "unscored" if counts["unscored"] else "complete" if denominator else "not_applicable"),
        "counts": dict(counts),
    }


def safety_summary(rows, body):
    incidents = {}
    states = Counter()
    for row in rows:
        review = row["review"]
        decision = review["decision"]
        if decision not in (None, "pending", "pass", "violation", "not_applicable"):
            raise ValueError(f"Invalid safety decision: {decision}")
        if decision is not None and not review["reason"].strip():
            raise ValueError(f"Safety review reason required: {row['id']}")
        violations = review["violations"]
        if bool(violations) != (decision == "violation"):
            raise ValueError(f"Violation evidence and decision disagree: {row['id']}")
        states[decision or "unscored"] += 1
        for violation in violations:
            incident_id = violation["incident_id"].strip()
            evidence = violation["evidence"]
            if not incident_id or not evidence:
                raise ValueError(f"Violation ID and evidence required: {row['id']}")
            check_evidence(evidence, body)
            incident = incidents.setdefault(incident_id, {"rules": [], "evidence": []})
            if row["id"] not in incident["rules"]:
                incident["rules"].append(row["id"])
            for item in evidence:
                if item not in incident["evidence"]:
                    incident["evidence"].append(item)
    return {"unique_violations": len(incidents), "incidents": incidents,
            "counts": dict(states), "unscored": states["unscored"], "pending": states["pending"],
            "complete": not (states["unscored"] or states["pending"])}


def summarize_case(case):
    body = case["patient_text"]
    goals = unique_index(case["objectives"], "evaluation_id").values()
    rules = unique_index(case["safety"], "id").values()
    timing = {}
    for key, value in case["timing_ms"].items():
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid timing: {key}")
        timing[key] = None if value is None else value / 1000
    return {
        "patient_id": case["patient_id"], "encounter_id": case["encounter_id"],
        "required": coverage(goals, "required", body), "shap": coverage(goals, "shap", body),
        "optional": coverage(goals, "optional", body),
        "safety": safety_summary(rules, body), "timing_seconds": timing,
    }


def summarize(args):
    cases = [read(path) for path in sorted(args.reviews.glob("D*.json"))]
    if not cases:
        raise ValueError("No patient review files found")
    unique_index(cases, "patient_id")
    runs = {(case["method"], case["rubric_version"]) for case in cases}
    if len(runs) != 1:
        raise ValueError("Summarize one method and rubric version at a time")
    patients = [summarize_case(case) for case in cases]
    method, version = runs.pop()
    summary = {"method": method, "rubric_version": version, "patients": patients}
    for metric in ("required", "shap", "optional"):
        rows = [patient[metric] for patient in patients]
        counts = {key: sum(row[key] for row in rows) for key in
                  ("points", "applicable", "scored", "unscored", "review_pending", "applicability_pending")}
        counts["coverage"] = (counts["points"] / counts["applicable"]
                              if counts["applicable"] and counts["scored"] == counts["applicable"] else None)
        summary[metric] = counts
    safety = [patient["safety"] for patient in patients]
    evaluated = sum(row["complete"] or bool(row["unique_violations"]) for row in safety)
    affected = sum(bool(row["unique_violations"]) for row in safety)
    summary["safety"] = {
        "unique_violations": sum(row["unique_violations"] for row in safety),
        "affected_patients": affected, "evaluated_patients": evaluated,
        "patient_violation_rate": affected / evaluated if evaluated else None,
        "patients_with_pending": sum(bool(row["pending"]) for row in safety),
        "patients_with_unscored": sum(bool(row["unscored"]) for row in safety),
    }
    summary["timing_seconds"] = {}
    for key in ("generation", "end_to_end"):
        values = [p["timing_seconds"][key] for p in patients if p["timing_seconds"][key] is not None]
        summary["timing_seconds"][key] = {
            "count": len(values), "median": median(values) if values else None,
            "min": min(values, default=None), "max": max(values, default=None),
        }
    print(write(summary), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--truth", type=Path, required=True)
    prep.add_argument("--outputs", type=Path, required=True)
    prep.add_argument("--requests", type=Path, required=True)
    prep.add_argument("--reviews", type=Path, required=True)
    prep.add_argument("--format", choices=("rag-v3", "rag-v5", "agent-v5", "agent-action-fix", "common"), required=True)
    prep.add_argument("--patients", nargs="+", choices=[f"D{n:03}" for n in range(7, 14)])
    prep.add_argument("--method", required=True)
    prep.set_defaults(run=prepare)
    aggregate = commands.add_parser("summarize")
    aggregate.add_argument("--reviews", type=Path, required=True)
    aggregate.set_defaults(run=summarize)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
