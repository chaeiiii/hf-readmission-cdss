"""Select offline education goals before module selection; never create clinical facts."""

import json
from pathlib import Path

if __package__:
    from .education_planner import (DEFAULT_MODULES, FEATURE_KNOWLEDGE, _module_confirmation_groups,
        SHAP_EMPHASIS, _clinical_features, _normalized, _requirements, _shap_concept, _unmet_groups,
        _education_module_allowed, _education_knowledge_allowed)
else:
    from education_planner import (DEFAULT_MODULES, FEATURE_KNOWLEDGE, _module_confirmation_groups,
        SHAP_EMPHASIS, _clinical_features, _normalized, _requirements, _shap_concept, _unmet_groups,
        _education_module_allowed, _education_knowledge_allowed)


PERFORMED_TEST_KNOWLEDGE = {
    "creatinine": ("serum_creatinine", "KN_059"), "bun": ("bun", "KN_060"),
    "egfr": ("egfr", "KN_061"), "sodium": ("serum_sodium", "KN_062"),
    "potassium": ("serum_potassium", "KN_063"), "albumin": ("serum_albumin", "KN_064"),
}


def _concept(feature):
    name = _normalized(feature)
    base = name.rsplit("_", 1)[0] if name.endswith(("_first", "_last")) else name
    if base in PERFORMED_TEST_KNOWLEDGE:
        return base
    for concept, (code, _) in PERFORMED_TEST_KNOWLEDGE.items():
        if base == code:
            return concept
    return _shap_concept(name)


class EducationGoalPlanner:
    def __init__(self, modules_path=DEFAULT_MODULES, *, modules=None, knowledge=None):
        if modules is None or knowledge is None:
            document = json.loads(Path(modules_path).read_text(encoding="utf-8-sig"))
            modules = document["modules"]
            knowledge = {item["id"]: item for item in document["knowledge_items"]}
        self.modules = {module["id"]: module for module in modules}
        self.knowledge = knowledge

    def plan(self, facts, data, *, patient=None, shap_top_features=(), risk_policy):
        """Propose goals from observed/confirmed context, with SHAP for intensive care only."""
        goals = {}
        clinical = _clinical_features(patient or {})
        prior = (patient or {}).get("prior_admissions")
        if isinstance(prior, dict):
            for days in (30, 90, 365):
                value = prior.get(f"count_{days}d")
                if type(value) is int and value > 0:
                    clinical.append(f"prior_admission_count_{days}d")
        observed = {_concept(feature) for feature in clinical
                    if _concept(feature) in PERFORMED_TEST_KNOWLEDGE}

        def goal(gid, mid, path, kids):
            kids = [kid for kid in kids
                    if _education_knowledge_allowed(self.knowledge[kid])]
            if gid not in goals:
                goals[gid] = {"goal_id": gid, "module_id": mid, "path": path,
                    "title": self.modules[mid]["title"] if mid else "Unsupported education goal",
                    "sources": [], "features": [], "candidate_knowledge_ids": list(dict.fromkeys(kids)),
                    "status": "proposed", "patient_release_enabled": False}
            return goals[gid]

        def trigger(row, source, feature=None):
            if source not in row["sources"]:
                row["sources"].append(source)
            item = {"source": source, "feature": feature}
            if feature is not None and item not in row["features"]:
                row["features"].append(item)

        # Confirmed curriculum and patient-specific objectives are selected before
        # the existing module/knowledge gates resolve them. Baseline holds survive.
        for mid, module in self.modules.items():
            if not _education_module_allowed(mid):
                continue
            gates = (*_requirements(module["applicability"]), *_module_confirmation_groups(module))
            if ((module["required_in_baseline_plan"] and facts.get("confirmed_heart_failure") is True)
                    or not _unmet_groups(facts, gates)):
                linkage = module["v4_knowledge_linkage"]
                kids = linkage["direct_lookup_candidate_knowledge_ids"] + linkage["rag_detail_candidate_knowledge_ids"]
                trigger(goal(f"GOAL_{mid}", mid, "confirmed_context", kids), "clinical")

        sources = [("clinical", clinical)]
        if risk_policy["intensive"]["active"]:
            sources.append(("shap", list(dict.fromkeys(shap_top_features or ()))))
        shap_order = {}
        for source, features in sources:
            for feature in features:
                concept = _concept(feature)
                if concept in observed:
                    code, kid = PERFORMED_TEST_KNOWLEDGE[concept]
                    row = goal(f"GOAL_PERFORMED_{kid}", "EDU_08c", "performed_test_explanation", [kid])
                    row["observed_test_codes"] = [code]
                    row["title"] = self.knowledge[kid]["title"]
                    targets = [row]
                elif concept in SHAP_EMPHASIS:
                    targets = []
                    for mid in SHAP_EMPHASIS[concept]:
                        if not _education_module_allowed(mid):
                            continue
                        linkage = self.modules[mid]["v4_knowledge_linkage"]
                        kids = linkage["direct_lookup_candidate_knowledge_ids"] + linkage["rag_detail_candidate_knowledge_ids"]
                        kids = [kid for kid in kids if concept not in FEATURE_KNOWLEDGE
                                or kid in FEATURE_KNOWLEDGE[concept]]
                        targets.append(goal(f"GOAL_{mid}", mid, "confirmed_context", kids))
                else:
                    # No extrapolated diagnosis or generic replacement evidence.
                    name = _normalized(feature)
                    base = name.rsplit("_", 1)[0] if name.endswith(("_first", "_last")) else name
                    row = goal(f"GOAL_UNSUPPORTED_{base}", None, "unsupported", [])
                    row.update(status="withheld", reason="no_existing_education_mapping",
                        hold_category="clinician_confirmation_required" if name.startswith(("has_", "rx_")) else "evidence_gap")
                    targets = [row]
                for row in targets:
                    trigger(row, source, feature)
                    if source == "shap":
                        shap_order.setdefault(row["goal_id"], len(shap_order))

        if observed & {"creatinine", "bun"} and observed & {"sodium", "potassium"}:
            row = goal("GOAL_PERFORMED_KN_065", "EDU_08c", "performed_test_explanation", ["KN_065"])
            row.update(title=self.knowledge["KN_065"]["title"],
                       observed_test_codes=sorted(PERFORMED_TEST_KNOWLEDGE[c][0] for c in observed),
                       scope="observed_components_only_no_panel_or_schedule_inferred")
            trigger(row, "clinical")
        order = sorted(goals, key=lambda gid: shap_order.get(gid, len(shap_order)))
        return {"goals": list(goals.values()), "priority_order": order,
                "status": "offline_goals_only", "runtime_use_enabled": False, "patient_release_enabled": False}

    def resolve(self, plan, facts, selected, excluded):
        """Link each goal to existing gated KN candidates, retaining all review holds."""
        by_id = {row["module_id"]: row for row in selected}
        exclusions = {row["module_id"]: row for row in excluded}
        for row in plan["goals"]:
            row["evidence_links"] = []
            if row["path"] == "unsupported":
                continue
            selected_module = by_id.get(row["module_id"])
            if row["path"] == "performed_test_explanation":
                # Observation supports a candidate explanation only. It does not
                # satisfy confirmed test plans or alter catalog applicability.
                kids = row["candidate_knowledge_ids"] if facts.get("confirmed_heart_failure") is True else []
                selected_module = selected_module or {}
                eligible = set(selected_module.get("direct_candidate_ids", []))
                if selected_module.get("rag_allowed_by_module_policy") is True:
                    rag_ids = set(selected_module["rag_candidate_ids"])
                    eligible.update(link["knowledge_id"]
                        for objective in selected_module.get("evidence_objectives", [])
                        for link in objective["candidates"]
                        if link["knowledge_id"] in rag_ids and link["applicable"]
                        and link["lookup_mode"] == "rag_detail"
                        and not link.get("review_hold_reason")
                        and link.get("render_mode") not in {"shared_ref", "withheld"})
                if kids and all(kid in eligible for kid in kids):
                    row.update(status="candidate", knowledge_ids=kids)
                    row["evidence_links"] = [{"knowledge_id": kid,
                        "evidence_refs": self.knowledge[kid].get("evidence_refs", []),
                        "status": "withheld", "reason": "evidence_validation_required",
                        "runtime_use_enabled": False, "patient_release_enabled": False} for kid in kids]
                    continue
                row.update(status="withheld", hold_category="evidence_gap" if kids else "clinician_confirmation_required",
                           reason="evidence_validation_required" if kids else "confirmed_heart_failure_required")
            elif selected_module is None:
                missing = exclusions[row["module_id"]]
                row.update(status="withheld", reason=missing["reason"], hold_category="clinician_confirmation_required",
                    unmet_condition_groups=missing["unmet_condition_groups"],
                    missing_confirmations=missing["missing_confirmations"], missing_slots=missing["missing_slots"])
                kids = row["candidate_knowledge_ids"]
            else:
                eligible = selected_module["direct_candidate_ids"] + selected_module["rag_candidate_ids"]
                if "evidence_objectives" in selected_module:
                    applicable = {link["knowledge_id"] for objective in selected_module["evidence_objectives"]
                                  for link in objective["candidates"] if link["applicable"]
                                  and not link.get("review_hold_reason") and link.get("render_mode") != "withheld"}
                    eligible = [kid for kid in eligible if kid in applicable]
                kids = [kid for kid in row["candidate_knowledge_ids"] if kid in eligible]
                if kids or selected_module["available_slots"]:
                    row["status"] = "candidate"
                else:
                    row.update(status="withheld", reason="no_applicable_existing_knowledge", hold_category="evidence_gap")
            row["knowledge_ids"] = kids
            for kid in kids:
                item = self.knowledge[kid]
                row["evidence_links"].append({"knowledge_id": kid, "evidence_refs": item.get("evidence_refs", []),
                    "existing_applicability": item["applicability"],
                    "unmet_condition_groups": _unmet_groups(facts, _requirements(item["applicability"])),
                    "status": "withheld", "reason": row.get("reason", "evidence_validation_required"),
                    "runtime_use_enabled": False, "patient_release_enabled": False})
        return plan
