"""Prepare clinical evidence requirements and queries without running a search."""

import argparse
import json
from pathlib import Path

if __package__:
    from .education_context_builder import EducationContextBuilder
    from .education_planner import DEFAULT_MODULES, EducationPlanner, _goal_objectives
else:
    from education_context_builder import EducationContextBuilder
    from education_planner import DEFAULT_MODULES, EducationPlanner, _goal_objectives


CODE_ONLY = {"EDU_02b", "EDU_08a"}
TEST_PURPOSES = {
    "serum_creatinine": "KN_059", "bun": "KN_060", "egfr": "KN_061",
    "serum_sodium": "KN_062", "serum_potassium": "KN_063", "serum_albumin": "KN_064",
    "cmp": "KN_065", "uacr": "KN_066", "digoxin_level": "KN_013",
}
RENAL_MARKERS = {"bun", "serum_creatinine"}
ELECTROLYTES = {"serum_sodium", "serum_potassium"}
CASE_DIR = Path(__file__).resolve().parent / "experiments" / "patient_education_retrieval" / "fixtures"

# Owned by the education workflow. These are distinct curriculum objectives,
# not expected document rankings and not search candidate filters.
TOPIC_QUESTIONS = {
    "KN_038": "박출률이 낮은 유형 설명을 돕기 위해 박출률의 뜻을 어떻게 쉽게 설명할 수 있나요?",
    "KN_040": "확정 식이 지침을 따르면서 조리나 외식 때 저염식을 실천할 방법 한 가지는 무엇인가요?",
    "KN_043": "이미 허용된 신체활동을 할 때 준비나 환경에 관한 실천 방법 한 가지는 무엇인가요?",
    "KN_053": "개별 식이 지침에 맞는 김치나 된장 조리 예시 한 가지는 무엇인가요?",
    "KN_079": "요리가 어려운 경우 확정 식사 지침에 맞춰 어떤 도움을 요청할 수 있나요?",
    "KN_080": "이미 허용된 활동을 일상에서 꾸준히 이어 가는 방법 한 가지는 무엇인가요?",
    "KN_013": "예정된 디곡신 혈중 농도 검사는 무엇을 확인하나요?",
    "KN_041": "확인된 신장 관련 식사 지침에서 칼륨이 든 식품은 어떻게 확인하나요?",
    "KN_065": "크레아티닌·BUN 같은 신장기능 지표와 나트륨·칼륨 같은 전해질 검사는 무엇을 각각 확인하나요?",
}

MEDICATION_QUESTIONS = {
    "general_side_effect_counseling": "퇴원약 복용 뒤 불편함이 생겼을 때 무엇을 의료진에게 알려야 하나요?",
    "medication_overview": "심부전 퇴원약은 약물군에 따라 증상 완화와 심부전 악화 예방에 어떤 역할을 하나요?",
    "acei_arb_purpose": "심부전 치료에서 퇴원 처방에 포함된 ACE 억제제 또는 ARB는 어떤 역할을 하나요?",
    "arni_purpose": "심부전 치료에서 사쿠비트릴·발사르탄(ARNI)은 어떤 역할을 하나요?",
    "beta_blocker_purpose": "심부전 치료에서 베타차단제는 심장 박동과 심장 부담에 어떤 역할을 하나요?",
    "mra_purpose": "심부전 치료에서 MRA는 알도스테론의 작용에 어떤 영향을 주나요?",
    "sglt2_purpose": "퇴원 처방에 포함된 SGLT2 억제제는 심부전 치료에서 어떤 역할을 하나요?",
    "diuretic_purpose": "심부전 치료에서 이뇨제는 몸에 쌓인 물과 나트륨을 줄이는 데 어떤 역할을 하나요?",
    "digoxin_monitoring": "디곡신 복용 중 혈중 농도를 확인하는 목적과 상담할 이상 증상은 무엇인가요?",
    "diuretic_electrolytes": "확인된 이뇨제 복용에 관한 칼륨·마그네슘 관찰 교육은 무엇인가요?",
    "acei_cough": "ACE 억제제 복용 중 마른기침이 계속되면 어떻게 상담하나요?",
    "raas_potassium_monitoring": "해당 퇴원 심부전 약을 복용할 때 칼륨 변화를 확인하는 이유는 무엇인가요?",
    "postural_dizziness": "퇴원약 복용 중 자세를 바꿀 때 어지러움이 나타나면 어떤 주의가 필요한가요?",
    "diuretic_dehydration": "이뇨제 과량 복용으로 생길 수 있는 탈수나 체중 변화와 관련해 무엇을 살피나요?",
    "sglt2_infection": "당뇨를 동반한 SGLT2 억제제 복용 환자는 생식기 감염이 의심될 때 어떻게 상담하나요?",
    "slow_pulse": "처방된 약 복용 중 맥박이 느려질 때 함께 나타날 수 있는 증상은 무엇인가요?",
    "sglt2_hf_indication": "당뇨가 없어도 심부전 치료 목적으로 SGLT2 억제제를 처방하는 이유는 무엇인가요?",
    "empagliflozin_kidney_monitoring": "엠파글리플로진 복용 중 예정된 신장기능과 체액 상태 확인의 목적은 무엇인가요?",
    "empagliflozin_volume_loss": "엠파글리플로진 복용 중 구토나 설사로 수분을 잃을 때 어떻게 상담하나요?",
}


def _load_object(path):
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return document


def load_fixture_inputs(directory=CASE_DIR, fixture_id="DEMO-001", *, extended=False):
    if not isinstance(fixture_id, str) or not fixture_id or Path(fixture_id).name != fixture_id:
        raise ValueError("Expected a fixture basename")
    directory = Path(directory)
    discharge_suffix = "confirmed_discharge_plan_extended" if extended else "confirmed_discharge_plan"
    return tuple(_load_object(directory / f"{fixture_id}_{suffix}.json")
                 for suffix in ("patient_response", "prediction_response", discharge_suffix))


def _shap_topics(prediction):
    if prediction.get("shap_status") != "computed":
        return []
    features = prediction.get("top_features")
    if not isinstance(features, list):
        raise ValueError("Expected a list of computed SHAP features")
    topics = []
    for row in features:
        if not isinstance(row, dict) or not isinstance(row.get("feature"), str):
            raise ValueError("Expected a SHAP feature name")
        # Explicitly missing measurements cannot drive education. Keep legacy name-only rows.
        if "value" in row and row["value"] is None:
            continue
        feature = row["feature"].strip().casefold()
        if feature not in topics:
            topics.append(feature)
    return topics


def _confirmed_tests(data):
    tests = data.get("confirmed_followup_tests")
    if tests is None:
        return []
    if not isinstance(tests, list) or any(not isinstance(test, dict) or not isinstance(test.get("code"), str)
                                          or not test["code"].strip() for test in tests):
        raise ValueError("Confirmed follow-up tests require non-empty codes")
    return list(dict.fromkeys(test["code"].strip().casefold() for test in tests))


def _medication_coverage(selected, catalog):
    direct = selected["direct_candidate_ids"]
    rag = selected["rag_candidate_ids"]
    requirements, queries = list(direct), []
    direct_topics = {catalog[kid].get("medication_education_topic") for kid in direct}
    groups = {}
    for kid in rag:
        topic = catalog[kid].get("medication_education_topic")
        if topic not in direct_topics or topic is None:
            groups.setdefault(topic, []).append(kid)
    for topic, ids in groups.items():
        requirements.extend(ids)
        if topic in MEDICATION_QUESTIONS and len(ids) <= 2:
            queries.append({"topic": topic, "query": MEDICATION_QUESTIONS[topic], "required_evidence_ids": ids})
    if queries and selected["rag_allowed_by_module_policy"]:
        return "rag_needed_if_approved", requirements, queries, []
    if requirements and set(requirements) <= set(direct):
        return "direct_sufficient_if_approved", requirements, [], []
    return "review_required", requirements, [], []


def _coverage(selected, facts, test_codes, catalog):
    mid = selected["module_id"]
    direct = selected["direct_candidate_ids"]
    rag = selected["rag_candidate_ids"]
    requirements, questions, uncovered = list(direct), [], []
    if mid in CODE_ONLY:
        status = "confirmed_data_only" if selected["available_slots"] else "review_required"
        return status, [], [], []
    if mid == "EDU_02c":
        return _medication_coverage(selected, catalog)

    if mid == "EDU_08c":
        requirements = []
        for code in test_codes:
            kid = TEST_PURPOSES.get(code)
            if kid in direct or kid in rag:
                requirements.append(kid)
                if kid in rag:
                    questions.append(TOPIC_QUESTIONS[kid])
            else:
                uncovered.append(code)
        if RENAL_MARKERS.intersection(test_codes) and ELECTROLYTES.intersection(test_codes) and "KN_065" in rag:
            requirements.append("KN_065")
            questions.append(TOPIC_QUESTIONS["KN_065"])
    elif mid == "EDU_09a":
        renal_tests = [name for code, name in (("egfr", "eGFR"), ("uacr", "소변 알부민/크레아티닌 검사"))
                       if code in test_codes]
        if renal_tests and "KN_025" in rag:
            requirements.append("KN_025")
            questions.append(f"확정된 {'·'.join(renal_tests)} 결과와 이전 결과의 변화를 의료진에게 어떻게 물어보나요?")
        elif not direct:
            return "review_required", [], [], []
    elif mid == "EDU_05b" and facts.get("confirmed_individual_potassium_diet_plan") is True and "KN_041" in rag:
        requirements.append("KN_041")
        questions.append(TOPIC_QUESTIONS["KN_041"])
    elif not direct and rag:
        requirements = rag
        if selected["rag_allowed_by_module_policy"]:
            topics = "·".join(catalog[kid]["title"] for kid in rag)
            questions.append(f"확정된 환자 상황에 적용되는 {topics} 교육에서 무엇을 설명해야 하나요?")

    requirements = list(dict.fromkeys(requirements))
    questions = list(dict.fromkeys(questions))
    if questions and selected["rag_allowed_by_module_policy"] and not uncovered:
        return "rag_needed_if_approved", requirements, questions, uncovered
    if requirements and set(requirements) <= set(direct) and not uncovered:
        return "direct_sufficient_if_approved", requirements, [], uncovered
    return "review_required", requirements, [], uncovered


def _objective_coverage(selected, tests, catalog):
    mid = selected["module_id"]
    requirements, queries, covered_tests = [], [], set()
    for objective in selected["evidence_objectives"]:
        candidates = [link for link in objective["candidates"] if link["applicable"]]
        if objective["kind"] == "fixed_required":
            requirements.extend(link["knowledge_id"] for link in candidates)
        if objective["kind"] != "optional":
            for link in candidates:
                covered_tests.update(link["confirmed_test_codes"])
        topics = []
        for link in candidates:
            if (link["lookup_mode"] != "rag_detail" or link.get("render_mode") == "shared_ref"
                    or link.get("review_hold_reason") or link.get("render_mode") == "withheld"):
                continue
            kid = link["knowledge_id"]
            item = catalog[kid]
            question = (MEDICATION_QUESTIONS.get(item.get("medication_education_topic"))
                        if mid == "EDU_02c" else TOPIC_QUESTIONS.get(kid))
            topics.append(question or f"확정된 환자 상황에서 {item['title']}을 어떻게 설명하나요?")
        if topics and selected["rag_allowed_by_module_policy"]:
            queries.append({"objective_id": objective["objective_id"],
                            "query": " ".join(dict.fromkeys(topics))})
    uncovered = [code for code in tests if code not in covered_tests] if mid == "EDU_08c" else []
    return ("review_required" if uncovered else "objective_based",
            list(dict.fromkeys(requirements)), queries, uncovered)

class EducationEvidencePlanner:
    def __init__(self, modules_path=DEFAULT_MODULES):
        self.modules_path = modules_path
        self.planner = EducationPlanner(modules_path)

    def plan(self, confirmed_facts, confirmed_data, *, shap_top_features=(), prediction=None, patient=None):
        if not isinstance(confirmed_facts, dict) or not isinstance(confirmed_data, dict):
            raise ValueError("Expected confirmed_facts and confirmed_data objects")
        tests = [] if confirmed_facts.get("confirmed_followup_tests") is False else _confirmed_tests(confirmed_data)
        education_plan = self.planner.plan(confirmed_facts, confirmed_data, shap_top_features=shap_top_features,
                                          prediction=prediction, patient=patient)
        modules, requirements, queries = [], {}, {}
        selected_ids = {row["module_id"] for row in education_plan["selected"]}
        catalog_modules = {row["id"]: row for row in self.planner.modules}
        for row in education_plan["selected"]:
            mid = row["module_id"]
            focus = education_plan["goal_plan"].get("focus_knowledge_ids", {}).get(mid, [])
            if "evidence_objectives" in row:
                row = dict(row, evidence_objectives=_goal_objectives(row["evidence_objectives"], focus))
            objective_based = "evidence_objectives" in row
            if objective_based:
                route, ids, questions, uncovered = _objective_coverage(row, tests, self.planner.knowledge)
            else:
                route, ids, questions, uncovered = _coverage(row, confirmed_facts, tests, self.planner.knowledge)
            goal_ids = [kid for kid in row.get("goal_evidence_ids", [])
                        if kid in row["direct_candidate_ids"] + row["rag_candidate_ids"]]
            ids = list(dict.fromkeys(ids + goal_ids))
            rag_goals = [kid for kid in goal_ids if kid in row["rag_candidate_ids"]]
            if rag_goals and not objective_based and row["rag_allowed_by_module_policy"]:
                questions.append(" ".join(self.planner.knowledge[kid]["title"] for kid in rag_goals))
                route = "rag_needed_if_approved"
            if ids:
                requirements[mid] = ids
            if questions:
                queries[mid] = questions if objective_based or mid == "EDU_02c" else " ".join(questions)
            modules.append({
                "module_id": mid, "route": route, "required_evidence_ids": ids,
                "missing_slots": row["missing_slots"], "uncovered_test_codes": uncovered,
                "shared_module_ids": [key for key in catalog_modules[mid]["shared_module_ids"] if key in selected_ids],
            })
            if objective_based:
                modules[-1]["evidence_objectives"] = row["evidence_objectives"]
        return {
            "education_plan": education_plan, "modules": modules,
            "goal_evidence": {goal["goal_id"]: goal["evidence_links"]
                              for goal in education_plan["goal_plan"]["goals"]},
            "required_evidence": requirements, "queries": queries,
            "patient_release_enabled": False,
        }

    def plan_fixture(self, directory=CASE_DIR, fixture_id="DEMO-001", *, extended=False):
        inputs = load_fixture_inputs(directory, fixture_id, extended=extended)
        return self.plan_inputs(*inputs, expected_subject_id=fixture_id)

    def plan_inputs(self, patient: dict, prediction: dict, discharge: dict, *, expected_subject_id=None):
        """Plan from the three existing synthetic fixture payloads without loading patient files."""
        documents = (patient, prediction, discharge)
        if any(not isinstance(document, dict) for document in documents):
            raise ValueError("Expected patient, prediction and discharge objects")
        subject_id, hadm_id = patient.get("subject_id"), patient.get("hadm_id")
        if (not all(isinstance(value, str) and value.strip() for value in (subject_id, hadm_id))
                or (expected_subject_id is not None and subject_id != expected_subject_id)
                or any((document.get("subject_id"), document.get("hadm_id")) != (subject_id, hadm_id)
                       for document in documents[1:])):
            raise ValueError("Fixture subject or admission IDs do not match")
        if discharge.get("synthetic_test_only") is not True or discharge.get("patient_release_enabled") is not False:
            raise ValueError("An internal synthetic discharge fixture is required")
        facts, data = discharge["confirmed_facts"], discharge["confirmed_data"]
        result = self.plan(facts, data, shap_top_features=_shap_topics(prediction), prediction=prediction, patient=patient)
        result["synthetic_test_only"] = True
        return result, facts, data

    def build_context(self, result, confirmed_facts, confirmed_data, *, builder=None):
        if builder is None:
            builder = EducationContextBuilder(self.modules_path)
        return builder.build(result["education_plan"], confirmed_facts, confirmed_data,
                             queries=result["queries"], required_evidence=result["required_evidence"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=CASE_DIR)
    parser.add_argument("--extended", action="store_true", help="Use the extended synthetic discharge plan")
    args = parser.parse_args()
    planner = EducationEvidencePlanner()
    result, facts, data = planner.plan_fixture(args.fixtures, extended=args.extended)
    context = planner.build_context(result, facts, data)
    result["approved_evidence_count"] = len(context["evidence"])
    result["rag_search_enabled"] = result["education_plan"]["rag_search_enabled"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
