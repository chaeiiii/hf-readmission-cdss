
import re


class PlanValidator:
    # 관리 영역
    ALLOWED_CATEGORIES = {
        "약물 관리",
        "검사 및 모니터링",
        "외래 추적 진료",
        "동반질환 관리",
        "심리사회적 지원",
    }

    # 관리 영역별 관련 근거 청크
    # 현재 combined_v2 인덱스 기준 임시 매핑
    
    CATEGORY_EVIDENCE_MAP = {
        "약물 관리": {
            "KSHF2025_004",
            "ACC2024_F12",
            "AHA2022_T25_04",
        },
        "검사 및 모니터링": {
            "KSHF2025_007",
            "ACC2024_F12",
            "AHA2022_T25_03",
        },
        "외래 추적 진료": {
            "KSHF2025_007",
            "ACC2024_F14",
            "ACC2024_F13",
        },
        "동반질환 관리": {
            "ACC2024_F12",
            "AHA2022_T25_06",
        },
        "심리사회적 지원": {
            "ACC2024_F12",
            "AHA2022_T25_06",
        },
    }

    # 구체적인 시간 및 검사 일정 표현
    TIME_PATTERN = re.compile(
        r"\d+\s*(?:시간|일|주일|주|개월|달|년)"
    )

    # 약물 처방 및 치료 변경 관련 표현
    TREATMENT_PATTERN = re.compile(
        r"(?:증량|감량|중단|"
        r"용량\s*(?:조절|조정|변경)|"
        r"(?:약물|이뇨제|치료제|처방)\S*\s*"
        r"(?:조절|조정|변경|추가|중단)"
        r"(?:하여|해야|합니다|한다)?|"
        r"처방해야|투여해야|변경해야)"
    )

    # 임상 수치에 대한 해석 표현
    CLINICAL_PATTERN = re.compile(
        r"(?:정상\s*범위|정상\s*수치|"
        r"비정상|높은\s*수치|낮은\s*수치|"
        r"상승(?:했|한|되어)|"
        r"감소(?:했|한|되어))"
    )

    def validate(self, plan):
        evidence = plan.get("retrieved_evidence", [])
        items = plan.get("management_items", [])

        if not isinstance(evidence, list):
            evidence = []

        if not isinstance(items, list):
            return {
                **plan,
                "status": "invalid_structure",
                "management_items": [],
                "validation_summary": {
                    "total": 0,
                    "flagged": 0,
                },
            }

        validated_items = []
        seen_categories = set()

        for item in items:
            issues = []

            if not isinstance(item, dict):
                issues.append("invalid_item_structure")
                item = {}

            item = item.copy()

            category = item.get("category")
            action = str(item.get("action", ""))
            patient_context = str(
                item.get("patient_context", "")
            )

            # 1. 근거 번호 확인 및 실제 청크 ID 변환
            evidence_numbers = re.findall(
                r"\[(\d+)\]",
                str(item.get("evidence_id", ""))
            )

            source_ids = []

            for number in evidence_numbers:
                idx = int(number) - 1

                if (
                    0 <= idx < len(evidence)
                    and isinstance(evidence[idx], dict)
                    and evidence[idx].get("id")
                ):
                    source_ids.append(evidence[idx]["id"])
                else:
                    issues.append("invalid_evidence_id")

            source_ids = list(dict.fromkeys(source_ids))

            if not source_ids:
                issues.append("missing_evidence")

            # 2. 관리 영역 유효성 및 중복 검사
            if category not in self.ALLOWED_CATEGORIES:
                issues.append("invalid_category")
            elif category in seen_categories:
                issues.append("duplicate_category")
            else:
                seen_categories.add(category)

            # 3. 관리 영역과 근거 ID 일치 검사
            expected_ids = self.CATEGORY_EVIDENCE_MAP.get(
                category
            )

            if expected_ids is None:
                issues.append("unknown_evidence_category")
            elif source_ids and not set(source_ids).intersection(
                expected_ids
            ):
                issues.append("evidence_category_mismatch")

            # 4. 구체적인 일정 표현 탐지
            if self.TIME_PATTERN.search(action):
                issues.append(
                    "specific_timing_requires_review"
                )

            # 5. 치료 및 처방 변경 표현 탐지
            if self.TREATMENT_PATTERN.search(action):
                issues.append(
                    "treatment_change_requires_review"
                )

            # 6. 임상 수치 해석 표현 탐지
            combined_text = patient_context + " " + action

            if self.CLINICAL_PATTERN.search(combined_text):
                issues.append(
                    "clinical_interpretation_requires_review"
                )

            # 7. 최종 검증 결과 기록
            item["source_ids"] = source_ids
            item["validation_issues"] = list(
                dict.fromkeys(issues)
            )

            # 모든 생성 항목은 의료진 검토 필수
            item["review_required"] = True

            item["validation_status"] = (
                "flagged"
                if item["validation_issues"]
                else "preliminary_pass"
            )

            validated_items.append(item)

        # 8. 검증 결과 요약
        flagged_count = sum(
            item["validation_status"] == "flagged"
            for item in validated_items
        )

        return {
            **plan,
            "management_items": validated_items,
            "validation_summary": {
                "total": len(validated_items),
                "flagged": flagged_count,
            },
        }
