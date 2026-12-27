# HeartLink B API 입력 데이터 명세서

## 1. 입력 데이터 구성

B의 교육 자료 생성 API는 C의 백엔드에서 통합한 환자 임상정보, A의 예측 결과 및 확정 퇴원 관리 정보를 입력받습니다.

| 필드 | 자료형 | 필수 여부 | 설명 |
|---|---|---|---|
| schema_version | string | 선택 | 요청 데이터 규격 버전 |
| is_synthetic | boolean | 필수 | 현재 true만 허용 |
| intended_use | string | 선택 | 데이터 사용 목적 |
| subject_id | string / integer | 필수 | 환자 ID |
| hadm_id | string / integer | 필수 | 입원 ID |
| clinical_context | object | 필수 | 환자 임상정보 |
| model_result | object | 필수 | A의 예측 결과 |
| discharge_plan | object | 필수 | 확정 퇴원 관리 정보 |

환자 ID와 입원 ID는 model_result 내부의 ID와 일치해야 합니다. B의 API 내부에서는 문자열로 변환하여 사용합니다.

## 2. 환자 임상정보(clinical_context)

| 필드 | 자료형 | 설명 |
|---|---|---|
| age | number | 환자 나이. C2는 0 이상 수치를 사용 |
| gender | string | 성별 |
| admitted_at | string | 입원 시각 |
| expected_discharge_date | string | 퇴원 예정일 |
| discharged_at | string / null | 실제 퇴원 시각 |
| hf_type | string / null | 확인된 심부전 유형 |
| has_ckd_confirmed | boolean / null | 확인된 만성신장질환 여부 |
| prior_admissions | object | 과거 입원 이력 |
| comorbidities | object | 과거 동반질환 정보 |
| labs | object | 혈액검사 정보 |
| inpatient_medication_snapshot | object | 입원 중 약물 사용 정보 |

### 2.1 심부전 유형

지원하는 심부전 유형은 HFrEF, HFmrEF, HFpEF, HFimpEF입니다.

확인되지 않은 유형은 null로 전달합니다. 지원하지 않는 유형은 현재 입력 어댑터에서 미확인 상태로 처리합니다.

### 2.2 입원 이력

| 필드 | 자료형 | 설명 |
|---|---|---|
| count | integer / null | 확인된 과거 입원 횟수 |
| count_365d | integer / null | 최근 365일 입원 횟수 |

count는 음수가 아닌 정수 또는 null이어야 합니다. 현재 교육 대상 선정에는 count를 활용합니다.

### 2.3 동반질환

기존 임상정보의 has_af_prior, has_ihd_prior, has_htn_prior, has_vhd_prior, has_ckd_prior, has_dm_prior, has_copd_prior 등의 필드를 유지합니다.

과거 동반질환 변수만으로 현재 확정 진단을 생성하지 않습니다. 만성신장질환 교육에는 별도로 확인된 has_ckd_confirmed를 사용합니다.

### 2.4 혈액검사 및 입원 중 약물

labs는 as_of와 items를 포함하며, 각 검사 항목은 lab_code, display_name, unit, first_value, last_value로 구성합니다.

inpatient_medication_snapshot은 as_of, route_scope, lookback_hours, flags를 포함합니다.

입원 중 약물 사용 여부를 확정 퇴원 처방으로 간주하지 않습니다. 혈액검사 수치만으로 새로운 추적 검사나 치료 지시를 생성하지 않습니다.

## 3. 예측 결과(model_result)

A의 C2 또는 기존 S5 API 응답을 model_result에 포함하여 전달합니다. B의 바깥 요청 구조는 유지합니다.

| A의 응답 필드 | B 내부 사용 방식 |
|---|---|
| subject_id | 환자 ID 일치 검증 |
| hadm_id | 입원 ID 일치 검증 |
| model_version | 모델 버전 확인 |
| risk_probability | readmission_probability로 변환 |
| threshold | 모델 버전별 고정 임계값 검증 |
| management_group | 관리군 일치 검증 |
| explanation | SHAP 정보 변환 |

### 3.1 관리군 분류

| 모델 버전 | 고정 임계값 |
|---|---|
| C2_48H_FP32_V1 | 0.33 |
| S5_48H_FP32 | 0.3294966258804802 |

기존 MOCK_UI_TEST_NOT_CLINICAL 형식은 S5 임계값을 사용하는 합성 테스트용으로 유지합니다.

- 표준관리군: 예측 확률이 임계값 미만
- 집중관리군: 예측 확률이 임계값 이상

반올림 전 확률을 사용하며, 임계값 또는 관리군이 일치하지 않는 요청은 거부합니다.

관리군 판정에는 Platt 보정된 risk_probability를 사용합니다. raw_probability는 보정 전 참고값이며 판정 기준이 아닙니다. B 내부의 readmission_probability는 이 보정 확률을 보존한 값입니다.

### 3.2 SHAP 정보

A의 explanation 내부 위험 증가·감소 요인을 B의 top_features 형식으로 변환합니다.

- shap_pp는 shap_value_pp로 변환합니다.
- 기여도 단위는 %p를 유지합니다.
- 원본 SHAP 변수명은 original_feature에 보존합니다.
- SHAP 설명이 없는 경우 not_computed로 처리합니다.
- Permutation SHAP / platt_calibrated / percentage_point와 방향별 최대 5개 제한을 유지합니다.

1단계에서는 기존 Planner용 top_features를 변경하지 않고 다음 내부 연결 지점을 추가합니다. 이 필드는 B 요청의 추가 필수 항목이나 새로운 응답 필드가 아닙니다.

| 내부 필드 | 의미 |
|---|---|
| raw_shap | 변환 전 explanation 및 flat top_features의 복사본 |
| shap_context.features | 수신한 모든 요인의 원래 변수명, original_feature, 값, 방향, %p 기여도 및 의미 |
| shap_context.education_management_features | 최소 필터를 통과한 구조화 요인. 증가·감소 모두 유지 |
| shap_context.excluded_features | 제외 변수명과 사유 |
| shap_context.additivity_validation | 필터 전 원본 전체 요인과 잔여 기여도에 대한 수치 검증 |

education_management_features에서는 값이 null, Unknown, no_ecg인 요인과 변수명이 *_missing인 요인만 제외합니다. 약물 0/1, 성별, 나이, los_days, 허용된 ECG 상태, 교육 목표 미매핑 변수도 보존합니다. 별도의 기여도 임계값이나 추가 개수 제한을 적용하지 않습니다. 원본 설명과 호환용 top_features는 이 필터로 줄이지 않습니다.

C2의 49개 변수 의미는 [C2 변수 사전](../../../docs/C2_VARIABLE_DICTIONARY.md)을 따릅니다. first/last 및 기간별 원래 이름을 유지하며, 기존 S5 Planner 별칭은 planner_feature로 함께 보존합니다. 미정의 변수는 이름과 값을 보존하고 정의 미확인으로 표시합니다. 미확인 단위와 원천 계산 규칙은 추가하지 않습니다. 약물 플래그는 확정 퇴원 처방·실제 복용이 아니며, ECG 상태는 확정 진단으로 승격하지 않습니다.

C2 explanation이 있으면 other_contribution_pp, reconstructed_probability, additivity_error가 필요합니다. base_probability + (필터 전 증가·감소 기여도 합 + other_contribution_pp) / 100을 재계산하고 보고된 재구성값·오차와 비교합니다. B의 확률 단위 수치 검증 허용오차는 1e-6이며, SHAP 기여도 필터가 아닙니다. A의 공식 허용오차를 가정한 값도 아닙니다. 가산성 불일치는 입력 오류로 거부합니다. 기존 S5 설명에서 검증 메타데이터가 없으면 not_provided로 기록합니다. 원본 explanation은 그대로 보존하고 additivity_error를 기존 shap_reconstruction_error에도 연결합니다.

현재 Planner의 교육 매핑과 검증 후 우선교육 선택 정책은 유지합니다. 구조화 요인의 공통 환자 분석·의료진 확인 사항·교육 목표·KN·프롬프트·Agent 활용은 이번 단계에 포함하지 않습니다. 감소 요인 전용 교육 모듈도 추가하지 않습니다.

기존 MOCK_UI_TEST_NOT_CLINICAL 형식도 합성 환자 테스트용으로 지원합니다.

C2에서 제외된 동반질환과 입원 이력은 clinical_context로 계속 전달할 수 있습니다. C2 SHAP으로 간주하거나 A의 예측 요청에 추가하지 않습니다.

## 4. 확정 퇴원 관리 정보(discharge_plan)

| 필드 | 자료형 | 설명 |
|---|---|---|
| education_as_of | string | 교육 자료 생성 기준 시각 |
| confirmations | object | 항목별 확정 시각 |
| medications | array / null | 확정 퇴원 처방 |
| appointments | array / null | 확정 외래 일정 |
| followup_tests | array / null | 확정 추적 검사 |
| diet | object / null | 확정 식이 지침 |
| fluid | object / null | 확정 수분 관리 지침 |
| activity | object / null | 확정 활동 지침 |
| weight | object / null | 확정 체중 관리 지침 |
| contact | object / null | 확정 연락처 정보 |

education_as_of와 confirmations 객체는 필수입니다. 개별 퇴원 관리 정보는 확인된 내용만 전달합니다.

### 4.1 퇴원 처방(medications)

| 필드 | 자료형 | 설명 |
|---|---|---|
| name | string | 약물명 |
| display_name | string | 화면 표시용 약물명 |
| drug_class | string | 약물 계열 |
| formulation | string | 제형 |
| dose_value | number | 확정 복용량 |
| dose_unit | string | 복용량 단위 |
| frequency_per_day | number | 하루 복용 횟수 |
| frequency_text | string | 복용 횟수 설명 |
| route | string | 투여 경로 |
| administration_instructions | string | 확정 복용 지침 |
| confirmed_at | string | 처방 확정 시각 |

확정된 약물 항목은 name과 confirmed_at이 필요합니다. 나머지 정보는 확인된 경우에 전달합니다.

### 4.2 외래 일정(appointments)

| 필드 | 자료형 | 설명 |
|---|---|---|
| appointment_date | string | 확정 외래 날짜 |
| appointment_time | string | 외래 시간 |
| department | string | 진료과 |
| facility_name | string | 의료기관 |
| confirmed_at | string | 일정 확정 시각 |

### 4.3 추적 검사(followup_tests)

| 필드 | 자료형 | 설명 |
|---|---|---|
| test_name | string | 검사명 |
| test_code | string / null | 검사 코드 |
| code_system | string / null | 검사 코드 체계 |
| scheduled_date | string / null | 확정 검사 예정일 |
| confirmed_at | string | 검사 확정 시각 |

HEARTLINK_LAB_ITEMS 코드 체계를 사용할 경우 다음과 같이 내부 코드를 변환합니다.

| 입력 코드 | 내부 코드 |
|---|---|
| creatinine | serum_creatinine |
| sodium | serum_sodium |
| potassium | serum_potassium |
| bun | bun |

코드가 없거나 지원하지 않는 코드 체계를 사용하는 검사는 확정 검사 목록에 유지하되, 검사 목적 교육에 필요한 근거를 확인하지 못하면 해당 교육 내용을 보류할 수 있습니다.

### 4.4 기타 확정 지침

| 항목 | 세부 필드 |
|---|---|
| diet | instructions, confirmed_at |
| fluid | daily_limit_ml, instructions, confirmed_at |
| activity | instructions, confirmed_at |
| weight | reference_weight_kg, contact_rule, confirmed_at |
| contact | facility_name, contact_desk, contact_phone, contact_hours, confirmed_at |

확인되지 않은 수치, 일정, 처방 및 연락 기준은 임의로 입력하지 않습니다.

## 5. 확정 시각 검증

모든 확정 시각과 education_as_of는 시간대가 포함된 ISO 8601 형식을 사용합니다.

예시: 2026-12-15T15:00:00+09:00

medications, appointments, followup_tests는 confirmations의 항목별 확정 시각과 개별 항목의 confirmed_at을 함께 사용합니다.

- 항목별 확정 시각은 education_as_of 이후일 수 없습니다.
- 개별 항목의 확정 시각은 해당 목록의 확정 시각 이후일 수 없습니다.
- 확정 시각이 없는 정보는 확정 퇴원 정보로 활용하지 않습니다.
- A의 예측 기준 시각과 B의 교육 자료 생성 기준 시각을 구분합니다.

## 6. 결측 정보 처리

| 입력값 | 의미 |
|---|---|
| null | 미확인 또는 제공되지 않은 정보 |
| [] | 확정된 목록에 해당 항목이 없음 |
| false | 명시적으로 확인된 부정 상태 |
| 0 | 확인된 수치가 0 |

확정 시각이 없는 빈 목록은 확정된 항목 없음으로 처리하지 않습니다.

결측 정보를 임의로 채우거나 새로운 처방, 진단, 검사 일정 및 수치 기준을 생성하지 않습니다.

## 7. 사용 제한 및 오류 처리

- 합성 환자 기반 내부 테스트만 허용합니다.
- 환자 및 입원 ID가 일치하지 않으면 요청을 거부합니다.
- 잘못된 예측 확률, 임계값, 관리군 및 확정 시각은 오류로 처리합니다.
- 교육 자료는 의료진 검토용 초안으로 반환합니다.
- 실제 임상 사용 및 환자 직접 제공은 비활성화되어 있습니다.

현재 입력 어댑터는 사전에 확인된 심부전 환자군을 전제로 합니다. 모든 임상 필드에 대한 엄격한 자료형 검증이 구현되어 있는 것은 아닙니다.
