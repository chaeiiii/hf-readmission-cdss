# 데이터 전달 및 API 전처리 명세

## 1. 역할 분담

### 도희: DB 조회 및 데이터 전달

- 예측 기준 시각까지 확보된 데이터를 조회
- 기존 학습 데이터와 동일한 추출 및 집계 기준 적용
- 지정된 55개 변수와 메타데이터 전달

### 혜령: 모델 API

- 요청 필드 및 자료형 검증
- 재원기간 계산
- 혈액검사 결측 지시자 생성
- 동반질환 결측 처리
- 범주형 및 수치형 자료형 변환
- 최종 모델 입력 순서 구성
- 모델 예측, 확률 보정, 관리군 분류 및 SHAP

## 2. 메타데이터

| 변수 | 자료형 | 설명 |
|---|---|---|
| subject_id | integer | 환자 ID |
| hadm_id | integer | 입원 ID |
| admittime | string | 입원 시각 |
| prediction_time | string | 예측 기준 시각 |

## 3. DB 전달 변수 55개

| 번호 | 변수명 | 허용 자료형 또는 값 |
|---:|---|---|
| 1 | age | number |
| 2 | prior_admission_count | integer |
| 3 | prior_admission_count_365d | integer |
| 4 | has_af_prior | 0 / 1 / null |
| 5 | has_ihd_prior | 0 / 1 / null |
| 6 | has_htn_prior | 0 / 1 / null |
| 7 | has_vhd_prior | 0 / 1 / null |
| 8 | has_ckd_prior | 0 / 1 / null |
| 9 | has_dm_prior | 0 / 1 / null |
| 10 | has_copd_prior | 0 / 1 / null |
| 11 | creatinine_first | number / null |
| 12 | creatinine_last | number / null |
| 13 | bun_first | number / null |
| 14 | bun_last | number / null |
| 15 | sodium_first | number / null |
| 16 | sodium_last | number / null |
| 17 | potassium_first | number / null |
| 18 | potassium_last | number / null |
| 19 | hemoglobin_first | number / null |
| 20 | hemoglobin_last | number / null |
| 21 | wbc_first | number / null |
| 22 | wbc_last | number / null |
| 23 | bicarbonate_first | number / null |
| 24 | bicarbonate_last | number / null |
| 25 | glucose_first | number / null |
| 26 | glucose_last | number / null |
| 27 | gender | F / M |
| 28 | rx_loop_diuretic_pre24h_enteral | 0 / 1 / Unknown |
| 29 | rx_beta_blocker_pre24h_enteral | 0 / 1 / Unknown |
| 30 | rx_acei_pre24h_enteral | 0 / 1 / Unknown |
| 31 | rx_arb_pre24h_enteral | 0 / 1 / Unknown |
| 32 | rx_mra_pre24h_enteral | 0 / 1 / Unknown |
| 33 | prior_admission_count_90d | integer |
| 34 | prior_admission_count_30d | integer |
| 35 | days_since_last_discharge | number / null |
| 36 | prior_mean_interval_days | number / null |
| 37 | prior_min_interval_days | number / null |
| 38 | prior_std_interval_days | number / null |
| 39 | prior_interval_delta_days | number / null |
| 40 | prior_hf_count | integer / null |
| 41 | prior_hf_count_365d | integer / null |
| 42 | prior_icu_count | integer |
| 43 | last_prior_los_days | number / null |
| 44 | prior_mean_los_days | number / null |
| 45 | prior_max_los_days | number / null |
| 46 | prior_los_delta_days | number / null |
| 47 | heart_rate | number / null |
| 48 | qrs_duration | number / null |
| 49 | qtc_bazett | number / null |
| 50 | ecg_af_status | explicit / no_ecg / uncertain / unmentioned |
| 51 | ecg_lbbb_status | explicit / no_ecg / uncertain / unmentioned |
| 52 | ecg_lvh_status | explicit / no_ecg / uncertain / unmentioned |
| 53 | echo_lvef | number / null |
| 54 | echo_lvedd | number / null |
| 55 | echo_la_dimen | number / null |

## 4. API 생성 변수 17개

| 변수명 | 생성 규칙 |
|---|---|
| los_days | (prediction_time - admittime) / 86400초 |
| creatinine_first_missing | creatinine_first이 null이면 1, 아니면 0 |
| creatinine_last_missing | creatinine_last이 null이면 1, 아니면 0 |
| bun_first_missing | bun_first이 null이면 1, 아니면 0 |
| bun_last_missing | bun_last이 null이면 1, 아니면 0 |
| sodium_first_missing | sodium_first이 null이면 1, 아니면 0 |
| sodium_last_missing | sodium_last이 null이면 1, 아니면 0 |
| potassium_first_missing | potassium_first이 null이면 1, 아니면 0 |
| potassium_last_missing | potassium_last이 null이면 1, 아니면 0 |
| hemoglobin_first_missing | hemoglobin_first이 null이면 1, 아니면 0 |
| hemoglobin_last_missing | hemoglobin_last이 null이면 1, 아니면 0 |
| wbc_first_missing | wbc_first이 null이면 1, 아니면 0 |
| wbc_last_missing | wbc_last이 null이면 1, 아니면 0 |
| bicarbonate_first_missing | bicarbonate_first이 null이면 1, 아니면 0 |
| bicarbonate_last_missing | bicarbonate_last이 null이면 1, 아니면 0 |
| glucose_first_missing | glucose_first이 null이면 1, 아니면 0 |
| glucose_last_missing | glucose_last이 null이면 1, 아니면 0 |

## 5. 결측 및 범주형 처리

- 수치형 null은 모델 입력 시 NaN으로 변환
- 동반질환 7종의 null은 0으로 변환
- prior_hf_count 및 prior_hf_count_365d는 null 허용 및 NaN 유지
- 약물 처방 Unknown은 독립 범주로 유지
- ECG no_ecg, uncertain, unmentioned는 서로 다른 범주로 유지
- 임의의 수치형 결측 대체, 정규화, 원핫 인코딩을 추가하지 않음

## 6. 예측 시점

- 실제 운영 기준: 퇴원 예정 시각 48시간 전
- prediction_time 이후의 정보 사용 금지
- 실제 퇴원 시각은 API 필수 입력이 아님
- API는 전달된 데이터의 실제 획득 시각을 독립적으로 검증하지 않음
- DB에서 시간 범위, 검사 단위, 이상치 및 집계 기준을 학습 시 규칙에 맞춰 적용해야 함

## 7. 최종 모델 입력 순서

| 순서 | 변수명 | 입력 출처 |
|---:|---|---|
| 1 | age | DB 전달 |
| 2 | los_days | API 생성 |
| 3 | prior_admission_count | DB 전달 |
| 4 | prior_admission_count_365d | DB 전달 |
| 5 | has_af_prior | DB 전달 |
| 6 | has_ihd_prior | DB 전달 |
| 7 | has_htn_prior | DB 전달 |
| 8 | has_vhd_prior | DB 전달 |
| 9 | has_ckd_prior | DB 전달 |
| 10 | has_dm_prior | DB 전달 |
| 11 | has_copd_prior | DB 전달 |
| 12 | creatinine_first | DB 전달 |
| 13 | creatinine_last | DB 전달 |
| 14 | bun_first | DB 전달 |
| 15 | bun_last | DB 전달 |
| 16 | sodium_first | DB 전달 |
| 17 | sodium_last | DB 전달 |
| 18 | potassium_first | DB 전달 |
| 19 | potassium_last | DB 전달 |
| 20 | hemoglobin_first | DB 전달 |
| 21 | hemoglobin_last | DB 전달 |
| 22 | wbc_first | DB 전달 |
| 23 | wbc_last | DB 전달 |
| 24 | bicarbonate_first | DB 전달 |
| 25 | bicarbonate_last | DB 전달 |
| 26 | glucose_first | DB 전달 |
| 27 | glucose_last | DB 전달 |
| 28 | gender | DB 전달 |
| 29 | rx_loop_diuretic_pre24h_enteral | DB 전달 |
| 30 | rx_beta_blocker_pre24h_enteral | DB 전달 |
| 31 | rx_acei_pre24h_enteral | DB 전달 |
| 32 | rx_arb_pre24h_enteral | DB 전달 |
| 33 | rx_mra_pre24h_enteral | DB 전달 |
| 34 | creatinine_first_missing | API 생성 |
| 35 | creatinine_last_missing | API 생성 |
| 36 | bun_first_missing | API 생성 |
| 37 | bun_last_missing | API 생성 |
| 38 | sodium_first_missing | API 생성 |
| 39 | sodium_last_missing | API 생성 |
| 40 | potassium_first_missing | API 생성 |
| 41 | potassium_last_missing | API 생성 |
| 42 | hemoglobin_first_missing | API 생성 |
| 43 | hemoglobin_last_missing | API 생성 |
| 44 | wbc_first_missing | API 생성 |
| 45 | wbc_last_missing | API 생성 |
| 46 | bicarbonate_first_missing | API 생성 |
| 47 | bicarbonate_last_missing | API 생성 |
| 48 | glucose_first_missing | API 생성 |
| 49 | glucose_last_missing | API 생성 |
| 50 | prior_admission_count_90d | DB 전달 |
| 51 | prior_admission_count_30d | DB 전달 |
| 52 | days_since_last_discharge | DB 전달 |
| 53 | prior_mean_interval_days | DB 전달 |
| 54 | prior_min_interval_days | DB 전달 |
| 55 | prior_std_interval_days | DB 전달 |
| 56 | prior_interval_delta_days | DB 전달 |
| 57 | prior_hf_count | DB 전달 |
| 58 | prior_hf_count_365d | DB 전달 |
| 59 | prior_icu_count | DB 전달 |
| 60 | last_prior_los_days | DB 전달 |
| 61 | prior_mean_los_days | DB 전달 |
| 62 | prior_max_los_days | DB 전달 |
| 63 | prior_los_delta_days | DB 전달 |
| 64 | heart_rate | DB 전달 |
| 65 | qrs_duration | DB 전달 |
| 66 | qtc_bazett | DB 전달 |
| 67 | ecg_af_status | DB 전달 |
| 68 | ecg_lbbb_status | DB 전달 |
| 69 | ecg_lvh_status | DB 전달 |
| 70 | echo_lvef | DB 전달 |
| 71 | echo_lvedd | DB 전달 |
| 72 | echo_la_dimen | DB 전달 |

## 8. 검증 범위 및 연동 전 확인사항

기존 Test 990건에서 72개 모델 입력값의 재현성 검증을 완료함.

이 명세는 API 입력 및 내부 전처리 규격임. DB 원본 데이터의 ICD 코드, 검사 itemid, 단위, 검사 선택 및 과거 입원 이력 세부 집계 공식은 기존 학습 데이터 추출 명세와 코드에 따름.

실제 백엔드 데이터 추출 결과와의 일치 여부는 통합 연동 시 별도 검증 필요.

## 9. 약물 입력 허용 범위

약물 상태 5개 변수는 다음 값을 허용한다.

- 문자열 "0", "1", "Unknown"
- 정수 0, 1
- null

정수 0과 1은 문자열로 변환하며,
null은 Unknown으로 변환한다.
모든 약물 입력 키는 필수이다.

API 안정성 개선 전후 Test 990건, 72개 변수의
전처리 재현성 검증에서 불일치 0건을 확인하였다.
