# 데이터 전달 및 API 전처리 명세

## 1. 역할 분담

### 도희: DB 조회 및 데이터 전달

- 예측 기준 시각까지 확보된 데이터를 조회
- 기존 학습 데이터와 동일한 추출 및 집계 기준 적용
- 모델 전달 변수 32개와 메타데이터 4개 전달

### 혜령: 모델 API

- 요청 필드 및 자료형 검증
- 재원기간 계산
- 혈액검사 결측 지시자 생성
- 범주형 및 수치형 자료형 변환
- 최종 모델 입력 순서 구성
- 모델 예측, 확률 보정, 관리군 분류 및 SHAP

## 2. 메타데이터

| 변수 | 자료형 | 설명 |
|---|---|---|
| subject_id | integer | 환자 ID |
| hadm_id | integer | 입원 ID |
| admittime | string | 입원 시각 |
| prediction_time | string | 의료진의 예측 요청 시각 |

## 3. DB 전달 변수 32개

메타데이터를 포함한 36개 키가 모두 필수다. 과거 입원 이력과 동반질환은 별도의 임상 참고 정보로만 활용한다. 해당 필드를 예측 요청에 추가하면 HTTP 422를 반환한다.

| 번호 | 변수명 | 허용 자료형 또는 값 |
|---:|---|---|
| 1 | age | number (0 이상) |
| 2 | creatinine_first | number / null |
| 3 | creatinine_last | number / null |
| 4 | bun_first | number / null |
| 5 | bun_last | number / null |
| 6 | sodium_first | number / null |
| 7 | sodium_last | number / null |
| 8 | potassium_first | number / null |
| 9 | potassium_last | number / null |
| 10 | hemoglobin_first | number / null |
| 11 | hemoglobin_last | number / null |
| 12 | wbc_first | number / null |
| 13 | wbc_last | number / null |
| 14 | bicarbonate_first | number / null |
| 15 | bicarbonate_last | number / null |
| 16 | glucose_first | number / null |
| 17 | glucose_last | number / null |
| 18 | gender | F / M |
| 19 | rx_loop_diuretic_pre24h_enteral | 문자열 `"0"`, `"1"`, `"Unknown"` / 정수 0, 1 / null |
| 20 | rx_beta_blocker_pre24h_enteral | 문자열 `"0"`, `"1"`, `"Unknown"` / 정수 0, 1 / null |
| 21 | rx_acei_pre24h_enteral | 문자열 `"0"`, `"1"`, `"Unknown"` / 정수 0, 1 / null |
| 22 | rx_arb_pre24h_enteral | 문자열 `"0"`, `"1"`, `"Unknown"` / 정수 0, 1 / null |
| 23 | rx_mra_pre24h_enteral | 문자열 `"0"`, `"1"`, `"Unknown"` / 정수 0, 1 / null |
| 24 | heart_rate | number / null |
| 25 | qrs_duration | number / null |
| 26 | qtc_bazett | number / null |
| 27 | ecg_af_status | explicit / no_ecg / uncertain / unmentioned |
| 28 | ecg_lbbb_status | explicit / no_ecg / unmentioned |
| 29 | ecg_lvh_status | explicit / no_ecg / uncertain / unmentioned |
| 30 | echo_lvef | number / null |
| 31 | echo_lvedd | number / null |
| 32 | echo_la_dimen | number / null |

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

- 수치형 `null`은 모델 입력에서 `NaN`으로 변환한다. 혈액검사 결측 지시자는 요청값의 `null` 여부로 계산한다.
- 약물 `Unknown`은 독립 범주로 유지한다. ECG는 각 필드에 허용된 범주를 그대로 유지한다. `ecg_lbbb_status`에서 `uncertain`은 HTTP 422 대상이다.
- API는 수치형 결측 대체, 정규화, 원핫 인코딩을 적용하지 않는다.

## 6. 예측 시점

- 학습과 후향 검증은 실제 퇴원 48시간 전을 기준으로 한다. 운영에서는 의료진의 예측 요청 시각을 `prediction_time`으로 사용한다. 실제 퇴원 시각은 요청 스키마에 포함되지 않는다.
- DB는 기준 시각까지 가용한 자료만 사용한다. API는 집계값을 받으며 원천의 시행·공개 시각을 검증할 수 없다.
- 혈액검사는 현재 입원의 유한한 수치 중 `charttime`과 `storetime`이 모두 기준 시각 이하인 행을 대상으로 한다. First는 입원부터 입원 후 24시간 또는 기준 시각 중 이른 시각까지의 최초값, Last는 입원 또는 기준 시각 48시간 전 중 늦은 시각부터 기준 시각까지의 최종값이다. 양 끝을 포함하고 `charttime`, `storetime`, `labevent_id` 순으로 정렬해 선택한다.
- 처방은 현재 입원의 기준 시각 직전 24시간과 겹치는 경구·경장 처방을 기존 v2 약제군·경로 기준으로 집계한다. 요청 시점에 가용한 처방 버전은 DB 조회 단계에서 확인한다.
- ECG와 Echo는 현재 입원의 입원 시각부터 기준 시각까지로 제한한다. ECG는 가장 최근 검사 1건을 사용하며 동률이면 큰 `study_id`를 선택한다. 적격 ECG가 없으면 수치 3개에 `null`, 판독 범주 3개에 `no_ecg`를 보낸다. Echo는 항목별 최신 적격 TTE 수치를 사용하며 측정 시각이 같으면 큰 `measurement_id`를 선택한다. 적격값이 없으면 `null`을 보낸다.
- 검사 단위, itemid, 기기 결측 코드와 수치 계산은 기존 추출 기준을 따른다. [C2 변수정의서](../docs/C2_VARIABLE_DICTIONARY.md)

## 7. 최종 모델 입력 순서

열 순서는 동결 모델의 [feature_order.csv](../final_model/configs/feature_order.csv)를 따른다.

| 순서 | 변수명 | 입력 출처 |
|---:|---|---|
| 1 | age | DB 전달 |
| 2 | los_days | API 생성 |
| 3 | creatinine_first | DB 전달 |
| 4 | creatinine_last | DB 전달 |
| 5 | bun_first | DB 전달 |
| 6 | bun_last | DB 전달 |
| 7 | sodium_first | DB 전달 |
| 8 | sodium_last | DB 전달 |
| 9 | potassium_first | DB 전달 |
| 10 | potassium_last | DB 전달 |
| 11 | hemoglobin_first | DB 전달 |
| 12 | hemoglobin_last | DB 전달 |
| 13 | wbc_first | DB 전달 |
| 14 | wbc_last | DB 전달 |
| 15 | bicarbonate_first | DB 전달 |
| 16 | bicarbonate_last | DB 전달 |
| 17 | glucose_first | DB 전달 |
| 18 | glucose_last | DB 전달 |
| 19 | gender | DB 전달 |
| 20 | rx_loop_diuretic_pre24h_enteral | DB 전달 |
| 21 | rx_beta_blocker_pre24h_enteral | DB 전달 |
| 22 | rx_acei_pre24h_enteral | DB 전달 |
| 23 | rx_arb_pre24h_enteral | DB 전달 |
| 24 | rx_mra_pre24h_enteral | DB 전달 |
| 25 | creatinine_first_missing | API 생성 |
| 26 | creatinine_last_missing | API 생성 |
| 27 | bun_first_missing | API 생성 |
| 28 | bun_last_missing | API 생성 |
| 29 | sodium_first_missing | API 생성 |
| 30 | sodium_last_missing | API 생성 |
| 31 | potassium_first_missing | API 생성 |
| 32 | potassium_last_missing | API 생성 |
| 33 | hemoglobin_first_missing | API 생성 |
| 34 | hemoglobin_last_missing | API 생성 |
| 35 | wbc_first_missing | API 생성 |
| 36 | wbc_last_missing | API 생성 |
| 37 | bicarbonate_first_missing | API 생성 |
| 38 | bicarbonate_last_missing | API 생성 |
| 39 | glucose_first_missing | API 생성 |
| 40 | glucose_last_missing | API 생성 |
| 41 | heart_rate | DB 전달 |
| 42 | qrs_duration | DB 전달 |
| 43 | qtc_bazett | DB 전달 |
| 44 | ecg_af_status | DB 전달 |
| 45 | ecg_lbbb_status | DB 전달 |
| 46 | ecg_lvh_status | DB 전달 |
| 47 | echo_lvef | DB 전달 |
| 48 | echo_lvedd | DB 전달 |
| 49 | echo_la_dimen | DB 전달 |

## 8. 검증 범위 및 연동 한계

Validation 926건에서 49개 입력 열의 전처리 일치를 확인했다. 아래 추가 검증은 Lab 시계열과 최종 48h 데이터에 대한 결과다. 운영 DB의 원본 추출 일치는 통합 연동 시 별도 확인이 필요하다.

### Creatinine

- 원본 추출 단계에서 itemid 50912의 0값을 제외한다. 48h 구축 단계에서 Creatinine 0값을 별도로 제거하지 않는다. API는 요청의 숫자 0을 그대로 사용하므로 0값 제외는 원본 추출 단계에서 적용한다.
- Lab 시계열 70,770건에서 0값, 음수값, 결측은 각각 0건이었다.
- 최종 48h 데이터 6,456건에서 first와 last 모두 0값과 음수값이 0건이었다. 결측은 first 535건, last 439건이었다.
- 기존 추출 규칙과 최종 데이터 상태는 일치했다. 시계열 파일의 직접적인 생성 이력은 미확인이다.

### ECG 판독 범주

- 원본 판독 함수는 `explicit`, `uncertain`, `negative`, `unmentioned`, `no_report`를 반환할 수 있다. 복수 상태 우선순위는 `explicit` > `uncertain` > `negative`이다. 사용 가능한 ECG가 없으면 `no_ecg`를 사용한다.
- 48h 데이터에서 `negative`와 `no_report`는 관측되지 않았다. LBBB의 `uncertain` 2건은 모두 입원 이전 ECG였으며 현재 입원 제한 과정에서 `no_ecg`로 변경됐다. Validation과 Test에서 Train에 미관측된 범주는 0건이었다.
- API는 3절의 기존 허용 범주를 적용한다. 학습에서 미관측되어 허용 목록에 없는 범주는 HTTP 422를 반환한다. 호출 측에서 임의로 다른 범주에 매핑하지 않는다.

### ECG·Echo 획득 시각

최종 48h 데이터 6,456건 기준이다. 표는 검사 획득 시각으로 집계한 기록 수이며 유효 수치값 건수와 구분한다.

| 항목 | 기존 기록 | 입원 이전 제외 | 현재 입원 유지 | 예측 이후 |
|---|---:|---:|---:|---:|
| ECG | 5,654 | 2,046 | 3,608 | 0 |
| LVEF | 5,142 | 2,135 | 3,007 | 0 |
| LVEDD | 5,285 | 2,172 | 3,113 | 0 |
| LA dimension | 5,270 | 2,196 | 3,074 | 0 |

획득 시각 기준 검증은 PASS다. ECG 원본의 `ecg_time`과 Echo 원본의 `measurement_datetime`만 확인할 수 있으며, 별도의 판독·저장·결과 공개 시각은 없다. 실제 결과 가용 시각 기준 검증은 불가능하며 후향 데이터에 시간적 누수가 있었을 가능성을 배제할 수 없다. 운영에서는 해당 입원에서 시행된 검사 중 예측 요청 당시 실제 조회 가능했던 결과만 사용한다.

## 9. 약물 입력 허용 범위

약물 상태 5개 변수는 다음 값을 허용한다.

- 문자열 "0", "1", "Unknown"
- 정수 0, 1
- null

정수 0과 1은 문자열로 변환하며,
null은 Unknown으로 변환한다.
모든 약물 입력 키는 필수이다.
