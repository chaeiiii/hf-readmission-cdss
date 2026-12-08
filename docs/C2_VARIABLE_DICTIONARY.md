# C2 변수정의서

## 기준

C2_48H_FP32_V1은 TabPFN FP32, seed 42, 앙상블 4개이며 아래 순서의 49개 열을 받습니다. 학습·기존 성능 검증의 기준점은 실제 퇴원 48시간 전입니다. 연동 계약의 `prediction_time`은 의료진이 해당 입원에 대해 예측을 요청한 시각입니다. 요청 시각 기반 운용에 대한 검증 상태는 [API 명세](../model_api_c2/API_SPEC.md)에 적었습니다.

도희는 메타데이터 4개와 아래 표의 도희 소관 입력 32개를 전달합니다. API는 LOS와 Lab 결측 지표 16개를 파생해 49열을 순서대로 구성합니다. 동반질환은 안내문 생성 서비스의 별도 입력입니다.

## 추출·결측 규칙

모든 기준 시각은 동일 시간대로 비교합니다. 환자와 입원 키를 대조하고, 해당 요청 시각에 이미 조회 가능했던 값만 사용합니다. 요청 후 추가·수정된 값은 이전 요청에 소급 적용하지 않습니다.

| 구분 | 기존 C2 입력에서 확인된 규칙 | 요청 시각 연동 계약 |
| --- | --- | --- |
| 기본정보 | 입원 기준 나이, 성별과 예측 시점까지의 LOS | 도희는 요청 시각에 확인 가능한 입원 기준 값을 전달합니다. API는 두 시각 차이에서 LOS를 계산합니다. |
| Lab | charttime·storetime이 모두 기준 시각 이하인 현재 입원의 유한한 수치. First는 [입원, min(입원+24h, 기준 시각)]의 최초값, Last는 [max(입원, 기준 시각−48h), 기준 시각]의 최종값. 양 끝 포함. charttime → storetime → labevent_id 오름차순 정렬 후 처음/마지막을 선택 | 기준 시각에 요청 시각을 적용합니다. 두 시각 중 하나가 없거나 늦으면 해당 행을 제외합니다. 적격값이 없으면 null. 출처 단위를 확인해 표의 단위로 전달하며 확인할 수 없는 단위는 결측 처리합니다. First와 Last가 같은 기록일 수 있습니다. |
| 처방 | 기존 모델은 48h v2 처방 피처 5개를 사용합니다. 0/1은 문자열, 미확인은 Unknown입니다. 동결 입력 캐시는 상태값을 제공하며, 원천 변경 이력 전체를 검증한 상태는 아닙니다. | [max(입원, 요청−24h), 요청]과 겹치는 현재 입원의 경구·경장 처방 중 요청 시점까지 입력되어 조회 가능한 버전을 사용합니다. 해당 약제군 확인은 "1", 해당 경로의 관측 가능한 기록에서 해당 군 없음은 "0", 기록이나 시점 확인 불가는 "Unknown"입니다. 투여 여부와 별개입니다. 분류는 기존 v2 약제·경로 매핑과 대조 후 확정합니다. |
| ECG | 입원 이후부터 기준 시각까지 가장 최근 ECG 1건. 동률은 study_id가 큰 기록을 사용합니다. 수치 계산에 기기 결측 코드 29999·32767·−32768·65535·65534를 제외합니다. 판독 범주는 explicit(명시), uncertain(불확실), unmentioned(판독에서 미언급), no_ecg(적격 ECG 없음)입니다. | 시행 및 해당 필드의 기록·공개 시각이 요청 시각 이하여야 합니다. 적격 ECG가 없으면 수치 3개 null 및 판독 범주 3개 no_ecg. 원본 판독에서 학습 미관측 범주가 나오면 임의 매핑하지 않습니다. API 허용 목록 밖 값은 HTTP 422로 거부합니다. |
| Echo | 항목별로 입원~기준 시각 내 가장 최근 TTE 수치. 측정 시각 동률이면 measurement_id가 큰 기록. LVEF 0은 결측으로 처리합니다. | 측정 및 결과 공개가 요청 시각까지 확인되는 항목만 전달합니다. 미가용 항목은 null. 항목마다 선택된 검사가 다를 수 있습니다. |

처방 상태 변경은 요청 시점의 데이터 버전으로 확인해야 합니다. 단위 환산이나 임의의 수치 대체를 API에서 자동 수행하지 않습니다.

## 추출 검증 결과

### Creatinine

원본 추출에서 itemid 50912의 0값을 제외합니다. 48h 구축 단계에는 Creatinine 0값을 별도로 제거하는 처리가 없습니다. Lab 시계열을 itemid 50912로 필터링하고 최종 48h 임상 마스터의 First·Last 열을 각각 집계했습니다.

| 데이터 단계 | 전체 건수 | 0값 | 음수값 | 결측 |
| --- | ---: | ---: | ---: | ---: |
| Lab 시계열 `lab_timeseries_18_v2.parquet` | 70,770 | 0 | 0 | 0 |
| 최종 48h `creatinine_first` | 6,456 | 0 | 0 | 535 |
| 최종 48h `creatinine_last` | 6,456 | 0 | 0 | 439 |

기존 추출 규칙과 최종 데이터 상태는 일치합니다. Lab 시계열 파일의 직접적인 생성 이력은 확인되지 않았습니다. [전처리 명세](../model_api_c2/PREPROCESSING_SPEC.md#8-검증-범위-및-연동-한계)

### ECG 판독 범주

원본 판독 함수는 `explicit`, `uncertain`, `negative`, `unmentioned`, `no_report`를 반환할 수 있습니다. 복수 상태의 우선순위는 `explicit` > `uncertain` > `negative`입니다. 사용 가능한 ECG가 없으면 `no_ecg`를 사용합니다. 48h 데이터에서 `negative`와 `no_report`는 관측되지 않았습니다.

48h 임상 마스터와 멀티모달 데이터를 입원·분할·기준 시각 키로 일대일 결합하고, C2의 현재 입원 제한을 적용한 뒤 분할별로 집계했습니다. [현재 입원 제한 구현](../experiments/run_s5_history_48h.py)

| 변수 | 분할 | explicit | uncertain | unmentioned | no_ecg |
| --- | --- | ---: | ---: | ---: | ---: |
| AF | Train (4,540) | 625 | 26 | 1,933 | 1,956 |
| AF | Validation (926) | 137 | 4 | 341 | 444 |
| AF | Test (990) | 136 | 4 | 402 | 448 |
| LBBB | Train (4,540) | 230 | 0 | 2,354 | 1,956 |
| LBBB | Validation (926) | 49 | 0 | 433 | 444 |
| LBBB | Test (990) | 50 | 0 | 492 | 448 |
| LVH | Train (4,540) | 317 | 133 | 2,134 | 1,956 |
| LVH | Validation (926) | 57 | 24 | 401 | 444 |
| LVH | Test (990) | 57 | 22 | 463 | 448 |

제한 전 LBBB의 `uncertain` 2건은 모두 ECG 획득 시각이 입원 시각보다 앞섰습니다. 두 ECG가 현재 입원 범위에서 제외되면서 해당 입원의 판독값은 `no_ecg`가 됐습니다. Validation·Test에서 Train 미관측 범주는 0건이었습니다.

### ECG·Echo 획득 시각 및 가용률

최종 48h 데이터 6,456건에서 획득 시각이 있는 기록을 집계했습니다. 가용률은 전체 6,456건 대비 제한 전 또는 제한 후 획득 기록 비율입니다. 유효 수치값의 비결측 비율과 구분합니다.

| 검사 | 기존 기록 | 입원 이전 제외 | 현재 입원 유지 | 예측 이후 | 제한 전 가용률 | 제한 후 가용률 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ECG | 5,654 | 2,046 | 3,608 | 0 | 87.58% | 55.89% |
| LVEF | 5,142 | 2,135 | 3,007 | 0 | 79.65% | 46.58% |
| LVEDD | 5,285 | 2,172 | 3,113 | 0 | 81.86% | 48.22% |
| LA dimension | 5,270 | 2,196 | 3,074 | 0 | 81.63% | 47.61% |

획득 시각 기준 검증을 통과했습니다. ECG 원본의 `ecg_time`과 Echo 원본의 `measurement_datetime`으로 확인했으며, 별도의 판독·저장·결과 공개 시각은 없습니다. 실제 결과 가용 시각을 검증할 수 없어 후향 자료의 잠재적 시간적 누수 가능성이 남습니다. 운영에서는 예측 요청 당시 실제 조회 가능했던 결과만 사용합니다.

## 모델 입력 49열

| 순서 | 변수명 | 모델 입력 자료형 | 단위 | 담당 | 추출·결측 |
| --- | --- | --- | --- | --- | --- |
| 1 | age | int64 | 년 | 도희 | 입원일 기준 정수 만 나이. MIMIC 재현 기준은 anchor_age + 입원 연도 − anchor_year. 필수 |
| 2 | los_days | float64 | 일 | API | (prediction_time − admittime)의 경과 초 ÷ 86,400. 0 이상 |
| 3 | creatinine_first | float64 | mg/dL | 도희 | 크레아티닌, itemid 50912. First 규칙 적용. 없으면 null → NaN |
| 4 | creatinine_last | float64 | mg/dL | 도희 | 크레아티닌, itemid 50912. Last 규칙 적용. 없으면 null → NaN |
| 5 | bun_first | float64 | mg/dL | 도희 | 혈중요소질소, itemid 51006. First 규칙 적용. 없으면 null → NaN |
| 6 | bun_last | float64 | mg/dL | 도희 | 혈중요소질소, itemid 51006. Last 규칙 적용. 없으면 null → NaN |
| 7 | sodium_first | float64 | mEq/L | 도희 | 나트륨, itemid 50983. First 규칙 적용. 없으면 null → NaN |
| 8 | sodium_last | float64 | mEq/L | 도희 | 나트륨, itemid 50983. Last 규칙 적용. 없으면 null → NaN |
| 9 | potassium_first | float64 | mEq/L | 도희 | 칼륨, itemid 50971. First 규칙 적용. 없으면 null → NaN |
| 10 | potassium_last | float64 | mEq/L | 도희 | 칼륨, itemid 50971. Last 규칙 적용. 없으면 null → NaN |
| 11 | hemoglobin_first | float64 | g/dL | 도희 | 혈색소, itemid 51222. First 규칙 적용. 없으면 null → NaN |
| 12 | hemoglobin_last | float64 | g/dL | 도희 | 혈색소, itemid 51222. Last 규칙 적용. 없으면 null → NaN |
| 13 | wbc_first | float64 | K/µL (10³/µL) | 도희 | 백혈구, itemid 51301. First 규칙 적용. 없으면 null → NaN |
| 14 | wbc_last | float64 | K/µL (10³/µL) | 도희 | 백혈구, itemid 51301. Last 규칙 적용. 없으면 null → NaN |
| 15 | bicarbonate_first | float64 | mEq/L | 도희 | 중탄산염, itemid 50882. First 규칙 적용. 없으면 null → NaN |
| 16 | bicarbonate_last | float64 | mEq/L | 도희 | 중탄산염, itemid 50882. Last 규칙 적용. 없으면 null → NaN |
| 17 | glucose_first | float64 | mg/dL | 도희 | 포도당, itemid 50931. First 규칙 적용. 없으면 null → NaN |
| 18 | glucose_last | float64 | mg/dL | 도희 | 포도당, itemid 50931. Last 규칙 적용. 없으면 null → NaN |
| 19 | gender | 문자열 | — | 도희 | 기존 학습 범주 F / M. 필수 |
| 20 | rx_loop_diuretic_pre24h_enteral | 문자열 | — | 도희 | 루프 이뇨제. 처방 규칙 적용. "0" / "1" / "Unknown" |
| 21 | rx_beta_blocker_pre24h_enteral | 문자열 | — | 도희 | 베타차단제. 처방 규칙 적용. "0" / "1" / "Unknown" |
| 22 | rx_acei_pre24h_enteral | 문자열 | — | 도희 | ACE 억제제. 처방 규칙 적용. "0" / "1" / "Unknown" |
| 23 | rx_arb_pre24h_enteral | 문자열 | — | 도희 | 안지오텐신 II 수용체 차단제. 처방 규칙 적용. "0" / "1" / "Unknown" |
| 24 | rx_mra_pre24h_enteral | 문자열 | — | 도희 | 미네랄코르티코이드 수용체 길항제. 처방 규칙 적용. "0" / "1" / "Unknown" |
| 25 | creatinine_first_missing | int8 | 0/1 | API | `creatinine_first`이 null이면 1, 값이 있으면 0 |
| 26 | creatinine_last_missing | int8 | 0/1 | API | `creatinine_last`이 null이면 1, 값이 있으면 0 |
| 27 | bun_first_missing | int8 | 0/1 | API | `bun_first`이 null이면 1, 값이 있으면 0 |
| 28 | bun_last_missing | int8 | 0/1 | API | `bun_last`이 null이면 1, 값이 있으면 0 |
| 29 | sodium_first_missing | int8 | 0/1 | API | `sodium_first`이 null이면 1, 값이 있으면 0 |
| 30 | sodium_last_missing | int8 | 0/1 | API | `sodium_last`이 null이면 1, 값이 있으면 0 |
| 31 | potassium_first_missing | int8 | 0/1 | API | `potassium_first`이 null이면 1, 값이 있으면 0 |
| 32 | potassium_last_missing | int8 | 0/1 | API | `potassium_last`이 null이면 1, 값이 있으면 0 |
| 33 | hemoglobin_first_missing | int8 | 0/1 | API | `hemoglobin_first`이 null이면 1, 값이 있으면 0 |
| 34 | hemoglobin_last_missing | int8 | 0/1 | API | `hemoglobin_last`이 null이면 1, 값이 있으면 0 |
| 35 | wbc_first_missing | int8 | 0/1 | API | `wbc_first`이 null이면 1, 값이 있으면 0 |
| 36 | wbc_last_missing | int8 | 0/1 | API | `wbc_last`이 null이면 1, 값이 있으면 0 |
| 37 | bicarbonate_first_missing | int8 | 0/1 | API | `bicarbonate_first`이 null이면 1, 값이 있으면 0 |
| 38 | bicarbonate_last_missing | int8 | 0/1 | API | `bicarbonate_last`이 null이면 1, 값이 있으면 0 |
| 39 | glucose_first_missing | int8 | 0/1 | API | `glucose_first`이 null이면 1, 값이 있으면 0 |
| 40 | glucose_last_missing | int8 | 0/1 | API | `glucose_last`이 null이면 1, 값이 있으면 0 |
| 41 | heart_rate | float64 | bpm | 도희 | 유효 RR에서 60000 / RR(ms). 유효값이 없으면 null → NaN |
| 42 | qrs_duration | float64 | ms | 도희 | 양수 QRS end − QRS onset. 유효값이 없으면 null → NaN |
| 43 | qtc_bazett | float64 | ms | 도희 | 양수 QT(ms) / √(RR(ms)/1000), QT = T end − QRS onset. 유효값이 없으면 null → NaN |
| 44 | ecg_af_status | 문자열 | — | 도희 | 심방세동 판독. ECG 범주 규칙 적용 |
| 45 | ecg_lbbb_status | 문자열 | — | 도희 | 좌각차단 판독. explicit / no_ecg / unmentioned 허용 |
| 46 | ecg_lvh_status | 문자열 | — | 도희 | 좌심실비대 판독. ECG 범주 규칙 적용 |
| 47 | echo_lvef | float64 | % | 도희 | 좌심실 박출률, 55%는 55. LVEF 0은 원본 추출 규칙에 따라 결측. 유효값이 없으면 null → NaN |
| 48 | echo_lvedd | float64 | cm | 도희 | 좌심실 이완기말 직경. 유효값이 없으면 null → NaN |
| 49 | echo_la_dimen | float64 | cm | 도희 | 좌심방 직경. 유효값이 없으면 null → NaN |

수치형 JSON `null`은 모델의 `NaN`으로 유지합니다. NaN/Infinity 문자열이나 비유한 JSON 숫자, 0으로 채운 결측, 미정의 범주 사용을 피합니다. First/Last 16개가 모두 결측이면 16개 지표를 모두 1로 파생하고 예측은 계속합니다.

열 순서와 API 입력 제약은 [동결 열 순서](../final_model/configs/feature_order.csv) 및 [운영 전처리 명세](../model_api_c2/PREPROCESSING_SPEC.md)를 참조합니다.
