# 모델 API 인터페이스 명세

## 1. 엔드포인트

C2 검증 주소는 `http://127.0.0.1:8010`이다.

| Method | Endpoint | 기능 |
|---|---|---|
| GET | /health | 모델 및 서버 상태 |
| GET | /model-info | 모델 설정 및 입력 변수 |
| POST | /predict | 위험 확률 및 관리군 |
| POST | /explain | 예측 및 SHAP 설명 |
| POST | /predict-with-explanation | 예측 및 SHAP 설명 |
| GET | /docs | Swagger UI |
| GET | /openapi.json | API 인터페이스 명세 |

/explain과 /predict-with-explanation은 동일한 응답 구조를 사용함.
설명 요청 시 모델 예측을 다시 수행함.

## 2. 요청 데이터

Content-Type: application/json

- 메타데이터: 4개
- DB 전달 변수: 32개
- 전체 요청 필드: 36개 (메타데이터 4개 포함)
- API 내부 생성 변수: 17개
- 최종 모델 입력: 49개

메타데이터:
subject_id, hadm_id, admittime, prediction_time

36개 키는 모두 필수다. 추가 필드는 HTTP 422를 반환한다. 결측 허용 수치에는 `null`을 사용한다. 두 시각은 ISO 8601 형식이며 시간대 오프셋 포함 여부가 같아야 한다. `prediction_time`은 입원 시각 이상이어야 한다.

학습 기준은 실제 퇴원 48시간 전이다. 운영에서는 의료진의 예측 요청 시각을 `prediction_time`에 넣는다. 과거 입원 이력과 동반질환은 예측 요청과 모델 입력에서 제외하고 별도의 임상 참고 정보로만 활용한다. ECG·Echo는 현재 입원으로 제한한다. 허용 범주와 추출 규칙은 [전처리 명세](PREPROCESSING_SPEC.md)에 따른다.

Creatinine(itemid 50912)의 0값은 원본 추출에서 제외한다. ECG는 필드별 허용 범주만 받으며 그 밖의 범주는 HTTP 422로 거부한다. 호출 측은 미관측 범주를 임의 매핑하지 않는다. ECG·Echo는 획득 시각 기준 검증을 통과했다. 별도의 판독·저장·결과 공개 시각이 없어 실제 결과 가용 시각은 검증할 수 없었으며, 후향 검증에 시간적 누수가 있었을 가능성이 남는다. 운영에서는 예측 요청 당시 실제 조회 가능했던 결과만 전달한다. [전처리 검증 수치 및 한계](PREPROCESSING_SPEC.md#8-검증-범위-및-연동-한계)

## 3. 예측 응답

| 필드 | 설명 |
|---|---|
| subject_id | 환자 ID |
| hadm_id | 입원 ID |
| prediction_time | 예측 기준 시각 |
| model_version | C2_48H_FP32_V1 |
| raw_probability | 보정 전 재입원 예측 확률 |
| risk_probability | Platt 보정 후 예측 확률 |
| threshold | 관리군 분류 임계값 |
| management_group | 관리군 |

확률 범위는 0~1이며 화면 표시 시 100을 곱하여 백분율로 변환.

## 4. 관리군 분류 기준

반올림 전 Platt 보정 확률에 고정 임계값 0.33을 적용한다.

- `risk_probability >= 0.33`이면 집중관리군
- `risk_probability < 0.33`이면 표준관리군

## 5. SHAP 설명

설명 대상: Platt 보정 후 예측 확률
설명 기법: Permutation SHAP

학습 분할의 Background 8×49, seed 42, `max_evals=495`, `batch_size=128`을 사용한다. 설명 엔드포인트는 예측 응답에 `explanation` 객체를 추가한다.

| 필드 | 설명 |
|---|---|
| method | Permutation SHAP |
| probability_type | platt_calibrated |
| base_probability | 기준 예측 확률 |
| unit | percentage_point |
| risk_increasing_factors | 양의 기여도 상위 최대 5개 |
| risk_decreasing_factors | 음의 기여도 상위 최대 5개 |
| other_contribution_pp | 나머지 변수의 기여도 합 |
| reconstructed_probability | SHAP 재구성 확률 |
| additivity_error | 재구성 오차 |

개별 기여 요인 반환 필드:
- feature: 모델 변수명
- value: 모델 입력값
- shap_pp: 예측 확률 기여도(%p)
- direction: increase 또는 decrease

값이 null인 변수와 이름이 _missing으로 끝나는 결측 지표는 순위를 매기기 전에 제외한다.
실제 입력값 0은 유효하다. 각 방향에서 최대 5개를 표시하고, 표시하지 않은 기여도는
other_contribution_pp에 포함한다. 49개 변수 전체에 대해 495회 평가 예산을 사용한다.

재구성 공식:

예측 확률 =
기준 확률 +
(표시된 증가 및 감소 기여도 합 + 기타 기여도 합) / 100

SHAP은 모델의 예측 기여도를 설명하며
임상적 인과관계 또는 치료 효과를 의미하지 않음.

## 6. 오류 응답

- HTTP 200: 정상 처리
- HTTP 403: 허용 목록에 없는 IP
- HTTP 422: 요청 스키마 또는 입력값 검증 실패
- HTTP 500: 모델 예측 또는 설명 생성 실패

## 7. 연동 권장 방식

위험 확률 및 관리군만 필요한 경우 /predict 호출.
설명이 필요한 경우 /predict-with-explanation 호출.

설명 생성은 예측보다 시간이 오래 걸리므로
백엔드 요청 시간 제한을 충분히 설정할 것.

## 8. 접근 제한 및 보안

- IP 허용 목록 기반 접근 제한 적용.
- HF_ALLOWED_IPS 환경변수로 허용 IP를 지정할 수 있다. 공개 배포본의 기본 허용 IP는 127.0.0.1이다.
- 허용되지 않은 IP 요청은 HTTP 403 반환.
- API Key 인증 기능은 구현되어 있으나 현재 활성화하지 않음.
- HF_API_KEY 환경변수 또는 별도 인증 파일 사용 가능.
- HTTP 422 응답에서 실제 입력값 및 검증 상세 메시지는 제외.
- 예측 및 설명 실패 로그에 환자별 입력값을 기록하지 않음.

## 9. 일괄 선정과 개별 예측의 구분

- 개별 API는 환자별 보정 확률에 고정 임계값을 적용하므로 전체 요청의 집중관리군 비율은 달라질 수 있다.
- 일괄 선정 전용 엔드포인트는 제공하지 않는다.
