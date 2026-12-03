# 모델 API 인터페이스 명세

## 1. 엔드포인트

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
- DB 전달 변수: 55개
- API 내부 생성 변수: 17개
- 최종 모델 입력: 72개

메타데이터:
subject_id, hadm_id, admittime, prediction_time

55개 입력 변수는 모두 키를 포함해야 함.
결측 허용 수치형 변수는 null 사용.
범주형 변수는 지정된 문자열 사용.
날짜는 ISO 8601 형식 사용.

실제 퇴원 시각은 요청 필수 항목이 아님.

## 3. 예측 응답

| 필드 | 설명 |
|---|---|
| subject_id | 환자 ID |
| hadm_id | 입원 ID |
| prediction_time | 예측 기준 시각 |
| model_version | 모델 버전 |
| raw_probability | 보정 전 재입원 예측 확률 |
| risk_probability | Platt 보정 후 예측 확률 |
| threshold | 관리군 분류 임계값 |
| management_group | 관리군 |

확률 범위는 0~1이며 화면 표시 시 100을 곱하여 백분율로 변환.

## 4. 관리군 분류 기준

Platt 보정 후 확률을 기준으로 분류.

임계값: 0.3294966258804802

- risk_probability >= threshold: 집중관리군
- risk_probability < threshold: 표준관리군

Validation 상위 25% 경계를 기준으로 확정한 고정 임계값.
환자별 API 예측에서는 집중관리군 비율이 25%로 고정되지 않음.

화면 표시용 반올림 확률이 아닌 원래 확률로 분류.

## 5. SHAP 설명

설명 대상: Platt 보정 후 예측 확률
설명 기법: Permutation SHAP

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

재구성 공식:

예측 확률 =
기준 확률 +
(표시된 증가 및 감소 기여도 합 + 기타 기여도 합) / 100

SHAP은 모델의 예측 기여도를 설명하며
임상적 인과관계 또는 치료 효과를 의미하지 않음.

## 6. 오류 응답

- HTTP 200: 정상 처리
- HTTP 422: 요청 스키마 또는 입력값 검증 실패
- HTTP 500: 모델 예측 또는 설명 생성 실패

## 7. 연동 권장 방식

위험 확률 및 관리군만 필요한 경우 /predict 호출.
설명이 필요한 경우 /predict-with-explanation 호출.

설명 생성은 예측보다 시간이 오래 걸리므로
백엔드 요청 시간 제한을 충분히 설정할 것.

## 8. 접근 제한 및 보안

- 현재 IP 허용 목록 기반 접근 제한 적용.
- HF_ALLOWED_IPS 환경변수로 허용 IP 지정 가능.
- 허용되지 않은 IP 요청은 HTTP 403 반환.
- API Key 인증 기능은 구현되어 있으나 현재 활성화하지 않음.
- HF_API_KEY 환경변수 또는 별도 인증 파일 사용 가능.
- HTTP 422 응답에서 실제 입력값 및 검증 상세 메시지는 제외.
- 예측 및 설명 실패 로그에 환자별 입력값을 기록하지 않음.

## 9. 일괄 선정과 개별 예측의 구분

- 일괄 선정 정책: 보정 전 확률 상위 25%.
- 개별 API: Platt 보정 확률과 고정 임계값으로 분류.
- 현재 일괄 선정 전용 엔드포인트는 제공하지 않음.
