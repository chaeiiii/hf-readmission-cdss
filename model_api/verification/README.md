# API 검증

## 검증 코드

프로젝트 루트에서 실행한다.

| 검증 | 실행 명령 |
|---|---|
| 전처리 | python -m model_api.verify_api --preprocessing-only |
| HTTP 예측 | python -m model_api.verify_api |
| HTTP SHAP | python -m model_api.verification.verify_shap |
| 임계값 경계 | python -m model_api.verification.verify_threshold |
| 오류 응답 보안 | python -m model_api.verification.verify_privacy |

## 실행 조건

- 기존 API 실행 환경 및 최종 모델 설정 필요.
- 전처리, HTTP 예측 및 SHAP 검증은 권한이 있는
  환경에서 기존 Test 데이터와 평가 결과 확보 필요.
- HTTP 검증은 localhost API만 허용.
- 임계값 검증은 실제 모델 추론 없이 분류 로직을 확인.
- 오류 응답 보안 검증에는 가상 입력만 사용.

## 검증 결과

api_verification_report.json은 2026-12-03에 수행한
테스트 서버 및 운영 서버 검증의 집계 기록이다.

실제 환자별 입력, 예측 결과 및 SHAP 값은 포함하지 않는다.
공개용 스크립트는 기존 검증 로직을 정리한 버전이다.
