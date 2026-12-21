# C2 API 연동 예시

| 파일 | 내용 |
|---|---|
| `request_example.json` | 두 예측 엔드포인트에 사용할 수 있는 가상 환자 요청. 음수 ID와 모든 입력값은 예시용이다. |
| `prediction_example.json` | 가상 요청에 대한 `POST /predict`의 실제 응답 |
| `response_example.json` | 같은 요청에 대한 `POST /predict-with-explanation`의 실제 응답 |
| `request_schema.json` | `schemas.py`의 `PredictionRequest` JSON Schema |
| `response_schema.json` | `schemas.py`의 `PredictionWithExplanation` JSON Schema |
| `model_info.json` | 검증 서버의 `GET /model-info` 응답 |
| `openapi.json` | 검증 서버의 `GET /openapi.json` 응답. 두 예측 응답 스키마를 모두 포함한다. |

예측·설명 응답은 C2_48H_FP32_V1의 FastAPI 테스트 클라이언트로 가상 요청을 실행해 생성했다. 관리군은 반올림 전 보정 확률과 고정 임계값 0.33으로 결정된다. SHAP 기여도는 퍼센트포인트다.
