# HeartLink 심부전 재입원 위험 예측

HeartLink는 심부전 입원 환자의 퇴원 후 30일 이내 비계획 재입원 위험을 예측한다. 현재 최종 모델은 **C2_48H_FP32_V1**이다.

| 경로 | 내용 |
|---|---|
| [final_model/](final_model/README.md) | 최종 C2 설정, 입력 순서, 평가 및 재현 안내 |
| [model_api_c2/](model_api_c2/README.md) | C2 API 코드, 인터페이스, 전처리, 검증 및 가상 환자 JSON 예시 |
| [docs/](docs/C2_VARIABLE_DICTIONARY.md) | C2 변수 정의와 추출 기준 |
| `experiments/` | 학습, 이력·동반질환 ablation, 강건성 및 앙상블 실험 |
| `results/` | 비식별 집계 성능과 검증 설정 |
| [experiments/s5_final/](experiments/s5_final/README.md) | 이전 S5 모델의 학습·평가·SHAP 코드와 설정 |
| [model_api/](model_api/README.md) | 이전 S5 API |

승인된 모델 아티팩트를 배치하고 저장소 루트에서 `uvicorn model_api_c2.main:app --host 127.0.0.1 --port 8010 --workers 1`로 실행한다. 설치, 경로 설정, 예측 호출은 [C2 API 안내](model_api_c2/README.md)를 따른다.
