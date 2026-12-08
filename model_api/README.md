> 이전 S5 API의 보존 문서입니다. 현재 운영 모델은 [C2 API](../model_api_c2/README.md)를 참조하세요.

# 심부전 30일 재입원 위험 예측 CDSS API

## 1. 모델 개요

- 모델: S5_48H_FP32 (TabPFN-v3.5)
- 예측 대상: 심부전 입원 환자
- 예측 목표: 퇴원 후 30일 이내 모든 원인 비계획 재입원
- 예측 시점: 퇴원 예정 48시간 전
- 입력 변수: 72개
- 확률 보정: Platt Scaling
- 설명 기법: Permutation SHAP

## 2. 실행 환경

검증된 Conda 환경: hf-xai

GPU: NVIDIA CUDA 지원 GPU
PyTorch: 2.10.0+cu128

기존 모델 실행 환경에서 API 패키지 설치:

python -m pip install -c model_api/constraints.txt fastapi==0.165.0 httpx==0.29.0

전체 패키지 버전은 requirements.txt 참조.

신규 환경 구축 시 CUDA 호환 PyTorch 및
TabPFN 모델 체크포인트 확보가 별도로 필요할 수 있음.

## 3. 필수 모델 파일

results/final_s5_48h_fp32/
- S5_48H_FP32.tabpfn_fit
- platt_calibrator.joblib
- final_config.json
- feature_order.csv

results/final_s5_xai_48h_01/
- shap_background.joblib

## 4. 서버 실행

프로젝트 루트에서 실행:

conda activate hf-xai

CUDA_VISIBLE_DEVICES=0 HF_DEVICE=cuda:0 uvicorn model_api.main:app \
  --host 127.0.0.1 \
  --port 8001 \
  --workers 1 --no-proxy-headers

CUDA_VISIBLE_DEVICES는 사용 가능한 GPU에 맞게 설정.

GPU 모델의 중복 로딩 방지를 위해 worker 1개 사용.

## 5. 서버 확인

curl http://127.0.0.1:8001/health

Swagger UI:
http://127.0.0.1:8001/docs

모델 정보:
http://127.0.0.1:8001/model-info

## 6. 관련 문서

- API_SPEC.md: API 요청 및 응답 규격
- PREPROCESSING_SPEC.md: 데이터 전달 및 전처리 범위
- examples/openapi.json: 실제 API 인터페이스
- examples/model_info.json: 실제 모델 설정
- examples/request_schema.json: 요청 JSON 스키마
- examples/request_example.json: 형식 설명용 요청 예시
- examples/response_example.json: 형식 설명용 응답 예시

## 7. 검증 결과

2026-12-03 기준 API 안정성 개선 후 검증 결과.

| 검증 항목 | 결과 |
|---|---|
| Python 문법 검증 | 9개 파일 PASS |
| 전처리 재현성 | Test 990건 × 72개 변수 |
| Schema 오류 | 0건 |
| 전처리 불일치 | 0건 |
| HTTP 예측 검증 | 10건 PASS |
| 예측 확률 MAE | 2.105e-7 |
| 예측 확률 최대 절대차 | 1.064e-6 |
| 관리군 분류 불일치 | 0건 |
| HTTP SHAP 검증 | 10건 PASS |
| 예측 및 설명 API 확률 차이 | 0.0 |
| 최대 SHAP 가산성 오차 | 2.046e-7 |
| 반복 SHAP 검증 | 2건, 반환 기여도 차이 0%p |
| 평균 SHAP HTTP 응답 시간 | 8.64초 |
| 최대 SHAP HTTP 응답 시간 | 8.87초 |
| 임계값 경계 검증 | 5건 PASS |
| 오류 응답 개인정보 보호 검증 | PASS |
| 운영 서버 반영 및 재현성 검증 | PASS |

독립 테스트 서버와 운영 서버에서 동일한
예측 재현성 및 SHAP 가산성 검증 결과를 확인하였다.

## 8. 주의사항

공개용 코드는 localhost 접근만 기본 허용한다.
외부 접근 시 HF_ALLOWED_IPS 환경변수에 허용 IP를 지정한다.
API Key 인증은 구현되어 있으나 기본 활성화되지 않는다.

학습된 모델, 확률 보정 객체, SHAP Background 및
MIMIC-IV 환자 데이터는 저장소에 포함하지 않는다.
실제 서비스 연동 전 인증 및 접근 제어 설정 필요.
동시 요청 처리 및 신규 설치 환경 재현성은 별도 검증 필요.
가상 환자 10명 통합 테스트는 보류 상태.

모델 예측은 임상적 의사결정을 보조하는 정보이며
확정적인 재입원 판단이나 치료 권고로 사용하지 않음.

모델과 SHAP Background는 접근 권한이 있는 환경에서만 사용.
