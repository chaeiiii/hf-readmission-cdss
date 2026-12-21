# 심부전 30일 재입원 위험 예측 CDSS API

## 1. 모델 개요

- 모델: C2_48H_FP32_V1 (TabPFN-v3.5)
- 예측 대상: 심부전 입원 환자
- 예측 목표: 퇴원 후 30일 이내 모든 원인 비계획 재입원
- 학습 기준 시각은 실제 퇴원 48시간 전이며, 운영 기준 시각은 의료진의 예측 요청 시각이다.
- 모델 입력은 49개다. 요청 필드 36개는 메타데이터 4개와 DB 전달 변수 32개로 구성되며, API가 파생 변수 17개를 생성한다.
- 과거 입원 이력과 동반질환은 임상 참고 정보로만 활용한다. ECG·Echo는 현재 입원 자료로 제한한다.
- Platt 보정 후 반올림 전 확률에 고정 임계값 0.33을 적용한다. 0.33 이상이면 집중관리군이다.
- Permutation SHAP은 학습 분할의 Background 8×49, seed 42, `max_evals=495`, `batch_size=128`을 사용한다.

## 2. 실행 환경

검증된 Conda 환경: hf-xai

GPU: NVIDIA CUDA 지원 GPU
PyTorch: 2.10.0+cu128

기존 모델 실행 환경에서 API 패키지 설치:

python -m pip install -c model_api_c2/constraints.txt fastapi==0.165.0 httpx==0.29.0

전체 패키지 버전은 requirements.txt 참조.

신규 환경 구축 시 CUDA 호환 PyTorch 및
TabPFN 모델 체크포인트 확보가 별도로 필요할 수 있음.

## 3. 필수 모델 파일

API는 기본적으로 아래 아티팩트 경로를 사용한다. `HF_C2_MODEL_DIR`과 `HF_C2_XAI_DIR`로 승인된 경로를 지정할 수 있다.

`results/final_c2_48h_fp32/`

- model.tabpfn_fit
- platt_calibrator.joblib
- final_config.json
- feature_order.csv

`results/final_c2_xai_48h_01/`

- shap_background.joblib

기본 모델 경로에 설정 파일이 없으면 저장소의 [공개 C2 설정](../final_model/configs/final_config.json)을 읽는다. 바이너리는 별도로 준비해야 한다.

## 4. 검증 서버 실행

프로젝트 루트에서 실행:

conda activate hf-xai

CUDA_VISIBLE_DEVICES=1 uvicorn model_api_c2.main:app \
  --host 127.0.0.1 \
  --port 8010 \
  --workers 1

CUDA_VISIBLE_DEVICES는 사용 가능한 GPU에 맞게 설정.

GPU 모델의 중복 로딩 방지를 위해 worker 1개 사용.

## 5. 서버 확인

curl http://127.0.0.1:8010/health

Swagger UI:
http://127.0.0.1:8010/docs

모델 정보:
http://127.0.0.1:8010/model-info

## 6. 관련 문서

- API_SPEC.md: API 요청 및 응답 규격
- PREPROCESSING_SPEC.md: 데이터 전달 및 전처리 범위
- 가상 요청과 실제 검증 응답은 [JSON 예시](examples/README.md)를 참조한다.

## 7. 기존 검증 기록

- Validation 926건 × 49개 입력 열 전처리 일치 PASS
- 포트 8010에서 HTTP 예측 확률과 임계값 경계 양쪽의 관리군 분류 검증 PASS
- HTTP SHAP 응답과 가산성 검증 PASS
- 제외 필드, 미허용 범주, 음수 나이, 시각 역전에 대한 HTTP 422 검증 PASS

검증 범위와 허용 오차는 [verify_api.py](verify_api.py)에 정의되어 있다.

- Creatinine 원본 추출은 itemid 50912의 0값을 제외한다. Lab 시계열 70,770건과 최종 48h 데이터 6,456건에서 Creatinine 0값과 음수값이 없었다.
- ECG에서 Validation·Test의 Train 미관측 범주는 0건이었다. API의 필드별 허용 범주를 유지하며 목록 밖 값은 HTTP 422로 거부한다.
- ECG·Echo 획득 시각 검증은 PASS였다. 예측 이후 획득 기록은 0건이었다.

## 8. 주의사항

위 검증 실행 예시는 localhost에 바인딩한다. 외부 접근은 별도 설정이 필요하다.
실제 서비스 연동 전 인증 및 접근 제어 설정 필요.
동시 요청 처리 및 신규 설치 환경 재현성은 별도 검증 필요.
Lab 시계열 파일의 직접적인 생성 이력은 미확인이다. ECG·Echo 원본에 별도의 판독·저장·결과 공개 시각이 없어 실제 결과 가용 시각은 검증할 수 없었다. 후향 검증의 잠재적 시간적 누수 가능성이 남으며, 운영에서는 예측 요청 당시 실제 조회 가능했던 결과만 사용한다. [전처리 검증 수치 및 한계](PREPROCESSING_SPEC.md#8-검증-범위-및-연동-한계)

모델 예측은 임상적 의사결정을 보조하는 정보이며
확정적인 재입원 판단이나 치료 권고로 사용하지 않음.

모델과 SHAP Background는 접근 권한이 있는 환경에서만 사용.


## 비공개 입력을 이용한 로컬 회귀 검증

승인된 환경에서 HF_API_KEY를 임시 주입하고 HF_ALLOWED_IPS에 루프백 주소를 허용한다.
HF_C2_MODEL_DIR에 동결 모델·보정기·설정 및 validation_raw_predictions.csv와 validation_reference_predictions.csv를 둔다.
HF_C2_XAI_DIR은 승인된 shap_background.joblib이 있는 디렉터리다.
TabPFN 기반 체크포인트와 PyArrow도 필요하다.

HF_VALIDATION_ROOT에 기존 검증 자료 루트를 지정한다. 생략하면 저장소 루트를 사용한다.
검증 시 다음 하위 경로를 읽는다.

- data/processed 아래 hf_clinical_master_48h.parquet, hf_multimodal_structured_48h.parquet
- results/final_s5_48h_fp32 아래 final_config.json, validation_reference_predictions.csv
- results/s5_history_48h_01/C2 아래 complete.json, feature_order.csv, validation_predictions.csv

저장소 루트에서 python -B -m model_api_c2.verify_api --in-process 명령으로 외부 포트를 열지 않고 실행한다.
기존 로컬 HTTP 서버를 시험할 때는 --in-process를 생략한다. 검증은 assert를 사용하므로 Python 최적화 옵션을 끈다.
결측과 결측 지표는 표시에서 제외하며, 표시되지 않은 기여도는 기타 기여도에 합산한다.
