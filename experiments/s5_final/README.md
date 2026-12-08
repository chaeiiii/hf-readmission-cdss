# 이전 S5 모델의 학습·평가·설명 기록

심부전 입원 환자의 퇴원 후 30일 이내 비계획 재입원
위험을 예측했던 이전 HeartLink 모델이다. 현재 운영 모델은 [C2](../../final_model/README.md)다.

## 모델 설정

- Model: S5_TabPFN_48h_FP32
- Prediction cutoff: 퇴원 48시간 전
- Input features: 72
- Estimators: 4
- Random state: 42
- Fit mode: low_memory
- Memory saving mode: auto
- Inference precision: float32
- Calibration: Platt logit

## 관리군 분류 기준

- 일괄 분류: 보정 전 예측 확률 상위 25%
- 선정 인원: ceil(N * 0.25)
- 동점 처리: hadm_id 오름차순
- 개별 분류: 보정 확률 >= 0.3294966258804802
- 분류 결과: 집중관리군 / 표준관리군

## Scripts

| 파일 | 역할 |
|---|---|
| freeze_final_s5_48h.py | 최종 모델 확정 및 저장 |
| update_final_threshold_48h.py | 운영 임계값 설정 |
| verify_final_s5_reload_48h.py | 모델 재로딩 및 재현성 검증 |
| evaluate_final_s5_test_48h.py | 최종 Test 평가 |
| build_final_s5_xai_48h.py | 최종 모델 SHAP 설명 구축 |

## Configurations

- configs/final_config.json: 최종 설정 및 72개 입력 변수 순서
- configs/run_config.json: 원본 학습 설정
- verification/: 재현성, Test 평가 및 XAI 검증 기록

## Environment

- TabPFN: 9.2.0
- PyTorch: 2.10.0+cu128
- scikit-learn: 1.9.1
- NumPy: 2.5.2
- pandas: 3.0.6
- joblib: 1.6.0

## Reproduction

프로젝트 루트를 기준으로 실행한다. 예를 들어 모델 재로딩 검증은 `python experiments/s5_final/verify_final_s5_reload_48h.py`를 사용한다.

원본 학습 결과 경로:
results/structured_48h_fp32_01/

최종 모델 저장 경로:
results/final_s5_48h_fp32/

configs/와 verification/은 설정 및 검증 기록의 보존본이다.
실행 시에는 각 스크립트가 참조하는 results/ 경로에
필요한 입력 파일과 학습 결과가 준비되어 있어야 한다.

## Data Security

MIMIC 원본 및 환자별 파생 데이터, 학습된 모델,
보정 객체, 환자별 예측 및 SHAP 결과는 포함하지 않는다.

따라서 저장소의 코드와 설정 파일만으로 즉시 추론할 수 없으며,
승인된 데이터 접근 환경과 별도의 모델 구축이 필요하다.
