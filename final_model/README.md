# 최종 C2 모델

**C2_48H_FP32_V1**은 TabPFN의 FP32 모델이며 seed 42와 estimator 4개를 사용한다. 모델 입력 49개는 API가 요청 필드 36개 중 메타데이터 4개를 제외한 32개에 파생 변수 17개를 더해 구성한다. 과거 입원 이력과 동반질환은 임상 참고 정보로만 사용한다. ECG·Echo 입력은 현재 입원으로 제한한다.

학습과 후향 검증 기준은 실제 퇴원 48시간 전이다. 운영 기준은 의료진의 실제 예측 요청 시각이다. Platt 보정 확률에 고정 임계값 0.33을 적용한다. 0.33 이상은 집중관리군이고 미만은 표준관리군이다. API의 Permutation SHAP은 보정 확률을 설명하며 학습 Background 8×49, seed 42, `max_evals=495`, `batch_size=128`을 사용한다. [API 및 전처리 안내](../model_api_c2/README.md)

## 설정과 재현 경로

- [동결 모델 설정](configs/final_config.json), [학습 설정](configs/training_config.json), [피처 순서](configs/feature_order.csv), [아티팩트 해시](configs/sha256_manifest.json)
- 입원 이력 제거와 현재 입원 영상 제한, C2 학습은 [run_s5_history_48h.py](../experiments/run_s5_history_48h.py)의 C2 실험에 있다. [train_structured_48h.py](../experiments/train_structured_48h.py)는 당시 C2 코드가 해시를 확인하는 전처리 원본이다. 이전 S5는 [별도 사본](../experiments/model_48h/train_structured_48h.py)을 참조한다.
- 동반질환 ablation, 최소 이력, 멀티시드, 가중 앙상블, 임계값 민감도는 `experiments/`에 보존했다. [재현 검증](../experiments/verify_s5_c2_final_48h.py), [결측 스트레스](../experiments/verify_c2_missingness_48h.py), [시간창 민감도](../results/c2_cutoff_validation_48h_01/evaluate.py)를 함께 참조한다. 시간창 검증은 후향 자료를 사용했다. 별도 기관 데이터 이식성은 미검증이다.
- [Platt 비교·적합](../experiments/compare_s5_c2_calibration_48h.py)의 연구 설정과 [기존 Test 평가](../results/final_c2_test_48h_01/evaluate.py)는 당시 0.30 기준을 보존한다. 운영 0.33의 [Test 집계](../results/final_c2_test_threshold033_48h_01/policy_metrics.csv)는 기존 Test 확률 990건을 고정 임계값으로 재집계한 결과다. 집중관리군 304건 중 실제 재입원은 112건이었다. 동결 설정의 `independent_test_completed`는 모델 동결 당시의 값을 보존한다.
- [운영 SHAP](../model_api_c2/explainer.py)과 [API 검증 스크립트](../model_api_c2/verify_api.py)는 최종 C2용이다. [이전 오프라인 SHAP 구현](../results/final_c2_xai_48h_01/c2_shap.py)과 [당시 집계 검증](verification/historical_xai_report.json)은 0.30 연구 정책의 기록이다.

## 외부 의존성

공개 저장소의 설정과 코드만으로는 모델을 실행할 수 없다. 승인된 보관 위치에서 `model.tabpfn_fit`, `platt_calibrator.joblib`, `shap_background.joblib`을 받아 [API 안내](../model_api_c2/README.md)의 경로에 배치한다. 환자 단위 데이터, 저장 예측, 설명값은 별도 승인 환경에서 관리한다. 재현 스크립트에는 48시간 임상·멀티모달 캐시, 분할·라벨, 원본 영상·검사·처방 캐시, 검증용 참조 예측 및 실험별 모델이 추가로 필요하다. 각 스크립트의 경로와 해시를 확인하고 저장소 루트를 작업 디렉터리로 사용한다. TabPFN·PyTorch·SHAP 버전은 [제약 파일](../model_api_c2/constraints.txt)을 참조한다. 분석 스크립트에는 PyArrow, SciPy, scikit-learn, Matplotlib도 필요하다.
