# ECG Waveform Embedding

12유도 ECG 파형의 임베딩을 추출하고 심부전 환자의
30일 이내 비계획 재입원 예측에 활용하기 위한 실험 코드이다.

## 외부 모델

- Model: 12-lead ECGFounder
- Repository: https://github.com/PKUDigitalHealth/ECGFounder
- License: MIT
- Copyright: 2025 PKUDigitalHealth
- Commit: 04edac702b61c91face519774ddcc0cd712fef23

## ECGFounder 설치

프로젝트 루트에서 실행한다.

```bash
git clone https://github.com/PKUDigitalHealth/ECGFounder.git experiments/ecg_waveform/ECGFounder
git -C experiments/ecg_waveform/ECGFounder checkout 04edac702b61c91face519774ddcc0cd712fef23
```

공식 저장소의 안내에 따라 모델 가중치를 확보한 후
다음 경로에 배치한다.

`experiments/ecg_waveform/ECGFounder/checkpoint/12_lead_ECGFounder.pth`

## 실험 코드

| 파일 | 역할 |
|---|---|
| download_ecg_waveforms.py | ECG 원본 파형 다운로드 |
| validate_ecg_waveforms.py | 파형 데이터 품질 검증 |
| ecgfounder_utils.py | 파형 전처리 및 인코더 로딩 |
| extract_ecg_embeddings.py | ECG 임베딩 추출 |
| run_ecg_embedding_only.py | ECG 임베딩 단독 예측 실험 |
| run_ecg_embedding_fusion.py | 임상 변수와 ECG 임베딩 결합 실험 |

## 데이터 보안

MIMIC 원본 파형, 환자별 임베딩, 예측 결과,
인증 정보 및 모델 가중치는 저장소에 포함하지 않는다.
