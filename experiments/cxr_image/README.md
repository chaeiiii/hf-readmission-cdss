# CXR Image Embedding

흉부 X-ray 이미지 임베딩을 활용한 심부전 환자의
30일 이내 비계획 재입원 예측 실험 코드이다.

## Encoder

- Library: TorchXRayVision 1.5.7
- Architecture: DenseNet121
- Weights: densenet121-res224-chex
- Image size: 224 x 224
- Embedding dimension: 1024
- Training strategy: Frozen encoder

## Installation

```bash
pip install torchxrayvision==1.5.7
```

## Scripts

| 파일 | 역할 |
|---|---|
| download_cxr_images.py | CXR 원본 이미지 다운로드 |
| validate_cxr_images.py | 이미지 품질 검증 |
| cxr_encoder_utils.py | 이미지 전처리 및 인코더 로딩 |
| extract_cxr_embeddings.py | 이미지 임베딩 추출 |
| aggregate_cxr_embeddings.py | 입원 단위 임베딩 집계 |
| merge_cxr_embeddings.py | 임상 데이터와 임베딩 연결 |
| run_cxr_embedding_only.py | 임베딩 단독 예측 실험 |
| run_cxr_embedding_fusion.py | 임상 변수와 임베딩 결합 실험 |

## Execution

모든 스크립트는 프로젝트 루트에서 실행한다.

## Data Security

MIMIC 원본 이미지, 환자별 임베딩, 예측 결과,
인증 정보 및 모델 가중치는 저장소에 포함하지 않는다.
