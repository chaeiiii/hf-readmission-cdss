# HeartLink — Personalized Discharge Education

심부전 환자의 재입원 위험 요인을 반영한 맞춤형 퇴원 교육 생성 및 검증 시스템

**2026.11–2026.12 | 3인 팀 프로젝트 | 이채연**

Python · FastAPI · RAG · LLM · BGE-M3 · FAISS · Ollama · LangGraph · SQLite

## Project Overview

HeartLink는 심부전 환자의 30일 이내 재입원 위험을 예측하고 환자별 퇴원 안내문을 제공하는 의료진 대상 의사결정 지원 프로토타입입니다. 환자마다 질환 이력, 검사 결과, 퇴원 후 관리 계획이 다르다는 점을 고려하여 필요한 교육을 선정하고 의료 근거에 기반한 안내문을 생성합니다.

전체 서비스는 위험 예측, 맞춤형 교육 생성, 의료진 검토·수정·인쇄 기능으로 구성됩니다. 저는 의료 지식베이스와 교육 생성·검증 서비스 및 API 개발을 담당했습니다.

[전체 프로젝트](../../README.md) · [시연 안내](../../DEMO_GUIDE.md)

## My Role

| 담당 영역 | 주요 구현 |
|---|---|
| Knowledge Engineering | 의료 지침 구조화, 교육 목표 및 근거 연결 |
| Retrieval Engineering | 의미 단위 청킹, 임베딩 비교, 조건부 검색 |
| Personalization | 임상정보 및 재입원 위험 요인 기반 교육 선정 |
| LLM Engineering | 컨텍스트 구성, 안내문 생성 및 검증 |
| Agent Engineering | 목표별 추가 검색 및 부분 재생성 |
| Backend Engineering | FastAPI 생성·수정 API 및 서비스 연동 |
| Knowledge Management | 의료 지식 확장 및 버전 관리 프로토타입 |
| Evaluation | 생성 방식별 품질 비교 및 회귀 테스트 |

## Key Results

| 평가 지표 | LLM Only | RAG | RAG + Agent |
|---|---:|---:|---:|
| 필수·위험 요인 교육 목표 충족률 | 57.38% | 88.52% | 88.52% |
| 의료 근거 일치율 | 90.32% | 100% | 100% |
| 관측 안전 규칙 위반 | 3건 | 0건 | 0건 |
| 평균 전체 처리 시간 | 5.26초 | 9.34초 | 16.15초 |

- RAG 적용 후 필수·위험 요인 교육 목표 충족률 **+31.14%p** (35/61 → 54/61 점수).
- 별도 Agent 보완 실험에서 선택 교육 목표 충족률 **+11.11%p** (15/18 → 17/18).
- 의료 근거 일치율은 평가 대상 문단 기준이며, 안전 규칙 위반은 자동 평가에서 관측된 건수입니다.

합성 환자 3명과 동일 모델(Gemma 4 12B)을 사용한 내부 자동 평가입니다. 선택 목표 실험은 별도 평가이며, 실제 환자 및 독립 의료진 대상 임상 검증은 수행하지 않았습니다. 처리 시간은 해당 평가 환경에서 측정한 값으로 실제 서비스 응답 시간과 구분됩니다.

## System Architecture

```mermaid
flowchart TD
    A["환자 임상정보 및 확정 퇴원 계획"] --> P["환자별 교육 목표 선정"]
    B["30일 재입원 위험 예측 및 SHAP 위험 요인"] --> P
    P --> R["의료 근거 직접 조회 및 조건부 벡터 검색"]
    R --> G["LLM 기반 안내문 생성"]
    G --> V["규칙 및 의미 검증"]
    V --> H["의료진 검토·수정"]
    V -->|선택적 보완| AG["교육 목표 기반 Agent"]
    AG --> H
    H --> O["확정 및 인쇄"]
```

교육 서비스의 개념적 흐름입니다. 예측 모델과 의료진 화면은 팀원 담당 영역이며, 교육 선정부터 생성·검증·수정 API까지를 담당했습니다.

## Engineering Highlights

### Medical Knowledge Engineering

국내외 심부전 진료지침(AHA/ACC/HFSA 2022, ACC 2024, KSHF 2025)을 환자 교육에 활용할 수 있도록 구조화했습니다.

| 구성 | 개선된 내부 실험용 지식베이스 규모 |
|---|---:|
| 교육 모듈 | 27개 |
| 교육 내용과 근거를 연결하는 목표 정의 | 78개 |
| 의료 지식 항목 | 90개 |
| 벡터 검색용 청크 | 27개 |

교육 목표별 근거, 환자 적용 조건, 생성 제한, 출처 및 사용 권한을 관리합니다. 승인된 자료와 실행 아티팩트는 공개 저장소와 별도로 관리합니다.

관련 코드: [청크 구축](build_patient_education_chunks.py), [인덱스 구축](build_patient_education_index.py), [교육 선정](education_planner.py)

### Patient-specific RAG

| 구분 | 초기 구현 | 개선 구현 |
|---|---|---|
| 청킹 | 문장 경계 기반 분할 | 의료 지식 의미 단위 분할 |
| 임베딩 | multilingual-e5-small | BGE-M3 Dense |
| 검색 범위 | 문서 유사도 중심 | 교육 목표 및 적용 조건 기반 |
| 검색 방식 | 벡터 검색 중심 | 직접 조회 및 조건부 검색 |

- 사전에 연결된 승인 근거가 충분하면 벡터 검색을 생략합니다.
- 교육 목표와 환자 적용 조건에 맞는 후보로 검색 범위를 제한합니다.
- 기본 Top-1 검색 후 추가 근거가 필요한 경우 Top-2를 요청합니다.
- E5, BGE Dense, BGE Hybrid 및 리랭커 비교 실험을 수행했습니다.

최종 기본 검색 경로는 BGE-M3 Dense와 FAISS를 사용하며, 리랭커는 별도 비교 실험으로 구분합니다.

관련 코드: [검색기](patient_education_retriever.py), [근거 선정](education_evidence_planner.py)

### Patient Personalization

질환 이력, 검사 결과, 확정된 퇴원 계획 및 재입원 위험 요인을 활용해 교육 적용 조건과 우선순위를 결정합니다. SHAP(예측에 대한 변수별 기여도)은 관련 교육을 강조하는 데 활용하며 질환 확진이나 치료 계획의 근거로 사용하지 않습니다.

관련 코드: [교육 선정](education_planner.py), [목표 선정](education_goal_planner.py)

### LLM Generation & Goal-driven Agent

Gemma 4 12B를 Ollama 환경에서 실행하고, 사전에 선정된 교육 목표와 의료 근거를 활용하여 안내문을 생성합니다. 부족한 교육 내용을 보완하기 위해 목표 기반 Agent를 구현했습니다.

| 행동 | 역할 |
|---|---|
| Search | 부족한 교육 목표에 필요한 의료 근거 검색 |
| Regenerate | 대상 문단 부분 재생성 |
| Stop | 보완 종료 |

검증 상태에 따라 허용된 행동을 선택하고 최대 2라운드로 제한합니다. 기존 충족 목표와 확정 의료정보를 보호하며 재검증을 통과한 변경만 채택합니다. Agent는 선택적 실행 기능입니다.

관련 코드: [컨텍스트 구성](education_context_builder.py), [생성](education_guide_generator.py), [Agent](education_agent.py), [검증](education_guide_review.py)

### Safety & Clinician Revision

| 의료진 직접 수정 | AI 수정 |
|---|---|
| 규칙 기반 검사 | 규칙 및 의미 검증 |
| LLM 검증 생략 | 교육 목표 재검증 |
| 변경 내용 의료진 검토 | 검증 실패 시 기존 결과 유지 |

확정 처방 및 검사 정보를 보호하고 HMAC-SHA256 기반 수정 상태 서명과 버전 확인을 적용했습니다. 변경되지 않은 영역의 검증 결과는 조건부로 재사용합니다. 직접 수정된 내용은 의미 검증 완료로 간주하지 않습니다.

관련 코드: [수정](education_revision.py), [상태 관리](education_revision_state.py), [검증 재사용](education_revision_reuse.py)

### Knowledge Base Management

신규 지식 등록 제안, 출처 및 사용 권한 검증, SQLite 기반 버전 관리, 활성 버전 변경 및 이전 버전 복원 기능을 내부 관리 프로토타입으로 개발했습니다. 신규 지식의 실제 환자 배포나 신규 RAG 지식의 자동 인덱싱 완료를 의미하지 않습니다.

[지식 관리 도구 안내](experiments/patient_education_retrieval/KNOWLEDGE_ADMIN.md)

## Troubleshooting

| 문제 | 개선 |
|---|---|
| 동일 집중관리군에서 유사한 교육 생성 | 임상정보 기반 적용 조건 세분화 및 SHAP 위험 요인과 교육 항목 연결 |
| 신장질환 과거력이 있으나 확진 여부가 미확정인 환자의 교육 누락 | 과거력과 확진 여부를 구분하고 허용된 교육과 근거 선정 조건 개선 |
| 의료진 직접 수정 과정의 불필요한 LLM 검증 | 직접 수정과 AI 수정 검증 경로 분리, 보호 정보 검사 유지 |
| 확정 검사 일정과 다른 날짜 또는 상대적 일정 표현 | 확정 일정과 날짜·요일 표현을 비교하는 규칙 기반 검증 추가 |

## Backend API & Testing

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | 서비스 상태 확인 |
| POST | `/patient-education` | 맞춤형 안내문 생성 |
| POST | `/patient-education/{guide_id}/revisions` | 안내문 수정 |

[API 구현](education_api.py) · [입력 명세](api_contract/INPUT_SPEC.md) · [수정 API 명세](EDUCATION_REVISION_API.md)

교육 선정, 검색, 생성 검증, Agent, 수정 및 예측 연동에 대한 테스트를 작성했습니다. 최종 수정 단계의 [PR #5](https://github.com/chaeiiii/hf-readmission-cdss/pull/5)에 교육 서비스 회귀 테스트 39건 통과가 기록되어 있습니다.

대표 테스트: [교육 선정](test_education_planner.py), [검색](test_patient_education_retriever.py), [Agent](test_education_agent.py), [수정](test_education_revision.py), [API](test_education_api.py)

## Getting Started

Python 3.11, FastAPI/Uvicorn, Ollama, BGE-M3 및 FAISS를 사용합니다. 승인된 지식베이스, 인덱스, 환경변수 및 실행 방법은 [전체 프로젝트 README](../../README.md)의 교육 서비스 실행 안내를 참고하세요.

저장소 루트에서 환경 설정을 완료한 후:

```bash
python -m uvicorn backend.rag.education_api:app --host 127.0.0.1 --port 8002 --no-proxy-headers --no-access-log
```

대표 테스트 실행:

```bash
python -m unittest discover -s backend/rag -p 'test_*prediction_adapter.py'
python -m unittest discover -s backend/rag -p 'test_education_api.py'
```

## Limitations

본 프로젝트는 합성 환자 기반 내부 의료 의사결정 지원 프로토타입입니다. 실제 환자 대상 임상적 유효성, 독립 의료진 평가 및 의료기관 운영 환경은 검증하지 않았습니다. 사용 권한이 제한된 자료와 실행 아티팩트는 별도로 관리하며 공개 코드만으로 전체 실험을 재현할 수 있는 것은 아닙니다.
