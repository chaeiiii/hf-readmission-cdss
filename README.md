# hf-readmission-cdss
Heart failure 30-day readmission risk prediction and personalized discharge education support using MIMIC-IV.

## HeartLink 심부전 재입원 위험 예측

HeartLink는 심부전 입원 환자의 퇴원 후 30일 이내 비계획 재입원 위험을 예측한다. 현재 최종 모델은 **C2_48H_FP32_V1**이다.

| 경로 | 내용 |
|---|---|
| [final_model/](final_model/README.md) | 최종 C2 설정, 입력 순서, 평가 및 재현 안내 |
| [model_api_c2/](model_api_c2/README.md) | C2 API 코드, 인터페이스, 전처리, 검증 및 가상 환자 JSON 예시 |
| [docs/](docs/C2_VARIABLE_DICTIONARY.md) | C2 변수 정의와 추출 기준 |
| `experiments/` | C2 학습, 보정 및 결측 강건성 검증 |
| `results/` | 비식별 집계 성능과 검증 설정 |

승인된 모델 아티팩트를 배치하고 저장소 루트에서 `uvicorn model_api_c2.main:app --host 127.0.0.1 --port 8010 --workers 1`로 실행한다. 설치, 경로 설정, 예측 호출은 [C2 API 안내](model_api_c2/README.md)를 따른다.

## 48시간 전처리와 재현 범위

원천 자료는 승인된 환경에서 처리한다. 데이터와 모델 파일은 Git 경로 밖에 보관한다.
전처리 의존성은 Python 3.11 이상, NumPy, pandas, PyArrow, scikit-learn이다.
검사·처방·영상 추출 시점은 최종 변수 사전과 대조한다.

- preprocessing/cutoff_48h에서는 HF_COHORT와 MIMIC_ROOT를 각각 코호트와 원천 데이터 디렉터리로 지정한다. 기본 폴더는 작업 디렉터리의 hf_cohort와 mimic_iv이다. HF_AUDIT_OUT은 비공개 출력 경로로 지정한다.
- common.load의 원격 대조를 사용하는 경우에만 HF_REFERENCE_HOST, HF_REFERENCE_ROOT와 선택적으로 HF_REFERENCE_PYTHON을 지정한다. 승인된 원격 환경에 experiments/data_quality_audit/server_reference.py와 기존 참조 자료가 있어야 한다. 원격 Python 기본값은 python3이다.
- preprocessing/clinical_features_48h/extract_vitals_icu.py의 첫 인수는 원천 코호트 루트다. 해당 루트의 src/build_medication_summary_v2_cutoff.py가 legacy_rules, legacy_frame, CLASSES, class_features, loop_features를 제공해야 한다. 원본이 확보되지 않아 원천부터 약물 변수를 재구축하는 단계는 외부 의존성으로 남는다. 약물 SQL과 검증 스크립트는 이 모듈을 대체하지 않는다.
- 승인된 임상 마스터와 구조화 마스터가 있으면 이 모듈 없이 [API 검증](model_api_c2/README.md)을 수행할 수 있다. 생성된 개별 예측과 설명, 전처리 자료를 저장소에 추가하지 않는다.

## 혈액검사 변수 추출

MIMIC-IV v2.2가 적재된 PostgreSQL에서 실행한다. `sql/lab_features.sql`은 심부전 코호트의 입·퇴원 시각을 기준으로 혈액검사 10종의 첫값과 마지막값을 추출한다.

### 1. 입력 코호트 준비

DBeaver에서 다음 쿼리로 `public.hf_cohort` 테이블이 있는지 확인한다.

```sql
SELECT to_regclass('public.hf_cohort') AS cohort_table;
```

- 테이블 이름이 반환되면 2단계로 진행한다.
- `NULL`이면 [sql/cohort_labels.sql](sql/cohort_labels.sql)의 전체 내용을 새 SQL 편집기에 복사한다. 첫 `WITH` 바로 위에 아래 한 줄을 추가하고, `CREATE TABLE`부터 마지막 `ORDER BY`까지 하나의 SQL 문으로 실행한다.

```sql
CREATE TABLE public.hf_cohort AS
```

### 2. 코호트 건수와 중복 확인

```sql
SELECT
    COUNT(*) AS admissions,
    COUNT(DISTINCT subject_id) AS patients,
    COUNT(DISTINCT hadm_id) AS distinct_admissions,
    COUNT(*) - COUNT(DISTINCT hadm_id) AS duplicate_admissions
FROM public.hf_cohort;
```

| 확인 항목 | MIMIC-IV v2.2 프로젝트 코호트 기준 |
|---|---:|
| 기준 입원 건수 | 8,077 |
| 환자 수 | 4,949 |
| 고유 입원 건수 | 8,077 |
| 중복 입원 건수 | 0 |

### 3. 혈액검사 추출 및 검증

[sql/lab_features.sql](sql/lab_features.sql)을 열고 파일 안의 번호 순서대로 실행한다.

1. **0번 — 입력 검증.** 코호트 건수, 필수 컬럼의 결측, 입·퇴원 시각의 순서를 확인한다.
2. **1번 — 결과 테이블 생성.** 최초 추출 시 `public.hf_lab_features`를 생성한다. 결과 테이블이 이미 있으면 2번부터 기존 결과를 검증한다.
3. **2~5번 — 결과 검증.** 출력 건수와 중복, 검사별 결측률, 모든 검사값이 결측인 입원 건수, 관찰된 검사 단위를 확인한다.

`public.hf_lab_features`는 기준 입원당 한 행이며, `subject_id`, `hadm_id`와 혈액검사 10종의 첫값·마지막값 20개로 구성된다.

**검사 시점 기준:** 이 SQL은 입원 중 측정되고 실제 퇴원 시각까지 기록된 검사 결과를 사용한다. 퇴원 48시간 전 예측 모델의 검사값은 해당 예측 시각까지 이용 가능했던 결과만으로 별도 집계한다.

## B 서비스 · 퇴원 교육 API

### Python 환경

Python 3.11 가상환경을 활성화하고 저장소 루트에서 설치합니다. 임베딩에 CUDA를 사용하는 환경은 해당 장치에 맞는 PyTorch 빌드를 준비합니다.

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install fastapi uvicorn requests httpx faiss-cpu -r backend/rag/experiments/patient_education_retrieval/requirements.txt
```

`HEARTLINK_ENABLE_AGENT=1`을 사용하는 기존 Agent 경로에는 `python -m pip install langgraph`가 추가로 필요합니다. Linux에서는 `source .venv/bin/activate`로 환경을 활성화합니다.

### 지식베이스와 인덱스

배포에 사용하는 지식 프로필과 승인된 파일 세트를 B 담당자에게 확인합니다. 카탈로그, 청크, 인덱스와 권한 기록은 Git에서 제외된 외부 의존성입니다. 카탈로그의 교육 모듈·의료 지식 ID와 청크의 ID가 일치해야 하며, 권한 기록의 `catalog_sha256`과 `chunks_sha256`은 실제 파일과 일치해야 합니다. Direct Lookup과 조건부 RAG에는 각 작업과 로컬 LLM 생성을 명시적으로 허용하는 출처 권한이 필요합니다.

| 프로필 | 필요한 파일과 경로 |
|---|---|
| `legacy` (코드 기본값) | `backend/rag/data/education_modules_v4.json`, `backend/rag/data/patient_education_chunks_v3.json`, `backend/rag/vectorstore/patient_education_v3_bge_m3_internal/`. 카탈로그는 `HEARTLINK_EDUCATION_MODULES_PATH`로 지정할 수 있으며 상대 경로의 기준은 `backend/rag/`입니다. 권한 JSON은 `HEARTLINK_PERMISSION_PATH`에 절대 경로를 지정합니다. |
| `v5` | `HEARTLINK_V5_BUNDLE`에 승인된 `catalog.json`(스키마 v4, 내부 리비전 5), `chunks.json`(v4), `permissions.json`을 둡니다. `HEARTLINK_V5_INDEX`에는 해당 청크의 인덱스 디렉터리를 지정합니다. 두 환경변수에는 절대 경로를 사용합니다. |
| `v6` | v5 묶음과 인덱스, 승인된 활성 스냅샷이 필요합니다. 실험 관리자와 승인 파일은 [v6 지식 확장 관리자](backend/rag/experiments/patient_education_retrieval/KNOWLEDGE_ADMIN.md)를 따릅니다. |

인덱스 디렉터리에는 `documents.faiss`, `metadata.json`, `manifest.json`이 필요합니다. 실제 교육 경로의 임베딩은 Dense `BAAI/bge-m3`(코드에 고정된 리비전, 1024차원)입니다. `BAAI/bge-reranker-v2-m3`는 오프라인 비교 실험에서 사용합니다. API의 검색 경로는 Dense 인덱스를 사용합니다.

승인된 legacy 청크에서 기본 내부 인덱스를 구축할 때는 아래 명령을 실행합니다. v5는 `prepare_knowledge_v5_index.py --bundle <승인 묶음 경로>`로 묶음을 먼저 검증하고, 인덱스 구축이 필요할 때 `--build --output <새 인덱스 디렉터리> --device cpu`를 추가합니다. 스크립트는 `backend/rag/experiments/patient_education_retrieval/`에 있습니다.

```powershell
python -m backend.rag.build_patient_education_index --encoder bge-m3 --internal-education-approved --device cpu
```

### 환경변수와 실행

Ollama 서버에 `gemma4:12b`를 준비합니다. 기본 연결은 `http://127.0.0.1:11434`이며, 다른 승인 서버는 `HEARTLINK_OLLAMA_BASE_URL`로 지정합니다. `GET /api/tags`에서 모델을 확인할 수 있습니다. Python 장치 설정은 `HEARTLINK_DEVICE`를 사용합니다(기본 `cuda`, CPU 실행은 `cpu`).

아래는 승인된 legacy 파일과 로컬 Ollama를 사용하는 PowerShell 예시입니다. `<...>`는 실행 환경의 값으로 대체합니다. 수정 연동에는 B와 C가 공유하는 `HEARTLINK_C_BACKEND_TOKEN`과 B만 보관하는 별도의 `HEARTLINK_REVISION_STATE_SECRET`이 모두 필요합니다. 비밀값은 실행 환경에서 주입합니다.

```powershell
$env:HEARTLINK_KNOWLEDGE_PROFILE = 'legacy'
$env:HEARTLINK_EDUCATION_MODULES_PATH = '<승인된 education_modules_v4.json 절대 경로>'
$env:HEARTLINK_PERMISSION_PATH = '<승인된 출처 권한 JSON 절대 경로>'
$env:HEARTLINK_DEVICE = 'cpu'
$env:HEARTLINK_OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
python -m uvicorn backend.rag.education_api:app --host 127.0.0.1 --port 8002 --no-proxy-headers --no-access-log
```

`GET http://127.0.0.1:8002/health`의 `configuration_ready`로 외부 파일·권한 설정을 확인합니다. 실제 생성과 근거 검증은 승인된 합성 입력으로 `POST /patient-education`을 호출해 확인합니다. RAG와 Direct Lookup은 교육 API의 생성 과정에서 사용됩니다. 수정 요청은 서명된 상태와 함께 `POST /patient-education/{guide_id}/revisions`로 보냅니다. [입력 계약](backend/rag/api_contract/INPUT_SPEC.md) · [수정 API 계약](backend/rag/EDUCATION_REVISION_API.md)

### 테스트와 A·C 연동

저장소 루트에서 실행합니다. C2의 Planner 연동 검사는 위에서 지정한 v4 교육 카탈로그를 읽습니다. API 테스트는 생성·검색·LLM 경계를 모의 처리합니다.

```powershell
python -m unittest discover -s backend/rag -p 'test_*prediction_adapter.py'
python -m unittest discover -s backend/rag -p 'test_education_api.py'
python backend/rag/experiments/patient_education_retrieval/run_education_pipeline_smoke.py --device cpu
```

스모크 테스트에는 legacy 내부 인덱스와 미리 캐시한 BGE-M3 모델이 필요합니다. 비기본 인덱스 경로는 `--index`로 지정합니다. 합성 안내문 생성과 의미 근거 검증에 Ollama를 사용하려면 `--run-ollama --semantic-review`를 추가합니다.

- A는 C2 `C2_48H_FP32_V1` 응답을 제공합니다. 변수 49개, 보정 확률 기준 0.33 이상 집중관리, Permutation SHAP 495회 평가 예산, 증감 각 최대 5개와 pp 단위를 사용합니다. B 입력의 `model_result`에는 응답과 SHAP 가산성 메타데이터를 보존합니다. [C2 API 계약](model_api_c2/API_SPEC.md)
- C는 A의 현재 평가와 승인된 합성 교육 입력을 결합해 B에 전달합니다. C에서 `HEARTLINK_C2_EDUCATION=1`, `HEARTLINK_EDUCATION_API_URL`, 공유 토큰을 설정합니다. 수정·삭제·저장 후 인쇄 및 PDF 출력은 C에서 현재 평가와 일치하는 확정 버전으로 확인합니다. [C 연동 조건](cdss_patient_api/README.md)
- C가 다른 호스트에 있으면 B 실행 명령의 `--host`에 C가 접근할 수 있는 B의 내부 인터페이스 IP를 지정하고 `--no-proxy-headers`를 사용합니다. B의 `HEARTLINK_EDUCATION_ALLOWED_CLIENT_IPS`에는 B가 실제 연결에서 보는 C 백엔드의 승인된 출발지 IP를 쉼표로 구분해 추가합니다. 기본 허용 IP는 `127.0.0.1`입니다. C의 `HEARTLINK_EDUCATION_API_URL`은 원격 C에서 접근 가능한 B의 기본 URL로 지정합니다. [B 네트워크 접근 계약](backend/rag/api_contract/API_SPEC.md#9-네트워크-접근-제한)

## C 서비스

C 서비스는 가상 입원 조회, A의 C2 48시간 예측과 SHAP 결과 표시, B의 퇴원 안내문 생성·검토·수정·확정·인쇄 흐름을 연결합니다.

- [FastAPI 실행, 격리 DB 준비 및 A/B 연동](cdss_patient_api/README.md)
- [React 화면 실행 및 빌드](cdss_frontend/README.md)

C 시연용 입력은 팀에서 사용을 승인한 합성 자료를 로컬에서 설정합니다.
