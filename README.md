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

## C 서비스

C 서비스는 가상 입원 조회, A의 C2 48시간 예측과 SHAP 결과 표시, B의 퇴원 안내문 생성·검토·수정·확정·인쇄 흐름을 연결합니다.

- [FastAPI 실행, 격리 DB 준비 및 A/B 연동](cdss_patient_api/README.md)
- [React 화면 실행 및 빌드](cdss_frontend/README.md)

C 시연용 입력은 팀에서 사용을 승인한 합성 자료를 로컬에서 설정합니다.
