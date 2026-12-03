# hf-readmission-cdss

Heart failure 30-day readmission risk prediction and personalized discharge education support using MIMIC-IV.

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
