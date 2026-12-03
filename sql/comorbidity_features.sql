-- 심부전 기준 입원 1건당 과거 동반질환 7종을 추출한다 (MIMIC-IV, PostgreSQL).
-- 코호트 선정 조건은 cohort_labels.sql과 동일하다.
-- 과거 입원이 없으면 NULL, 있으면 해당 ICD 코드 관찰 여부에 따라 1 또는 0이다.
-- 과거 입원에 진단 행이 전혀 없는 경우도 원본 추출 규칙에 따라 0이다.
WITH hf_admissions AS (
    SELECT DISTINCT a.subject_id, a.hadm_id, a.admittime
    FROM mimiciv_hosp.admissions AS a
    JOIN mimiciv_hosp.diagnoses_icd AS d ON d.hadm_id = a.hadm_id
    WHERE d.seq_num = 1
      AND ((d.icd_version = 9 AND d.icd_code LIKE '428%')
        OR (d.icd_version = 10 AND d.icd_code LIKE 'I50%'))
      AND a.hospital_expire_flag = 0
      AND a.dischtime IS NOT NULL
)
SELECT
    c.subject_id,
    c.hadm_id,
    CASE WHEN COUNT(p.hadm_id) > 0 THEN 1 ELSE 0 END AS has_prior_admission,
    COUNT(DISTINCT p.hadm_id) AS prior_admission_count,
    MAX(CASE
        WHEN (d.icd_version = 9 AND d.icd_code = '42731')
            OR (d.icd_version = 10 AND (
                d.icd_code IN ('I480', 'I4891')
                OR d.icd_code LIKE 'I481%' OR d.icd_code LIKE 'I482%'
            )) THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_af_prior,
    MAX(CASE
        WHEN (d.icd_version = 9 AND substr(d.icd_code, 1, 3) IN ('410', '411', '412', '413', '414'))
            OR (d.icd_version = 10 AND substr(d.icd_code, 1, 3) IN ('I20', 'I21', 'I22', 'I23', 'I24', 'I25')) THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_ihd_prior,
    MAX(CASE
        WHEN (d.icd_version = 9 AND substr(d.icd_code, 1, 3) IN ('401', '402', '403', '404', '405'))
            OR (d.icd_version = 10 AND substr(d.icd_code, 1, 3) IN ('I10', 'I11', 'I12', 'I13', 'I15')) THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_htn_prior,
    MAX(CASE
        WHEN (d.icd_version = 9 AND (
                substr(d.icd_code, 1, 3) IN ('394', '395', '396', '397')
                OR d.icd_code IN ('4240', '4241', '4242', '4243')
            ))
            OR (d.icd_version = 10 AND substr(d.icd_code, 1, 3) IN (
                'I05', 'I06', 'I07', 'I08', 'I34', 'I35', 'I36', 'I37'
            )) THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_vhd_prior,
    MAX(CASE
        WHEN (d.icd_version = 9 AND d.icd_code LIKE '585%')
            OR (d.icd_version = 10 AND d.icd_code LIKE 'N18%') THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_ckd_prior,
    MAX(CASE
        WHEN (d.icd_version = 9 AND substr(d.icd_code, 1, 3) IN ('249', '250'))
            OR (d.icd_version = 10 AND substr(d.icd_code, 1, 3) IN ('E08', 'E09', 'E10', 'E11', 'E13')) THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_dm_prior,
    MAX(CASE
        WHEN (d.icd_version = 9 AND (d.icd_code LIKE '4912%' OR d.icd_code = '496'))
            OR (d.icd_version = 10 AND d.icd_code LIKE 'J44%') THEN 1
        WHEN p.hadm_id IS NOT NULL THEN 0
    END) AS has_copd_prior
FROM hf_admissions AS c
LEFT JOIN mimiciv_hosp.admissions AS p
    ON p.subject_id = c.subject_id
   AND p.hadm_id <> c.hadm_id
   AND p.dischtime < c.admittime
LEFT JOIN mimiciv_hosp.diagnoses_icd AS d ON d.hadm_id = p.hadm_id
GROUP BY c.subject_id, c.hadm_id
ORDER BY c.hadm_id;
