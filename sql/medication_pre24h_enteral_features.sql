-- MIMIC-IV / PostgreSQL: 기준 입원별 퇴원 전 24시간의 경구·경관 처방 7계열.
-- 코호트는 cohort_labels.sql의 심부전 주진단 및 생존 퇴원 조건을 적용한다.
-- 관찰 구간은 실제 퇴원 시각을 기준으로 하고, 시작은 입원 시각보다 앞설 수 없다.
-- 1 = 해당 경구·경관 처방 확인, 0 = 조건에 맞는 처방 미확인, NULL = 판정 불가.
-- has_any_rx_record는 해당 입원의 전체 처방 행 존재 여부다.
WITH base AS MATERIALIZED (
    SELECT DISTINCT a.subject_id, a.hadm_id, a.admittime, a.dischtime
    FROM mimiciv_hosp.admissions AS a
    JOIN mimiciv_hosp.diagnoses_icd AS d ON d.hadm_id = a.hadm_id
    WHERE d.seq_num = 1
      AND ((d.icd_version = 9 AND d.icd_code LIKE '428%')
        OR (d.icd_version = 10 AND d.icd_code LIKE 'I50%'))
      AND a.hospital_expire_flag = 0
      AND a.dischtime IS NOT NULL
),
rx AS MATERIALIZED (
    SELECT c.subject_id, c.hadm_id,
           p.drug, p.route, p.drug_type, p.starttime, p.stoptime,
           CASE
             WHEN c.admittime IS NULL OR c.dischtime IS NULL
               OR c.dischtime <= c.admittime THEN 'invalid_admission_window'
             WHEN p.starttime IS NULL THEN 'missing_start'
             WHEN p.stoptime IS NULL THEN 'missing_stop'
             WHEN p.stoptime < p.starttime THEN 'reversed_interval'
             WHEN p.stoptime = p.starttime THEN 'zero_duration'
             WHEN p.starttime < c.dischtime AND p.stoptime > c.admittime
               THEN 'confirmed_overlap'
             ELSE 'outside_admission'
           END AS time_scope
    FROM base c
    JOIN mimiciv_hosp.prescriptions p
      ON p.subject_id = c.subject_id AND p.hadm_id = c.hadm_id
),
classified AS (
    SELECT
        hadm_id,
        time_scope,
        drug,
        route,
        starttime,
        stoptime,
        CASE
            WHEN LOWER(TRIM(drug)) IN (
                'furosemide',
                'furosemide (latex free)',
                'furosemide-heart failure',
                'torsemide',
                'bumetanide',
                'bumetan',
                'bumetanid'
            ) THEN 'loop_diuretic'

            WHEN LOWER(TRIM(drug)) IN (
                'benazepril', 'captopril',
                'enalapril', 'enalapril maleate',
                'enalaprilat', 'lisinopril',
                'moexipril', 'quinapril',
                'ramipril', 'trandolapril'
            ) THEN 'acei'

            WHEN LOWER(TRIM(drug)) IN (
                'atacand', 'avapro', 'benicar',
                'candesartan', 'candesartan 8 mg tab',
                'irbesartan',
                'irbesartan-hydrochlorothiazide',
                'losartan potassium',
                'olmesartan', 'valsartan'
            ) THEN 'arb'

            WHEN LOWER(TRIM(drug)) IN (
                'entresto',
                'sacubitril-valsartan',
                'sacubitril/valsartan(lcz696)',
                'sacubitril-valsartan (24mg-26mg)',
                'sacubitril-valsartan (49mg-51mg)',
                'sacubitril-valsartan (97mg-103mg)',
                'sacubitril'
            ) THEN 'arni'

            WHEN LOWER(TRIM(drug)) IN (
                'acebutolol', 'acebutolol hcl',
                'atenolol', 'bisoprolol fumarate',
                'carvedilol', 'coreg', 'labetalol',
                'metoprolol',
                'metoprolol succinate',
                'metoprolol succinate xl',
                'metoprolol tartrate',
                'metoprolol xl (toprol xl)',
                'nadolol', 'nebivolol',
                'nebivolol (bystolic)', 'bystolic',
                'propranolol', 'propranolol la',
                'sotalol'
            ) THEN 'beta_blocker'

            WHEN LOWER(TRIM(drug)) IN (
                'spironolactone', 'eplerenone'
            ) THEN 'mra'

            WHEN LOWER(TRIM(drug)) IN (
                'dapagliflozin', 'empagliflozin'
            ) THEN 'sglt2i'
        END AS drug_class,

        UPPER(TRIM(COALESCE(route, ''))) IN (
            'PO', 'PO/NG', 'ORAL',
            'NG', 'OG', 'ND', 'G TUBE', 'J TUBE',
            'IV', 'IV DRIP', 'IV BOLUS', 'PB',
            'IM', 'SC', 'SUBCUT'
        ) AS route_ok
    FROM rx
),

pre24_rx AS (
    SELECT
        c.*,

        UPPER(TRIM(COALESCE(c.route, ''))) IN (
            'PO', 'PO/NG', 'ORAL',
            'NG', 'OG', 'ND', 'G TUBE', 'J TUBE'
        ) AS is_enteral,

        CASE
            -- 시간 정보가 불확실한 기록
            WHEN c.time_scope NOT IN (
                'confirmed_overlap', 'outside_admission'
            ) THEN NULL

            -- 유효한 처방 기간이 퇴원 전 24시간과 겹침
            WHEN c.time_scope = 'confirmed_overlap'
             AND c.starttime < b.dischtime
             AND c.stoptime > GREATEST(
                 b.admittime,
                 b.dischtime - INTERVAL '24 hours'
             )
            THEN 1

            ELSE 0
        END AS in_pre24h

    FROM classified c
    JOIN base b ON b.hadm_id = c.hadm_id
),

pre24_per_class AS (
    SELECT
        hadm_id,
        drug_class,

        MAX(CASE
            WHEN is_enteral AND in_pre24h = 1
            THEN 1 ELSE 0
        END) AS confirmed,

        MAX(CASE
            WHEN is_enteral AND in_pre24h IS NULL
            THEN 1
            WHEN NOT route_ok
             AND (in_pre24h = 1 OR in_pre24h IS NULL)
            THEN 1
            ELSE 0
        END) AS uncertain

    FROM pre24_rx
    WHERE drug_class IS NOT NULL
    GROUP BY hadm_id, drug_class
),

classes(drug_class) AS (
    VALUES
        ('loop_diuretic'),
        ('beta_blocker'),
        ('acei'),
        ('arb'),
        ('arni'),
        ('mra'),
        ('sglt2i')
),

rx_presence AS (
    SELECT
        hadm_id,
        COUNT(*) AS n_rx_rows
    FROM rx
    GROUP BY hadm_id
),

pre24_flags AS (
    SELECT
        b.hadm_id,
        c.drug_class,

        CASE
            WHEN COALESCE(r.n_rx_rows, 0) > 0 THEN 1
            ELSE 0
        END AS has_any_rx_record,

        CASE
            WHEN COALESCE(r.n_rx_rows, 0) = 0 THEN NULL

            WHEN b.admittime IS NULL
              OR b.dischtime IS NULL
              OR b.dischtime <= b.admittime
            THEN NULL

            WHEN p.confirmed = 1 THEN 1
            WHEN p.uncertain = 1 THEN NULL

            WHEN c.drug_class = 'acei'
             AND EXISTS (
                 SELECT 1
                 FROM rx x
                 WHERE x.hadm_id = b.hadm_id
                   AND LOWER(TRIM(x.drug)) = 'inv-enalapril'
             )
            THEN NULL

            ELSE 0
        END AS rx_flag

    FROM base b
    CROSS JOIN classes c

    LEFT JOIN rx_presence r
      ON r.hadm_id = b.hadm_id

    LEFT JOIN pre24_per_class p
      ON p.hadm_id = b.hadm_id
     AND p.drug_class = c.drug_class
)

SELECT
    b.subject_id,
    f.hadm_id,
    f.has_any_rx_record,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'loop_diuretic'
    ) AS rx_loop_diuretic_pre24h_enteral,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'beta_blocker'
    ) AS rx_beta_blocker_pre24h_enteral,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'acei'
    ) AS rx_acei_pre24h_enteral,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'arb'
    ) AS rx_arb_pre24h_enteral,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'arni'
    ) AS rx_arni_pre24h_enteral,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'mra'
    ) AS rx_mra_pre24h_enteral,

    MAX(f.rx_flag) FILTER (
        WHERE f.drug_class = 'sglt2i'
    ) AS rx_sglt2i_pre24h_enteral

FROM pre24_flags f
JOIN base b
  ON b.hadm_id = f.hadm_id

GROUP BY
    b.subject_id,
    f.hadm_id,
    f.has_any_rx_record

ORDER BY f.hadm_id;
