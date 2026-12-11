-- HEARTLINK admission metadata migration
-- 2026-12-10
-- 주치의 및 입원과 컬럼 추가
-- 가상 환자 현재·과거 입원 정보 입력

BEGIN;

-- 1. 컬럼 추가
ALTER TABLE cdss_demo.admissions
ADD COLUMN IF NOT EXISTS attending_physician TEXT;

ALTER TABLE cdss_demo.admissions
ADD COLUMN IF NOT EXISTS department TEXT;

-- 2. 현재 입원 가상 환자 13건
UPDATE cdss_demo.admissions AS a
SET
    attending_physician = m.physician,
    department = '순환기내과'
FROM (
    VALUES
        ('D001', 'A001', '김하트'),
        ('D002', 'A002', '김하트'),
        ('D003', 'A003', '김하트'),
        ('D004', 'A004', '김하트'),
        ('D005', 'A005', '이하트'),
        ('D006', 'A006', '이하트'),
        ('D007', 'A007', '이하트'),
        ('D008', 'A008', '이하트'),
        ('D009', 'A009', '박하트'),
        ('D010', 'A010', '박하트'),
        ('D011', 'A011', '박하트'),
        ('D012', 'A012', '박하트'),
        ('D013', 'A013', '박하트')
) AS m(subject_id, hadm_id, physician)
WHERE a.subject_id = m.subject_id
  AND a.hadm_id = m.hadm_id
  AND a.attending_physician IS NULL
  AND a.department IS NULL;

-- 3. 과거 입원 가상 환자 정보
UPDATE cdss_demo.admissions AS a
SET
    attending_physician = m.physician,
    department = m.department
FROM cdss_demo.admission_diagnoses AS d
JOIN (
    VALUES
        ('심부전 악화', '김하트', '순환기내과'),
        ('폐렴', '이호흡', '호흡기내과'),
        ('관상동맥질환', '이하트', '순환기내과'),
        ('빠른 심실반응을 동반한 심방세동',
         '박하트', '순환기내과'),
        ('협심증', '이하트', '순환기내과'),
        ('급성 신손상', '김신장', '신장내과'),
        ('만성폐쇄성폐질환 악화',
         '이호흡', '호흡기내과'),
        ('저혈당', '박내분비', '내분비내과')
) AS m(diagnosis_name, physician, department)
    ON d.diagnosis_name = m.diagnosis_name
WHERE a.hadm_id = d.hadm_id
  AND d.diagnosis_role = 'primary'
  AND a.subject_id IN (
      'D001', 'D002', 'D003', 'D004',
      'D005', 'D006', 'D007', 'D008',
      'D009', 'D010', 'D011', 'D012',
      'D013'
  )
  AND a.hadm_id LIKE a.subject_id || '-H%'
  AND a.attending_physician IS NULL
  AND a.department IS NULL;

COMMIT;

-- 4. 반영 결과 확인
SELECT
    department,
    attending_physician,
    COUNT(*) AS admission_count
FROM cdss_demo.admissions
GROUP BY department, attending_physician
ORDER BY department, attending_physician;