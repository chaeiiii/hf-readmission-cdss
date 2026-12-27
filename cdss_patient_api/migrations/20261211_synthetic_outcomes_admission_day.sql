-- Apply to the existing demo outcomes table before deploying the updated outcomes API.
-- A single DO statement keeps the schema change and backfill atomic, including when run by the importer.
DO $migration$
BEGIN
    ALTER TABLE cdss_demo.synthetic_outcomes ADD COLUMN IF NOT EXISTS admission_day date;

    IF EXISTS (
        SELECT 1 FROM cdss_demo.synthetic_outcomes
        WHERE is_synthetic IS DISTINCT FROM TRUE OR hadm_id !~ '^OUT-A[0-9]+$'
    ) THEN
        RAISE EXCEPTION 'Admission-day backfill requires a synthetic outcomes table';
    END IF;

    -- Synthetic stay length is 3 + (last digit of hadm_id modulo 5), in KST calendar days.
    UPDATE cdss_demo.synthetic_outcomes
    SET admission_day = (discharge_at AT TIME ZONE 'Asia/Seoul')::date
                        - (3 + right(hadm_id, 1)::integer % 5)
    WHERE admission_day IS NULL;

    ALTER TABLE cdss_demo.synthetic_outcomes ALTER COLUMN admission_day SET NOT NULL;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'cdss_demo.synthetic_outcomes'::regclass
          AND conname = 'synthetic_outcomes_admission_day_check'
    ) THEN
        ALTER TABLE cdss_demo.synthetic_outcomes
        ADD CONSTRAINT synthetic_outcomes_admission_day_check
        CHECK (admission_day <= (discharge_at AT TIME ZONE 'Asia/Seoul')::date);
    END IF;

    COMMENT ON COLUMN cdss_demo.synthetic_outcomes.admission_day IS
        'Asia/Seoul admission date for the synthetic outcomes demo';
END
$migration$;
