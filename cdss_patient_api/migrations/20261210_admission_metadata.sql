-- Add admission display metadata without populating patient or provider data.
BEGIN;

ALTER TABLE cdss_demo.admissions
    ADD COLUMN IF NOT EXISTS attending_physician text,
    ADD COLUMN IF NOT EXISTS department text;

COMMIT;
