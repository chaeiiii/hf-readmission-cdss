BEGIN;

ALTER TABLE cdss_demo.patients
    ADD COLUMN IF NOT EXISTS medical_history_reviewed_at timestamp without time zone,
    ADD COLUMN IF NOT EXISTS admission_history_reviewed_at timestamp without time zone;

ALTER TABLE cdss_demo.admissions
    ADD COLUMN IF NOT EXISTS history_source text CHECK (length(btrim(history_source)) > 0),
    ADD COLUMN IF NOT EXISTS history_is_synthetic boolean NOT NULL DEFAULT false
        CHECK (NOT history_is_synthetic OR history_source IS NOT NULL),
    ADD COLUMN IF NOT EXISTS history_icu_stays jsonb
        CHECK (history_icu_stays IS NULL OR jsonb_typeof(history_icu_stays) = 'array');

CREATE TABLE IF NOT EXISTS cdss_demo.medical_history (
    history_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    subject_id text NOT NULL REFERENCES cdss_demo.patients(subject_id),
    condition_name text NOT NULL CHECK (length(btrim(condition_name)) > 0),
    diagnosed_on date,
    diagnosis_code text CHECK (length(btrim(diagnosis_code)) > 0),
    code_system text CHECK (length(btrim(code_system)) > 0),
    source text NOT NULL CHECK (length(btrim(source)) > 0),
    is_synthetic boolean NOT NULL DEFAULT false,
    CHECK ((diagnosis_code IS NULL) = (code_system IS NULL)),
    UNIQUE NULLS NOT DISTINCT (subject_id, condition_name, diagnosed_on, diagnosis_code, code_system, source)
);

CREATE TABLE IF NOT EXISTS cdss_demo.admission_diagnoses (
    hadm_id text NOT NULL REFERENCES cdss_demo.admissions(hadm_id),
    sequence_no integer NOT NULL CHECK (sequence_no > 0),
    diagnosis_role text NOT NULL CHECK (diagnosis_role IN ('primary', 'secondary')),
    diagnosis_name text NOT NULL CHECK (length(btrim(diagnosis_name)) > 0),
    diagnosis_code text CHECK (length(btrim(diagnosis_code)) > 0),
    code_system text CHECK (length(btrim(code_system)) > 0),
    source text NOT NULL CHECK (length(btrim(source)) > 0),
    is_synthetic boolean NOT NULL DEFAULT false,
    CHECK ((diagnosis_code IS NULL) = (code_system IS NULL)),
    PRIMARY KEY (hadm_id, sequence_no)
);

CREATE UNIQUE INDEX IF NOT EXISTS admission_diagnoses_one_primary
    ON cdss_demo.admission_diagnoses (hadm_id) WHERE diagnosis_role = 'primary';

-- The application only reads these records. Existing model columns and grants are unchanged.
GRANT SELECT ON cdss_demo.medical_history, cdss_demo.admission_diagnoses TO heartlink_c_app;

COMMIT;
