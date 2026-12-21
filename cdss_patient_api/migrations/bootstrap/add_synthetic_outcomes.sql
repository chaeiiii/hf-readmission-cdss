DO $guard$
BEGIN
    IF current_database() <> 'heartlink_history_demo' OR inet_server_port() <> 56217
       OR host(inet_server_addr()) <> '127.0.0.1'
       OR (current_setting('cluster_name') <> 'heartlink-c2-demo'
           AND replace(current_setting('data_directory'), chr(92), '/') NOT LIKE '%/tmp/heartlink-clinical-history-demo/pgdata-local-dev')
    THEN
        RAISE EXCEPTION 'Synthetic outcomes require the isolated local database';
    END IF;
END
$guard$;

CREATE TABLE IF NOT EXISTS cdss_demo.synthetic_outcomes (
    subject_id text NOT NULL CHECK (subject_id ~ '^OUT-P[0-9]+$'),
    hadm_id text PRIMARY KEY CHECK (hadm_id ~ '^OUT-A[0-9]+$'),
    discharge_at timestamptz NOT NULL,
    model_version text NOT NULL,
    risk_probability numeric NOT NULL CHECK (risk_probability BETWEEN 0 AND 1),
    management_group text NOT NULL CHECK (management_group IN ('standard', 'intensive')),
    guide_generated boolean NOT NULL,
    guide_confirmed boolean NOT NULL,
    readmission_at timestamptz,
    followup_status text NOT NULL CHECK (followup_status IN ('completed', 'pending', 'unknown')),
    is_synthetic boolean NOT NULL CHECK (is_synthetic),
    CHECK (NOT guide_confirmed OR guide_generated),
    CHECK (readmission_at IS NULL OR readmission_at > discharge_at AND readmission_at <= discharge_at + interval '720 hours')
);

GRANT SELECT ON cdss_demo.synthetic_outcomes TO heartlink_c_app;
