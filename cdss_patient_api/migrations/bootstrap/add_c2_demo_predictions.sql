BEGIN;
DO $guard$
BEGIN
    IF current_database() <> 'heartlink_history_demo' OR inet_server_port() <> 56217
       OR host(inet_server_addr()) <> '127.0.0.1'
       OR (current_setting('cluster_name') <> 'heartlink-c2-demo'
           AND replace(current_setting('data_directory'), chr(92), '/') NOT LIKE '%/tmp/heartlink-clinical-history-demo/pgdata-local-dev')
    THEN
        RAISE EXCEPTION 'C2 demo results may only be installed on the isolated local copy';
    END IF;
END
$guard$;

CREATE TABLE IF NOT EXISTS cdss_demo.c2_prediction_runs (
    run_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    hadm_id text NOT NULL REFERENCES cdss_demo.admissions(hadm_id),
    model_version text NOT NULL CHECK (model_version = 'C2_48H_FP32_V1'),
    prediction_time timestamptz NOT NULL,
    expected_discharge date NOT NULL,
    input_hash text NOT NULL CHECK (length(input_hash) = 64),
    input_snapshot jsonb NOT NULL,
    response jsonb,
    elapsed_ms integer NOT NULL CHECK (elapsed_ms >= 0),
    error text,
    recorded_at timestamptz NOT NULL DEFAULT now(),
    CHECK (response IS NOT NULL OR error IS NOT NULL)
);

CREATE UNIQUE INDEX IF NOT EXISTS c2_prediction_runs_success_key
    ON cdss_demo.c2_prediction_runs(hadm_id, model_version, expected_discharge, input_hash)
    WHERE error IS NULL;
CREATE INDEX IF NOT EXISTS c2_prediction_runs_latest
    ON cdss_demo.c2_prediction_runs(hadm_id, run_id DESC);
GRANT SELECT, INSERT ON cdss_demo.c2_prediction_runs TO heartlink_c_app;
COMMIT;
