-- Run as the owner of the isolated C demo schema after the bootstrap migrations.
BEGIN;

GRANT USAGE ON SCHEMA cdss_demo TO heartlink_c_app;
GRANT SELECT ON cdss_demo.patients, cdss_demo.admissions, cdss_demo.comorbidities,
    cdss_demo.cxr_results, cdss_demo.ecg_results, cdss_demo.echo_results,
    cdss_demo.lab_features, cdss_demo.lab_items, cdss_demo.medications,
    cdss_demo.discharge_guides, cdss_demo.discharge_guide_versions,
    cdss_demo.discharge_guide_revision_states, cdss_demo.discharge_guide_revision_candidates
TO heartlink_c_app;

GRANT UPDATE (expected_discharge) ON cdss_demo.admissions TO heartlink_c_app;
GRANT INSERT ON cdss_demo.discharge_guides, cdss_demo.discharge_guide_versions,
    cdss_demo.discharge_guide_revision_states, cdss_demo.discharge_guide_revision_candidates
TO heartlink_c_app;
GRANT UPDATE (status, resolved_at, applied_version_no)
    ON cdss_demo.discharge_guide_revision_candidates TO heartlink_c_app;
GRANT USAGE ON SEQUENCE cdss_demo.discharge_guides_guide_id_seq,
    cdss_demo.discharge_guide_versions_version_id_seq, cdss_demo.c2_prediction_runs_run_id_seq
TO heartlink_c_app;

COMMIT;
