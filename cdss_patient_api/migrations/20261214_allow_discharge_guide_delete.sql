BEGIN;

ALTER TABLE cdss_demo.discharge_guide_revision_candidates
    DROP CONSTRAINT IF EXISTS discharge_guide_revision_candidates_mode_check,
    ADD CONSTRAINT discharge_guide_revision_candidates_mode_check
        CHECK (mode IN ('ai', 'direct', 'delete'));

COMMIT;
