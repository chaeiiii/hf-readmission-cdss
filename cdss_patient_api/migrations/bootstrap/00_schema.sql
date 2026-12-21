-- DDL only from the local PostgreSQL 16 demo snapshot.
CREATE SCHEMA IF NOT EXISTS cdss_demo;
--
-- PostgreSQL database dump
--


-- Dumped from database version 16.11
-- Dumped by pg_dump version 16.11

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: admissions; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.admissions (
    hadm_id text NOT NULL,
    subject_id text NOT NULL,
    admittime timestamp without time zone NOT NULL,
    expected_discharge date,
    dischtime timestamp without time zone,
    prior_admission_count integer,
    prior_admission_count_365d integer,
    has_prior_admission smallint,
    CONSTRAINT admissions_check CHECK (((expected_discharge IS NULL) OR (expected_discharge >= (admittime)::date))),
    CONSTRAINT admissions_check1 CHECK (((dischtime IS NULL) OR (dischtime >= admittime)))
);


--
-- Name: comorbidities; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.comorbidities (
    hadm_id text NOT NULL,
    has_af_prior smallint,
    has_ihd_prior smallint,
    has_htn_prior smallint,
    has_vhd_prior smallint,
    has_ckd_prior smallint,
    has_dm_prior smallint,
    has_copd_prior smallint,
    CONSTRAINT comorbidities_has_af_prior_check CHECK ((has_af_prior = ANY (ARRAY[0, 1]))),
    CONSTRAINT comorbidities_has_ckd_prior_check CHECK ((has_ckd_prior = ANY (ARRAY[0, 1]))),
    CONSTRAINT comorbidities_has_copd_prior_check CHECK ((has_copd_prior = ANY (ARRAY[0, 1]))),
    CONSTRAINT comorbidities_has_dm_prior_check CHECK ((has_dm_prior = ANY (ARRAY[0, 1]))),
    CONSTRAINT comorbidities_has_htn_prior_check CHECK ((has_htn_prior = ANY (ARRAY[0, 1]))),
    CONSTRAINT comorbidities_has_ihd_prior_check CHECK ((has_ihd_prior = ANY (ARRAY[0, 1]))),
    CONSTRAINT comorbidities_has_vhd_prior_check CHECK ((has_vhd_prior = ANY (ARRAY[0, 1])))
);


--
-- Name: cxr_results; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.cxr_results (
    hadm_id text NOT NULL,
    exam_date date,
    cxr_cardiomegaly smallint,
    cxr_pleural_effusion smallint,
    cxr_edema smallint,
    CONSTRAINT cxr_results_check CHECK (((exam_date IS NOT NULL) OR ((cxr_cardiomegaly IS NULL) AND (cxr_pleural_effusion IS NULL) AND (cxr_edema IS NULL)))),
    CONSTRAINT cxr_results_cxr_cardiomegaly_check CHECK ((cxr_cardiomegaly = ANY (ARRAY['-1'::integer, 0, 1]))),
    CONSTRAINT cxr_results_cxr_edema_check CHECK ((cxr_edema = ANY (ARRAY['-1'::integer, 0, 1]))),
    CONSTRAINT cxr_results_cxr_pleural_effusion_check CHECK ((cxr_pleural_effusion = ANY (ARRAY['-1'::integer, 0, 1])))
);


--
-- Name: discharge_guide_revision_candidates; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.discharge_guide_revision_candidates (
    candidate_id uuid DEFAULT gen_random_uuid() NOT NULL,
    guide_id bigint NOT NULL,
    base_c_version_no integer NOT NULL,
    base_b_version_no integer NOT NULL,
    b_version_no integer NOT NULL,
    mode text NOT NULL,
    target jsonb NOT NULL,
    edit jsonb NOT NULL,
    guide_content jsonb NOT NULL,
    revision_state jsonb NOT NULL,
    status text DEFAULT 'pending'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    resolved_at timestamp with time zone,
    applied_version_no integer,
    CONSTRAINT discharge_guide_revision_candidates_base_b_version_no_check CHECK ((base_b_version_no > 0)),
    CONSTRAINT discharge_guide_revision_candidates_check CHECK ((b_version_no = (base_b_version_no + 1))),
    CONSTRAINT discharge_guide_revision_candidates_mode_check CHECK ((mode = ANY (ARRAY['ai'::text, 'direct'::text]))),
    CONSTRAINT revision_candidates_content_ck CHECK ((((jsonb_typeof(target) = 'object'::text) AND (jsonb_typeof(edit) = 'object'::text) AND ((edit ->> 'mode'::text) = mode) AND (jsonb_typeof(guide_content) = 'object'::text)) IS TRUE)),
    CONSTRAINT revision_candidates_state_ck CHECK ((((jsonb_typeof(revision_state) = 'object'::text) AND (jsonb_typeof((revision_state -> 'payload'::text)) = 'object'::text) AND (jsonb_typeof((revision_state -> 'signature'::text)) = 'string'::text) AND (btrim((revision_state ->> 'signature'::text)) <> ''::text) AND ((revision_state #>> '{payload,guide_id}'::text[]) = (guide_id)::text) AND ((revision_state #>> '{payload,base_version}'::text[]) = (b_version_no)::text)) IS TRUE)),
    CONSTRAINT revision_candidates_status_ck CHECK ((((status = 'pending'::text) AND (resolved_at IS NULL) AND (applied_version_no IS NULL)) OR ((status = 'cancelled'::text) AND (resolved_at IS NOT NULL) AND (applied_version_no IS NULL)) OR ((status = 'applied'::text) AND (resolved_at IS NOT NULL) AND (applied_version_no IS NOT NULL) AND (applied_version_no = (base_c_version_no + 1)))))
);


--
-- Name: discharge_guide_revision_states; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.discharge_guide_revision_states (
    guide_id bigint NOT NULL,
    version_no integer NOT NULL,
    revision_state jsonb NOT NULL,
    CONSTRAINT revision_states_initial_id_ck CHECK (((version_no <> 1) OR (((jsonb_typeof((revision_state #> '{payload,state_id}'::text[])) = 'string'::text) AND (btrim((revision_state #>> '{payload,state_id}'::text[])) <> ''::text)) IS TRUE))),
    CONSTRAINT revision_states_shape_ck CHECK ((((jsonb_typeof(revision_state) = 'object'::text) AND (jsonb_typeof((revision_state -> 'payload'::text)) = 'object'::text) AND (jsonb_typeof((revision_state -> 'signature'::text)) = 'string'::text) AND (btrim((revision_state ->> 'signature'::text)) <> ''::text)) IS TRUE))
);


--
-- Name: discharge_guide_versions; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.discharge_guide_versions (
    version_id bigint NOT NULL,
    guide_id bigint NOT NULL,
    version_no integer NOT NULL,
    guide_content jsonb NOT NULL,
    change_type text NOT NULL,
    review_status text NOT NULL,
    reviewer_label text,
    review_note text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT discharge_guide_versions_change_type_check CHECK ((change_type = ANY (ARRAY['generated'::text, 'manual_edit'::text, 'confirmed'::text, 'ai_edit'::text]))),
    CONSTRAINT discharge_guide_versions_check CHECK (((change_type = 'confirmed'::text) = (review_status = 'confirmed'::text))),
    CONSTRAINT discharge_guide_versions_check1 CHECK (((change_type <> 'confirmed'::text) OR (NULLIF(btrim(reviewer_label), ''::text) IS NOT NULL))),
    CONSTRAINT discharge_guide_versions_review_status_check CHECK ((review_status = ANY (ARRAY['pending_review'::text, 'confirmed'::text]))),
    CONSTRAINT discharge_guide_versions_version_no_check CHECK ((version_no > 0))
);


--
-- Name: discharge_guide_versions_version_id_seq; Type: SEQUENCE; Schema: cdss_demo; Owner: -
--

ALTER TABLE cdss_demo.discharge_guide_versions ALTER COLUMN version_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME cdss_demo.discharge_guide_versions_version_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: discharge_guides; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.discharge_guides (
    guide_id bigint NOT NULL,
    hadm_id text NOT NULL,
    generation_no integer NOT NULL,
    model_version text NOT NULL,
    prediction_snapshot jsonb NOT NULL,
    generation_request jsonb NOT NULL,
    original_response jsonb NOT NULL,
    upstream_status text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT discharge_guides_generation_no_check CHECK ((generation_no > 0))
);


--
-- Name: discharge_guides_guide_id_seq; Type: SEQUENCE; Schema: cdss_demo; Owner: -
--

ALTER TABLE cdss_demo.discharge_guides ALTER COLUMN guide_id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME cdss_demo.discharge_guides_guide_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: ecg_results; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.ecg_results (
    hadm_id text NOT NULL,
    exam_date date,
    heart_rate numeric,
    qrs_duration numeric,
    qtc_bazett numeric,
    ecg_af_status text NOT NULL,
    ecg_lbbb_status text NOT NULL,
    ecg_lvh_status text NOT NULL,
    CONSTRAINT ecg_results_check CHECK ((((exam_date IS NULL) = (ecg_af_status = 'no_ecg'::text)) AND ((exam_date IS NULL) = (ecg_lbbb_status = 'no_ecg'::text)) AND ((exam_date IS NULL) = (ecg_lvh_status = 'no_ecg'::text)))),
    CONSTRAINT ecg_results_check1 CHECK (((exam_date IS NOT NULL) OR ((heart_rate IS NULL) AND (qrs_duration IS NULL) AND (qtc_bazett IS NULL)))),
    CONSTRAINT ecg_results_ecg_af_status_check CHECK ((ecg_af_status = ANY (ARRAY['explicit'::text, 'uncertain'::text, 'unmentioned'::text, 'no_ecg'::text]))),
    CONSTRAINT ecg_results_ecg_lbbb_status_check CHECK ((ecg_lbbb_status = ANY (ARRAY['explicit'::text, 'uncertain'::text, 'unmentioned'::text, 'no_ecg'::text]))),
    CONSTRAINT ecg_results_ecg_lvh_status_check CHECK ((ecg_lvh_status = ANY (ARRAY['explicit'::text, 'uncertain'::text, 'unmentioned'::text, 'no_ecg'::text])))
);


--
-- Name: echo_results; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.echo_results (
    hadm_id text NOT NULL,
    lvef_last numeric,
    lvef_date date,
    lvedd_last numeric,
    lvedd_date date,
    la_dimen_last numeric,
    la_dimen_date date
);


--
-- Name: lab_features; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.lab_features (
    hadm_id text NOT NULL,
    as_of_time timestamp without time zone NOT NULL,
    creatinine_first numeric,
    creatinine_last numeric,
    bun_first numeric,
    bun_last numeric,
    sodium_first numeric,
    sodium_last numeric,
    potassium_first numeric,
    potassium_last numeric,
    hemoglobin_first numeric,
    hemoglobin_last numeric,
    wbc_first numeric,
    wbc_last numeric,
    platelet_first numeric,
    platelet_last numeric,
    bicarbonate_first numeric,
    bicarbonate_last numeric,
    glucose_first numeric,
    glucose_last numeric,
    CONSTRAINT lab_features_bicarbonate_first_check CHECK ((bicarbonate_first >= (0)::numeric)),
    CONSTRAINT lab_features_bicarbonate_last_check CHECK ((bicarbonate_last >= (0)::numeric)),
    CONSTRAINT lab_features_bun_first_check CHECK ((bun_first >= (0)::numeric)),
    CONSTRAINT lab_features_bun_last_check CHECK ((bun_last >= (0)::numeric)),
    CONSTRAINT lab_features_creatinine_first_check CHECK ((creatinine_first >= (0)::numeric)),
    CONSTRAINT lab_features_creatinine_last_check CHECK ((creatinine_last >= (0)::numeric)),
    CONSTRAINT lab_features_glucose_first_check CHECK ((glucose_first >= (0)::numeric)),
    CONSTRAINT lab_features_glucose_last_check CHECK ((glucose_last >= (0)::numeric)),
    CONSTRAINT lab_features_hemoglobin_first_check CHECK ((hemoglobin_first >= (0)::numeric)),
    CONSTRAINT lab_features_hemoglobin_last_check CHECK ((hemoglobin_last >= (0)::numeric)),
    CONSTRAINT lab_features_platelet_first_check CHECK ((platelet_first >= (0)::numeric)),
    CONSTRAINT lab_features_platelet_last_check CHECK ((platelet_last >= (0)::numeric)),
    CONSTRAINT lab_features_potassium_first_check CHECK ((potassium_first >= (0)::numeric)),
    CONSTRAINT lab_features_potassium_last_check CHECK ((potassium_last >= (0)::numeric)),
    CONSTRAINT lab_features_sodium_first_check CHECK ((sodium_first >= (0)::numeric)),
    CONSTRAINT lab_features_sodium_last_check CHECK ((sodium_last >= (0)::numeric)),
    CONSTRAINT lab_features_wbc_first_check CHECK ((wbc_first >= (0)::numeric)),
    CONSTRAINT lab_features_wbc_last_check CHECK ((wbc_last >= (0)::numeric))
);


--
-- Name: lab_items; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.lab_items (
    lab_code text NOT NULL,
    display_name text NOT NULL,
    unit text NOT NULL,
    sort_order smallint NOT NULL,
    CONSTRAINT lab_items_sort_order_check CHECK ((sort_order > 0))
);


--
-- Name: medications; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.medications (
    hadm_id text NOT NULL,
    as_of_time timestamp without time zone NOT NULL,
    rx_loop_diuretic_pre24h_enteral smallint,
    rx_beta_blocker_pre24h_enteral smallint,
    rx_acei_pre24h_enteral smallint,
    rx_arb_pre24h_enteral smallint,
    rx_arni_pre24h_enteral smallint,
    rx_mra_pre24h_enteral smallint,
    rx_sglt2i_pre24h_enteral smallint,
    CONSTRAINT medications_rx_acei_pre24h_enteral_check CHECK ((rx_acei_pre24h_enteral = ANY (ARRAY[0, 1]))),
    CONSTRAINT medications_rx_arb_pre24h_enteral_check CHECK ((rx_arb_pre24h_enteral = ANY (ARRAY[0, 1]))),
    CONSTRAINT medications_rx_arni_pre24h_enteral_check CHECK ((rx_arni_pre24h_enteral = ANY (ARRAY[0, 1]))),
    CONSTRAINT medications_rx_beta_blocker_pre24h_enteral_check CHECK ((rx_beta_blocker_pre24h_enteral = ANY (ARRAY[0, 1]))),
    CONSTRAINT medications_rx_loop_diuretic_pre24h_enteral_check CHECK ((rx_loop_diuretic_pre24h_enteral = ANY (ARRAY[0, 1]))),
    CONSTRAINT medications_rx_mra_pre24h_enteral_check CHECK ((rx_mra_pre24h_enteral = ANY (ARRAY[0, 1]))),
    CONSTRAINT medications_rx_sglt2i_pre24h_enteral_check CHECK ((rx_sglt2i_pre24h_enteral = ANY (ARRAY[0, 1])))
);


--
-- Name: patients; Type: TABLE; Schema: cdss_demo; Owner: -
--

CREATE TABLE cdss_demo.patients (
    subject_id text NOT NULL,
    patient_name text NOT NULL,
    gender text NOT NULL,
    age smallint NOT NULL,
    birth_date date,
    CONSTRAINT patients_age_check CHECK ((age >= 0)),
    CONSTRAINT patients_gender_check CHECK ((gender = ANY (ARRAY['M'::text, 'F'::text, 'U'::text])))
);


--
-- Name: admissions admissions_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.admissions
    ADD CONSTRAINT admissions_pkey PRIMARY KEY (hadm_id);


--
-- Name: comorbidities comorbidities_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.comorbidities
    ADD CONSTRAINT comorbidities_pkey PRIMARY KEY (hadm_id);


--
-- Name: cxr_results cxr_results_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.cxr_results
    ADD CONSTRAINT cxr_results_pkey PRIMARY KEY (hadm_id);


--
-- Name: discharge_guide_revision_candidates discharge_guide_revision_candidates_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_revision_candidates
    ADD CONSTRAINT discharge_guide_revision_candidates_pkey PRIMARY KEY (candidate_id);


--
-- Name: discharge_guide_versions discharge_guide_versions_guide_id_version_no_key; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_versions
    ADD CONSTRAINT discharge_guide_versions_guide_id_version_no_key UNIQUE (guide_id, version_no);


--
-- Name: discharge_guide_versions discharge_guide_versions_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_versions
    ADD CONSTRAINT discharge_guide_versions_pkey PRIMARY KEY (version_id);


--
-- Name: discharge_guides discharge_guides_hadm_id_generation_no_key; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guides
    ADD CONSTRAINT discharge_guides_hadm_id_generation_no_key UNIQUE (hadm_id, generation_no);


--
-- Name: discharge_guides discharge_guides_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guides
    ADD CONSTRAINT discharge_guides_pkey PRIMARY KEY (guide_id);


--
-- Name: ecg_results ecg_results_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.ecg_results
    ADD CONSTRAINT ecg_results_pkey PRIMARY KEY (hadm_id);


--
-- Name: echo_results echo_results_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.echo_results
    ADD CONSTRAINT echo_results_pkey PRIMARY KEY (hadm_id);


--
-- Name: lab_features lab_features_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.lab_features
    ADD CONSTRAINT lab_features_pkey PRIMARY KEY (hadm_id);


--
-- Name: lab_items lab_items_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.lab_items
    ADD CONSTRAINT lab_items_pkey PRIMARY KEY (lab_code);


--
-- Name: lab_items lab_items_sort_order_key; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.lab_items
    ADD CONSTRAINT lab_items_sort_order_key UNIQUE (sort_order);


--
-- Name: medications medications_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.medications
    ADD CONSTRAINT medications_pkey PRIMARY KEY (hadm_id);


--
-- Name: patients patients_pkey; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.patients
    ADD CONSTRAINT patients_pkey PRIMARY KEY (subject_id);


--
-- Name: discharge_guide_revision_candidates revision_candidates_applied_unique; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_revision_candidates
    ADD CONSTRAINT revision_candidates_applied_unique UNIQUE (guide_id, applied_version_no);


--
-- Name: discharge_guide_revision_states revision_states_pk; Type: CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_revision_states
    ADD CONSTRAINT revision_states_pk PRIMARY KEY (guide_id, version_no);


--
-- Name: admissions_subject_id_idx; Type: INDEX; Schema: cdss_demo; Owner: -
--

CREATE INDEX admissions_subject_id_idx ON cdss_demo.admissions USING btree (subject_id);


--
-- Name: revision_candidates_one_pending_idx; Type: INDEX; Schema: cdss_demo; Owner: -
--

CREATE UNIQUE INDEX revision_candidates_one_pending_idx ON cdss_demo.discharge_guide_revision_candidates USING btree (guide_id, base_c_version_no) WHERE (status = 'pending'::text);


--
-- Name: revision_states_initial_id_uidx; Type: INDEX; Schema: cdss_demo; Owner: -
--

CREATE UNIQUE INDEX revision_states_initial_id_uidx ON cdss_demo.discharge_guide_revision_states USING btree (((revision_state #>> '{payload,state_id}'::text[]))) WHERE (version_no = 1);


--
-- Name: admissions admissions_subject_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.admissions
    ADD CONSTRAINT admissions_subject_id_fkey FOREIGN KEY (subject_id) REFERENCES cdss_demo.patients(subject_id);


--
-- Name: comorbidities comorbidities_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.comorbidities
    ADD CONSTRAINT comorbidities_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: cxr_results cxr_results_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.cxr_results
    ADD CONSTRAINT cxr_results_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: discharge_guide_versions discharge_guide_versions_guide_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_versions
    ADD CONSTRAINT discharge_guide_versions_guide_id_fkey FOREIGN KEY (guide_id) REFERENCES cdss_demo.discharge_guides(guide_id);


--
-- Name: discharge_guides discharge_guides_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guides
    ADD CONSTRAINT discharge_guides_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: ecg_results ecg_results_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.ecg_results
    ADD CONSTRAINT ecg_results_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: echo_results echo_results_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.echo_results
    ADD CONSTRAINT echo_results_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: lab_features lab_features_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.lab_features
    ADD CONSTRAINT lab_features_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: medications medications_hadm_id_fkey; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.medications
    ADD CONSTRAINT medications_hadm_id_fkey FOREIGN KEY (hadm_id) REFERENCES cdss_demo.admissions(hadm_id);


--
-- Name: discharge_guide_revision_candidates revision_candidates_applied_fk; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_revision_candidates
    ADD CONSTRAINT revision_candidates_applied_fk FOREIGN KEY (guide_id, applied_version_no) REFERENCES cdss_demo.discharge_guide_versions(guide_id, version_no);


--
-- Name: discharge_guide_revision_candidates revision_candidates_base_fk; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_revision_candidates
    ADD CONSTRAINT revision_candidates_base_fk FOREIGN KEY (guide_id, base_c_version_no) REFERENCES cdss_demo.discharge_guide_versions(guide_id, version_no);


--
-- Name: discharge_guide_revision_states revision_states_version_fk; Type: FK CONSTRAINT; Schema: cdss_demo; Owner: -
--

ALTER TABLE ONLY cdss_demo.discharge_guide_revision_states
    ADD CONSTRAINT revision_states_version_fk FOREIGN KEY (guide_id, version_no) REFERENCES cdss_demo.discharge_guide_versions(guide_id, version_no);


--
-- PostgreSQL database dump complete
--


