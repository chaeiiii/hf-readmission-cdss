"""Verify deliverables and record inspected source inputs without patient rows."""
from common import *
import argparse
import platform
parser=argparse.ArgumentParser()
parser.add_argument('--record-manifest', action='store_true')
args=parser.parse_args()
def table(n): return pd.read_csv(OUT/(n+'.csv'))
def checks():
    c=json.loads((OUT/'execution_config.json').read_text(encoding='utf8'))
    assert len(c['columns'])==66 and set(c['columns'])==set(table('variable_quality').variable)
    assert table('missing_and_loss').shape[0]==132
    assert table('availability_by_history').shape[0]==528
    assert table('structure_checks').unmatched_keys.eq(0).all()
    pop=table('group_population')
    assert pop[pop.history.eq('0-2')].set_index('group').admissions.to_dict()=={'A':148,'B':29,'C':678}
    for h,expected in [('0',(75,8,381)),('1-2',(73,21,297))]:
        assert tuple(pop[pop.history.eq(h)].sort_values('group').admissions)==expected
    assert table('lab_event_audit')[['first_windowed_mismatch','last_windowed_mismatch','reversed']].eq(0).all().all()
    assert table('modality_linkage_audit').mismatched.eq(0).all()
    assert table('label_and_history_checks').query("check=='label_replay_mismatch'").affected.eq(0).all()
    assert table('improvement_priorities')['유형'].nunique()==7
    assert table('temporal_leakage_audit').shape[0]>=9
    assert table('additional_variable_feasibility').denominator.eq(8077).any()
    assert set(table('missed_group_comparison').group)=={'A','B','C'}
    for f in OUT.glob('*.csv'):
        assert not set(pd.read_csv(f,nrows=0).columns).intersection(K+['study_id','emar_id','labevent_id'])
    service=json.loads((OUT/'service_check.json').read_text(encoding='utf8'))
    assert all(x['raw66_mismatched_rows']==0 and x['qc_qrs_mismatched_rows']==1 for x in service['demo_check'])
checks()
if args.record_manifest:
    files=[C/'hf_baseline_merged.csv',C/'hf_split_index.csv',C/'variable_definitions_a.md',C/'validate_cohort_labels.sql',C/'../csv/cohort_labels.sql',C/'../csv/lab_features.sql',C/'../csv/lab_features_v2.csv',C/'src/comorbidity_medication_preprocessing.py',C/'docs/comorbidity_medication_preprocessing.md',C/'src/lab_preprocessing.py',C/'cohort_baseline.ipynb',C/'mock_api/mock_api.py',
        *[C/'data'/s for s in ['cohort.csv','cohort_labels.csv','comorbidity_features.csv','lab_features_baseline.csv','medication_pre24h_enteral_features.csv','processed/hf_multimodal_features.csv']],
        *[C/'experiments'/s for s in ['create_multimodal_features.py','create_multimodal_features_updated.py']],
        *[C/'ecg'/s for s in ['record_list.csv','machine_measurements.csv','create_ecg_features.py','improve_ecg_reports.py','features/ecg_features_180d_v3.csv']],
        *[C/'cxr'/s for s in ['cxr_ed_image_matches.csv','mimic-cxr-2.0.0-chexpert.csv.gz','create_cxr_features.py','create_cxr_model_features.py','features/cxr_features_14labels.csv','features/cxr_features_model.csv']],
        *[C/'echo'/s for s in ['structured-measurement.csv.gz','echo_features_365d.csv','create_echo_features_180d.py','create_echo_model_features.py','features/echo_features_model.csv']],
        *[C/'note_data'/s for s in ['past_medical_history.csv','services.csv']],
        *[RAW/'hosp'/(s+'.csv') for s in ['admissions','patients','diagnoses_icd','labevents','pharmacy','prescriptions','emar','emar_detail','omr']],
        *[RAW/'icu'/(s+'.csv') for s in ['icustays','chartevents','d_items']]]
    rows=[]
    for p in files:
        p=p.resolve()
        rows.append(dict(source=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p) if p.stat().st_size<100_000_000 else '',identifier='SHA256' if p.stat().st_size<100_000_000 else 'path + size + mtime'))
    write('local_source_manifest',rows)
    (OUT/'verified.txt').open('x',encoding='utf8').write('PASS — schema, source alignment, cohort counts, label replay, laboratory endpoints, modality linkage, service preprocessing and aggregate-only CSV headers.\nPython '+platform.python_version()+'\n')
print('PASS')

