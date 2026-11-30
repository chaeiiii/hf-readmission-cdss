"""Audit coverage of unused source fields and potential destinations, without creating input files."""
from common import *
df,_,_=load()
fields={}
for file,cols in [
 (C/'../csv/lab_features_v2.csv',['albumin_first','albumin_last','ntprobnp_first','ntprobnp_last']),
 (C/'data/medication_pre24h_enteral_features.csv',['rx_arni_pre24h_enteral','rx_sglt2i_pre24h_enteral']),
 (C/'ecg/features/ecg_features_180d_v3.csv',['pr_interval','p_duration','qt_interval','p_axis','qrs_axis','t_axis','ecg_atrial_flutter_status','ecg_rbbb_status','ecg_sinus_tachycardia_status','ecg_av_block_status','ecg_st_t_abnormality_status']),
 (C/'echo/echo_features_365d.csv',['septal_thickness_last','mv_peak_e_a_last'])]:
    raw=pd.read_csv(file,usecols=K+cols).set_index('hadm_id').reindex(df.index)
    assert raw.subject_id.eq(df.subject_id).all()
    for col in cols:
        fields[col+'_documented']=raw[col].notna() & ~raw[col].isin(['no_ecg','no_report','unmentioned'])
        if col.startswith('rx_'):fields[col+'_positive']=raw[col].eq(1)
cxr=pd.read_csv(C/'cxr/features/cxr_features_14labels.csv').set_index('hadm_id').reindex(df.index)
for c in cxr.filter(regex='^cxr_[A-Z]').columns:
    fields[c+'_documented']=cxr[c].notna()
for c in [k for k in df if k.startswith('rx_')]:
    fields[c+'_unknown_with_rx_record']=df[c].isna() & df.has_any_rx_record.eq(1)
describe(df.assign(**fields),list(fields),'group_other_sources')
# Outcome-free whole-cohort coverage of non-ICU sources for discharge planning.
allrows=availability_frame()
ad=pd.read_csv(RAW/'hosp/admissions.csv',usecols=K+['discharge_location','marital_status']).set_index('hadm_id').reindex(allrows.index)
assert ad.subject_id.eq(allrows.subject_id).all()
extra={'destination_recorded':ad.discharge_location.notna(),'marital_status_recorded':ad.marital_status.notna()}
pmh=pd.read_csv(C/'note_data/past_medical_history.csv',usecols=K+['subject','concept_name','temporal_status'])
extra['pmh_patient_concept']=allrows.index.isin(pmh.loc[pmh.subject.eq('PATIENT')&pmh.temporal_status.isin(['PAST','CURRENT'])&pmh.concept_name.notna(),'hadm_id'])
omr=pd.read_csv(RAW/'hosp/omr.csv',usecols=['subject_id','chartdate','result_name','result_value']).merge(allrows.reset_index(drop=True),on='subject_id')
dd=pd.to_datetime(omr.chartdate)
omr=omr[dd.gt(omr.admittime.dt.normalize()) & dd.lt(omr.dischtime.dt.normalize()) & omr.result_value.notna()]
for kind,term in [('bp','blood pressure'),('weight','weight')]:
    sub=omr[omr.result_name.str.lower().str.contains(term)]
    extra['omr_'+kind+'_interior_date']=allrows.index.isin(sub.hadm_id)
    if kind=='weight':
        n=sub.groupby('hadm_id').chartdate.nunique();extra['omr_weight_two_dates']=allrows.index.isin(n[n.ge(2)].index)
describe(allrows.assign(**extra),list(extra),'full_group_other_sources')

