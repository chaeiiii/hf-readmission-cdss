"""Audit cohort timing, label definitions, prior-history and current-admission sources."""
from common import *
df,meta,spl=load()
p=RAW/'hosp'
a=pd.read_csv(p/'admissions.csv',usecols=K+['admittime','dischtime','admission_type','discharge_location','marital_status','admission_location','hospital_expire_flag'])
a=a[a.subject_id.isin(df.subject_id)].copy()
for c in ['admittime','dischtime']: a[c]=pd.to_datetime(a[c])
base=a.set_index('hadm_id').loc[df.index]
assert (base.subject_id==df.subject_id).all() and (base.admittime==df.admittime).all() and (base.dischtime==df.dischtime).all()
patients=pd.read_csv(p/'patients.csv').set_index('subject_id')
expected_age=df.subject_id.map(patients.anchor_age)+df.admittime.dt.year-df.subject_id.map(patients.anchor_year)
f={}
linked=df[K+['admittime','dischtime']].reset_index(drop=True).merge(a,on='subject_id',suffixes=('','_other'))
linked=linked[linked.hadm_id.ne(linked.hadm_id_other)]
delay=linked.admittime_other-linked.dischtime
future=linked[(delay>pd.Timedelta(0))&(delay<=pd.Timedelta(days=30))]
prev=linked[linked.admittime_other.lt(linked.admittime)&linked.dischtime_other.lt(linked.admittime)]
def flag(ids): return pd.Series(df.index.isin(ids),index=df.index)
def tally(rows): return rows.groupby('hadm_id').size().reindex(df.index,fill_value=0)
current=flag(future.loc[~future.admission_type.isin(['ELECTIVE','SURGICAL SAME DAY ADMISSION'])&future.admission_type.notna(),'hadm_id'])
old=flag(future.loc[future.admission_type.notna()&future.admission_type.ne('ELECTIVE'),'hadm_id'])
dod=pd.to_datetime(df.subject_id.map(patients.dod))
checks=dict(label_replay_mismatch=current.ne(df[Y]),elective_only_mismatch=old.ne(df[Y]),
    same_timestamp_other_admission=flag(linked.loc[delay.eq(pd.Timedelta(0)),'hadm_id']),
    possible_transfer_or_continuation_24h=flag(future.loc[(future.admittime_other-future.dischtime).le(pd.Timedelta(days=1)),'hadm_id']),
    discharge_to_acute_setting=base.discharge_location.fillna('').str.contains('ACUTE HOSPITAL|ACUTE FACILITY',case=False),
    death_date_0_to_30d=(dod-df.dischtime.dt.normalize()).dt.days.between(0,30),
    age_mismatch=expected_age.ne(df.age),sex_mismatch=df.subject_id.map(patients.gender).ne(df.gender),
    los_mismatch=~np.isclose((df.dischtime-df.admittime).dt.total_seconds()/86400,df.los_days,atol=1e-6),
    prior_count_mismatch=tally(prev).ne(df.prior_admission_count),recent_count_mismatch=tally(prev[prev.admittime_other.ge(prev.admittime-pd.Timedelta(days=365))]).ne(df.prior_admission_count_365d))
checks['death_0_to_30d_label0']=checks['death_date_0_to_30d']&df[Y].eq(0)
write('label_and_history_checks',[dict(split=s,check=k,n=len(g),affected=int(pd.Series(v,index=df.index).loc[g.index].sum())) for s,g in df.groupby('split') for k,v in checks.items()])
f['destination_recorded']=base.discharge_location.notna()
f['marital_status_recorded']=base.marital_status.notna()
f['documented_death_30d']=checks['death_date_0_to_30d']
pmh=pd.read_csv(C/'note_data/past_medical_history.csv',usecols=K+['subject','temporal_status','concept_name'])
pmh=pmh[pmh.subject.eq('PATIENT')&pmh.temporal_status.isin(['CURRENT','PAST'])&pmh.concept_name.notna()].merge(df[K].reset_index(drop=True),on=K)
f['pmh_patient_concept']=flag(pmh.hadm_id)
services=pd.read_csv(C/'note_data/services.csv',usecols=K+['service']).merge(df[K].reset_index(drop=True),on=K)
f['discharge_note_service_section']=flag(services.loc[services.service.notna(),'hadm_id'])
# Explicit, limited dictionaries: matches are chart evidence, not clinical adjudications.
rules={'af':('42731','I48','atrial fibrillation'),'ihd':('410|411|412|413|414','I2[0-5]','coronary artery disease|myocardial infarction|ischemic heart disease'),
'htn':('40[1-5]','I1[0-5]','hypertension'),'vhd':('39[4-7]|424','I0[5-8]|I3[4-9]','valvular heart disease|aortic stenosis|mitral regurgitation'),
'ckd':('585','N18','chronic kidney disease|chronic renal failure'),'dm':('250','E0[89]|E1[013]','diabetes mellitus|type [12] diabetes'),
'copd':('49[126]','J4[134]','chronic obstructive pulmonary disease|copd')}
dx=pd.read_csv(p/'diagnoses_icd.csv',dtype={'icd_code':'string'},usecols=K+['icd_code','icd_version'])
dx=dx[dx.subject_id.isin(df.subject_id)]
counts=[]
for k,(icd9,icd10,concept) in rules.items():
    match=(dx.icd_version.eq(9)&dx.icd_code.str.match(icd9))|(dx.icd_version.eq(10)&dx.icd_code.str.match(icd10))
    ids=dx.loc[match,'hadm_id']
    prior=flag(prev.loc[prev.hadm_id_other.isin(ids),'hadm_id'])
    current_dx=flag(ids)
    note=flag(pmh.loc[pmh.concept_name.str.contains(concept,case=False,na=False),'hadm_id'])
    historical=df['has_'+k+'_prior']
    f['current_icd_'+k]=current_dx
    f['pmh_'+k]=note
    for s,g in df.groupby('split'):
        idx=g.index
        counts.append(dict(split=s,condition=k,icd9_prefix_regex=icd9,icd10_prefix_regex=icd10,pmh_terms=concept,n=len(g),prior_missing=historical[idx].isna().sum(),
            source_prior_proxy_mismatch=(historical[idx].notna()&historical[idx].ne(prior[idx])).sum(),
            current_icd_with_prior_unknown=(current_dx[idx]&historical[idx].isna()).sum(),
            current_icd_with_prior_zero=(current_dx[idx]&historical[idx].eq(0)).sum(),
            pmh_with_prior_unknown=(note[idx]&historical[idx].isna()).sum()))
icu_or=[f['current_icd_'+k] for k in rules]
f['any_current_icd7']=np.logical_or.reduce(icu_or)
f['any_pmh7']=np.logical_or.reduce([f['pmh_'+k] for k in rules])
f['prior_unknown_current_icd7']=f['any_current_icd7']&df.has_prior_admission.eq(0)
f['prior_unknown_pmh7']=f['any_pmh7']&df.has_prior_admission.eq(0)
write('diagnosis_provenance',counts)
# OMR belongs to patients and often outpatient encounters. Only unambiguous calendar dates inside admission.
omr=pd.read_csv(p/'omr.csv',usecols=['subject_id','chartdate','result_name','result_value'])
omr=omr[omr.subject_id.isin(df.subject_id)&omr.result_value.notna()].merge(df[K+['admittime','dischtime']].reset_index(drop=True),on='subject_id')
day=pd.to_datetime(omr.chartdate)
omr=omr[day.gt(omr.admittime.dt.normalize())&day.lt(omr.dischtime.dt.normalize())]
for key,term in [('weight','weight'),('bp','blood pressure')]:
    sub=omr[omr.result_name.str.lower().str.contains(term)]
    f['omr_'+key+'_interior_date']=flag(sub.hadm_id)
    if key=='weight':
        n=sub.groupby('hadm_id').chartdate.nunique()
        f['omr_weight_two_dates']=flag(n[n.ge(2)].index)
describe(df.assign(**f),list(f),'group_clinical_sources')

