from common import *
df,_,_=load()
base=df[K+['admittime','dischtime']].reset_index(drop=True)
stats=[];units=[];fields={}
def compare(name,series,expected):
    series=series.reindex(df.index);expected=expected.reindex(df.index)
    if pd.api.types.is_numeric_dtype(expected):
        mismatch=~np.isclose(pd.to_numeric(series).astype(float),expected.astype(float),equal_nan=True)
    else: mismatch=~(series.fillna('no value')==expected.fillna('no value'))
    for split,g in df.groupby('split'):
        stats.append(dict(split=split,field=name,compared=len(g),mismatched=int(pd.Series(mismatch,index=df.index).loc[g.index].sum())))
def times(mod,selected,stamp):
    t=pd.to_datetime(selected[stamp]).reindex(df.index)
    fields[mod+'_acquired']=t.notna()
    fields[mod+'_hours_to_discharge']=(df.dischtime-t).dt.total_seconds()/3600
    fields[mod+'_pre_admission']=t.lt(df.admittime)
    fields[mod+'_within_last24h']=fields[mod+'_hours_to_discharge'].between(0,24)
    assert not t.gt(df.dischtime).any()
ecg=pd.read_csv(C/'ecg/features/ecg_features_180d_v3.csv').set_index('hadm_id')
records=pd.read_csv(C/'ecg/record_list.csv',usecols=['subject_id','study_id','ecg_time'])
machine=pd.read_csv(C/'ecg/machine_measurements.csv',usecols=['subject_id','study_id','ecg_time','qrs_end','qrs_onset','rr_interval','t_end'])
m=machine.merge(records,on=['subject_id','study_id','ecg_time'],validate='one_to_one')
m=m[m.subject_id.isin(base.subject_id)].merge(base,on='subject_id')
m.ecg_time=pd.to_datetime(m.ecg_time)
m=m[m.ecg_time.between(m.admittime-pd.Timedelta(days=180),m.dischtime)]
sel=m.sort_values(['hadm_id','ecg_time','study_id']).drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
compare('ecg.selected_study',sel.study_id,ecg.ecg_study_id)
times('ecg',sel,'ecg_time')
for col in ['rr_interval','qrs_onset','qrs_end','t_end']:
    sel[col]=sel[col].mask(sel[col].isin([29999,32767,-32768,65535,65534]))
rr=sel.rr_interval.where(sel.rr_interval.gt(0))
qrs=sel.qrs_end-sel.qrs_onset
qt=sel.t_end-sel.qrs_onset
for name,values in [('heart_rate',60000/rr),('qrs_duration',qrs.where(qrs.gt(0))),('qtc_bazett',qt.where(qt.gt(0))/np.sqrt(rr/1000))]:
    compare('machine.'+name,values,df[name])
cxr=pd.read_csv(C/'cxr/features/cxr_features_14labels.csv').set_index('hadm_id')
matches=pd.read_csv(C/'cxr/cxr_ed_image_matches.csv',usecols=K+['study_id','study_datetime','ViewPosition','edregtime','edouttime','cxr_source'])
matches=matches.merge(base,on=K,validate='many_to_one')
sx=matches[matches.ViewPosition.str.upper().isin(['AP','PA'])].sort_values(['hadm_id','study_datetime','study_id']).drop_duplicates('hadm_id',keep='last')
labels={'Cardiomegaly':'cxr_cardiomegaly','Edema':'cxr_edema','Pleural Effusion':'cxr_pleural_effusion'}
cx=pd.read_csv(C/'cxr/mimic-cxr-2.0.0-chexpert.csv.gz',usecols=['subject_id','study_id']+list(labels))
sx=sx.merge(cx,on=['subject_id','study_id'],validate='many_to_one',how='left',indicator=True).set_index('hadm_id')
assert sx._merge.eq('both').all()
compare('cxr.selected_study',sx.study_id,cxr.cxr_study_id)
times('cxr',sx,'study_datetime')
st=pd.to_datetime(sx.study_datetime)
fields['cxr_before_admit_outside_documented_ED']=((st<sx.admittime)&~st.between(pd.to_datetime(sx.edregtime),pd.to_datetime(sx.edouttime))).reindex(df.index,fill_value=False)
for lab,col in labels.items():
    compare('CheXpert.'+col,sx[lab].map({1:'positive',0:'negative',-1:'uncertain'}).fillna('unmentioned').reindex(df.index,fill_value='no_cxr'),df[col])
parts=[]
for b in pd.read_csv(C/'echo/structured-measurement.csv.gz',chunksize=200000,usecols=['subject_id','measurement_id','measurement_datetime','measurement','result','unit','test_type']):
    b=b[b.subject_id.isin(base.subject_id)&b.test_type.eq('tte')&b.measurement.isin(['lvef','lvedd','la_dimen','septal_thickness','mv_peak_e_a'])].merge(base,on='subject_id')
    b['when']=pd.to_datetime(b.measurement_datetime,errors='coerce')
    b['numeric']=pd.to_numeric(b.result,errors='coerce')
    parts.append(b[b.when.between(b.admittime-pd.Timedelta(days=365),b.dischtime)&np.isfinite(b.numeric)&b.measurement_id.notna()])
ech=pd.concat(parts).sort_values(['hadm_id','measurement','when','measurement_id'],kind='stable')
times('echo',ech.sort_values('when').drop_duplicates('hadm_id',keep='last').set_index('hadm_id'),'when')
for k in ['lvef','lvedd','la_dimen']:
    src=ech[ech.measurement.eq(k)].drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
    v=src.numeric
    if k=='lvef':
        fields['echo_lvef_zero_masked']=v.eq(0).reindex(df.index,fill_value=False)
        v=v.mask(v.eq(0))
    compare('echo.'+k,v,df['echo_'+k])
    fields['echo_'+k+'_hours_to_discharge']=(df.dischtime-src.when).dt.total_seconds()/3600
ech['split']=ech.hadm_id.map(df.split)
write('echo_source_units',ech.groupby(['split','measurement','unit'],dropna=False).agg(linked_rows=('numeric','size'),admissions=('hadm_id','nunique'),min=('numeric','min'),max=('numeric','max')).reset_index())
for name in ['ecg_af_status','ecg_lbbb_status','ecg_lvh_status']: compare('ecg_report.'+name,ecg[name],df[name])
write('modality_linkage_audit',stats)
describe(df.assign(**fields),list(fields),'group_modalities')

