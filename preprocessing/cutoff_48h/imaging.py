"""Selection by acquisition time; no report-release timestamp is imputed."""
from design import *

def candidates(df):
    cohort=df[K+['admittime','dischtime']].reset_index(drop=True)
    keys=['subject_id','study_id','ecg_time']
    records=pd.read_csv(C/'ecg/record_list.csv',usecols=keys)
    machine=pd.read_csv(C/'ecg/machine_measurements.csv',usecols=keys+['rr_interval','qrs_onset','qrs_end','t_end'])
    ecg=records.merge(machine,on=keys,validate='one_to_one').merge(cohort,on='subject_id')
    ecg['time']=pd.to_datetime(ecg.ecg_time)
    ecg=ecg[ecg.time.between(ecg.admittime-pd.Timedelta(days=180),ecg.dischtime)].copy()
    for c in ['rr_interval','qrs_onset','qrs_end','t_end']:
        ecg[c]=ecg[c].mask(ecg[c].isin([29999,32767,-32768,65535,65534]))
    rr=ecg.rr_interval.where(ecg.rr_interval.gt(0))
    qt=ecg.t_end-ecg.qrs_onset; qrs=ecg.qrs_end-ecg.qrs_onset
    ecg['heart_rate']=60000/rr;ecg['qrs_duration']=qrs.where(qrs.gt(0))
    ecg['qtc_bazett']=qt.where(qt.gt(0))/np.sqrt(rr/1000)
    ecg=ecg.sort_values(['hadm_id','time','study_id'],kind='stable')
    cxr=pd.read_csv(C/'cxr/cxr_ed_image_matches.csv',usecols=K+['study_id','study_datetime','ViewPosition','edregtime','edouttime'])
    cxr=cxr[cxr.ViewPosition.str.upper().isin(['AP','PA'])].merge(cohort,on=K,validate='many_to_one')
    cxr['time']=pd.to_datetime(cxr.study_datetime)
    # The matches table already encodes the original ED/admission linkage. Audit the lower bound.
    assert (cxr.time.ge(cxr.admittime)|cxr.time.between(pd.to_datetime(cxr.edregtime),pd.to_datetime(cxr.edouttime))).all()
    assert cxr.time.le(cxr.dischtime).all()
    cxr=cxr.sort_values(['hadm_id','time','study_id'],kind='stable').drop_duplicates(['hadm_id','study_id'],keep='last')
    measures=['lvef','lvedd','la_dimen','septal_thickness','mv_peak_e_a']
    parts=[]
    for raw in pd.read_csv(C/'echo/structured-measurement.csv.gz',chunksize=200000,
            usecols=['subject_id','measurement_id','measurement_datetime','test_type','measurement','result']):
        raw=raw[raw.test_type.eq('tte')&raw.measurement.isin(measures)].merge(cohort,on='subject_id')
        raw['time']=pd.to_datetime(raw.measurement_datetime,errors='coerce')
        raw['value']=pd.to_numeric(raw.result,errors='coerce')
        parts.append(raw[raw.time.between(raw.admittime-pd.Timedelta(days=365),raw.dischtime)&np.isfinite(raw.value)&raw.measurement_id.notna()])
    echo=pd.concat(parts).sort_values(['hadm_id','time','measurement_id'],kind='stable')
    return ecg,cxr,echo

def selected_at(df,records,h):
    ecg,cxr,echo=[t[t.time.le(t.dischtime-pd.Timedelta(hours=h)) & t.dischtime.sub(pd.Timedelta(hours=h)).ge(t.admittime)] for t in records]
    es=ecg.drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
    cs=cxr.drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
    # A measurement row ID is not assumed to identify an entire TTE study.
    latest=echo.drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
    result={'ECG_study':selection(es.study_id),'CXR_study':selection(cs.study_id),
            'Echo_5measure_latest_time':selection(latest.time)}
    for col in ['heart_rate','qrs_duration','qtc_bazett']:
        s=es[es[col].notna()]
        result[col]=selection(s.study_id,s[col])
    metrics=echo[echo.measurement.isin(['lvef','lvedd','la_dimen'])].drop_duplicates(['hadm_id','measurement'],keep='last')
    metrics=metrics[~(metrics.measurement.eq('lvef')&metrics.value.eq(0))]
    recent=metrics.drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
    result['Echo_model3_latest_time']=selection(recent.time)
    for col in ['lvef','lvedd','la_dimen']:
        s=metrics[metrics.measurement.eq(col)].set_index('hadm_id')
        result['echo_'+col]=selection(s.measurement_id,s.value)
    return result

def run_imaging(df,audit,out):
    records=candidates(df)
    prior=pd.read_csv(audit/'group_modalities.csv').query("history=='all' and group=='all'")
    reference=selected_at(df,records,0)
    for k,path,idcol in [('ECG_study','ecg/features/ecg_features_180d_v3.csv','ecg_study_id'),
                          ('CXR_study','cxr/features/cxr_features_14labels.csv','cxr_study_id')]:
        stored=pd.read_csv(C/path,usecols=K+[idcol]).set_index('hadm_id').reindex(df.index)
        assert df.subject_id.eq(stored.subject_id).all()
        np.testing.assert_allclose(reference[k].event.reindex(df.index),stored[idcol],rtol=0,atol=0,equal_nan=True)
    for col,src in reference.items():
        if 'value' in src: np.testing.assert_allclose(src.value.reindex(df.index),df[col],rtol=1e-8,atol=1e-8,equal_nan=True)
    available3=df[['echo_lvef','echo_lvedd','echo_la_dimen']].notna().any(axis=1)
    assert available3.eq(df.index.isin(reference['Echo_model3_latest_time'].index)).all()
    for var,old in [('ECG_study','ecg_acquired'),('CXR_study','cxr_acquired'),('Echo_5measure_latest_time','echo_acquired')]:
        for split,g in df.groupby('split'):
            row=prior[(prior.variable==old)&(prior.split==split)].iloc[0]
            assert round(row['mean']*row.n)==g.index.isin(reference[var].index).sum()
    rows=[]
    for h in HOURS:
        current=selected_at(df,records,h) if h else reference
        for var,series in current.items():
            rows.extend(transitions(df,reference[var],series,h,var))
    pd.DataFrame(rows).to_csv(out/'imaging_vs_discharge.csv',index=False,encoding='utf-8-sig',mode='x')

