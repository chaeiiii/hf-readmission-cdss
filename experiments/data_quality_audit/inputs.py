from common import *
df,meta,split=load()
columns=meta['columns']
idx=df.index
struct=[]
files={'cohort':'data/cohort.csv','labels':'data/cohort_labels.csv','lab':'data/lab_features_baseline.csv','conditions':'data/comorbidity_features.csv','medications':'data/medication_pre24h_enteral_features.csv','multimodal':'data/processed/hf_multimodal_features.csv','ecg':'ecg/features/ecg_features_180d_v3.csv','cxr':'cxr/features/cxr_features_model.csv','echo':'echo/features/echo_features_model.csv'}
for tag,path in files.items():
    raw=pd.read_csv(C/path)
    assert raw.hadm_id.is_unique and raw[K].notna().all().all()
    audit=split[K].merge(raw[K],on=K,how='outer',indicator=True,validate='one_to_one')
    assert audit._merge.eq('both').all()
    dev=raw.set_index('hadm_id').loc[idx]
    common=sorted((set(dev.columns)&set(df.columns)) - {'subject_id','hadm_id','admittime','dischtime'})
    for col in common:
        x=dev[col];z=df[col]
        if pd.api.types.is_numeric_dtype(z):
            assert np.isclose(x,z,equal_nan=True,atol=1e-7).all(),(tag,col)
        else: assert x.fillna('').equals(z.fillna('')),(tag,col)
    struct.append(dict(table=tag,rows=len(raw),unique_patients=raw.subject_id.nunique(),repeated_patient_rows=len(raw)-raw.subject_id.nunique(),missing_keys=0,duplicate_admissions=0,unmatched_keys=0,development_values_checked='|'.join(common)))
write('structure_checks',struct)
write('split_counts',split.groupby('split').agg(admissions=('hadm_id','size'),patients=('subject_id','nunique')).reset_index())
work={}; quality=[];missing=[]; coverage=[];numeric=[];states=[];compare={}
null_count=pd.Series(0,index=idx)
semantic_count=pd.Series(0,index=idx)
for col in columns:
    indicator=col.endswith('_missing')
    dx=col.startswith('has_') and col.endswith('_prior')
    rx=col.startswith('rx_')
    srcvar=col.removesuffix('_missing')
    src=df[srcvar]
    if indicator:
        before=src.isna().astype(int);after=before
        method='generated from laboratory NA before imputation'
    elif dx:
        before=src;after=src.fillna(0);method='structural NA -> 0; has_prior_admission retained'
    elif rx:
        before=src;after=src.map({0:'0',1:'1'}).fillna('Unknown');method='0 / 1 / Unknown category'
    else:
        before=after=src
        method='native numeric or recorded category'
    iscat=rx or col=='gender' or col.endswith('_status') or col.startswith('cxr_')
    if iscat:
        after=after.fillna('Unknown').astype(str)
    semantic=before.notna() & ~after.isin(['Unknown','no_ecg','no_report','no_cxr','unmentioned','not_measured'])
    if indicator: semantic=before.notna()
    # Uncertain/explicit negative are documented observations; unmentioned is a preserved state.
    if not indicator:
        null_count+=before.isna().astype(int)
        semantic_count+=(~semantic).astype(int)
    compare[col+'_observed']=semantic.astype(int)
    if not iscat: compare[col]=after
    else:
        for state in sorted(after.unique()):
            compare[col+'='+str(state)]=after.eq(state).astype(int)
    modality=('derived_lab_flag' if indicator else 'prior_icd' if dx else 'prescription' if rx else 'ECG' if col in ['heart_rate','qrs_duration','qtc_bazett'] or col.startswith('ecg_') else 'CXR' if col.startswith('cxr_') else 'Echo' if col.startswith('echo_') else 'lab' if srcvar.split('_')[0] in LAB.values() else 'cohort')
    quality.append(dict(variable=col,source_column=srcvar,source_domain=modality,raw_dtype=str(src.dtype),model_dtype=str(after.dtype),preprocessing=method,
        dl_rule='training median -> RobustScaler' if col in meta['numeric_medians'] else 'OneHotEncoder(handle_unknown=ignore)' if iscat else 'passthrough',
        dl_median=meta['numeric_medians'].get(col),availability_definition='documented state or value; excludes unknown/no exam/no report/unmentioned; for indicators means computable'))
    for splitname,g in df.groupby('split'):
        i=g.index;raw=before.loc[i];final=after.loc[i]
        qc=final.mask(final.gt(1000)) if col=='qrs_duration' else final
        missing.append(dict(variable=col,split=splitname,n=len(i),raw_missing=raw.isna().sum(),raw_missing_pct=100*raw.isna().mean(),tabpfn_missing=final.isna().sum(),tabpfn_missing_pct=100*final.isna().mean(),qc_missing=qc.isna().sum(),qc_missing_pct=100*qc.isna().mean(),dl_transformed_missing=0,raw_missing_to_zero=(raw.isna()&final.eq(0)).sum(),raw_missing_to_unknown=(raw.isna()&final.eq('Unknown')).sum(),semantic_unavailable=(~semantic.loc[i]).sum()))
        if iscat:
            for state,count in final.value_counts(dropna=False).items(): states.append(dict(split=splitname,variable=col,state=state,count=count))
        if not iscat or rx:
            x=pd.to_numeric(raw,errors='coerce');clean=x[np.isfinite(x)]
            q=clean.quantile([0,.01,.05,.25,.5,.75,.95,.99,1]);iqr=q[.75]-q[.25]
            numeric.append(dict(variable=col,split=splitname,n=len(x),observed=len(clean),mean=clean.mean(),sd=clean.std(),min=q[0],p01=q[.01],p05=q[.05],q1=q[.25],median=q[.5],q3=q[.75],iqr=iqr,p95=q[.95],p99=q[.99],max=q[1],negative=x.lt(0).sum(),zero=x.eq(0).sum(),infinite=np.isinf(x).sum(),outside_3iqr=int((clean.lt(q[.25]-3*iqr)|clean.gt(q[.75]+3*iqr)).sum()) if iqr>0 else None))
        for h,sub in g.groupby('history'):
            si=sub.index
            coverage.append(dict(split=splitname,history=h,variable=col,n=len(si),available=semantic.loc[si].sum(),available_pct=100*semantic.loc[si].mean(),non_null=before.loc[si].notna().sum()))
m=pd.DataFrame(missing)
shift=m.pivot(index='variable',columns='split',values='raw_missing_pct')
m['validation_minus_train_missing_pp']=m.variable.map(shift.validation-shift.train)
write('variable_quality',quality);write('missing_and_loss',m);write('numeric_outliers',numeric)
write('availability_by_history',coverage);write('category_states',states)
compare.update(raw_input_missing_count=null_count,semantic_unavailable_count=semantic_count,
               final_tabpfn_na_count=df[[*['heart_rate','qrs_duration','qtc_bazett','echo_lvef','echo_lvedd','echo_la_dimen'],*[n+'_'+side for n in LAB.values() for side in ['first','last']]]].isna().sum(axis=1),
               history_unavailable=df.has_prior_admission.eq(0),rx_source_available=df.has_any_rx_record,lab_available_count_18=df[[n+'_'+side for n in LAB.values() for side in ['first','last']]].notna().sum(axis=1),
               ecg_linked=df.ecg_af_status.ne('no_ecg'),cxr_linked=df.cxr_edema.ne('no_cxr'),echo_any_model_value=df[['echo_lvef','echo_lvedd','echo_la_dimen']].notna().any(axis=1))
for model in MODELS: compare['prob_'+model]=df['prob_'+model]
features=pd.DataFrame(compare,index=idx)
base=df[['subject_id','split','history','group']].join(features)
describe(base,list(features),'group_inputs')
# Admission-weighted A-B contrast with patient-cluster sandwich uncertainty.
rows=[]
for h in ['0-2','0','1-2']:
    g=base[base.group.isin(['A','B'])]
    if h!='0-2':g=g[g.history.eq(h)]
    for col in features:
        tmp=g[[col,'group','subject_id']].dropna()
        x=tmp.loc[tmp.group.eq('A'),col].astype(float);y=tmp.loc[tmp.group.eq('B'),col].astype(float)
        if min(len(x),len(y))<2:continue
        pool=np.sqrt((x.var()+y.var())/2);diff=x.mean()-y.mean()
        influence=pd.concat([(x-x.mean())/len(x),-(y-y.mean())/len(y)])
        scores=influence.groupby(tmp.subject_id).sum()
        se=np.sqrt(scores.pow(2).sum()*len(scores)/(len(scores)-1)) if len(scores)>1 else np.nan
        rows.append(dict(history=h,variable=col,n_A=len(x),n_B=len(y),patients_union=len(scores),difference_A_minus_B=diff,smd=diff/pool if pool>0 else np.nan,cluster_approx_lower=diff-1.96*se,cluster_approx_upper=diff+1.96*se))
write('group_patient_cluster_contrasts',rows)
ids=df[df.group.ne('-')]
write('group_population',[dict(history=h,group=gr,admissions=len(g),patients=g.subject_id.nunique()) for s,h,gr,g in strata(ids) if gr!='all'])
meta.update(environment={'pandas':pd.__version__,'numpy':np.__version__,'pyarrow':pa.__version__},cohort=str(C),raw=str(RAW),test='structural ID and split counts only',audit_sources=files)
OUT.mkdir(exist_ok=True)
with (OUT/'execution_config.json').open('x',encoding='utf8') as stream: json.dump(meta,stream,ensure_ascii=False,indent=2)

