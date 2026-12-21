"""Build cutoff-specific changing columns from source events for Validation."""
import argparse
import ast
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from prepare_labs import C, HOURS, read_cohort
from design import RAW, K, scan
from imaging import candidates, selected_at

RX = {
    'loop_diuretic':r'furosemide|lasix|torsemide|demadex|bumetanide|bumex|ethacrynic acid',
    'beta_blocker':r'metoprolol|lopressor|toprol|carvedilol|coreg|bisoprolol|atenolol|propranolol|nadolol|labetalol|nebivolol|pindolol|acebutolol|betaxolol|sotalol',
    'acei':r'lisinopril|enalapril|captopril|benazepril|fosinopril|quinapril|ramipril|perindopril|trandolapril|moexipril',
    'arb':r'losartan|valsartan|irbesartan|candesartan|telmisartan|olmesartan|eprosartan|azilsartan',
    'mra':r'spironolactone|aldactone|eplerenone|inspra'}
ROUTES = ['PO','PO/NG','NG','NGT','ORAL','G TUBE','OG','GT','J TUBE','PO/GT','PO/NGT']

def prescriptions(df):
    def records(name,fields):
        return pd.concat(scan(RAW/'hosp'/f'{name}.csv',K+['pharmacy_id']+fields,{'hadm_id':df.index}),ignore_index=True)
    rx=records('prescriptions',['starttime','stoptime','drug','route'])
    pharmacy=records('pharmacy',['entertime'])
    rx=rx.merge(pharmacy,on=K+['pharmacy_id'],how='left',validate='many_to_one')
    assert rx.subject_id.eq(rx.hadm_id.map(df.subject_id)).all()
    for name in ('starttime','stoptime','entertime'):
        rx[name]=pd.to_datetime(rx[name],format='mixed')
    for name,pattern in RX.items():
        rx[name]=rx.drug.str.contains(pattern,case=False,na=False)
    rx['arb'] &= ~rx.drug.str.contains('sacubitril|entresto',case=False,na=False)
    return rx

def rx_at(rx,df,cutoff):
    end=rx.hadm_id.map(cutoff)
    start=pd.concat([end-pd.Timedelta(hours=24),rx.hadm_id.map(df.admittime)],axis=1).max(axis=1)
    observed=rx.loc[rx.entertime.le(end) & rx.starttime.le(end) & rx.stoptime.ge(start) & rx.drug.notna()]
    enteral=observed[observed.route.str.upper().isin(ROUTES)]
    active=enteral.groupby('hadm_id')[list(RX)].any().astype(float)
    return active.rename(columns=lambda s:'rx_'+s+'_pre24h_enteral')

def reports(ids):
    # Import only the two pure historical v3 classifiers and their literal patterns.
    # Running the original module as a script would regenerate existing feature files.
    path = Path(__file__).with_name("improve_ecg_reports.py")
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    names={'classify_segment','classify_finding'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    namespace={'re':re}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    patterns=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='PATTERNS')
    fields=[f'report_{i}' for i in range(18)]
    raw=pd.read_csv(C/'ecg/machine_measurements.csv',usecols=['study_id']+fields,low_memory=False)
    raw=raw[raw.study_id.isin(ids)].set_index('study_id')
    assert raw.index.is_unique and set(raw.index)==set(ids)
    texts=raw[fields].fillna('').astype(str).agg(' | '.join,axis=1).str.strip(' |')
    return pd.DataFrame({f'ecg_{k}_status':texts.map(lambda t:namespace['classify_finding'](t,k,patterns[k])) for k in ['af','lbbb','lvh']})

def main(out):
    df=read_cohort().query("split=='validation'")
    records=candidates(df)
    selections={h:selected_at(df,records,h) for h in HOURS}
    ids=set().union(*(s['ECG_study'].event.tolist() for s in selections.values()))
    ecg=reports(ids)
    cxnames={'Cardiomegaly':'cxr_cardiomegaly','Pleural Effusion':'cxr_pleural_effusion','Edema':'cxr_edema'}
    cxr=pd.read_csv(C/'cxr/mimic-cxr-2.0.0-chexpert.csv.gz',usecols=['study_id']+list(cxnames)).set_index('study_id')
    assert cxr.index.is_unique
    rx=prescriptions(df)
    valbase=pd.read_csv(C/'hf_baseline_merged.csv').set_index('hadm_id').loc[df.index]
    target=out/'updates'
    target.mkdir(exist_ok=False)
    audit=[]
    for h,selection in selections.items():
        cutoff=df.dischtime-pd.Timedelta(hours=h)
        idx=df.index[cutoff.ge(df.admittime)]
        updates=pd.DataFrame(index=idx)
        updates['los_days']=(cutoff[idx]-df.admittime[idx]).dt.total_seconds()/86400
        for col,s in selection.items():
            if 'value' in s: updates[col]=s.value
        eid=selection['ECG_study'].event
        for col in ecg:
            updates[col]=eid.map(ecg[col]).reindex(idx,fill_value='no_ecg')
        cid=selection['CXR_study'].event
        assert cid.isin(cxr.index).all()
        for label,col in cxnames.items():
            updates[col]=cid.map(cxr[label]).map({1:'positive',0:'negative',-1:'uncertain'}).fillna('unmentioned').reindex(idx,fill_value='no_cxr')
        meds=rx_at(rx,df,cutoff)
        for col in meds: updates[col]=meds[col]
        if h==0:
            for col in updates:
                ref=valbase[col].loc[idx] if col in valbase else df[col].loc[idx]
                x=updates[col]
                if pd.api.types.is_numeric_dtype(x):
                    diff=~np.isclose(ref,x,atol=1e-10,rtol=1e-10,equal_nan=True)
                else:
                    diff=~(ref.eq(x)|(ref.isna()&x.isna()))
                audit.append(dict(variable=col,mismatched=int(diff.sum())))
                if col not in meds: assert not diff.any(),(col,diff.sum())
        for mode in ('stored','measured'):
            labs=pd.read_parquet(out/'lab_inputs'/f'labs_{mode}_{h}.parquet')
            assert set(labs.index)==set(idx)
            vals=updates.join(labs,validate='one_to_one')
            vals.to_parquet(target/f'{mode}_{h}.parquet')
    pd.DataFrame(audit).to_csv(out/'zero_source_check.csv',index=False,mode='x')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
