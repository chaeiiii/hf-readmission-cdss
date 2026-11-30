"""Shared denominators and transition counts for the paired cutoff audit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data_quality_audit'))
from common import C, RAW, K, LAB, sha, scan
HOURS=(0,6,12,24)

def subsets(df):
    for split in ['development','train','validation']:
        sub=df if split=='development' else df[df.split.eq(split)]
        yield split,'all',sub.index
        for name,g in sub.groupby('history',observed=True):
            yield split,name,g.index

def read_cohort():
    split=pd.read_csv(C/'hf_split_index.csv',usecols=K+['split'])
    assert split.hadm_id.is_unique and split[K].notna().all().all()
    assert split.groupby('subject_id').split.nunique().eq(1).all()
    keep=split[split.split.isin(['train','validation'])]
    labcols=[v+'_'+side for v in LAB.values() for side in ['first','last']]
    base=pd.read_csv(C/'hf_baseline_merged.csv',usecols=K+['admittime','dischtime','prior_admission_count_365d','los_days']+labcols,parse_dates=['admittime','dischtime'])
    frame=keep.merge(base,on=K,validate='one_to_one').merge(pd.read_csv(C/'data/processed/hf_multimodal_features.csv'),on=K,validate='one_to_one')
    assert frame.groupby('split').size().to_dict()=={'train':5705,'validation':1153}
    assert frame[['admittime','dischtime','prior_admission_count_365d']].notna().all().all()
    frame['history']=pd.cut(frame.prior_admission_count_365d,[-1,0,2,5,np.inf],labels=['0','1-2','3-5','6+'])
    assert frame.history.notna().all() and frame.dischtime.ge(frame.admittime).all()
    return frame.set_index('hadm_id',drop=False)

def selection(series,values=None):
    result=series.rename('event').to_frame()
    if values is not None:result['value']=values
    return result

def transitions(df,base,current,h,variable):
    """Report paired changes for eligible admissions, and baseline records in ineligible admissions."""
    a=base.reindex(df.index); b=current.reindex(df.index)
    eligible=(df.dischtime-pd.Timedelta(hours=h)).ge(df.admittime)
    was=a.event.notna(); now=b.event.notna()
    assert not (now & ~eligible).any()
    both=was & now
    metrics={'eligible':eligible,'invalid':~eligible,'baseline_available_all':was,'baseline_available_eligible':was&eligible,
             'baseline_available_invalid':was&~eligible,'available':now,'paired_both':both,
             'lost':was&eligible&~now,'gained':~was&now,'event_replaced':both&a.event.ne(b.event)}
    if 'value' in a:
        changed=both & a.value.ne(b.value)
        assert not (changed & a.event.eq(b.event)).any()
        metrics['value_changed']=changed
        metrics['replaced_same_value']=metrics['event_replaced']&~changed
    result=[]
    delta=(b.value-a.value).where(both&a.value.ne(b.value)) if 'value' in a else None
    counts=pd.DataFrame(metrics,index=df.index)
    for split,history,idx in subsets(df):
        m=counts.loc[idx].sum().astype(int).to_dict()
        assert m['available']==m['baseline_available_eligible']-m['lost']+m['gained']
        row=dict(hours_before=h,split=split,history=history,variable=variable,n=len(idx),**m)
        row['available_pct_all']=100*m['available']/len(idx)
        row['available_pct_eligible']=100*m['available']/m['eligible'] if m['eligible'] else np.nan
        row['lost_pct_among_baseline_eligible']=100*m['lost']/m['baseline_available_eligible'] if m['baseline_available_eligible'] else np.nan
        if delta is not None:
            d=delta.loc[idx].dropna()
            row['changed_value_mean_delta']=d.mean()
            row['changed_value_median_abs_delta']=d.abs().median()
        result.append(row)
    return result

def los_rows(df,h):
    hours=(df.dischtime-df.admittime).dt.total_seconds()/3600
    assert np.allclose(hours/24,df.los_days)
    rows=[]
    for split,history,idx in subsets(df):
        original=hours[idx]
        raw=original-h
        eligible=raw.ge(0)
        rows.append(dict(hours_before=h,split=split,history=history,n=len(idx),eligible=int(eligible.sum()),invalid=int((~eligible).sum()),
            invalid_pct=100*(~eligible).mean(),zero_los=int(raw.eq(0).sum()),raw_min_hours=raw.min(),
            original_mean_hours_eligible=original[eligible].mean(),cutoff_mean_hours_eligible=raw[eligible].mean(),
            original_median_hours_eligible=original[eligible].median(),cutoff_median_hours_eligible=raw[eligible].median(),
            paired_change_hours=-h,paired_change_days=-h/24))
    return rows

