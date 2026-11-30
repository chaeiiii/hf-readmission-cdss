"""Assemble Validation inputs locally and verify the historical schema without a model."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from prepare_labs import C, HOURS

def main(out,audit):
    cols=json.loads((audit/'execution_config.json').read_text(encoding='utf8'))['columns']
    keys=['subject_id','hadm_id']
    clinical=pd.read_csv(C/'hf_baseline_merged.csv')
    split=pd.read_csv(C/'hf_split_index.csv')
    df=clinical.merge(split.loc[split.split.eq('validation'),keys],on=keys,validate='one_to_one')
    df=df.merge(pd.read_csv(C/'data/processed/hf_multimodal_features.csv'),on=keys,validate='one_to_one').set_index('hadm_id')
    assert len(df)==1153 and len(cols)==len(set(cols))==66
    local=out/'validation_inputs'
    local.mkdir(exist_ok=False)
    registry=[]
    for h in HOURS:
        end=pd.to_datetime(df.dischtime)-pd.Timedelta(hours=h)
        flags=end.ge(pd.to_datetime(df.admittime))
        idx=df.index[flags]
        registry.append(dict(hours=h,total=len(df),eligible=len(idx),invalid=int((~flags).sum()),events=int(df.loc[idx,'readmission_30d_unplanned'].sum())))
        for mode in ['stored','measured','stored_historical_rx']:
            lab='measured' if mode=='measured' else 'stored'
            updates=pd.read_parquet(out/'updates'/f'{lab}_{h}.parquet')
            assert set(updates.index)==set(idx)
            x=df.loc[idx].copy()
            for col in updates:
                if mode!='stored_historical_rx' or not col.startswith('rx_'):
                    x[col]=updates.loc[idx,col]
            for col in cols:
                if col.endswith('_missing'):
                    x[col]=x[col.removesuffix('_missing')].isna().astype('int8')
                elif col.endswith('_prior') and col.startswith('has_'):
                    assert not (x[col].isna()&x.has_prior_admission.eq(1)).any()
                    x[col]=x[col].fillna(0)
                elif col.startswith('rx_'):
                    x[col]=x[col].map({0:'0',1:'1'}).fillna('Unknown')
                elif col=='gender' or col.endswith('_status') or col.startswith('cxr_'):
                    x[col]=x[col].fillna('Unknown').astype(str)
            x.loc[:,cols].to_parquet(local/f'{mode}_{h}.parquet')
    pd.DataFrame(registry).to_csv(out/'eligibility.csv',index=False,mode='x')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('audit',type=Path)
    args=p.parse_args()
    main(args.out,args.audit)
