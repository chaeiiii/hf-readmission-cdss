"""Score the saved fitted M4_All model, with the original feature builder and batch order."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/tabpfn"))

import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from tabpfn.model_loading import load_fitted_tabpfn_model
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_tabpfn_multimodal as source
from compare_dl_models import get_topk_indices

KEYS = ['subject_id','hadm_id']
Y = source.TARGET
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validation():
    keys = pd.read_csv(source.SPLIT)
    keys = keys.loc[keys.split.eq('validation'),KEYS]
    df = pd.read_csv(source.CLINICAL).merge(keys,on=KEYS,validate='one_to_one')
    df = df.merge(pd.read_csv(source.MULTIMODAL,usecols=KEYS+source.EXPERIMENTS['M4_All']),on=KEYS,validate='one_to_one')
    assert len(df)==1153 and df[Y].sum()==288
    return df.set_index('hadm_id',drop=False)

def features(df, cols):
    x,_ = source.make_features(df,'M4')
    for name in source.NUMERIC_EXTRA:
        x[name] = pd.to_numeric(df[name],errors='raise').astype(float)
    for name in source.CATEGORICAL_EXTRA:
        x[name] = df[name].astype('string').fillna('Unknown').astype(str)
    assert len(x.columns)==len(cols)==66 and set(x.columns)==set(cols)
    return x.loc[:,cols]

def metrics(df,p,idx,mode,h,group):
    probs=p.loc[idx].to_numpy()
    labels=df.loc[idx,Y].to_numpy()
    selected=get_topk_indices(probs,20)
    tp=int(labels[selected].sum())
    return dict(mode=mode,hours=h,population=group,n=len(idx),events=int(labels.sum()),selected=len(selected),
                AUROC=roc_auc_score(labels,probs),AUPRC=average_precision_score(labels,probs),
                Brier=brier_score_loss(labels,probs),Precision_at_20=tp/len(selected),
                Recall_at_20=tp/labels.sum(),captured=tp)

def main(out,stage):
    df=validation()
    modelpath=source.OUT/'M4_All_TabPFN.tabpfn_fit'
    cols=json.loads((source.OUT/'M4_All_TabPFN_features.json').read_text())
    model=load_fitted_tabpfn_model(modelpath,device='cuda')
    batch=source.predict_positive_batched
    pos=list(model.classes_).index(1)
    common=df.index[(pd.to_datetime(df.dischtime)-pd.to_datetime(df.admittime)).ge(pd.Timedelta(hours=48))]
    orig=features(df,cols)
    def evaluate(x):
        pred=pd.Series(batch(model,x,pos),index=x.index,name='probability')
        assert pred.notna().all() and pred.between(0,1).all()
        return pred
    if stage=='replay':
        hist=pd.read_csv(source.OUT/'tabpfn_multimodal_predictions.csv',float_precision='round_trip')
        hist=hist.loc[hist.model.eq('M4_All_TabPFN')].set_index('hadm_id')
        assert len(hist)==len(df) and hist.index.is_unique
        ref=hist.loc[df.index]
        assert (ref.subject_id==df.subject_id).all() and (ref[Y]==df[Y]).all()
        p=evaluate(orig)
        diff=(p-ref.risk_probability).abs()
        orig.to_parquet(out/'historical_inputs.parquet')
        pd.DataFrame(dict(replayed=p,saved=ref.risk_probability)).to_parquet(out/'replay_predictions.parquet')
        stats=dict(n=len(df),max_abs=float(diff.max()),mean_abs=float(diff.mean()),exact=int(diff.eq(0).sum()),
                   within_1e_5=int(diff.le(1e-5).sum()),top20_overlap=len(set(get_topk_indices(p,20))&set(get_topk_indices(ref.risk_probability,20))),
                   model_sha256=digest(modelpath),batch_size=source.PREDICT_BATCH_SIZE,
                   feature_file_sha256=digest(source.OUT/'M4_All_TabPFN_features.json'),torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0))
        with (out/'replay_check.json').open('x') as f: json.dump(stats,f,indent=2)
        rows=[metrics(df,s,i,m,0,g) for m,s in [('historical_replay',p),('historical_saved',ref.risk_probability)]
              for g,i in [('eligible',df.index),('common',common)]]
        pd.DataFrame(rows).to_csv(out/'metrics_replay.csv',index=False,mode='x')
        print(stats,flush=True)
        return
    replay=pd.read_parquet(out/'replay_predictions.parquet')
    if (out/'cutoff_predictions').exists():
        raise FileExistsError('Use a new output directory for a second scoring run.')
    target=out/'cutoff_predictions'
    target.mkdir()
    rows=[]
    diffs=[]
    for h in (0,6,12,24,48):
        idx=df.index[(pd.to_datetime(df.dischtime)-pd.to_datetime(df.admittime)).ge(pd.Timedelta(hours=h))]
        assert common.isin(idx).all()
        for mode in ('stored','measured','stored_historical_rx'):
            lab_mode = 'measured' if mode=='measured' else 'stored'
            updates=pd.read_parquet(out/'updates'/f'{lab_mode}_{h}.parquet')
            if mode=='stored_historical_rx':
                updates=updates.drop(columns=[col for col in updates if col.startswith('rx_')])
            assert not updates.index.has_duplicates and set(updates.index)==set(idx)
            sub=df.loc[idx].copy()
            for col in updates:
                assert col in sub.columns and col not in KEYS+[Y]
                sub[col]=updates.loc[idx,col]
            x=features(sub,cols)
            if h==0:
                for col in cols:
                    a=orig[col]; b=x[col]
                    mask=(a.notna()|b.notna()) & ~(a.eq(b).fillna(False))
                    if pd.api.types.is_numeric_dtype(a):
                        mask=~np.isclose(a,b,equal_nan=True,rtol=1e-12,atol=1e-12)
                    diffs.append(dict(mode=mode,variable=col,different=int(mask.sum())))
                    if mode=='stored_historical_rx': assert not mask.any(),col
            x.to_parquet(target/f'inputs_{mode}_{h}.parquet')
            p=evaluate(x)
            if h==0 and mode=='stored_historical_rx':
                assert (p-replay.replayed.loc[idx]).abs().max()<1e-5
            p.to_frame().to_parquet(target/f'predictions_{mode}_{h}.parquet')
            for g,i in [('eligible',idx),('common',common)]:
                rows.append(metrics(df,p,i,mode,h,g))
            print(mode,h,rows[-2],flush=True)
    pd.DataFrame(rows).to_csv(out/'metrics_cutoff.csv',index=False,mode='x')
    pd.DataFrame(diffs).to_csv(out/'zero_input_differences.csv',index=False,mode='x')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('stage',choices=['replay','cutoffs'])
    args=parser.parse_args()
    if args.stage=='replay' and (args.out/'replay_check.json').exists(): raise FileExistsError('Saved replay exists')
    main(args.out,args.stage)
