"""Common-cohort verification from stored probabilities; no estimator is loaded."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/tabpfn"))

import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENTS), str(EXPERIMENTS / 'validation_followup')]
import compare_dl_models as comparison
from analyze_validation import WeightedRanking, direct_metrics
from run_tabpfn_multimodal import CLINICAL, SPLIT, OUT as HISTORICAL

HOURS = [0, 6, 12, 24, 48]
METRICS = ['AUROC','AUPRC','Brier','Precision_at_20','Recall_at_20']
KEYS = comparison.KEYS
TARGET = comparison.TARGET
REPS, SEED = 5000, 42

def read_common():
    split = pd.read_csv(SPLIT,usecols=KEYS+['split'])
    valid_keys = split.loc[split.split.eq('validation'),KEYS]
    clinical = pd.read_csv(CLINICAL,usecols=KEYS+[TARGET,'admittime','dischtime'],parse_dates=['admittime','dischtime'])
    val = clinical.merge(valid_keys,on=KEYS,validate='one_to_one').set_index('hadm_id')
    assert val.index.is_unique and val.index.notna().all() and val.subject_id.notna().all()
    hours = (val.dischtime-val.admittime).dt.total_seconds()/3600
    ordered = {h:val.index[hours.ge(h)] for h in HOURS}
    common = val.loc[ordered[48]]
    assert len(common)==926 and common[TARGET].isin([0,1]).all() and common[TARGET].sum()==248
    hist = pd.read_csv(HISTORICAL/'tabpfn_multimodal_predictions.csv',usecols=['model',*KEYS,TARGET,'risk_probability'],float_precision='round_trip')
    hist = hist.loc[hist.model.eq('M4_All_TabPFN')].set_index('hadm_id').loc[common.index]
    pd.testing.assert_frame_equal(hist[['subject_id',TARGET]],common[['subject_id',TARGET]],check_exact=True)
    return common,ordered,hist.risk_probability

def top_flags(prob):
    flags = np.zeros(len(prob),dtype=bool)
    flags[comparison.get_topk_indices(prob,20)] = True
    return flags

def bootstrap(y,subject,probs,contrasts):
    # Integer cluster multiplicities expand every admission of each drawn patient.
    # Stable ordering of admission copies follows the original validation order.
    labels,patient = np.unique(subject,return_inverse=True)
    rng = np.random.default_rng(SEED)
    rankers = [WeightedRanking(y,p) for p in probs]
    draws = np.empty((REPS,len(probs),len(METRICS)))
    for i in range(REPS):
        samples = rng.integers(len(labels),size=len(labels))
        weight = np.bincount(samples,minlength=len(labels))[patient]
        assert 0 < weight @ y < weight.sum()
        draws[i] = [r.score(weight) for r in rankers]
        if i < 5:
            ids = np.repeat(np.arange(len(y)),weight)
            for j,p in enumerate(probs):
                np.testing.assert_allclose(draws[i,j],direct_metrics(y[ids],p[ids]),rtol=1e-12,atol=1e-12)
    rows=[]
    points=np.asarray([direct_metrics(y,p) for p in probs])
    for name,a,b in contrasts:
        diff=draws[:,b]-draws[:,a]
        bounds=np.quantile(diff,[.025,.975],axis=0)
        for m,metric in enumerate(METRICS):
            rows.append(dict(comparison=name,metric=metric,reference=points[a,m],candidate=points[b,m],
                             delta=points[b,m]-points[a,m],lower95=bounds[0,m],upper95=bounds[1,m],
                             patients=len(labels),admissions=len(y),replicates=REPS,seed=SEED,ci='paired percentile'))
    return rows

def main(base,updated,out):
    common,ordered,saved = read_common()
    y = common[TARGET].to_numpy(dtype=int)
    probs,keys,performance=[],[],[]
    replays={}
    for name,root in [('old',base),('v2',updated)]:
        replay=pd.read_parquet(root/'replay_predictions.parquet')
        assert replay.index.equals(ordered[0])
        replays[name]=replay.loc[common.index]
        np.testing.assert_array_equal(replays[name].saved,saved)
        metrics=pd.read_csv(root/'metrics_cutoff.csv').query("population=='common' and mode=='stored'").set_index('hours')
        for h in HOURS:
            pred=pd.read_parquet(root/'cutoff_predictions'/f'predictions_stored_{h}.parquet',columns=['probability'])
            assert pred.index.name=='hadm_id' and pred.index.equals(ordered[h])
            p=pred.loc[common.index,'probability'].to_numpy(dtype=float)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            point=direct_metrics(y,p)
            flags=top_flags(p)
            captured=int(y[flags].sum())
            prev=metrics.loc[h]
            np.testing.assert_allclose(point,prev[METRICS].to_numpy(dtype=float),rtol=0,atol=1e-7)
            assert (len(y),int(y.sum()),int(flags.sum()),captured)==tuple(prev[['n','events','selected','captured']])
            performance.append(dict(rx=name,hours=h,n=len(y),events=int(y.sum()),selected=int(flags.sum()),captured=captured,**dict(zip(METRICS,point))))
            keys.append((name,h))
            probs.append(p)
    pd.testing.assert_frame_equal(replays['old'],replays['v2'],check_exact=True)
    zero=probs[keys.index(('v2',0))]
    checks=[]
    for col in ['replayed','saved']:
        ref=replays['v2'][col].to_numpy(dtype=float)
        d=np.abs(zero-ref)
        checks.append(dict(reference=col,n=len(y),subjects=common.subject_id.nunique(),events=int(y.sum()),
            patient_admission_label_matches=len(y),identical=int((d==0).sum()),within_1e_8=int((d<=1e-8).sum()),
            within_1e_5=int((d<=1e-5).sum()),mae=d.mean(),max_abs=d.max(),top_overlap=int((top_flags(zero)&top_flags(ref)).sum())))
    pairs=[(f'v2_{h}h_minus_v2_0h',keys.index(('v2',0)),keys.index(('v2',h))) for h in HOURS[1:]]
    pairs.extend((f'v2_minus_old_{h}h',keys.index(('old',h)),keys.index(('v2',h))) for h in HOURS)
    changes,stability=[],[]
    for name,a,b in pairs:
        left,right=probs[a],probs[b]
        d=np.abs(right-left)
        changes.append(dict(comparison=name,mae=d.mean(),median_abs=np.median(d),p95_abs=np.quantile(d,.95),
                            max_abs=d.max(),spearman=spearmanr(left,right).statistic))
        l,r=top_flags(left),top_flags(right)
        both=l&r
        new=r&~l
        excluded=l&~r
        assert len(y[l])==len(y[r])==186 and new.sum()==excluded.sum()
        stability.append(dict(comparison=name,selected=186,overlap=both.sum(),new=new.sum(),excluded=excluded.sum(),
                              retention=both.sum()/l.sum(),jaccard=both.sum()/(l|r).sum(),reference_captured=y[l].sum(),
                              candidate_captured=y[r].sum(),gained_readmissions=y[new].sum(),lost_readmissions=y[excluded].sum()))
    intervals=bootstrap(y,common.subject_id.to_numpy(),probs,pairs)
    out.mkdir(parents=True,exist_ok=False)
    for n,rows in [('replay_check',checks),('performance',performance),('probability_change',changes),
                   ('selection_stability',stability),('bootstrap_differences',intervals)]:
        pd.DataFrame(rows).to_csv(out/f'{n}.csv',index=False,mode='x')
    print(f'{len(y)} admissions, {common.subject_id.nunique()} patients, {len(intervals)} intervals; verified')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('base','updated','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.base,args.updated,args.out)
