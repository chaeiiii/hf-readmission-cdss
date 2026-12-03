"""Compare fixed-capacity selection globally, also reporting separate within-group ranks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss

def compare_validation(out,frame):
    import compare_dl_models as compare
    keys=compare.KEYS
    target=compare.TARGET
    raw=compare.OUT/'dl_comparison_predictions.csv'
    old=pd.read_csv(raw,float_precision='round_trip')
    flags=pd.read_csv(compare.OUT/'validation_20261126_01/analysis/case_flags_historical.csv')
    names=list(compare.MODEL_NAMES)
    ranking_order=old[keys+[target]].copy()
    assert len(old)==len(frame)==len(flags) and not old.duplicated(keys).any()
    # Stable ties follow the historical comparison's row order for both models.
    frame=ranking_order.merge(frame,on=keys+[target],validate='one_to_one')
    assert len(frame)==1153
    flags=ranking_order.merge(flags,on=keys+[target],validate='one_to_one')
    for name in names:
        check=np.zeros(len(old),dtype=bool)
        check[compare.get_topk_indices(old['prob_'+name],20)]=True
        assert flags[name].dtype==bool and np.array_equal(flags[name],check)
    np.testing.assert_allclose(frame.original_probability,old.prob_TabPFN,atol=1e-12,rtol=0)
    for name in ['original','candidate']:
        selected=np.zeros(len(frame),dtype=bool)
        selected[compare.get_topk_indices(frame[name+'_probability'],20)]=True
        frame[name+'_selected']=selected
    assert np.array_equal(frame.original_selected,flags.TabPFN)
    counts=frame.prior_admission_count_365d
    assert counts.ge(0).all() and counts.mod(1).eq(0).all()
    frame['group_365d']=pd.cut(counts,[-1,0,2,5,np.inf],labels=['0','1-2','3-5','6+'])
    y=frame[target].eq(1)
    common_miss=(counts.le(2)&y&~flags[names].any(axis=1))
    assert common_miss.sum()==148 and y.sum()==288
    frame['original_four_missed_0_to_2']=common_miss
    frame['gained_readmission']=y&~frame.original_selected&frame.candidate_selected
    frame['lost_readmission']=y&frame.original_selected&~frame.candidate_selected
    frame.to_csv(out/'validation_predictions.csv',index=False,mode='x')
    groups={'all':np.ones(len(frame),dtype=bool),
            **{'recent_'+g:frame.group_365d.eq(g) for g in ['0','1-2','3-5','6+']},
            'lifetime_none':frame.has_prior_admission.eq(0)}
    assert groups['lifetime_none'].sum()==298
    metrics=[]
    transitions=[]
    for group,mask in groups.items():
        part=frame.loc[mask]
        labels=part[target].to_numpy(dtype=int)
        for name in ['original','candidate']:
            scores=part[name+'_probability'].to_numpy(dtype=float)
            overall=part[name+'_selected'].to_numpy()
            local=np.zeros(len(part),dtype=bool)
            local[compare.get_topk_indices(scores,20)]=True
            for policy,selected in [('global_top20',overall),('within_group_top20',local)]:
                captured=int(labels[selected].sum())
                nsel=int(selected.sum())
                metrics.append(dict(group=group,policy=policy,model=name,n=len(labels),positives=int(labels.sum()),
                    AUROC=roc_auc_score(labels,scores),AUPRC=average_precision_score(labels,scores),
                    Brier=brier_score_loss(labels,scores),selected=nsel,captured=captured,
                    Precision_at_20=captured/nsel if nsel else np.nan,Recall_at_20=captured/labels.sum()))
        both=part.original_selected&part.candidate_selected
        swapped_out=part.original_selected&~part.candidate_selected
        swapped_in=part.candidate_selected&~part.original_selected
        transitions.append(dict(group=group,selected_both=int(both.sum()),selected_only_original=int(swapped_out.sum()),
             selected_only_candidate=int(swapped_in.sum()),captured_both=int((both&part[target].eq(1)).sum()),
             gained=int(part.gained_readmission.sum()),lost=int(part.lost_readmission.sum()),
             net=int(part.gained_readmission.sum()-part.lost_readmission.sum()),
             original_four_missed=int(part.original_four_missed_0_to_2.sum()),
             recovered_from_148=int((part.original_four_missed_0_to_2&part.candidate_selected).sum())))
    m=pd.DataFrame(metrics)
    t=pd.DataFrame(transitions).set_index('group')
    primary=m[m.policy.eq('global_top20')].pivot(index='group',columns='model',values='captured')
    assert (primary.candidate-primary.original).eq(t.net).all()
    assert t.loc['all','selected_only_original']==t.loc['all','selected_only_candidate']
    assert t.loc['all','original_four_missed']==148 and primary.loc['all','original']==98
    for col in t:
        assert t.loc[[g for g in groups if g.startswith('recent_')],col].sum()==t.loc['all',col]
    m.to_csv(out/'metrics.csv',index=False,mode='x')
    t.to_csv(out/'capture_changes.csv',mode='x')
