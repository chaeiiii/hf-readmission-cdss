from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path.cwd()/'experiments'))
import run_s5_history_48h as s5

OUT=Path(__file__).resolve().parent
BASE=Path('results/s5_history_48h_01/C2')
CAL=Path('results/s5_c2_calibration_48h_01')
KEYS=s5.KEYS
LABEL=s5.TARGET
THRESHOLD=.30
B=2000
BOOT_SEED=42
HISTORY=[
    {'model':'S5 FP32','cutoff_hours':48,'path':'results/final_s5_test_48h_01','scope':'최종 평가 (990건·637명·252건 재입원)'},
    {'model':'S5 FP32','cutoff_hours':48,'path':'results/s5_missingness_test_48h_01','scope':'결측 스트레스'},
    {'model':'S5 FP32','cutoff_hours':48,'path':'results/s5_missingness_extended_test_48h_01','scope':'확장 결측 스트레스'},
    {'model':'S5 FP32','cutoff_hours':48,'path':'results/s5_missingness_bootstrap_test_48h_01','scope':'결측 스트레스 bootstrap'},
    {'model':'G0 FP32','cutoff_hours':6,'path':'results/final_test_20261202_111405','scope':'6h Test 평가'}]

def read(path):
    return pd.read_csv(path,float_precision='round_trip')

def load_inputs(cfg):
    features=cfg['features']
    histories=s5.HISTORY_COUNTS
    metadata=KEYS+['split','prediction_time','cutoff_hours']
    cp=s5.DATA/'hf_clinical_master_48h.parquet'
    ip=s5.DATA/'hf_multimodal_structured_48h.parquet'
    context=['admittime','dischtime',LABEL]+histories
    media=s5.ECG+s5.ECHO
    timestamps=[c+'_acquisition_time' for c in ['ecg',*s5.ECHO]]
    identifiers=['ecg_study_id']+[c+'_measurement_id' for c in s5.ECHO]
    def split_keys(split):
        return pd.read_parquet(cp,columns=KEYS+['split'],filters=[('split','=',split)])
    splits=[split_keys(split) for split in ['train','validation','test']]
    assert [len(s) for s in splits]==[4540,926,990]
    membership=pd.concat(splits,ignore_index=True)
    assert membership[KEYS].notna().all().all() and membership.hadm_id.is_unique
    assert membership.groupby('subject_id').split.nunique().eq(1).all()
    split_reference=pd.read_csv(s5.DATA/'hf_split_index.csv',usecols=KEYS+['split'])
    assert split_reference.hadm_id.is_unique
    assert len(membership.merge(split_reference,on=KEYS+['split'],validate='one_to_one'))==len(membership)
    baseline=pd.read_csv(s5.DATA/'hf_baseline_merged.csv',usecols=KEYS+[LABEL])
    frames={}
    for split in ('validation','test'):
        filt=[('split','=',split)]
        a=pd.read_parquet(cp,columns=metadata+context+[c for c in features if c not in media],filters=filt)
        b=pd.read_parquet(ip,columns=metadata+media+timestamps+identifiers,filters=filt)
        f=a.merge(b,on=metadata,validate='one_to_one')
        assert len(a)==len(b)==len(f)=={'validation':926,'test':990}[split]
        assert f.hadm_id.is_unique and f[KEYS].notna().all().all()
        checks=f[KEYS+[LABEL]].merge(baseline,on=KEYS,validate='one_to_one',suffixes=('','_ref'))
        assert len(checks)==len(f) and checks[LABEL].eq(checks[LABEL+'_ref']).all()
        assert f[LABEL].isin([0,1]).all()
        assert f.split.eq(split).all() and f.cutoff_hours.eq(48).all()
        assert f.prediction_time.eq(f.dischtime-pd.Timedelta(hours=48)).all()
        assert f.prediction_time.ge(f.admittime).all()
        np.testing.assert_allclose(f.los_days,(f.prediction_time-f.admittime)/pd.Timedelta(days=1),rtol=0,atol=1e-12)
        for col in histories:
            assert f[col].notna().all() and f[col].ge(0).all() and f[col].mod(1).eq(0).all()
        for col in features:
            if col.endswith('_missing'):
                assert f[col].eq(f[col.removesuffix('_missing')].isna().astype(int)).all()
        frames[split]=s5.restrict_imaging(f)
    assert [(f.subject_id.nunique(),int(f[LABEL].sum())) for f in frames.values()]==[(631,248),(637,252)]
    return frames

def div(a,b):
    return a/b if b else np.nan

def scores(y,p,edges):
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    bins=np.digitize(p,edges[1:-1])
    count=np.bincount(bins,minlength=len(edges)-1)
    residual=np.bincount(bins,weights=p-y,minlength=len(count))
    c=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    return dict(AUROC=roc_auc_score(y,p) if np.unique(y).size==2 else np.nan,
                AUPRC=average_precision_score(y,p) if y.sum() else np.nan,
                Brier=float(np.mean((p-y)**2)),
                LogLoss=float(-np.mean(y*np.log(c)+(1-y)*np.log1p(-c))),
                ECE=float(np.abs(residual).sum()/len(y)))

def policy(y,p):
    s=p>=THRESHOLD
    tp=int(y[s].sum())
    k=int(s.sum())
    fp=k-tp
    fn=int(y.sum())-tp
    tn=len(y)-k-fn
    return dict(TN=tn,FP=fp,FN=fn,TP=tp,selected=k,selection_rate=k/len(y),
                Precision=div(tp,k),Recall=div(tp,tp+fn),
                Specificity=div(tn,tn+fp),F1=div(2*tp,k+y.sum()))

def table(head,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [head,['---']*len(head),*rows])

def number(value,spec='.4f'):
    return format(value,spec) if np.isfinite(value) else '—'

def main():
    model_path=BASE/'model.tabpfn_fit'
    val_path=BASE/'validation_predictions.csv'
    cal_path=CAL/'C2_platt_calibrator.joblib'
    cfg=json.loads((BASE/'config.json').read_text())
    complete=json.loads((BASE/'complete.json').read_text())
    cal_cfg=json.loads((CAL/'run_config.json').read_text())
    source=Path('experiments/train_structured_48h.py')
    assert s5.sha(source)==cfg['provenance']['design_sha256']
    assert s5.sha(Path('experiments/run_s5_history_48h.py'))==cfg['provenance']['experiment_sha256']
    assert s5.sha(model_path)==complete['model_sha256']
    assert s5.sha(val_path)==complete['predictions_sha256']==cal_cfg['C2_sha256']
    assert cfg['model']=='C2' and cfg['provenance']['splits']==['train','validation']
    for name,expected in cfg['provenance']['inputs'].items():
        st=(s5.DATA/name).stat()
        assert dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)==expected
    features=cfg['features']
    assert len(set(features))==49 and features==read(BASE/'feature_order.csv').feature.tolist()
    frames=load_inputs(cfg)
    val,test=frames['validation'],frames['test']
    design=s5.design_function(source)
    xt=design(test,features)
    assert xt.shape==(990,49) and xt.columns.tolist()==features
    assert xt.dtypes.equals(design(val,features).dtypes)
    eps=cal_cfg['epsilon']
    edges=np.asarray(cal_cfg['ECE_edges'])
    obj=joblib.load(cal_path)
    reg=obj['calibrator']
    operating=json.loads((CAL/'C2_operating_candidate.json').read_text())
    assert obj['epsilon']==eps==operating['epsilon'] and reg.classes_.tolist()==[0,1]
    assert reg.n_features_in_==1 and operating['fit_split']=='full_validation'
    assert float(reg.intercept_[0])==operating['intercept'] and float(reg.coef_[0,0])==operating['slope']>0
    def apply(p):
        p=np.clip(p,eps,1-eps)
        return reg.predict_proba(np.log(p/(1-p)).reshape(-1,1))[:,1]
    pval,_=s5.probability(val_path,val)
    fullfit=val[KEYS+[LABEL]].merge(read(CAL/'C2_full_validation_fit.csv'),on=KEYS,validate='one_to_one')
    assert len(fullfit)==926 and fullfit.label.eq(fullfit[LABEL]).all()
    np.testing.assert_array_equal(fullfit.raw_probability,pval)
    np.testing.assert_allclose(apply(pval),fullfit.fitted_probability,atol=2e-15,rtol=0)
    oof=val[KEYS+[LABEL]].merge(read(CAL/'oof_predictions.csv').query("model == 'C2'"),on=KEYS,validate='one_to_one')
    assert len(oof)==926 and oof.label.eq(oof[LABEL]).all() and oof.groupby('subject_id').fold.nunique().eq(1).all()
    np.testing.assert_array_equal(oof.raw_probability,pval)
    lab=[c for c in features if c.endswith(('_first','_last'))]
    config=dict(model='C2',seed=42,model_config=cfg['model_config'],input_order=features,cutoff_hours=48,
                model_path=str(model_path),model_sha256=s5.sha(model_path),
                calibrator_path=str(cal_path),calibrator_sha256=s5.sha(cal_path),calibrator_fit='full_validation',
                epsilon=eps,ece_edges=edges.tolist(),threshold=THRESHOLD,operator='>=',
                split_counts=dict(train=4540,validation=926,test=990),test_patients=637,test_positives=252,
                checks=['patient and admission separation','split membership','source label match','48h timestamps',
                        'ordered input features','saved artifacts','Platt Validation probability reproduction',
                        'Lab missing indicators','ECG and Echo admission-to-cutoff restriction'],
                prior_test_use=HISTORY,matching_prior_c2_evaluation_found=False,
                bootstrap=dict(unit='patient',iterations=B,seed=BOOT_SEED,method='percentile',fixed_threshold=True),
                model_refit=False,calibrator_refit=False,threshold_retuned=False,
                initial_attempts=['GPU 1 model load failed before prediction (NVML / insufficient free memory)',
                                  'GPU 0 attempted prediction failed with CUDA OOM; no scores saved'])
    pp=OUT/'test_predictions.csv'
    manifest=OUT/'prediction_manifest.json'
    if pp.exists():
        meta=json.loads(manifest.read_text())
        assert meta['model_sha256']==config['model_sha256'] and meta['calibrator_sha256']==config['calibrator_sha256']
        assert meta['prediction_sha256']==s5.sha(pp)
    else:
        import torch
        from tabpfn.model_loading import load_fitted_tabpfn_model
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        model=load_fitted_tabpfn_model(model_path,device='cuda:0')
        assert list(model.feature_names_in_)==features and model.n_features_in_==49
        assert model.random_state==42 and model.n_estimators==len(model.ensemble_configs_)==4
        assert list(model.classes_)==[0,1] and model.inference_precision==torch.float32
        torch.cuda.synchronize()
        start=time.perf_counter()
        raw=model.predict_proba(xt)[:,1].astype(float)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        assert np.isfinite(raw).all() and ((raw>=0)&(raw<=1)).all()
        adjusted=apply(raw)
        pred=test[KEYS+[LABEL]+s5.HISTORY_COUNTS].rename(columns={LABEL:'label'}).assign(
            lab_all_missing=test[lab].isna().all(axis=1),raw_probability=raw,
            calibrated_probability=adjusted,selected=adjusted>=THRESHOLD)
        s5.atomic(pp,lambda path:pred.to_csv(path,index=False))
        s5.save_json(manifest,dict(model_sha256=config['model_sha256'],calibrator_sha256=config['calibrator_sha256'],
                                  prediction_sha256=s5.sha(pp),predict_calls=1,predict_seconds=seconds))
    pred=read(pp)
    assert pred[KEYS].equals(test[KEYS]) and pred.label.eq(test[LABEL]).all()
    np.testing.assert_allclose(apply(pred.raw_probability.to_numpy()),pred.calibrated_probability,rtol=0,atol=2e-15)
    assert np.array_equal(pred.selected,pred.calibrated_probability.ge(THRESHOLD))
    config['prediction']=json.loads(manifest.read_text())
    print('Verified Test inputs and saved predictions',flush=True)

    y=pred.label.to_numpy()
    raw=pred.raw_probability.to_numpy()
    calibrated=pred.calibrated_probability.to_numpy()
    vy=oof.label.to_numpy()
    vq=oof.oof_probability.to_numpy()
    vp=oof.raw_probability.to_numpy()
    prob=[dict(split=split,score=kind,**scores(yy,ps,edges))
          for split,yy,a,b in [('Test',y,raw,calibrated),('Validation',vy,vp,vq)]
          for kind,ps in [('Raw',a),('Platt',b)]]
    policies=[dict(split=split,**policy(yy,ps)) for split,yy,ps in [('Test',y,calibrated),('Validation OOF',vy,vq)]]
    group_def={'First·Last Lab':{'전체 결측':pred.lab_all_missing,'하나 이상 가용':~pred.lab_all_missing}}
    for col,name in zip(s5.HISTORY_COUNTS,['전체 과거 입원','최근 365일 입원']):
        c=pred[col]
        group_def[name]={'0회':c.eq(0),'1~2회':c.between(1,2),'3~5회':c.between(3,5),'6회 이상':c.ge(6)}
    subgroups=[]
    for dim,buckets in group_def.items():
        assert sum(int(m.sum()) for m in buckets.values())==990
        for group,m in buckets.items():
            assert m.any()
            subgroups.append(dict(dimension=dim,group=group,n=int(m.sum()),patients=pred.loc[m,'subject_id'].nunique(),
                                  positives=int(y[m].sum()),**scores(y[m],calibrated[m],edges),**policy(y[m],calibrated[m])))
    clusters=list(pred.groupby('subject_id',sort=True).indices.values())
    rng=np.random.default_rng(BOOT_SEED)
    distribution=[]
    for iteration in range(B):
        index=np.concatenate([clusters[j] for j in rng.integers(len(clusters),size=len(clusters))])
        yy=y[index]
        qq=calibrated[index]
        assert 0<yy.sum()<len(yy)
        s=policy(yy,qq)
        record=dict(iteration=iteration+1,**{f'Raw_{k}':v for k,v in scores(yy,raw[index],edges).items()},
                    **{f'Platt_{k}':v for k,v in scores(yy,qq,edges).items()})
        record.update({k:s[k] for k in ['selection_rate','Precision','Recall','Specificity','F1']})
        distribution.append(record)
    boot=pd.DataFrame(distribution)
    assert len(boot)==B and not boot.isna().any().any()
    ci=[]
    point={f'{row["score"]}_{k}':row[k] for row in prob[:2] for k in ['AUROC','AUPRC','Brier','LogLoss','ECE']}
    point.update({k:policies[0][k] for k in ['selection_rate','Precision','Recall','Specificity','F1']})
    for metric,value in point.items():
        lo,hi=boot[metric].quantile([.025,.975])
        ci.append(dict(metric=metric,point=value,lower=lo,upper=hi,iterations=B))
    for name,rows in [('probability_metrics',prob),('policy_metrics',policies),('subgroup_metrics',subgroups),
                      ('bootstrap_confidence_intervals',ci),('bootstrap_distributions',boot)]:
        s5.save_csv(OUT/(name+'.csv'),pd.DataFrame(rows))
    s5.save_json(OUT/'evaluation_config.json',config)

    parts=['# 동결 C2 48h Test 평가',
           'C2 49열·seed 42, 저장된 전체 Validation 적합 Platt 보정기, 보정 확률 ≥0.30을 사용했습니다. Test 990건(637명, 재입원 252건)의 환자 분리, 입원 키·라벨, 입력 순서 및 동결 산출물을 검증했습니다.',
           '## 확률 성능',
           table(['평가군·점수','AUROC','AUPRC','Brier','LogLoss','ECE'],[
               [r['split']+' '+('Platt OOF' if r['split']=='Validation' and r['score']=='Platt' else r['score']),
                *[number(r[k]) for k in ['AUROC','AUPRC','Brier','LogLoss','ECE']]] for r in prob]),
           '## 보정 확률 ≥0.30',
           table(['평가군','TN','FP','FN','TP','선정 건수 (선정률)','Precision','Recall','Specificity','F1'],[
               [r['split'],*[r[k] for k in ['TN','FP','FN','TP']],f"{r['selected']} ({r['selection_rate']:.2%})",
                *[number(r[k],'.2%') for k in ['Precision','Recall','Specificity','F1']]] for r in policies]),
           '## Test 하위군',
           table(['구분','하위군','입원','재입원','AUROC','AUPRC','Brier','선정률','Precision','Recall','Specificity','F1'],[
               [r['dimension'],r['group'],r['n'],r['positives'],*[number(r[k]) for k in ['AUROC','AUPRC','Brier']],
                *[number(r[k],'.2%') for k in ['selection_rate','Precision']],
                f"{r['TP']}/{r['positives']} ({number(r['Recall'],'.2%')})",
                *[number(r[k],'.2%') for k in ['Specificity','F1']]] for r in subgroups]),
           '## Test 주요 지표 95% CI',
           '환자 단위 복원추출 2,000회, percentile 구간입니다. 각 환자의 모든 입원을 포함했습니다. ECE는 동일 폭 구간 10개를 사용했습니다.',
           table(['지표','점 추정','95% CI'],[
               [r['metric'],number(r['point'],spec),f"{number(r['lower'],spec)}–{number(r['upper'],spec)}"]
               for r in ci if not r['metric'].startswith('Raw_')
               for spec in ['.4f' if r['metric'].startswith('Platt_') else '.2%']]),
           '## 기존 Test 사용 이력',
           '동일 C2·Platt·0.30 평가 결과는 확인되지 않아 동결 C2 예측을 한 번 완료했습니다. 앞선 GPU 시도는 메모리 오류로 예측 파일을 생성하지 못했습니다. 동일한 48h Test 코호트는 S5 최종 평가와 결측 스트레스·bootstrap에 사용됐습니다. 별도의 6h G0 Test 평가 이력도 있습니다.',
           ' · '.join(f"[{r['scope']}]({r['path']})" for r in HISTORY),
           '[예측](results/final_c2_test_48h_01/test_predictions.csv) · [설정](results/final_c2_test_48h_01/evaluation_config.json) · [성능·하위군·CI](results/final_c2_test_48h_01)']
    Path('codex_result.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
    print('Wrote Test metrics, confidence intervals and report',flush=True)

if __name__=='__main__':
    main()
