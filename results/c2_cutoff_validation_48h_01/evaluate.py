import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

D = Path('data/processed')
OUT = Path(__file__).resolve().parent
MODEL = Path('results/s5_history_48h_01/C2')
CAL = Path('results/s5_c2_calibration_48h_01')
CACHE = Path('results/deep_learning/comparison/cutoff_m4_validation_v2_rx_20261127_01/updates')
KEY = ['subject_id', 'hadm_id']
LAB = dict(zip([50912,51006,50983,50971,51222,51301,50882,50931],
               ['creatinine','bun','sodium','potassium','hemoglobin','wbc','bicarbonate','glucose']))
ECG = ['heart_rate','qrs_duration','qtc_bazett','ecg_af_status','ecg_lbbb_status','ecg_lvh_status']
ECHO = ['echo_lvef','echo_lvedd','echo_la_dimen']
LABEL = 'readmission_30d_unplanned'
HOURS = [48,36,24,12,6,0]

def validation(path, cols):
    frame = pd.read_parquet(path, columns=cols+['split'], filters=[('split','=','validation')])
    assert len(frame)==926 and frame.split.eq('validation').all()
    return frame.drop(columns='split')

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def equal(a,b):
    return a.eq(b).fillna(False)|(a.isna()&b.isna())

def cutoff_labs(events, start, cutoff, idx):
    e = events[events.charttime.between(start,cutoff)&events.storetime.le(cutoff)]
    selectors = {'first':e.charttime.le(start.loc[e.index]+pd.Timedelta(hours=24)),
                 'last':e.charttime.ge(cutoff.loc[e.index]-pd.Timedelta(hours=48))}
    values = {}
    for side, mask in selectors.items():
        picked = e[mask].drop_duplicates(['hadm_id','itemid'],keep=side)
        for item,name in LAB.items():
            values[f'{name}_{side}'] = picked[picked.itemid.eq(item)].set_index('hadm_id').valuenum.reindex(idx)
    return pd.DataFrame(values,index=idx)

def main():
    cfg=json.loads((MODEL/'config.json').read_text())
    components=json.loads((MODEL/'complete.json').read_text())
    raw_path=MODEL/'validation_predictions.csv'
    model_path=MODEL/'model.tabpfn_fit'
    assert digest(raw_path)==components['predictions_sha256']
    assert digest(model_path)==components['model_sha256']
    assert digest(Path('experiments/train_structured_48h.py'))==cfg['provenance']['design_sha256']
    for name, signature in cfg['provenance']['inputs'].items():
        stat=(D/name).stat()
        assert {'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}==signature
    feature=cfg['features']
    assert len(feature)==49 and feature==pd.read_csv(MODEL/'feature_order.csv').feature.tolist()
    lab_cols=[c for c in feature if c.endswith(('_first','_last'))]
    rx=[c for c in feature if c.startswith('rx_')]
    clinical=validation(D/'hf_clinical_master_48h.parquet',KEY+['admittime','dischtime','prediction_time',LABEL]+
                        [c for c in feature if c not in ECG+ECHO])
    tcols=[c+'_acquisition_time' for c in ['ecg',*ECHO]]
    image=validation(D/'hf_multimodal_structured_48h.parquet',KEY+['prediction_time','ecg_study_id']+ECG+ECHO+tcols)
    saved=pd.read_csv(raw_path,float_precision='round_trip').set_index('hadm_id')
    df=clinical.merge(image,on=KEY+['prediction_time'],validate='one_to_one').set_index('hadm_id')
    assert df.index.is_unique and set(df.index)==set(saved.index)
    df=df.reindex(saved.index)
    assert df.subject_id.equals(saved.subject_id) and df[LABEL].eq(saved.label).all()
    assert df.subject_id.nunique()==631 and df[LABEL].sum()==248
    assert df.prediction_time.eq(df.dischtime-pd.Timedelta(hours=48)).all()
    oof=pd.read_csv(CAL/'oof_predictions.csv',float_precision='round_trip').query("model == 'C2'").set_index('hadm_id').reindex(df.index)
    assert oof.subject_id.equals(df.subject_id) and oof.label.eq(df[LABEL]).all()
    assert oof.raw_probability.equals(saved.raw_probability)
    assert oof.groupby('subject_id').fold.nunique().eq(1).all()
    folds=pd.read_csv(CAL/'fold_thresholds.csv',float_precision='round_trip').query("model == 'C2'").set_index('fold')
    assert set(oof.fold)==set(folds.index)==set(range(1,6))
    eps=json.loads((CAL/'run_config.json').read_text())['epsilon']
    intercept=oof.fold.map(folds.intercept).to_numpy()
    slope=oof.fold.map(folds.slope).to_numpy()
    def calibrate(raw):
        return expit(intercept+slope*logit(np.clip(raw,eps,1-eps)))
    np.testing.assert_allclose(calibrate(saved.raw_probability),oof.oof_probability,rtol=0,atol=2e-15)

    ev=pd.read_parquet(D/'lab_timeseries_18_v2.parquet',
        columns=KEY+['itemid','labevent_id','charttime','storetime','valuenum'],
        filters=[('hadm_id','in',df.index.tolist()),('itemid','in',list(LAB))])
    assert ev.subject_id.eq(ev.hadm_id.map(df.subject_id)).all()
    assert ev.labevent_id.is_unique
    ev=ev[np.isfinite(ev.valuenum)].sort_values(['charttime','storetime','labevent_id'],kind='stable').reset_index(drop=True)
    start=ev.hadm_id.map(df.admittime)
    lab_frames={h:cutoff_labs(ev,start,ev.hadm_id.map(df.dischtime-pd.Timedelta(hours=h)),df.index) for h in HOURS}
    pd.testing.assert_frame_equal(lab_frames[48][lab_cols],df[lab_cols],check_dtype=False,check_exact=True)
    for col in lab_cols:
        assert df[col+'_missing'].eq(df[col].isna().astype(int)).all()
    missing=df[lab_cols].isna().all(axis=1)
    assert missing.sum()==73 and df.loc[missing,LABEL].sum()==23

    # Verify ECG study selection using acquisition times and the same source linkage.
    ek=['subject_id','study_id','ecg_time']
    def ecg_source(path, fields):
        parts=[]
        for chunk in pd.read_csv(path,usecols=ek+fields,chunksize=100000):
            parts.append(chunk[chunk.subject_id.isin(df.subject_id)])
        return pd.concat(parts,ignore_index=True)
    raw_fields=['rr_interval','qrs_onset','qrs_end','t_end']
    rec=ecg_source('data/ecg/record_list.csv',[]).merge(
        ecg_source('data/ecg/machine_measurements.csv',raw_fields),on=ek,validate='one_to_one')
    rec['time']=pd.to_datetime(rec.ecg_time)
    rec=rec.merge(df.reset_index()[KEY+['admittime','dischtime']],on='subject_id')
    rec=rec[rec.time.between(rec.admittime-pd.Timedelta(days=180),rec.dischtime)].sort_values(['time','study_id'])
    for c in raw_fields:
        rec[c]=rec[c].mask(rec[c].isin([29999,32767,-32768,65535,65534]))
    rr=rec.rr_interval.where(rec.rr_interval.gt(0))
    qt=rec.t_end-rec.qrs_onset
    qrs=rec.qrs_end-rec.qrs_onset
    rec['heart_rate']=60000/rr
    rec['qrs_duration']=qrs.where(qrs.gt(0))
    rec['qtc_bazett']=qt.where(qt.gt(0))/np.sqrt(rr/1000)
    raw48=pd.read_parquet(CACHE/'stored_48.parquet',columns=ECG+ECHO).reindex(df.index)
    for col in ECG+ECHO:
        assert equal(raw48[col],df[col]).all(), col
    assert df.ecg_acquisition_time.notna().equals(df.ecg_study_id.notna())
    medication=pd.read_csv('medication_cutoff_v2_validation.csv',usecols=KEY+['hours']+rx)
    assert not medication.duplicated(KEY+['hours']).any()
    assert 36 not in set(medication.hours)

    matrices={}
    audit=[]
    for h in [24,12,6,0]:
        t=df.dischtime-pd.Timedelta(hours=h)
        assert t.ge(df.admittime).all()
        update=pd.read_parquet(CACHE/f'stored_{h}.parquet',columns=['los_days']+ECG+ECHO+rx)
        assert update.index.is_unique and df.index.isin(update.index).all()
        update=update.reindex(df.index)
        z=df[feature].copy()
        z['los_days']=(t-df.admittime)/pd.Timedelta(days=1)
        np.testing.assert_allclose(z.los_days,update.los_days,rtol=0,atol=2e-14)
        for col in lab_cols:
            z[col]=lab_frames[h][col]
            z[col+'_missing']=z[col].isna().astype(df[col+'_missing'].dtype)
        meds=medication[medication.hours.eq(h)].set_index('hadm_id').reindex(df.index)
        assert meds.subject_id.eq(df.subject_id).all()
        for col in rx:
            assert meds[col].dropna().isin([0,1]).all() and equal(meds[col],update[col]).all()
            z[col]=meds[col].map({0:'0',1:'1'}).fillna('Unknown')
        es=rec[rec.time.le(rec.dischtime-pd.Timedelta(hours=h))].drop_duplicates('hadm_id',keep='last').set_index('hadm_id').reindex(df.index)
        baseline=rec[rec.time.le(rec.dischtime-pd.Timedelta(hours=48))].drop_duplicates('hadm_id',keep='last').set_index('hadm_id').reindex(df.index)
        assert equal(baseline.study_id,df.ecg_study_id).all() and equal(baseline.time,df.ecg_acquisition_time).all()
        ecg_in=es.time.between(df.admittime,t)
        for col in ECG[:3]:
            np.testing.assert_allclose(es[col],update[col],rtol=1e-9,atol=1e-9,equal_nan=True)
            z[col]=es[col].where(ecg_in)
        for col in ECG[3:]:
            assert update.loc[es.study_id.isna(),col].eq('no_ecg').all()
            z[col]=update[col].where(ecg_in,'no_ecg')
        # Snapshots use the same latest-measurement selector as the 48h C2 artifact.
        # If an unchanged value could still be the pre-admission result, suppress it.
        # A changed non-null value, or a newly populated field, requires a newer measurement.
        ambiguous=0
        for col in ECHO:
            ct=df[col+'_acquisition_time']
            assert ct.dropna().le(df.prediction_time[ct.notna()]).all()
            changed=update[col].notna()&~equal(update[col],raw48[col])
            in48=ct.between(df.admittime,df.prediction_time)
            ambiguous+=int((update[col].notna()&~changed&~in48).sum())
            z[col]=update[col].where(changed|in48)
        for col in feature:
            z[col]=z[col].astype(df[col].dtype)
        assert z.columns.tolist()==feature
        assert z.select_dtypes(include=['object','string']).notna().all().all()
        matrices[h]=z
        audit.append({'hours':h,'ecg_available':int(ecg_in.sum()),'echo_available':int(z[ECHO].notna().any(axis=1).sum()),
                      'echo_pre_admission_or_ambiguous_cells_masked':ambiguous,'rx_available':int(z[rx].ne('Unknown').any(axis=1).sum())})
    print('Lab, LOS, ECG source checks and prescription snapshot checks passed',flush=True)

    import torch
    from tabpfn.model_loading import load_fitted_tabpfn_model
    model=load_fitted_tabpfn_model(model_path,device='cuda:0')
    assert model.random_state==42 and model.n_estimators==4 and model.inference_precision==torch.float32
    assert list(model.feature_names_in_)==feature
    raw_probs={48:saved.raw_probability.to_numpy()}
    calibrated={48:oof.oof_probability.to_numpy()}
    for h,z in matrices.items():
        raw=model.predict_proba(z)[:,list(model.classes_).index(1)].astype(float)
        assert np.isfinite(raw).all() and ((raw>=0)&(raw<=1)).all()
        raw_probs[h]=raw
        calibrated[h]=calibrate(raw)
        print(f'{h}h prediction completed',flush=True)

    summaries=[]
    y=df[LABEL].to_numpy()
    for h in HOURS:
        for name, mask in [('전체',np.ones(len(df),dtype=bool)),('48h Lab 전체 결측',missing.to_numpy())]:
            n=int(mask.sum())
            lab=lab_frames[h].loc[mask,lab_cols]
            row=dict(hours=h,cohort=name,n=n,positive=int(y[mask].sum()),
                     first=int(lab[[c for c in lab_cols if c.endswith('_first')]].notna().any(axis=1).sum()),
                     last=int(lab[[c for c in lab_cols if c.endswith('_last')]].notna().any(axis=1).sum()),
                     lab=int(lab.notna().any(axis=1).sum()))
            if h in calibrated:
                p=calibrated[h][mask]
                truth=y[mask]
                selected=p>=.30
                k=int(selected.sum())
                tp=int(truth[selected].sum())
                row.update(auroc=roc_auc_score(truth,p),auprc=average_precision_score(truth,p),
                           brier=brier_score_loss(truth,p),selected=k,captured=tp,
                           precision=tp/k if k else np.nan,recall=tp/truth.sum())
            summaries.append(row)
    metrics=pd.DataFrame(summaries)
    metrics.to_csv(OUT/'metrics.csv',index=False,mode='x')
    pd.DataFrame(audit).to_csv(OUT/'input_audit.csv',index=False,mode='x')
    def ratio(a,b):
        return f'{int(a)}/{b} ({a/b:.2%})'
    lines=['# C2 Validation · 퇴원 전 시점별 성능',
           '동결 C2 49열·seed 42, 동일 Validation 926건(재입원 248건). 48h 원시·OOF 예측은 기존 파일을 사용했습니다. 이후 시점에는 같은 환자 fold의 저장된 Platt 계수를 적용했습니다. 모든 성능 지표는 보정 점수 기준입니다.',
           '| 퇴원 전 | 평가군 | First 가용 | Last 가용 | Lab ≥1 가용 | AUROC | AUPRC | Brier | 0.30 선정 | 포착 | Precision | Recall |',
           '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for a in metrics.itertuples():
        row=[f'{a.hours}h',f'{a.cohort} ({a.n}건)',ratio(a.first,a.n),ratio(a.last,a.n),ratio(a.lab,a.n)]
        if pd.isna(a.auroc):
            row+=['—']*7
        else:
            row += [f'{a.auroc:.4f}',f'{a.auprc:.4f}',f'{a.brier:.4f}',ratio(a.selected,a.n),
                    f'{int(a.captured)}/{a.positive}',f'{a.precision:.2%}' if pd.notna(a.precision) else '—',f'{a.recall:.2%}']
        lines.append('| '+' | '.join(row)+' |')
    lines += ['',
              '36h는 해당 시점 처방 스냅샷이 없어 Lab만 집계했습니다. 24·12·6·0h는 Lab 검사·저장 시간과 ECG 시행 시간을 확인하고, 시점별 v2 처방 스냅샷을 기존 입력 캐시와 대조했습니다. Echo는 시점별 측정값 스냅샷을 사용했습니다. 48h 원본과 비교해 입원 전 값이 그대로 남았거나 같은 값의 재측정을 구분할 수 없는 셀은 결측 처리했습니다. Echo·처방의 시점 제한은 저장된 추출 규칙에 근거했으며, 원천 측정·약국 입력 시각은 이 서버에서 직접 재검증할 수 없었습니다. 영상 결과의 실제 공개 시각은 확인할 수 없습니다.',
              f'입원 전 값 또는 동일값 재측정 가능성으로 결측 처리한 Echo 셀(24/12/6/0h)은 {"/".join(str(row["echo_pre_admission_or_ambiguous_cells_masked"]) for row in audit)}개입니다.',
              '[시점별 집계 및 입력 검증](results/c2_cutoff_validation_48h_01)']
    Path('codex_result.md').write_text('\n'.join(lines[:2])+'\n\n'+'\n'.join(lines[2:])+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
