"""Patient-level permutation SHAP for the frozen C2 Platt probability."""
from pathlib import Path
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from tabpfn.model_loading import load_fitted_tabpfn_model

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
import run_s5_history_48h as s5

BASE=ROOT/'results/s5_history_48h_01/C2'
CAL=ROOT/'results/s5_c2_calibration_48h_01'
SOURCE=ROOT/'experiments/train_structured_48h.py'
SEED=42
BACKGROUND_SIZE=8
THRESHOLD=.30
ATOL=1e-5

class C2Shap:
    """Explain a single preprocessed admission in the existing S5 JSON format."""

    def __init__(self, background_path=OUT/'shap_background.joblib'):
        artifact=joblib.load(background_path)
        self.features=artifact['features']
        self.categories=artifact['categories']
        self.background=artifact['background']
        self.seed=artifact['seed']
        self.max_evals=artifact['max_evals']
        self.design=s5.design_function(SOURCE)
        model_path=BASE/'model.tabpfn_fit'
        cfg=json.loads((BASE/'config.json').read_text())
        manifest=json.loads((BASE/'complete.json').read_text())
        assert self.features==cfg['features'] and len(set(self.features))==49
        assert s5.sha(SOURCE)==cfg['provenance']['design_sha256']
        assert s5.sha(model_path)==manifest['model_sha256']==artifact['model_sha256']
        self.model=load_fitted_tabpfn_model(model_path,device='cuda:0')
        assert self.model.random_state==42 and self.model.n_estimators==4
        assert self.model.inference_precision==torch.float32
        assert list(self.model.feature_names_in_)==self.features
        self.model.executor_.save_peak_mem=True
        self.positive=list(self.model.classes_).index(1)
        cal_path=CAL/'C2_platt_calibrator.joblib'
        assert s5.sha(cal_path)==artifact['calibrator_sha256']
        platt=joblib.load(cal_path)
        self.reg=platt['calibrator']
        self.eps=platt['epsilon']
        assert self.reg.classes_.tolist()==[0,1] and self.reg.coef_[0,0]>0
        self.base_probability=float(self.predict_encoded(self.background).mean())

    def encode(self,frame):
        columns=self.design(frame,self.features).copy()
        for col,values in self.categories.items():
            mapped=columns[col].map({value:i for i,value in enumerate(values)})
            if mapped.isna().any():
                raise ValueError(f'Unknown category in {col}')
            columns[col]=mapped
        return columns.to_numpy(dtype=float)

    def decode(self,values):
        frame=pd.DataFrame(np.atleast_2d(values),columns=self.features)
        for col,cats in self.categories.items():
            codes=frame[col].to_numpy()
            assert np.isfinite(codes).all() and ((codes>=0)&(codes<len(cats))&(codes==np.floor(codes))).all()
            frame[col]=np.asarray(cats,dtype=object)[codes.astype(int)]
        return frame

    def predict(self,frame):
        raw=self.model.predict_proba(frame)[:,self.positive].astype(float)
        assert np.isfinite(raw).all() and ((raw>=0)&(raw<=1)).all()
        clipped=np.clip(raw,self.eps,1-self.eps)
        return self.reg.predict_proba(np.log(clipped/(1-clipped)).reshape(-1,1))[:,1]

    def predict_encoded(self,values):
        rows=np.atleast_2d(values)
        return np.concatenate([self.predict(self.decode(rows[i:i+128])) for i in range(0,len(rows),128)])

    def explain(self,frame,case='patient'):
        """Return the S5-shaped JSON payload for one admission."""
        payload,_,_=self.explain_details(frame,case)
        return payload

    def explain_details(self,frame,case):
        if len(frame)!=1:
            raise ValueError('Provide exactly one admission')
        frame=self.design(frame,self.features)
        z=self.encode(frame)
        start=time.perf_counter()
        explainer=shap.PermutationExplainer(
            self.predict_encoded,shap.maskers.Independent(self.background,max_samples=len(self.background)),
            feature_names=self.features,seed=self.seed)
        result=explainer(z,max_evals=self.max_evals,batch_size=128,silent=True)
        probability=float(self.predict_encoded(z)[0])
        torch.cuda.synchronize()
        values=np.asarray(result.values).reshape(-1)
        base=float(np.asarray(result.base_values).item())
        reconstructed=float(base+values.sum())
        error=abs(reconstructed-probability)
        assert len(values)==49 and np.isfinite(values).all()
        assert error<=ATOL and abs(base-self.base_probability)<=ATOL
        factors=[]
        for col,value in zip(self.features,values,strict=True):
            input_value=frame[col].iloc[0]
            if pd.isna(input_value):
                input_value=None
            elif isinstance(input_value,np.generic):
                input_value=input_value.item()
            direction='increase' if value>0 else 'decrease' if value<0 else 'neutral'
            factors.append(dict(feature=col,value=input_value,shap_pp=float(value*100),direction=direction))
        increases=sorted((f for f in factors if f['direction']=='increase'),key=lambda f:-f['shap_pp'])[:5]
        decreases=sorted((f for f in factors if f['direction']=='decrease'),key=lambda f:f['shap_pp'])[:5]
        other=float(values.sum()*100-sum(f['shap_pp'] for f in increases+decreases))
        assert abs(base+(sum(f['shap_pp'] for f in increases+decreases)+other)/100-probability)<=ATOL
        payload=dict(case=case,risk_probability=probability,
                     management_group='집중관리군' if probability>=THRESHOLD else '표준관리군',
                     threshold=THRESHOLD,explanation=dict(method='Permutation SHAP',
                        probability_type='platt_calibrated',base_probability=base,unit='percentage_point',
                        risk_increasing_factors=increases,risk_decreasing_factors=decreases,
                        other_contribution_pp=other,reconstructed_probability=reconstructed,additivity_error=error))
        json.dumps(payload,allow_nan=False)
        return payload,factors,time.perf_counter()-start

def validate():
    cfg=json.loads((BASE/'config.json').read_text())
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and torch.cuda.device_count()==1
    assert cfg['provenance']['physical_gpu']==1
    features=cfg['features']
    media=s5.ECG+s5.ECHO
    names=s5.KEYS+['split','prediction_time']
    for name,expected in cfg['provenance']['inputs'].items():
        st=(s5.DATA/name).stat()
        assert dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)==expected
    clinical=s5.read_panel(s5.DATA/'hf_clinical_master_48h.parquet',
        names+['admittime',s5.TARGET]+[c for c in features if c not in media])
    image=s5.read_panel(s5.DATA/'hf_multimodal_structured_48h.parquet',
        names+media+[c+'_acquisition_time' for c in ['ecg',*s5.ECHO]]+
        ['ecg_study_id']+[c+'_measurement_id' for c in s5.ECHO])
    frame=s5.restrict_imaging(clinical.merge(image,on=names,validate='one_to_one'))
    train=frame[frame.split.eq('train')]
    val=frame[frame.split.eq('validation')].reset_index(drop=True)
    assert (len(train),len(val),int(val[s5.TARGET].sum()))==(4540,926,248)
    assert set(train.subject_id).isdisjoint(val.subject_id)
    design=s5.design_function(SOURCE)
    xtrain=design(train,features)
    xval=design(val,features)
    cats={c:sorted(xtrain[c].unique().tolist()) for c in features if c=='gender' or c.startswith('rx_') or c in s5.ECG[3:]}
    for c,v in cats.items():
        assert xval[c].isin(v).all()
    sample=xtrain.sample(n=BACKGROUND_SIZE,random_state=SEED).copy()
    for c,values in cats.items():
        sample[c]=sample[c].map({value:i for i,value in enumerate(values)})
    background=dict(background=sample.to_numpy(dtype=float),features=features,categorical_features=list(cats),
                    categories=cats,seed=SEED,max_evals=5*(2*len(features)+1),source_split='train',
                    background_size=BACKGROUND_SIZE,model_sha256=s5.sha(BASE/'model.tabpfn_fit'),
                    calibrator_sha256=s5.sha(CAL/'C2_platt_calibrator.joblib'))
    joblib.dump(background,OUT/'shap_background.joblib')
    ref_path=CAL/'C2_full_validation_fit.csv'
    ref=val[s5.KEYS+[s5.TARGET]].merge(pd.read_csv(ref_path,float_precision='round_trip'),on=s5.KEYS,validate='one_to_one')
    assert len(ref)==926 and ref.label.eq(ref[s5.TARGET]).all()
    raw,_=s5.probability(BASE/'validation_predictions.csv',val)
    np.testing.assert_array_equal(raw,ref.raw_probability)
    expected=ref.fitted_probability.to_numpy()
    lab=[c for c in features if c.endswith(('_first','_last'))]
    lab_missing=xval[lab].isna().all(axis=1)
    no_ecg=xval[s5.ECG[3:]].eq('no_ecg').all(axis=1)
    no_echo=xval[s5.ECHO].isna().all(axis=1)
    no_rx=xval[list(c for c in cats if c.startswith('rx_'))].eq('Unknown').all(axis=1)
    all_missing=lab_missing&no_ecg&no_echo&no_rx
    assert lab_missing.sum()==73 and all_missing.sum()==33
    all_rows=np.ones(len(val),dtype=bool)
    ranking=np.abs(expected-THRESHOLD)
    requests=[('highest_risk',all_rows,-expected),('lowest_risk',all_rows,expected),
              ('boundary_above',expected>=THRESHOLD,ranking),('boundary_below',expected<THRESHOLD,ranking),
              ('ecg_echo_available',~no_ecg&~no_echo,ranking),('all_lab_missing',lab_missing,ranking),
              ('lab_ecg_echo_rx_unavailable',all_missing,ranking)]
    cases={}
    for name,mask,order in requests:
        candidates=np.flatnonzero(mask)
        cases[name]=next(int(i) for i in candidates[np.argsort(order[candidates],kind='stable')] if i not in cases.values())
    positions=list(cases.values())
    engine=C2Shap()
    probe=xval.iloc[positions]
    decoded=engine.decode(engine.encode(probe))
    for c in features:
        np.testing.assert_array_equal(decoded[c].to_numpy(),probe[c].to_numpy())
    np.testing.assert_allclose(engine.predict(probe),engine.predict_encoded(engine.encode(probe)),atol=ATOL,rtol=0)
    payloads=[]
    features_rows=[]
    rows=[]
    for name,i in cases.items():
        torch.cuda.reset_peak_memory_stats()
        payload,factors,seconds=engine.explain_details(xval.iloc[[i]],name)
        result=payload['explanation']
        probability=payload['risk_probability']
        ref_error=abs(probability-expected[i])
        assert ref_error<=ATOL and (probability>=THRESHOLD)==(expected[i]>=THRESHOLD)
        assert sum(f['value'] is None for f in factors)==xval.iloc[i].isna().sum()
        assert all(f['value']==xval.loc[i,f['feature']] for f in factors if f['feature'] in cats)
        payloads.append(payload)
        features_rows.extend({'case':name,**f} for f in factors)
        rows.append(dict(case=name,risk_probability=probability,group=payload['management_group'],
                         base_probability=result['base_probability'],reconstruction_error=result['additivity_error'],
                         reference_probability_error=ref_error,missing_features=sum(f['value'] is None for f in factors),
                         seconds=seconds,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
                         positive_factors=len(result['risk_increasing_factors']),negative_factors=len(result['risk_decreasing_factors'])))
        print(name,f'{seconds:.2f}s',f'additivity error {result["additivity_error"]:.3g}',flush=True)
    repeat_name='lab_ecg_echo_rx_unavailable'
    _,repeat,_=engine.explain_details(xval.iloc[[cases[repeat_name]]],repeat_name)
    old=[r['shap_pp'] for r in features_rows if r['case']==repeat_name]
    repeat_error=float(np.max(np.abs(np.asarray(old)-[r['shap_pp'] for r in repeat])))
    assert repeat_error<=ATOL*100
    s5.save_json(OUT/'explanation_examples.json',payloads)
    s5.save_csv(OUT/'all_feature_contributions.csv',pd.DataFrame(features_rows))
    summary=pd.DataFrame(rows)
    s5.save_csv(OUT/'explanation_verification.csv',summary)
    report=dict(model='C2',feature_count=49,probability_type='platt_calibrated',threshold=THRESHOLD,
                method='Permutation SHAP',seed=SEED,max_evals=engine.max_evals,inference_memory_saving=True,inference_batch_size=128,background_split='train',
                background_size=BACKGROUND_SIZE,case_split='validation',case_count=len(cases),gpu=0,
                python=sys.executable,allocator=os.environ.get('PYTORCH_ALLOC_CONF'),
                max_batched_estimator_rows=os.environ.get('TABPFN_MAX_BATCHED_ESTIMATOR_ROWS'),shap_version=shap.__version__,base_probability=engine.base_probability,
                max_additivity_error=float(summary.reconstruction_error.max()),
                max_reference_probability_error=float(summary.reference_probability_error.max()),
                median_seconds=float(summary.seconds.median()),max_seconds=float(summary.seconds.max()),
                max_gpu_gib=float(summary.peak_gpu_gib.max()),repeat_case=repeat_name,repeat_max_difference_pp=repeat_error,
                model_sha256=background['model_sha256'],calibrator_sha256=background['calibrator_sha256'])
    s5.save_json(OUT/'xai_verification_report.json',report)
    lines=['# 동결 C2 환자별 SHAP','',
           'C2 49열·seed 42와 저장 Platt 보정기에 S5와 동일한 Permutation SHAP 및 JSON 형식을 적용했습니다. 학습군 8건을 배경으로 사용했습니다. 위험 증가·감소 각 최대 5개와 나머지 기여도를 확률 퍼센트포인트(pp)로 반환합니다.','',
           '| Validation 사례 | 보정 확률 | 결측 변수 | 합산 오차 | 실행시간 |',
           '| --- | --- | --- | --- | --- |']
    for r in summary.itertuples():
        lines.append(f'| {r.case} | {r.risk_probability:.2%} | {r.missing_features} | {r.reconstruction_error:.3g} | {r.seconds:.2f}초 |')
    lines.extend(['',
        f'7건의 최대 합산 오차 {report["max_additivity_error"]:.3g}, 저장 Validation 보정 확률과 최대 차이 {report["max_reference_probability_error"]:.3g}, 실행시간 중앙값 {report["median_seconds"]:.2f}초였습니다. hf-xai·GPU 0에서 검증했습니다. 최대 결측 사례 반복 실행의 SHAP 차이는 {repeat_error:.3g} pp였습니다.',
        '',
        '수치 결측은 JSON null로 출력했고, 처방 Unknown과 ECG no_ecg는 모델 범주로 보존했습니다. 결측 지표는 S5 방식대로 변수별로 설명했습니다.',
        '',
        '[구현](results/final_c2_xai_48h_01/c2_shap.py) · [JSON 예시](results/final_c2_xai_48h_01/explanation_examples.json) · [검증 집계](results/final_c2_xai_48h_01/explanation_verification.csv) · [산출물](results/final_c2_xai_48h_01)'])
    (ROOT/'codex_result.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':
    validate()
