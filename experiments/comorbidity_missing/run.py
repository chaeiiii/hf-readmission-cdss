"""One seed, original discharge-time M4_All, changing only seven structural zeros."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/tabpfn"))

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier
from tabpfn.model_loading import load_fitted_tabpfn_model, save_fitted_tabpfn_model

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
import run_tabpfn_multimodal as source
import compare_dl_models as compare
from run_tabpfn import COMORBIDITY
from evaluate import compare_validation

KEYS = compare.KEYS
Y = source.TARGET
DX = list(COMORBIDITY)
AUDIT = compare.OUT / 'data_quality_audit_20261126_01'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_parts():
    split = pd.read_csv(source.SPLIT, usecols=KEYS+['split'])
    assert split.hadm_id.is_unique and split.groupby('subject_id').split.nunique().eq(1).all()
    keys = split.loc[split.split.isin(['train','validation'])]
    raw = pd.read_csv(source.CLINICAL).merge(keys, on=KEYS, validate='one_to_one')
    extra = pd.read_csv(source.MULTIMODAL, usecols=KEYS+source.EXPERIMENTS['M4_All'])
    raw = raw.merge(extra,on=KEYS,validate='one_to_one')
    return {name: part.copy() for name,part in raw.groupby('split',sort=False)}

def original_matrix(part, columns):
    x,_ = source.make_features(part, 'M4')
    for name in source.EXPERIMENTS['M4_All']:
        if name in source.NUMERIC_EXTRA:
            x[name] = pd.to_numeric(part[name], errors='raise').astype(float)
        else:
            assert name in source.CATEGORICAL_EXTRA
            x[name] = part[name].astype('string').fillna('Unknown').astype(str)
    assert x.columns.tolist()==columns and len(columns)==66 and len(set(DX))==7
    return x

def verify_inputs(part, x, name, expected_missing, audit):
    absent = part.has_prior_admission.eq(0)
    assert part.has_prior_admission.isin([0,1]).all()
    assert absent.equals(part.prior_admission_count.eq(0))
    assert part.loc[absent,'prior_admission_count_365d'].eq(0).all()
    assert part.loc[absent,DX].isna().all().all()
    assert part.loc[~absent,DX].isin([0,1]).all().all()
    assert x.loc[absent,DX].eq(0).all().all()
    reference = audit.loc[audit.split.eq(name)].set_index('condition')
    assert len(reference)==7 and int(absent.sum())==expected_missing
    candidate = x.copy()
    candidate.loc[absent,DX] = np.nan
    pd.testing.assert_frame_equal(candidate.drop(columns=DX),x.drop(columns=DX),check_exact=True)
    pd.testing.assert_frame_equal(candidate.loc[~absent],x.loc[~absent],check_exact=True)
    pd.testing.assert_frame_equal(candidate[DX],part[DX],check_exact=True)
    rows=[]
    for col in x.columns:
        equal = x[col].eq(candidate[col]) | (x[col].isna() & candidate[col].isna())
        changed = ~equal
        assert np.array_equal(changed,absent if col in DX else np.zeros(len(x),bool))
        if col in DX:
            assert reference.loc[col[4:-6],'prior_missing']==expected_missing
        rows.append(dict(split=name,feature=col,rows=len(x),changed=int(changed.sum()),
                         old_missing=int(x[col].isna().sum()),new_missing=int(candidate[col].isna().sum())))
    return candidate,rows

def main(out):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    config = json.loads((AUDIT/'execution_config.json').read_text())
    columns = json.loads(source.FEATURES_PATH.read_text())
    assert columns==config['columns']
    originals = [source.CLINICAL,source.SPLIT,source.MULTIMODAL,source.MODEL_PATH,source.FEATURES_PATH,
                 source.OUT/'tabpfn_multimodal_predictions.csv',compare.OUT/'dl_comparison_predictions.csv',
                 compare.OUT/'validation_20261126_01/analysis/case_flags_historical.csv']
    hashes={str(p):sha(p) for p in originals}
    for p in originals[:3]:
        assert hashes[str(p)]==config['source_hash'][p.name]
    parts=read_parts()
    matrices={}
    changes=[]
    provenance=pd.read_csv(AUDIT/'diagnosis_provenance.csv')
    for name,expected in [('train',(5705,1449,1259)),('validation',(1153,288,298))]:
        part=parts[name]
        assert (len(part),part[Y].sum())==expected[:2]
        old=original_matrix(part,columns)
        matrices[name],rows=verify_inputs(part,old,name,expected[2],provenance)
        changes.extend(rows)
        if name=='validation':
            historical=old
    pd.DataFrame(changes).to_csv(out/'input_comparison.csv',index=False,mode='x')
    print('Verified 66 features and 1259/298 admissions before fit.',flush=True)
    val=parts['validation']
    reference=pd.read_csv(source.OUT/'tabpfn_multimodal_predictions.csv',float_precision='round_trip')
    reference=reference.loc[reference.model.eq('M4_All_TabPFN')].set_index(KEYS)
    key_index=pd.MultiIndex.from_frame(val[KEYS])
    assert reference.index.is_unique and len(reference)==len(val)
    reference=reference.loc[key_index]
    assert np.array_equal(reference[Y],val[Y])
    original=load_fitted_tabpfn_model(source.MODEL_PATH,device='cuda')
    settings=dict(device='cuda',n_estimators=4,random_state=42,fit_mode='low_memory',memory_saving_mode='auto')
    candidate=TabPFNClassifier(**settings)
    # Verify every initial estimator parameter against the actual fitted artifact.
    old_params=original.get_params(deep=False)
    new_params=candidate.get_params(deep=False)
    assert old_params.keys()==new_params.keys()
    mismatches={k:(str(old_params[k]),str(new_params[k])) for k in old_params if str(old_params[k])!=str(new_params[k])}
    if mismatches:
        raise ValueError(f'Constructor parameter mismatch: {mismatches}')
    def predict(model,frame):
        return source.predict_positive_batched(model,frame,list(model.classes_).index(1)).astype(float)
    baseline=predict(original,historical)
    replay_error=float(np.max(np.abs(baseline-reference.risk_probability.to_numpy())))
    assert replay_error<=1e-5
    del original
    gc.collect()
    torch.cuda.empty_cache()
    print('Historical replay verified; fitting one seed.',flush=True)
    candidate.fit(matrices['train'],parts['train'][Y].to_numpy(dtype=int))
    model_path=out/'M4_All_prior_NaN_TabPFN.tabpfn_fit'
    check=predict(candidate,matrices['validation'].iloc[:10])
    save_fitted_tabpfn_model(candidate,model_path)
    del candidate
    gc.collect()
    torch.cuda.empty_cache()
    fitted=load_fitted_tabpfn_model(model_path,device='cuda')
    restored=predict(fitted,matrices['validation'].iloc[:10])
    np.testing.assert_allclose(check,restored,atol=1e-6,rtol=1e-5)
    prob=predict(fitted,matrices['validation'])
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    frame=val[KEYS+[Y,'prior_admission_count','prior_admission_count_365d','has_prior_admission']].copy()
    frame['original_probability']=reference.risk_probability.to_numpy()
    frame['candidate_probability']=prob
    compare_validation(out,frame)
    assert all(sha(p)==hashes[str(p)] for p in originals)
    manifest=dict(settings=settings,batch_size=source.PREDICT_BATCH_SIZE,feature_order=columns,changed_columns=DX,
                  definition='has_prior_admission == 0, identical to lifetime prior_admission_count == 0',
                  population='original discharge-time Train and Validation; patient disjoint',outcome=Y,
                  source_sha256=hashes,audit_dir=str(AUDIT),candidate_sha256=sha(model_path),
                  training_order_hash=hashlib.sha256(parts['train'][KEYS].to_csv(index=False).encode()).hexdigest(),
                  validation_order_hash=hashlib.sha256(val[KEYS].to_csv(index=False).encode()).hexdigest(),
                  constructor_parameters={k:str(v) for k,v in new_params.items()},
                  historical_replay_max_abs_error=replay_error,save_reload_check_max_abs=float(np.max(abs(check-restored))),
                  tabpfn=version('tabpfn'),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                  train_rows=5705,validation_rows=1153,train_no_history=1259,validation_no_history=298,
                  test_evaluated=False,code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    with (out/'run_config.json').open('x') as f:
        json.dump(manifest,f,indent=2,ensure_ascii=False)
    print('Completed and verified original artifacts.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
