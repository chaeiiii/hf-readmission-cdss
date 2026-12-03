"""Read saved validation artifacts and fitted preprocessing only. Executed on team server."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))

import contextlib
import hashlib
import io
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, average_precision_score
root = Path.cwd()
sys.path.insert(0, str(root/'experiments'))
import compare_dl_models as cmp
import preprocessing_dl as prep
K, Y = cmp.KEYS, cmp.TARGET
follow = cmp.OUT/'validation_20261126_01'
with contextlib.redirect_stdout(io.StringIO()):
    data = cmp.merge_clinical(cmp.merge_predictions())
    cmp.validate_comparison_data(data)
scores = pd.read_csv(cmp.OUT/'dl_comparison_predictions.csv')
pd.testing.assert_frame_equal(data, scores[data.columns],check_exact=False,atol=1e-14,rtol=0)
flags = pd.read_csv(follow/'analysis/case_flags_historical.csv')
data = data.merge(flags[K+[Y]+cmp.MODEL_NAMES],on=K+[Y],validate='one_to_one')
assert len(data)==1153
for m in cmp.MODEL_NAMES:
    assert data[m].dtype == bool
    ranks = np.zeros(len(data),bool)
    ranks[cmp.get_topk_indices(data['prob_'+m],20)] = True
    assert np.array_equal(ranks,data[m])
data = data.sort_values(K)
def digest(df):
    return hashlib.sha256(df.to_csv(index=False,lineterminator='\n').encode()).hexdigest()
ab = pd.read_csv(root/'results/tabpfn_multimodal/tabpfn_prior_count_ablation_predictions.csv')
v = data.merge(ab,on=K+[Y,'prior_admission_count_365d'],validate='one_to_one')
assert len(v)==1153 and (v[Y]==v.y_true).all()
cols = json.loads((root/'results/tabpfn_multimodal/M4_All_TabPFN_features.json').read_text())
baseline = pd.read_csv(prep.CLINICAL)
spl = pd.read_csv(prep.SPLIT)
dev = baseline.merge(spl[spl.split.isin(['train','validation'])],on=K,validate='one_to_one').merge(pd.read_csv(prep.MULTIMODAL),on=K,validate='one_to_one')
saved = joblib.load(root/'results/deep_learning/dl_preprocessor.joblib')
transform = saved['preprocessor']
dl = {}
for name, g in dev.groupby('split'):
    with contextlib.redirect_stdout(io.StringIO()):
        x = prep.prepare_features(g)
    arr = transform.transform(x)
    assert arr.shape==(len(g),104) and np.isfinite(arr).all()
    dl[name]={'rows':len(x),'width':arr.shape[1],'nonfinite':int((~np.isfinite(arr)).sum())}
med = transform.named_transformers_['numeric'].named_steps['imputer'].statistics_
meta = {'columns':cols,'numeric_medians':dict(zip(prep.NUMERIC_COLS,med)),'dl':dl,
        'key_label_hash':digest(data[K+[Y]]),'keys':K,
        'source_hash':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (prep.CLINICAL,prep.SPLIT,prep.MULTIMODAL)},
        'ablation':{},'source_files':[str(p.relative_to(root)) for p in [*cmp.MODEL_PATHS.values(),cmp.OUT/'dl_comparison_predictions.csv',follow/'analysis/case_flags_historical.csv',root/'results/tabpfn_multimodal/tabpfn_prior_count_ablation_predictions.csv']]}
for col in ['prob_ablation','risk_probability']:
    prob=v[col].to_numpy()
    flags=np.zeros(len(v),bool)
    flags[cmp.get_topk_indices(prob,20)]=True
    yes=v[Y].eq(1)
    meta['ablation'][col]={'auroc':roc_auc_score(yes,prob),'ap':average_precision_score(yes,prob),'captured':int((flags&yes).sum()),'low_captured':int((flags&yes&v.prior_admission_count_365d.le(2)).sum()),'max_diff_vs_original':float(abs(prob-v.prob_TabPFN).max())}
meta['rows']=data[cmp.MODEL_NAMES+cmp.PROB_COLS].to_dict('list')
print(json.dumps(meta))

