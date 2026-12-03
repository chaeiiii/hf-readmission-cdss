"""Compare the actual demo transformer with study inputs. No predictions or fitting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))

from contextlib import redirect_stdout
import hashlib
import json,runpy,sys
import numpy as np
import pandas as pd
root=Path.cwd()
sys.path.insert(0,str(root/'experiments'))
import preprocessing_dl as prep
import run_tabpfn
from compare_dl_models import OUT,MODEL_PATHS
saved=root/'results/tabpfn_multimodal'
demo_path=saved/'predict_DEMO_001_tabpfn.py'
demo=runpy.run_path(str(demo_path))
keys=['subject_id','hadm_id']
split=pd.read_csv(prep.SPLIT)
df=pd.read_csv(prep.CLINICAL).merge(split[split.split.isin(['train','validation'])],on=keys,validate='one_to_one').merge(pd.read_csv(prep.MULTIMODAL),on=keys,validate='one_to_one')
cols=json.loads((saved/'M4_All_TabPFN_features.json').read_text())
summary=[]
for name,sub in df.groupby('split'):
    serving=demo['make_model_frame'](sub,cols)
    import io
    with redirect_stdout(io.StringIO()): x=prep.prepare_features(sub)[cols].copy()
    qc_difference=(~np.isclose(serving.qrs_duration,x.qrs_duration,equal_nan=True)).sum()
    x['qrs_duration']=sub.qrs_duration
    pd.testing.assert_frame_equal(serving,x,check_dtype=False)
    summary.append(dict(split=name,admissions=len(x),raw66_mismatched_rows=0,qc_qrs_mismatched_rows=int(qc_difference)))
paths=[prep.CLINICAL,prep.MULTIMODAL,prep.SPLIT,root/'experiments/deep_learning/preprocessing_dl.py',root/'experiments/run_tabpfn.py',root/'experiments/tabpfn/run_tabpfn_multimodal.py',root/'experiments/deep_learning/compare_dl_models.py',demo_path,saved/'M4_All_TabPFN_features.json',root/'results/deep_learning/dl_preprocessor.joblib',*MODEL_PATHS.values(),OUT/'dl_comparison_predictions.csv',OUT/'dl_prior_group_metrics.csv',OUT/'validation_20261126_01/analysis/case_flags_historical.csv',saved/'tabpfn_prior_count_ablation_predictions.csv',OUT/'validation_20261126_01/qrs_source.csv',OUT/'validation_20261126_01/qrs_counts.csv']
print(json.dumps(dict(demo_check=summary,files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})))

