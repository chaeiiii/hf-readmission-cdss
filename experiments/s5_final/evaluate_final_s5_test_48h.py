from pathlib import Path
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch

from tabpfn.model_loading import load_fitted_tabpfn_model
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "results/final_s5_48h_fp32"
OUT = ROOT / "results/final_s5_test_48h_01"

assert not OUT.exists()

# Reuse verified preprocessing
source = ROOT / "experiments/s5_final/verify_final_s5_reload_48h.py"
code = source.read_text()

start_marker = "# Align saved reference predictions"
assert code.count(start_marker) == 1

prefix = code.split(start_marker)[0]

prefix = prefix.replace(
    'clinical.split.eq("validation")',
    'clinical.split.eq("test")'
)

prefix = prefix.replace(
    "assert len(val) == 926",
    "assert len(val) == 990"
).replace(
    "assert val.subject_id.nunique() == 631",
    "assert val.subject_id.nunique() == 637"
).replace(
    "assert val[TARGET].sum() == 248",
    "assert val[TARGET].sum() == 252"
).replace(
    "assert xv.shape == (926, 72)",
    "assert xv.shape == (990, 72)"
)

exec(compile(prefix, str(source), "exec"))

test = val
xtest = xv

assert len(test) == 990
assert test.subject_id.nunique() == 637
assert y.sum() == 252
assert xtest.shape == (990, 72)

# Verify final artifacts
def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024*1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

model_path = FINAL / "S5_48H_FP32.tabpfn_fit"
cal_path = FINAL / "platt_calibrator.joblib"

assert sha256(model_path) == cfg["model_sha256"]
assert sha256(cal_path) == cfg["calibrator_sha256"]

reload_report = json.loads(
    (FINAL / "reload_verification.json").read_text()
)

assert reload_report["top25_exact_match"]
assert reload_report["fixed_exact_match"]

threshold = cfg["individual_selection"]["threshold"]
assert threshold == 0.3294966258804802

print("[Test input and frozen artifacts] PASS")

# T1: Frozen model prediction
OUT.mkdir(parents=True)

model = load_fitted_tabpfn_model(
    model_path, device="cuda:0"
)

assert model.n_estimators == 4
assert len(model.ensemble_configs_) == 4
assert model.inference_precision == torch.float32

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
start = time.perf_counter()

positive = list(model.classes_).index(1)

p_raw = model.predict_proba(
    xtest
)[:, positive].astype(float)

torch.cuda.synchronize()
seconds = time.perf_counter() - start

peak_gpu = (
    torch.cuda.max_memory_allocated() / 1024**3
)

assert np.isfinite(p_raw).all()
assert ((p_raw >= 0) & (p_raw <= 1)).all()

obj = joblib.load(cal_path)
eps = obj["epsilon"]

def logit(p):
    p = np.clip(p, eps, 1-eps)
    return np.log(p/(1-p))

p_cal = obj["calibrator"].predict_proba(
    logit(p_raw).reshape(-1,1)
)[:, 1]

assert np.isfinite(p_cal).all()
assert ((p_cal >= 0) & (p_cal <= 1)).all()

hadm = test.hadm_id.to_numpy()

def select_top(p, ids, fraction=.25):
    k = int(np.ceil(len(p)*fraction))
    order = np.lexsort((ids, -p))
    selected = np.zeros(len(p), dtype=bool)
    selected[order[:k]] = True
    return selected

fixed = p_cal >= threshold
top25 = select_top(p_raw, hadm, .25)
top20 = select_top(p_raw, hadm, .20)

assert top25.sum() == 248
assert top20.sum() == 198

def ratio(a,b):
    return float(a/b) if b else np.nan

def probability_metrics(y, p):
    valid = len(np.unique(y)) == 2
    return {
        "AUROC": roc_auc_score(y,p) if valid else np.nan,
        "AUPRC": average_precision_score(y,p) if valid else np.nan,
        "Brier": brier_score_loss(y,p),
        "LogLoss": log_loss(y,p,labels=[0,1]),
        "Mean_probability": float(p.mean()),
        "Prevalence": float(y.mean())
    }

def classification_metrics(y, selected):
    tp = int(np.sum((y==1)&selected))
    fp = int(np.sum((y==0)&selected))
    fn = int(np.sum((y==1)&~selected))
    tn = int(np.sum((y==0)&~selected))

    return {
        "N": len(y),
        "Positive": int(y.sum()),
        "Selected": int(selected.sum()),
        "Selected_fraction": float(selected.mean()),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": ratio(tp,tp+fp),
        "Recall": ratio(tp,tp+fn),
        "Specificity": ratio(tn,tn+fp),
        "NPV": ratio(tn,tn+fn),
        "Accuracy": ratio(tp+tn,len(y)),
        "F1": ratio(2*tp,2*tp+fp+fn),
        "F2": ratio(5*tp,5*tp+fp+4*fn)
    }

prob_rows = [
    {"Probability":"Raw",
     **probability_metrics(y,p_raw)},
    {"Probability":"Platt",
     **probability_metrics(y,p_cal)}
]

policy_rows = [
    {"Policy":name,
     **classification_metrics(y,s)}
    for name,s in [
        ("Fixed_threshold",fixed),
        ("Top25",top25),
        ("Top20",top20)
    ]
]

pred = test[K].copy()
pred["label"] = y
pred["raw_probability"] = p_raw
pred["calibrated_probability"] = p_cal
pred["selected_fixed_threshold"] = fixed
pred["selected_top25"] = top25
pred["selected_top20"] = top20

pred.to_csv(
    OUT/"test_predictions.csv",index=False
)

prob_df = pd.DataFrame(prob_rows)
policy_df = pd.DataFrame(policy_rows)

prob_df.to_csv(
    OUT/"probability_metrics.csv",index=False
)
policy_df.to_csv(
    OUT/"policy_metrics.csv",index=False
)

print("\n[T1 Probability metrics]")
print(prob_df.round(4).to_string(index=False))

print("\n[T1 Policy metrics]")
print(policy_df.round(4).to_string(index=False))

print("\n[Inference resources]")
print("Seconds:",seconds)
print("Peak GPU GiB:",peak_gpu)

# T2: Patient-level cluster bootstrap
print("\n[T2 Patient-level bootstrap]",flush=True)

subjects = test.subject_id.to_numpy()
patients = np.unique(subjects)

clusters = [
    np.flatnonzero(subjects==pid)
    for pid in patients
]

rng = np.random.default_rng(42)
B = 2000
boot_rows = []

for b in range(B):
    sampled = rng.integers(
        0,len(clusters),size=len(clusters)
    )

    ix = np.concatenate(
        [clusters[i] for i in sampled]
    )

    yb = y[ix]
    rb = p_raw[ix]
    cb = p_cal[ix]

    if len(np.unique(yb)) < 2:
        continue

    fb = cb >= threshold
    tb = select_top(rb,hadm[ix],.25)

    row = {"iteration":b}

    for name,p in [("Raw",rb),("Platt",cb)]:
        for metric,value in probability_metrics(yb,p).items():
            row[f"{name}_{metric}"] = value

    for name,s in [("Fixed",fb),("Top25",tb)]:
        m = classification_metrics(yb,s)

        for metric in [
            "Selected_fraction","TP",
            "Precision","Recall","Specificity",
            "NPV","F1","F2"
        ]:
            row[f"{name}_{metric}"] = m[metric]

    boot_rows.append(row)

    if (b+1)%500 == 0:
        print(f"Bootstrap {b+1}/{B}",flush=True)

boot = pd.DataFrame(boot_rows)

boot.to_csv(
    OUT/"bootstrap_distributions.csv",index=False
)

ci_rows = []

for col in boot.columns:
    if col=="iteration":
        continue

    v = boot[col].dropna()

    ci_rows.append({
        "Metric":col,
        "Bootstrap_mean":v.mean(),
        "CI_lower_95":v.quantile(.025),
        "CI_upper_95":v.quantile(.975),
        "Valid_iterations":len(v)
    })

ci = pd.DataFrame(ci_rows)
ci.to_csv(
    OUT/"bootstrap_confidence_intervals.csv",
    index=False
)

print("\n[T2 Confidence intervals]")
print(ci.round(4).to_string(index=False))

# T3: Calibration
def calibration_stats(name,p):
    edges = np.linspace(0,1,11)

    bins = np.clip(
        np.digitize(p,edges[1:-1]),
        0,9
    )

    rows = []
    ece = 0.0

    for b in range(10):
        mask = bins==b

        if not mask.any():
            continue

        mp = float(p[mask].mean())
        observed = float(y[mask].mean())

        ece += (
            mask.mean()*abs(mp-observed)
        )

        rows.append({
            "Probability":name,
            "Bin":b+1,
            "N":int(mask.sum()),
            "Mean_prediction":mp,
            "Observed_rate":observed
        })

    # Evaluation-only calibration regression
    reg = LogisticRegression(
        C=1e8,solver="lbfgs",
        max_iter=1000
    )

    reg.fit(logit(p).reshape(-1,1),y)

    summary = {
        "Probability":name,
        "ECE_10_equal_width":ece,
        "Calibration_intercept":float(reg.intercept_[0]),
        "Calibration_slope":float(reg.coef_[0,0]),
        "Mean_probability":float(p.mean()),
        "Observed_rate":float(y.mean())
    }

    return summary,rows

cal_summary = []
cal_curve = []

for name,p in [("Raw",p_raw),("Platt",p_cal)]:
    summary,rows = calibration_stats(name,p)
    cal_summary.append(summary)
    cal_curve.extend(rows)

cal_df = pd.DataFrame(cal_summary)

cal_df.to_csv(
    OUT/"calibration_metrics.csv",index=False
)

pd.DataFrame(cal_curve).to_csv(
    OUT/"calibration_curve.csv",index=False
)

print("\n[T3 Calibration metrics]")
print(cal_df.round(4).to_string(index=False))

# T3: Subgroups
groups = {}

prior = test.prior_admission_count_365d

groups["Prior365d_0"] = prior.eq(0)
groups["Prior365d_1_2"] = prior.between(1,2)
groups["Prior365d_3_5"] = prior.between(3,5)
groups["Prior365d_6plus"] = prior.ge(6)

groups["Age_under65"] = test.age.lt(65)
groups["Age_65_79"] = test.age.between(65,79)
groups["Age_80plus"] = test.age.ge(80)

for sex in sorted(test.gender.dropna().unique()):
    groups[f"Gender_{sex}"] = test.gender.eq(sex)

# Availability defined by numeric measurement presence
ecg = test[
    ["heart_rate","qrs_duration","qtc_bazett"]
].notna().any(axis=1)

echo = test[
    ["echo_lvef","echo_lvedd","echo_la_dimen"]
].notna().any(axis=1)

groups["ECG_and_Echo"] = ecg & echo
groups["ECG_only"] = ecg & ~echo
groups["Echo_only"] = ~ecg & echo
groups["Neither"] = ~ecg & ~echo

for col in [
    "has_af_prior","has_ihd_prior",
    "has_htn_prior","has_vhd_prior",
    "has_ckd_prior","has_dm_prior",
    "has_copd_prior"
]:
    groups[f"{col}_1"] = test[col].eq(1)
    groups[f"{col}_0"] = test[col].eq(0)

sub_rows = []

for name,mask in groups.items():
    m = mask.fillna(False).to_numpy(dtype=bool)

    if not m.any():
        continue

    row = {
        "Subgroup":name,
        "Admissions":int(m.sum()),
        "Patients":int(test.loc[m,"subject_id"].nunique()),
        "Readmissions":int(y[m].sum()),
        **probability_metrics(y[m],p_cal[m])
    }

    for policy,s in [
        ("Fixed",fixed),
        ("Global_top25",top25)
    ]:
        for metric,value in classification_metrics(
            y[m],s[m]
        ).items():
            row[f"{policy}_{metric}"] = value

    sub_rows.append(row)

sub = pd.DataFrame(sub_rows)

sub.to_csv(
    OUT/"subgroup_metrics.csv",index=False
)

print("\n[T3 Subgroup metrics]")

cols = [
    "Subgroup","Admissions","Readmissions",
    "Prevalence","AUROC","AUPRC","Brier",
    "Fixed_Selected","Fixed_TP",
    "Fixed_Precision","Fixed_Recall",
    "Global_top25_Selected","Global_top25_TP"
]

print(sub[cols].round(4).to_string(index=False))

# Save evaluation configuration
config = {
    "model":"S5_48H_FP32",
    "cutoff_hours":48,
    "feature_count":72,
    "test_admissions":990,
    "test_patients":637,
    "test_positives":252,
    "threshold":threshold,
    "top_fraction":.25,
    "bootstrap_iterations":B,
    "bootstrap_unit":"patient",
    "bootstrap_seed":42,
    "bootstrap_completed":len(boot),
    "calibration":"frozen_platt",
    "model_retrained":False,
    "calibrator_retrained":False,
    "threshold_changed":False,
    "model_sha256":sha256(model_path),
    "calibrator_sha256":sha256(cal_path),
    "predict_seconds":seconds,
    "peak_gpu_gib":peak_gpu
}

(OUT/"evaluation_config.json").write_text(
    json.dumps(config,indent=2)
)

assert sha256(model_path)==cfg["model_sha256"]
assert sha256(cal_path)==cfg["calibrator_sha256"]

print("\n[Final artifact integrity] PASS")
print("Saved:",OUT)
print("[T1-T3 FINAL TEST EVALUATION] COMPLETE")
