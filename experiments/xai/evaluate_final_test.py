import hashlib
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from common_fp32 import (
    ROOT,
    load_data,
    load_model,
    predict,
)

from run_tabpfn import make_features, TARGET

DATA = ROOT / "data/processed"
FINAL = ROOT / "results/final_g0_fp32"

OUT = (
    ROOT / "results"
    / f"final_test_{datetime.now():%Y%m%d_%H%M%S}"
)

K = ["subject_id", "hadm_id"]
THRESHOLD = 0.30
BATCH_SIZE = 256
TOL = 1e-5

# 1. 기존 학습 데이터 및 최종 설정 검증
d = load_data()
cfg = d["config"]
features = d["features"]

assert cfg["model"] == "G0_FP32"
assert cfg["cutoff_hours"] == 6
assert cfg["threshold"] == THRESHOLD
assert cfg["calibration"] == "none"
assert len(features) == 63

source = DATA / "hf_clinical_v2_expanded_cutoff.csv"

source_hash = hashlib.sha256(
    source.read_bytes()
).hexdigest()

assert source_hash == cfg["clinical_sha256"]

# 2. Test 데이터 구성
df = pd.read_csv(source)

test_all = df.loc[
    df.cutoff_hours.eq(6)
    & df.split.eq("test")
].copy()

assert len(test_all) == 1219
assert not test_all.duplicated(K).any()
assert test_all.eligible.isin([True, False]).all()

test = test_all.loc[
    test_all.eligible.eq(True)
].copy()

excluded = test_all.loc[
    test_all.eligible.eq(False)
].copy()

assert len(test) == 1212
assert len(excluded) == 7

order = pd.read_csv(
    DATA / "hf_baseline_merged.csv",
    usecols=K,
)

split = pd.read_csv(
    DATA / "hf_split_index.csv",
    usecols=K + ["split"],
)

assert not order.duplicated(K).any()
assert not split.duplicated(K).any()

test = order.merge(
    test,
    on=K,
    sort=False,
    validate="one_to_one",
).merge(
    split,
    on=K,
    validate="one_to_one",
    suffixes=("", "_check"),
).reset_index(drop=True)

assert len(test) == 1212
assert test.split.eq("test").all()
assert test.split.equals(test.split_check)
assert test.subject_id.nunique() == 741

assert set(test.subject_id).isdisjoint(
    d["train"].subject_id
)

assert set(test.subject_id).isdisjoint(
    d["val"].subject_id
)

print("[Test cohort verification] PASS")
print("Admissions:", len(test))
print("Patients:", test.subject_id.nunique())
print("Excluded:", len(excluded))

# 3. 기존 G0 전처리 재사용
base_cols = features[:49]

def design(frame):
    m4, _ = make_features(frame, "M4")
    x = m4[base_cols].copy()

    for col in features[49:]:
        x[col] = pd.to_numeric(
            frame[col], errors="raise"
        )

    assert x.columns.tolist() == features
    assert not np.isinf(
        x.select_dtypes("number").to_numpy()
    ).any()

    return x

# 전처리 구현이 기존 학습 입력과 동일한지 검증
pd.testing.assert_frame_equal(
    design(d["train"]),
    d["xt"],
)

pd.testing.assert_frame_equal(
    design(d["val"]),
    d["xv"],
)

xs = design(test)

assert xs.shape == (1212, 63)

pd.testing.assert_series_equal(
    xs.dtypes,
    d["xt"].dtypes,
)

# 범주형 입력 확인
for col in features:
    if not pd.api.types.is_numeric_dtype(
        d["xt"][col]
    ):
        train_levels = set(
            d["xt"][col].dropna().unique()
        )

        test_levels = set(
            xs[col].dropna().unique()
        )

        unseen = test_levels - train_levels

        print("Categorical:", col,
              "Unseen:", sorted(unseen))

        assert not unseen, (
            col, "Unseen category", unseen
        )

assert test[TARGET].isin([0, 1]).all()

ys = test[TARGET].astype(int).to_numpy()

print("\n[Test input verification] PASS")
print("Shape:", xs.shape)
print("Missing cells:", xs.isna().sum().sum())
print("Positive admissions:", ys.sum())
print("Prevalence:", ys.mean())

# 4. 저장 모델 로딩
model = load_model()

assert model.inference_precision == torch.float32

print("\n[Model loading] PASS")
print("Precision:", model.inference_precision)

# 5. 배치 추론
def predict_batched(x):
    return np.concatenate([
        predict(model, x.iloc[i:i+BATCH_SIZE])
        for i in range(0, len(x), BATCH_SIZE)
    ])

def top20(p, frame):
    # Validation과 동일하게 올림 적용
    n = int(np.ceil(len(p) * 0.20))

    rank = np.lexsort((
        frame.hadm_id.to_numpy(),
        -p,
    ))

    selected = np.zeros(len(p), dtype=bool)
    selected[rank[:n]] = True

    return selected

# 6. Validation 재현 검증
p_val = predict_batched(d["xv"])
p_ref = d["p_ref"]

diff = np.abs(p_val - p_ref)

assert diff.max() <= TOL

assert np.array_equal(
    top20(p_val, d["val"]),
    top20(p_ref, d["val"]),
)

assert np.array_equal(
    p_val >= THRESHOLD,
    p_ref >= THRESHOLD,
)

print("\n[Validation reproduction] PASS")
print("MAE:", diff.mean())
print("Max difference:", diff.max())

# 7. 최종 Test 예측
print("\n[Final Test prediction]", flush=True)

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

p_test = predict_batched(xs)

torch.cuda.synchronize()

elapsed = time.perf_counter() - start
peak_gpu = torch.cuda.max_memory_allocated() / 1024**3

assert len(p_test) == 1212
assert np.isfinite(p_test).all()
assert ((p_test >= 0) & (p_test <= 1)).all()

print("Seconds:", elapsed)
print("Peak GPU GiB:", peak_gpu)
print("[Prediction] PASS")

# 8. 성능 평가 함수
def ratio(a, b):
    return float(a / b) if b else None

def evaluate(y, p, frame):

    selected20 = top20(p, frame)
    selected030 = p >= THRESHOLD

    tn, fp, fn, tp = confusion_matrix(
        y, selected030,
        labels=[0, 1],
    ).ravel()

    captured20 = int(y[selected20].sum())
    prevalence = float(y.mean())

    # Calibration 진단용 회귀
    # 실제 예측 확률에는 보정을 적용하지 않음
    logits = logit(
        np.clip(p, 1e-7, 1-1e-7)
    ).reshape(-1, 1)

    calibration_model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000,
    )

    calibration_model.fit(logits, y)

    return {
        "admissions": len(y),
        "patients": frame.subject_id.nunique(),
        "readmissions": int(y.sum()),
        "prevalence": prevalence,

        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "LogLoss": log_loss(y, p),

        "mean_predicted_probability": float(p.mean()),
        "calibration_slope": float(
            calibration_model.coef_[0, 0]
        ),
        "calibration_intercept": float(
            calibration_model.intercept_[0]
        ),

        "Selected@20": int(selected20.sum()),
        "Captured@20": captured20,
        "Precision@20": ratio(
            captured20, selected20.sum()
        ),
        "Recall@20": ratio(captured20, y.sum()),
        "Lift@20": ratio(
            captured20 / selected20.sum(),
            prevalence,
        ),
        "Top20_min_probability": float(
            p[selected20].min()
        ),

        "Selected@0.30": int(selected030.sum()),
        "SelectedRate@0.30": float(
            selected030.mean()
        ),
        "Captured@0.30": int(tp),
        "Precision@0.30": ratio(tp, tp + fp),
        "Recall@0.30": ratio(tp, tp + fn),
        "Specificity@0.30": ratio(tn, tn + fp),
        "NPV@0.30": ratio(tn, tn + fn),
        "F1@0.30": ratio(
            2 * tp, 2 * tp + fp + fn
        ),
        "Accuracy@0.30": ratio(
            tp + tn, len(y)
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

# 기존 저장 Validation 확률 사용
val_metrics = evaluate(
    d["yv"], p_ref, d["val"]
)

test_metrics = evaluate(
    ys, p_test, test
)

assert test_metrics["Selected@20"] == 243

comparison = pd.DataFrame(
    [val_metrics, test_metrics],
    index=["Validation", "Test"],
).T

comparison["Test_minus_Validation"] = (
    comparison["Test"] - comparison["Validation"]
)

print("\n[Validation vs Test]")
print(comparison.round(6).to_string())

# 9. 결과 저장
OUT.mkdir(parents=True, exist_ok=False)

for name, frame, y, p in [
    ("validation", d["val"], d["yv"], p_ref),
    ("test", test, ys, p_test),
]:
    predictions = frame[K].copy()
    predictions["label"] = y
    predictions["risk_probability"] = p
    predictions["selected_top20"] = top20(p, frame)
    predictions["selected_030"] = p >= THRESHOLD

    predictions["management_group"] = np.where(
        p >= THRESHOLD,
        "intensive",
        "standard",
    )

    predictions.to_csv(
        OUT / f"{name}_predictions.csv",
        index=False,
    )

    # Calibration curve
    observed, predicted = calibration_curve(
        y, p,
        n_bins=10,
        strategy="quantile",
    )

    pd.DataFrame({
        "mean_predicted": predicted,
        "observed_rate": observed,
    }).to_csv(
        OUT / f"{name}_calibration.csv",
        index=False,
    )

    # ROC curve
    fpr, tpr, thresholds = roc_curve(y, p)

    pd.DataFrame({
        "fpr": fpr,
        "tpr": tpr,
        "threshold": thresholds,
    }).to_csv(
        OUT / f"{name}_roc.csv",
        index=False,
    )

    # PR curve
    precision, recall, _ = precision_recall_curve(
        y, p
    )

    pd.DataFrame({
        "precision": precision,
        "recall": recall,
    }).to_csv(
        OUT / f"{name}_pr.csv",
        index=False,
    )

# 제외 데이터 및 변수 품질 기록
excluded[
    K + ["cutoff_hours", "eligible", "los_days"]
].to_csv(
    OUT / "excluded_test_admissions.csv",
    index=False,
)

pd.DataFrame({
    "feature": features,
    "dtype": xs.dtypes.astype(str).to_numpy(),
    "train_missing_rate":
        d["xt"].isna().mean().to_numpy(),
    "validation_missing_rate":
        d["xv"].isna().mean().to_numpy(),
    "test_missing_rate":
        xs.isna().mean().to_numpy(),
}).to_csv(
    OUT / "feature_quality.csv",
    index=False,
)

comparison.to_csv(
    OUT / "validation_test_comparison.csv"
)

pd.DataFrame([
    {"split": "validation", **val_metrics},
    {"split": "test", **test_metrics},
]).to_csv(
    OUT / "metrics.csv",
    index=False,
)

evaluation_config = {
    "model": cfg["model"],
    "model_path": str(
        FINAL / "G0_FP32.tabpfn_fit"
    ),
    "fit_state_sha256": cfg["fit_state_sha256"],
    "clinical_sha256": source_hash,
    "features": features,
    "cutoff_hours": 6,
    "threshold": THRESHOLD,
    "top20_rounding": "ceil",
    "top20_tiebreak": "hadm_id_ascending",
    "inference_precision": "float32",
    "inference_batch_size": BATCH_SIZE,
    "test_total": 1219,
    "test_eligible": 1212,
    "test_patients": 741,
    "test_excluded": 7,
    "test_prediction_seconds": elapsed,
    "peak_gpu_gib": peak_gpu,
    "validation_max_diff": float(diff.max()),
    "calibration_applied": False,
    "model_refitted": False,
    "threshold_retuned": False,
    "test_evaluated": True,
    "bootstrap_completed": False,
}

(OUT / "evaluation_config.json").write_text(
    json.dumps(evaluation_config, indent=2)
)

print("\n[Final Test metrics]")
print(json.dumps(test_metrics, indent=2))

print("\nOutput:", OUT)
print("[ALL CHECKS] PASS")
