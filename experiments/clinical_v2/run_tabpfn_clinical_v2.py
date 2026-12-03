import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import json

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_tabpfn import (
    make_features,
    evaluate,
    TARGET,
    SEED,
)


# 1. 경로 및 설정
ROOT = Path(__file__).resolve().parents[2]

DATA = (
    ROOT / "data/processed/hf_clinical_v2_cutoff.csv"
)

BASE = (
    ROOT / "data/processed/hf_baseline_merged.csv"
)

OUT = ROOT / "results/clinical_v2/cutoff_baseline"

KEYS = ["subject_id", "hadm_id"]

MODEL_CONFIG = {
    "device": "cuda",
    "n_estimators": 4,
    "random_state": SEED,
    "fit_mode": "low_memory",
    "memory_saving_mode": "auto",
}

if OUT.exists():
    raise FileExistsError(OUT)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

print("TabPFN:", getattr(tabpfn, "__version__", "unknown"))
print("Torch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))


# 2. 데이터 로드 및 검증
df = pd.read_csv(DATA)

assert df.shape == (16154, 48)

assert not df.duplicated(
    KEYS + ["cutoff_hours"]
).any()

assert df.groupby("subject_id").split.nunique().eq(1).all()

assert df.groupby(KEYS)[TARGET].nunique().eq(1).all()

# Test 제외
df = df.loc[
    df["split"].isin(["train", "validation"])
].copy()

assert not df["split"].eq("test").any()

zero = df.loc[
    df["cutoff_hours"].eq(0) & df["eligible"]
].copy()

six = df.loc[
    df["cutoff_hours"].eq(6) & df["eligible"]
].copy()

train_0 = zero.loc[zero.split.eq("train")].copy()
train_6 = six.loc[six.split.eq("train")].copy()

val_0 = zero.loc[zero.split.eq("validation")].copy()
val_6 = six.loc[six.split.eq("validation")].copy()

assert len(train_0) == 5705
assert len(train_6) == 5698
assert len(val_0) == len(val_6) == 1153

# 기존 baseline 행 순서 유지
baseline_order = pd.read_csv(
    BASE, usecols=KEYS
)

order = {
    hadm: i
    for i, hadm in enumerate(baseline_order.hadm_id)
}


def align(frame):
    result = frame.copy()
    result["_order"] = result.hadm_id.map(order)

    assert result["_order"].notna().all()

    return (
        result.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


train_0 = align(train_0)
train_6 = align(train_6)
val_0 = align(val_0)
val_6 = align(val_6)

train_0_common = train_0.loc[
    train_0.hadm_id.isin(train_6.hadm_id)
].reset_index(drop=True)

assert train_0_common[KEYS].equals(train_6[KEYS])
assert val_0[KEYS].equals(val_6[KEYS])

assert train_0_common[TARGET].equals(train_6[TARGET])
assert val_0[TARGET].equals(val_6[TARGET])

assert set(train_0.subject_id).isdisjoint(
    val_0.subject_id
)

print("\n[Data validation PASS]")


# 3. 기존 전처리 재사용
X_train_0, features = make_features(train_0, "M4")
X_train_common, names2 = make_features(train_0_common, "M4")
X_train_6, names3 = make_features(train_6, "M4")

X_val_0, names4 = make_features(val_0, "M4")
X_val_6, names5 = make_features(val_6, "M4")

assert features == names2 == names3 == names4 == names5
assert len(features) == 54

assert TARGET not in features

assert not set(
    KEYS + [
        "admittime",
        "dischtime",
        "prediction_time",
        "cutoff_hours",
        "eligible",
        "split"
    ]
).intersection(features)

y_train_0 = train_0[TARGET].astype(int).to_numpy()

y_train_common = (
    train_0_common[TARGET].astype(int).to_numpy()
)

y_train_6 = train_6[TARGET].astype(int).to_numpy()

y_val = val_0[TARGET].astype(int).to_numpy()

assert y_val.sum() == 288

print("\n[Model inputs]")
print("Train 0h:", X_train_0.shape)
print("Train 0h common:", X_train_common.shape)
print("Train 6h:", X_train_6.shape)
print("Validation 0h:", X_val_0.shape)
print("Validation 6h:", X_val_6.shape)


# 4. 평가 함수
metrics = []
predictions = []

TOP_K = 231


def evaluate_model(clf, X, name, train_n, train_h, val_h):

    p = clf.predict_proba(X)[
        :, list(clf.classes_).index(1)
    ]

    assert len(p) == len(y_val)
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    result = evaluate(y_val, p, name)

    # 위험도 상위 20%
    ranked = np.lexsort((
        val_0.hadm_id.to_numpy(),
        -p
    ))

    selected = np.zeros(len(p), dtype=bool)
    selected[ranked[:TOP_K]] = True

    captured = int(y_val[selected].sum())

    result.update({
        "model": name,
        "train_n": train_n,
        "train_cutoff": train_h,
        "validation_cutoff": val_h,
        "Selected@20": TOP_K,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / y_val.sum(),
        "Captured@20": captured,
        "Threshold@20": float(p[ranked[TOP_K - 1]]),
    })

    metrics.append(result)

    predictions.append(pd.DataFrame({
        "model": name,
        "subject_id": val_0.subject_id.to_numpy(),
        "hadm_id": val_0.hadm_id.to_numpy(),
        TARGET: y_val,
        "risk_probability": p,
        "selected_top20": selected,
    }))

    print(f"\n[{name}]")

    print(pd.DataFrame([result])[
        [
            "AUROC",
            "AUPRC",
            "Brier_Score",
            "Precision@20",
            "Recall@20",
            "Captured@20",
        ]
    ].to_string(index=False))


# 5. 모델 1: 기존 전체 Train 0h
print("\n[Training model 1: 0h full]")

clf = TabPFNClassifier(**MODEL_CONFIG)
clf.fit(X_train_0, y_train_0)

evaluate_model(
    clf, X_val_0,
    "A0", len(train_0), 0, 0
)

evaluate_model(
    clf, X_val_6,
    "A1", len(train_0), 0, 6
)

del clf
torch.cuda.empty_cache()


# 6. 모델 2: 공통 Train 0h
print("\n[Training model 2: 0h common]")

clf = TabPFNClassifier(**MODEL_CONFIG)
clf.fit(X_train_common, y_train_common)

evaluate_model(
    clf, X_val_0,
    "A0_Common", len(train_0_common), 0, 0
)

evaluate_model(
    clf, X_val_6,
    "A1_Common", len(train_0_common), 0, 6
)

del clf
torch.cuda.empty_cache()


# 7. 모델 3: 공통 Train 6h
print("\n[Training model 3: 6h common]")

clf = TabPFNClassifier(**MODEL_CONFIG)
clf.fit(X_train_6, y_train_6)

evaluate_model(
    clf, X_val_6,
    "A2", len(train_6), 6, 6
)

del clf
torch.cuda.empty_cache()


# 8. 결과 검증 및 저장
metrics_df = pd.DataFrame(metrics)

predictions_df = pd.concat(
    predictions, ignore_index=True
)

assert len(metrics_df) == 5
assert len(predictions_df) == 5765

assert not predictions_df.duplicated(
    ["model"] + KEYS
).any()

assert predictions_df.groupby(
    "model"
).selected_top20.sum().eq(231).all()

OUT.mkdir(parents=True, exist_ok=False)

metrics_df.to_csv(
    OUT / "metrics.csv",
    index=False,
    mode="x",
)

predictions_df.to_csv(
    OUT / "predictions.csv",
    index=False,
    mode="x",
)

config = {
    "tabpfn_version": getattr(tabpfn, "__version__", "unknown"),
    "torch_version": torch.__version__,
    "model_config": MODEL_CONFIG,
    "features": features,
    "n_features": len(features),
    "top_k": TOP_K,
    "test_used": False,
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8",
)

print("\n[Final comparison]")

print(metrics_df[
    [
        "model",
        "train_n",
        "AUROC",
        "AUPRC",
        "Brier_Score",
        "Precision@20",
        "Recall@20",
        "Captured@20",
    ]
].round(4).to_string(index=False))

print("\n[Validation PASS]")
print("Output:", OUT)
