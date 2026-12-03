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
)


# 1. 경로 설정
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/hf_clinical_v2_cutoff.csv"
BASE = ROOT / "data/processed/hf_baseline_merged.csv"

REF = ROOT / "results/clinical_v2/ablation"
OUT = ROOT / "results/clinical_v2/ablation_combined"

KEYS = ["subject_id", "hadm_id"]

if OUT.exists():
    raise FileExistsError(OUT)

assert torch.cuda.is_available()


# 2. 기존 실험 설정 재사용
config = json.loads(
    (REF / "run_config.json").read_text(
        encoding="utf-8"
    )
)

MODEL_CONFIG = config["model_config"]
TOP_K = config["top_k"]

assert config["tabpfn_version"] == tabpfn.__version__
assert config["torch_version"] == torch.__version__
assert TOP_K == 231

REMOVED = list(dict.fromkeys(
    config["removed_features"]["B2"]
    + config["removed_features"]["B3"]
))

assert len(REMOVED) == 5

print("[Removed features]")
print("\n".join(REMOVED))


# 3. 데이터 로드
df = pd.read_csv(DATA)

df = df.loc[
    df.cutoff_hours.eq(6)
    & df.eligible
    & df.split.isin(["train", "validation"])
].copy()

assert not df.duplicated(KEYS).any()

baseline = pd.read_csv(BASE, usecols=KEYS)

order = {
    hadm: i
    for i, hadm in enumerate(baseline.hadm_id)
}

df["_order"] = df.hadm_id.map(order)

assert df["_order"].notna().all()

df = df.sort_values("_order")

train = df.loc[
    df.split.eq("train")
].reset_index(drop=True)

val = df.loc[
    df.split.eq("validation")
].reset_index(drop=True)

assert len(train) == 5698
assert len(val) == 1153

assert set(train.subject_id).isdisjoint(
    val.subject_id
)

y_train = train[TARGET].astype(int).to_numpy()
y_val = val[TARGET].astype(int).to_numpy()

assert y_val.sum() == 288


# 4. 기존 전처리 및 변수 제거
X_train, features = make_features(train, "M4")
X_val, val_features = make_features(val, "M4")

assert features == val_features
assert features == config["feature_sets"]["B0"]
assert set(REMOVED).issubset(features)

selected_features = [
    col for col in features
    if col not in REMOVED
]

assert len(selected_features) == 49

X_train = X_train[selected_features]
X_val = X_val[selected_features]

print("\n[Input validation PASS]")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)


# 5. B4 모델 학습
print("\n[Training B4]")

clf = TabPFNClassifier(**MODEL_CONFIG)

clf.fit(X_train, y_train)

p = clf.predict_proba(X_val)[
    :, list(clf.classes_).index(1)
]

assert len(p) == len(y_val)
assert np.isfinite(p).all()
assert ((p >= 0) & (p <= 1)).all()


# 6. 상위 20% 평가
ranked = np.lexsort((
    val.hadm_id.to_numpy(),
    -p
))

selected = np.zeros(len(p), dtype=bool)
selected[ranked[:TOP_K]] = True

captured = int(y_val[selected].sum())

metrics = evaluate(y_val, p, "B4")

metrics.update({
    "model": "B4",
    "n_features": len(selected_features),
    "train_n": len(train),
    "Selected@20": TOP_K,
    "Precision@20": captured / TOP_K,
    "Recall@20": captured / y_val.sum(),
    "Captured@20": captured,
    "Threshold@20": float(p[ranked[TOP_K - 1]]),
})

new_predictions = pd.DataFrame({
    "model": "B4",
    "subject_id": val.subject_id.to_numpy(),
    "hadm_id": val.hadm_id.to_numpy(),
    TARGET: y_val,
    "risk_probability": p,
    "selected_top20": selected,
})

del clf
torch.cuda.empty_cache()


# 7. 기존 B0~B3 결과 통합
old_metrics = pd.read_csv(REF / "metrics.csv")
old_predictions = pd.read_csv(REF / "predictions.csv")

assert set(old_metrics.model) == {
    "B0", "B1", "B2", "B3"
}

metrics_df = pd.concat(
    [old_metrics, pd.DataFrame([metrics])],
    ignore_index=True
)

predictions_df = pd.concat(
    [old_predictions, new_predictions],
    ignore_index=True
)

assert len(metrics_df) == 5
assert len(predictions_df) == 5765

assert not predictions_df.duplicated(
    ["model"] + KEYS
).any()

for name, group in predictions_df.groupby("model"):

    check = val[KEYS + [TARGET]].merge(
        group[KEYS + [TARGET]],
        on=KEYS,
        how="outer",
        indicator=True,
        suffixes=("_val", "_pred"),
        validate="one_to_one"
    )

    assert check["_merge"].eq("both").all()

    assert check[f"{TARGET}_val"].eq(
        check[f"{TARGET}_pred"]
    ).all()

    assert group.selected_top20.sum() == TOP_K


# 8. 성능 차이 계산
COMPARE_COLS = [
    "AUROC",
    "AUPRC",
    "Brier_Score",
    "Precision@20",
    "Recall@20",
    "Captured@20",
]

delta_df = metrics_df[
    ["model", "n_features"]
].copy()

base_metrics = metrics_df.loc[
    metrics_df.model.eq("B0")
].iloc[0]

for col in COMPARE_COLS:
    delta_df[f"delta_{col}"] = (
        metrics_df[col] - base_metrics[col]
    )

b3 = metrics_df.loc[
    metrics_df.model.eq("B3")
].iloc[0]

b4 = metrics_df.loc[
    metrics_df.model.eq("B4")
].iloc[0]

delta_b3 = pd.DataFrame({
    "metric": COMPARE_COLS,
    "B3": [b3[c] for c in COMPARE_COLS],
    "B4": [b4[c] for c in COMPARE_COLS],
    "delta": [b4[c] - b3[c] for c in COMPARE_COLS],
})


# 9. 결과 저장
OUT.mkdir(parents=True, exist_ok=False)

metrics_df.to_csv(
    OUT / "metrics.csv",
    index=False,
    mode="x"
)

predictions_df.to_csv(
    OUT / "predictions.csv",
    index=False,
    mode="x"
)

delta_df.to_csv(
    OUT / "delta_vs_baseline.csv",
    index=False,
    mode="x"
)

delta_b3.to_csv(
    OUT / "delta_b4_vs_b3.csv",
    index=False,
    mode="x"
)

config["feature_sets"]["B4"] = selected_features
config["removed_features"]["B4"] = REMOVED

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

print("\n[Final comparison]")
print(
    metrics_df[
        ["model", "n_features"] + COMPARE_COLS
    ].round(6).to_string(index=False)
)

print("\n[Delta vs B0]")
print(delta_df.round(6).to_string(index=False))

print("\n[B4 vs B3]")
print(delta_b3.round(6).to_string(index=False))

print("\n[Validation PASS]")
print("Output:", OUT)
