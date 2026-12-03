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
    MISSING,
    TARGET,
    SEED,
)


# 1. 경로 및 설정
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/hf_clinical_v2_cutoff.csv"
BASE = ROOT / "data/processed/hf_baseline_merged.csv"

REF = ROOT / "results/clinical_v2/cutoff_baseline"
OUT = ROOT / "results/clinical_v2/ablation"

KEYS = ["subject_id", "hadm_id"]
TOP_K = 231

MODEL_CONFIG = {
    "device": "cuda",
    "n_estimators": 4,
    "random_state": SEED,
    "fit_mode": "low_memory",
    "memory_saving_mode": "auto",
}

EXPERIMENTS = {
    "B1": list(MISSING),
    "B2": ["has_prior_admission"],
    "B3": [
        "platelet_first",
        "platelet_last",
        "platelet_first_missing",
        "platelet_last_missing",
    ],
}

EXPECTED_FEATURES = {
    "B1": 36,
    "B2": 53,
    "B3": 50,
}

if OUT.exists():
    raise FileExistsError(OUT)

assert torch.cuda.is_available()

print("TabPFN:", tabpfn.__version__)
print("GPU:", torch.cuda.get_device_name(0))


# 2. 데이터 로드
df = pd.read_csv(DATA)

df = df.loc[
    df.cutoff_hours.eq(6)
    & df.eligible
    & df.split.isin(["train", "validation"])
].copy()

assert not df.duplicated(KEYS).any()

assert df.groupby("subject_id").split.nunique().eq(1).all()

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


# 3. 기존 M4 전처리
X_train, features = make_features(train, "M4")
X_val, val_features = make_features(val, "M4")

assert features == val_features
assert len(features) == 54

config = json.loads(
    (REF / "run_config.json").read_text(
        encoding="utf-8"
    )
)

assert config["features"] == features
assert config["model_config"] == MODEL_CONFIG
assert config["tabpfn_version"] == tabpfn.__version__
assert config["torch_version"] == torch.__version__
assert config["top_k"] == TOP_K

print("\n[Input validation PASS]")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)


# 4. 공통 평가 함수
metrics = []
predictions = []
feature_sets = {"B0": features}


def record_result(name, p, selected_features):

    assert len(p) == len(y_val)
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    ranked = np.lexsort((
        val.hadm_id.to_numpy(),
        -p
    ))

    selected = np.zeros(len(p), dtype=bool)
    selected[ranked[:TOP_K]] = True

    captured = int(y_val[selected].sum())

    result = evaluate(y_val, p, name)

    result.update({
        "model": name,
        "n_features": len(selected_features),
        "train_n": len(train),
        "Selected@20": TOP_K,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / y_val.sum(),
        "Captured@20": captured,
        "Threshold@20": float(
            p[ranked[TOP_K - 1]]
        ),
    })

    metrics.append(result)

    predictions.append(pd.DataFrame({
        "model": name,
        "subject_id": val.subject_id.to_numpy(),
        "hadm_id": val.hadm_id.to_numpy(),
        TARGET: y_val,
        "risk_probability": p,
        "selected_top20": selected,
    }))

    print(f"\n[{name}]")

    print(pd.DataFrame([result])[
        [
            "n_features",
            "AUROC",
            "AUPRC",
            "Brier_Score",
            "Precision@20",
            "Recall@20",
            "Captured@20",
        ]
    ].to_string(index=False))


# 5. B0: 기존 A2 예측 결과 재사용
reference = pd.read_csv(
    REF / "predictions.csv"
)

reference = reference.loc[
    reference.model.eq("A2")
].copy()

assert len(reference) == 1153
assert not reference.duplicated(KEYS).any()

aligned = val[KEYS + [TARGET]].merge(
    reference[
        KEYS + [
            TARGET,
            "risk_probability",
            "selected_top20"
        ]
    ],
    on=KEYS,
    how="left",
    suffixes=("", "_ref"),
    validate="one_to_one",
)

assert aligned[TARGET].eq(
    aligned[f"{TARGET}_ref"]
).all()

p_base = aligned.risk_probability.to_numpy()

record_result("B0", p_base, features)

assert np.array_equal(
    predictions[0]["selected_top20"].to_numpy(),
    aligned["selected_top20"].to_numpy()
)

ref_metrics = pd.read_csv(
    REF / "metrics.csv"
)

ref_metrics = ref_metrics.loc[
    ref_metrics.model.eq("A2")
].iloc[0]

for col in [
    "AUROC",
    "AUPRC",
    "Brier_Score",
    "Precision@20",
    "Recall@20",
    "Captured@20",
]:
    print(
        f"{col}: "
        f"current={metrics[0][col]:.15f}, "
        f"reference={ref_metrics[col]:.15f}, "
        f"diff={abs(metrics[0][col] - ref_metrics[col]):.15e}"
    )

    assert np.isclose(
        metrics[0][col],
        ref_metrics[col],
        rtol=1e-10,
        atol=1e-7 if col == "Brier_Score" else 1e-10,
    ), col

print("B0 reproduction PASS")


# 6. B1~B3 독립 제거 실험
for name, removed in EXPERIMENTS.items():

    assert set(removed).issubset(features)

    selected_features = [
        col for col in features
        if col not in removed
    ]

    assert len(selected_features) == (
        EXPECTED_FEATURES[name]
    )

    feature_sets[name] = selected_features

    print(f"\n[Training {name}]")
    print("Removed:", removed)
    print("Features:", len(selected_features))

    clf = TabPFNClassifier(**MODEL_CONFIG)

    clf.fit(
        X_train[selected_features],
        y_train
    )

    p = clf.predict_proba(
        X_val[selected_features]
    )[:, list(clf.classes_).index(1)]

    record_result(
        name,
        p,
        selected_features
    )

    del clf
    torch.cuda.empty_cache()


# 7. B0 대비 성능 차이
metrics_df = pd.DataFrame(metrics)

predictions_df = pd.concat(
    predictions,
    ignore_index=True
)

COMPARE_COLS = [
    "AUROC",
    "AUPRC",
    "Brier_Score",
    "Precision@20",
    "Recall@20",
    "Captured@20",
]

base_metrics = metrics_df.loc[
    metrics_df.model.eq("B0")
].iloc[0]

delta_df = metrics_df[
    ["model", "n_features"]
].copy()

for col in COMPARE_COLS:
    delta_df[f"delta_{col}"] = (
        metrics_df[col] - base_metrics[col]
    )


# 8. 품질 검증
assert len(metrics_df) == 4
assert len(predictions_df) == 4612

assert not predictions_df.duplicated(
    ["model"] + KEYS
).any()

assert predictions_df.groupby(
    "model"
).selected_top20.sum().eq(TOP_K).all()

assert predictions_df.groupby(
    "model"
)[TARGET].sum().eq(288).all()


# 9. 저장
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

delta_df.to_csv(
    OUT / "delta_vs_baseline.csv",
    index=False,
    mode="x",
)

(OUT / "run_config.json").write_text(
    json.dumps({
        "reference": "A2",
        "tabpfn_version": tabpfn.__version__,
        "torch_version": torch.__version__,
        "model_config": MODEL_CONFIG,
        "feature_sets": feature_sets,
        "removed_features": EXPERIMENTS,
        "top_k": TOP_K,
        "test_used": False,
    }, indent=2),
    encoding="utf-8",
)

print("\n[Final comparison]")

print(metrics_df[
    ["model", "n_features"] + COMPARE_COLS
].round(4).to_string(index=False))

print("\n[Delta vs B0]")
print(delta_df.round(6).to_string(index=False))

print("\n[Validation PASS]")
print("Output:", OUT)
