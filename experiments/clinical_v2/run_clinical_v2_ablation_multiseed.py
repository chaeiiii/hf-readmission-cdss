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


# 1. 경로 및 설정
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/hf_clinical_v2_cutoff.csv"
BASE = ROOT / "data/processed/hf_baseline_merged.csv"

REF = ROOT / "results/clinical_v2/ablation_combined"
OUT = ROOT / "results/clinical_v2/ablation_multiseed"

KEYS = ["subject_id", "hadm_id"]

MODELS = ["B0", "B3", "B4"]
NEW_SEEDS = [43, 44]
SEEDS = [42, 43, 44]

if OUT.exists():
    raise FileExistsError(OUT)

assert torch.cuda.is_available()

config = json.loads(
    (REF / "run_config.json").read_text(
        encoding="utf-8"
    )
)

MODEL_CONFIG = config["model_config"]
TOP_K = config["top_k"]
FEATURE_SETS = config["feature_sets"]

assert config["tabpfn_version"] == tabpfn.__version__
assert config["torch_version"] == torch.__version__

assert MODEL_CONFIG["random_state"] == 42
assert TOP_K == 231

print("TabPFN:", tabpfn.__version__)
print("GPU:", torch.cuda.get_device_name(0))


# 2. 데이터 로드 및 정렬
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


# 3. 기존 전처리 및 변수 구성
X_train, features = make_features(train, "M4")
X_val, val_features = make_features(val, "M4")

assert features == val_features
assert features == FEATURE_SETS["B0"]

EXPECTED = {
    "B0": 54,
    "B3": 50,
    "B4": 49
}

for model in MODELS:

    cols = FEATURE_SETS[model]

    assert len(cols) == EXPECTED[model]
    assert set(cols).issubset(features)

print("\n[Input validation PASS]")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)


# 4. 평가 및 결과 기록
metrics = []
predictions = []


def record(model, seed, p):

    # 모든 Seed에서 동일한 자료형으로 평가
    p = np.asarray(p, dtype=np.float64)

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

    result = evaluate(y_val, p, model)

    result.update({
        "model": model,
        "seed": seed,
        "n_features": len(FEATURE_SETS[model]),
        "Selected@20": TOP_K,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / y_val.sum(),
        "Captured@20": captured,
    })

    metrics.append(result)

    predictions.append(pd.DataFrame({
        "model": model,
        "seed": seed,
        "subject_id": val.subject_id.to_numpy(),
        "hadm_id": val.hadm_id.to_numpy(),
        TARGET: y_val,
        "risk_probability": p,
        "selected_top20": selected,
    }))

    print(f"\n[{model} | Seed {seed}]")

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

    return selected


# 5. Seed 42 기존 결과 재사용
old_pred = pd.read_csv(REF / "predictions.csv")
old_metrics = pd.read_csv(REF / "metrics.csv")

METRIC_COLS = [
    "AUROC",
    "AUPRC",
    "Brier_Score",
    "Precision@20",
    "Recall@20",
    "Captured@20",
]

for model in MODELS:

    previous = old_pred.loc[
        old_pred.model.eq(model)
    ].copy()

    assert len(previous) == 1153
    assert not previous.duplicated(KEYS).any()

    aligned = val[KEYS + [TARGET]].merge(
        previous[
            KEYS + [
                TARGET,
                "risk_probability",
                "selected_top20"
            ]
        ],
        on=KEYS,
        how="outer",
        indicator=True,
        suffixes=("", "_ref"),
        validate="one_to_one"
    )

    assert len(aligned) == 1153
    assert aligned["_merge"].eq("both").all()

    assert aligned[TARGET].eq(
        aligned[f"{TARGET}_ref"]
    ).all()

    # 수정: 기존 Validation 행 순서로 재정렬
    aligned = (
        aligned.set_index(KEYS)
        .reindex(pd.MultiIndex.from_frame(val[KEYS]))
        .reset_index()
    )

    # 재정렬 후 연결 키 검증
    assert aligned[KEYS].equals(val[KEYS])

    # 재정렬 후 라벨 검증
    assert aligned[TARGET].eq(
        aligned[f"{TARGET}_ref"]
    ).all()

    assert aligned[TARGET].equals(val[TARGET])

    # 예측값 및 선정 정보 검증
    assert aligned["risk_probability"].notna().all()

    assert aligned["selected_top20"].isin(
        [True, False]
    ).all()

    print(f"\n[{model} Seed 42 alignment PASS]")

    selected = record(
        model,
        42,
        aligned.risk_probability.to_numpy()
    )

    assert np.array_equal(
        selected,
        aligned.selected_top20.to_numpy()
    )

    ref = old_metrics.loc[
        old_metrics.model.eq(model)
    ].iloc[0]

    for col in METRIC_COLS:

        tolerance = (
            1e-7 if col == "Brier_Score"
            else 1e-10
        )

        assert np.isclose(
            metrics[-1][col],
            ref[col],
            rtol=1e-10,
            atol=tolerance
        ), (model, col)

print("\n[Seed 42 reproduction PASS]")


# 6. Seed 43·44 추가 학습
for seed in NEW_SEEDS:

    for model in MODELS:

        cols = FEATURE_SETS[model]

        current_config = {
            **MODEL_CONFIG,
            "random_state": seed,
        }

        print(
            f"\n[Training {model}, "
            f"seed={seed}, features={len(cols)}]",
            flush=True
        )

        clf = TabPFNClassifier(
            **current_config
        )

        clf.fit(
            X_train[cols],
            y_train
        )

        p = clf.predict_proba(
            X_val[cols]
        )[:, list(clf.classes_).index(1)]

        record(model, seed, p)

        del clf
        torch.cuda.empty_cache()


# 7. 결과 통합 및 검증
metrics_df = pd.DataFrame(metrics)

predictions_df = pd.concat(
    predictions,
    ignore_index=True
)

assert len(metrics_df) == 9
assert len(predictions_df) == 10377

assert not predictions_df.duplicated(
    ["model", "seed"] + KEYS
).any()

assert predictions_df.groupby(
    ["model", "seed"]
).size().eq(1153).all()

assert predictions_df.groupby(
    ["model", "seed"]
).selected_top20.sum().eq(TOP_K).all()

assert predictions_df.groupby(
    ["model", "seed"]
)[TARGET].sum().eq(288).all()

assert metrics_df.groupby(
    "model"
).seed.nunique().eq(3).all()


# 8. Seed별 평균 및 표준편차
summary = metrics_df.groupby(
    "model"
)[METRIC_COLS].agg(["mean", "std", "min", "max"])

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()


# 9. 동일 Seed의 B0 대비 성능 차이
reference = metrics_df.loc[
    metrics_df.model.eq("B0"),
    ["seed"] + METRIC_COLS
]

paired = metrics_df.merge(
    reference,
    on="seed",
    suffixes=("", "_base"),
    validate="many_to_one"
)

delta = paired[
    ["model", "seed"]
].copy()

for col in METRIC_COLS:

    delta[f"delta_{col}"] = (
        paired[col] - paired[f"{col}_base"]
    )

delta_cols = [
    f"delta_{col}"
    for col in METRIC_COLS
]

delta_summary = delta.groupby(
    "model"
)[delta_cols].agg(["mean", "std"])

delta_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in delta_summary.columns
]

delta_summary = delta_summary.reset_index()


# 10. Seed별 개선 횟수
wins = []

for model in ["B3", "B4"]:

    part = delta.loc[
        delta.model.eq(model)
    ]

    for col in METRIC_COLS:

        values = part[f"delta_{col}"]

        improved = (
            values.lt(0)
            if col == "Brier_Score"
            else values.gt(0)
        )

        worse = (
            values.gt(0)
            if col == "Brier_Score"
            else values.lt(0)
        )

        wins.append({
            "model": model,
            "metric": col,
            "improved_seeds": int(improved.sum()),
            "equal_seeds": int(values.eq(0).sum()),
            "worse_seeds": int(worse.sum()),
        })

wins_df = pd.DataFrame(wins)


# 11. 저장
OUT.mkdir(parents=True, exist_ok=False)

outputs = {
    "metrics_by_seed.csv": metrics_df,
    "predictions_by_seed.csv": predictions_df,
    "metrics_summary.csv": summary,
    "delta_by_seed.csv": delta,
    "delta_summary.csv": delta_summary,
    "improvement_counts.csv": wins_df,
}

for filename, frame in outputs.items():

    frame.to_csv(
        OUT / filename,
        index=False,
        mode="x"
    )

(OUT / "run_config.json").write_text(
    json.dumps({
        "model_config": MODEL_CONFIG,
        "models": MODELS,
        "seeds": SEEDS,
        "feature_sets": {
            m: FEATURE_SETS[m]
            for m in MODELS
        },
        "seed_42_reused": True,
        "tabpfn_version": tabpfn.__version__,
        "torch_version": torch.__version__,
        "top_k": TOP_K,
        "test_used": False,
    }, indent=2),
    encoding="utf-8"
)


# 12. 결과 출력
print("\n[Performance by seed]")

print(
    metrics_df[
        ["model", "seed"] + METRIC_COLS
    ].round(6).to_string(index=False)
)

print("\n[Mean performance]")

print(
    summary[
        ["model"] + [
            f"{c}_mean"
            for c in METRIC_COLS
        ]
    ].round(6).to_string(index=False)
)

print("\n[Standard deviation]")

print(
    summary[
        ["model"] + [
            f"{c}_std"
            for c in METRIC_COLS
        ]
    ].round(6).to_string(index=False)
)

print("\n[Delta vs B0 by seed]")
print(delta.round(6).to_string(index=False))

print("\n[Improvement counts]")
print(wins_df.to_string(index=False))

print("\n[Validation PASS]")
print("Output:", OUT)
