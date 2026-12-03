import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import json
import gc

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_tabpfn import make_features, evaluate, TARGET

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RESULT = ROOT / "results/clinical_v2"

OUT = RESULT / "expanded_multiseed"

assert not OUT.exists()
assert torch.cuda.is_available()

KEYS = ["subject_id", "hadm_id"]

MODELS = ["C0", "C1", "C8-a", "C8-c", "C8-d"]
SEEDS = [43, 44]

# 1. 기존 실험 설정
expanded = RESULT / "expanded"
combination = RESULT / "combination"

cfg1 = json.loads(
    (expanded / "run_config.json").read_text()
)

cfg2 = json.loads(
    (combination / "run_config.json").read_text()
)

feature_sets = {
    **cfg1["feature_sets"],
    **cfg2["feature_sets"]
}

MODEL_CONFIG = cfg1["model_config"]
TOP_K = cfg1["top_k"]

assert MODEL_CONFIG == cfg2["model_config"]
assert MODEL_CONFIG["random_state"] == 42
assert TOP_K == 231


# 2. 데이터 로드
df = pd.read_csv(
    DATA / "hf_clinical_v2_expanded_cutoff.csv"
)

df = df.loc[
    df.cutoff_hours.eq(6)
    & df.eligible
    & df.split.isin(["train", "validation"])
].copy()

baseline = pd.read_csv(
    DATA / "hf_baseline_merged.csv",
    usecols=KEYS
)

order = {
    hadm: i
    for i, hadm in enumerate(baseline.hadm_id)
}

df["_order"] = df.hadm_id.map(order)

assert df["_order"].notna().all()
assert not df.duplicated(KEYS).any()

df = df.sort_values("_order")

train = df.loc[
    df.split.eq("train")
].reset_index(drop=True)

val = df.loc[
    df.split.eq("validation")
].reset_index(drop=True)

assert len(train) == 5698
assert len(val) == 1153

y_train = train[TARGET].astype(int).to_numpy()
y_val = val[TARGET].astype(int).to_numpy()

assert y_train.sum() == 1445
assert y_val.sum() == 288


# 3. 입력 전처리
Xtr_base, _ = make_features(train, "M4")
Xva_base, _ = make_features(val, "M4")

B4 = feature_sets["C0"]

def build_input(frame, base, model):

    cols = feature_sets[model]
    X = base[B4].copy()

    for col in cols:

        if col in X.columns:
            continue

        if col in ["admission_type", "admission_location"]:
            X[col] = (
                frame[col].fillna("Unknown").astype(str)
            )

        else:
            X[col] = pd.to_numeric(
                frame[col], errors="raise"
            )

    return X[cols]


# 4. Seed 42 결과 재사용
metrics_rows = []
prediction_rows = []

for model in MODELS:

    ref = expanded if model in ["C0", "C1"] else combination

    m = pd.read_csv(ref / "metrics.csv")
    p = pd.read_csv(ref / "predictions.csv")

    m = m.loc[m.model.eq(model)].copy()
    p = p.loc[p.model.eq(model)].copy()

    assert len(m) == 1
    assert len(p) == 1153

    check = val[KEYS + [TARGET]].merge(
        p,
        on=KEYS + [TARGET],
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert check["_merge"].eq("both").all()
    assert p.selected_top20.sum() == TOP_K

    m["seed"] = 42
    p["seed"] = 42

    metrics_rows.extend(m.to_dict("records"))
    prediction_rows.append(p)

print("[Seed 42 reuse PASS]")


# 5. 신규 학습
OUT.mkdir(parents=True, exist_ok=False)

def save_results():

    pd.DataFrame(metrics_rows).to_csv(
        OUT / "metrics.csv",
        index=False
    )

    pd.concat(
        prediction_rows,
        ignore_index=True
    ).to_csv(
        OUT / "predictions.csv",
        index=False
    )

save_results()

for model in MODELS:

    Xtr = build_input(train, Xtr_base, model)
    Xva = build_input(val, Xva_base, model)

    assert Xtr.columns.tolist() == feature_sets[model]
    assert Xtr.columns.tolist() == Xva.columns.tolist()

    for seed in SEEDS:

        print(
            f"\n[Training {model}, seed={seed}]",
            flush=True
        )

        params = {
            **MODEL_CONFIG,
            "random_state": seed
        }

        clf = TabPFNClassifier(**params)
        clf.fit(Xtr, y_train)

        p = clf.predict_proba(Xva)[
            :, list(clf.classes_).index(1)
        ]

        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        ranked = np.lexsort((
            val.hadm_id.to_numpy(),
            -p
        ))

        selected = np.zeros(len(p), dtype=bool)
        selected[ranked[:TOP_K]] = True

        captured = int(y_val[selected].sum())

        m = evaluate(y_val, p, model)

        m.update({
            "model": model,
            "seed": seed,
            "n_features": Xtr.shape[1],
            "Selected@20": TOP_K,
            "Precision@20": captured / TOP_K,
            "Recall@20": captured / y_val.sum(),
            "Captured@20": captured,
            "Threshold@20": float(
                p[ranked[TOP_K - 1]]
            )
        })

        metrics_rows.append(m)

        prediction_rows.append(
            pd.DataFrame({
                "model": model,
                "seed": seed,
                "subject_id": val.subject_id,
                "hadm_id": val.hadm_id,
                TARGET: y_val,
                "risk_probability": p,
                "selected_top20": selected
            })
        )

        save_results()

        print(pd.DataFrame([m]).to_string(index=False))

        del clf
        gc.collect()
        torch.cuda.empty_cache()


# 6. 결과 검증 및 비교
metrics = pd.DataFrame(metrics_rows)

predictions = pd.concat(
    prediction_rows,
    ignore_index=True
)

assert len(metrics) == 15
assert len(predictions) == 15 * 1153

assert not predictions.duplicated(
    ["model", "seed"] + KEYS
).any()

assert predictions.groupby(
    ["model", "seed"]
).selected_top20.sum().eq(TOP_K).all()

COLS = [
    "AUROC", "AUPRC", "Brier_Score",
    "Precision@20", "Recall@20", "Captured@20"
]

summary = metrics.groupby("model")[COLS].agg(
    ["mean", "std"]
)

summary.columns = [
    f"{a}_{b}" for a, b in summary.columns
]

summary = summary.reindex(MODELS)

summary.to_csv(OUT / "summary.csv")

print("\n[Multi-seed summary]")
print(summary.round(6).to_string())


# 7. 입원 이력별 포착 수
predictions = predictions.merge(
    val[KEYS + ["prior_admission_count_365d"]],
    on=KEYS,
    how="left",
    validate="many_to_one"
)

predictions["group"] = pd.cut(
    predictions.prior_admission_count_365d,
    bins=[-1, 0, 2, 5, np.inf],
    labels=["0", "1-2", "3-5", "6+"]
)

predictions["captured"] = (
    predictions[TARGET]
    * predictions.selected_top20
)

subgroups = predictions.groupby(
    ["model", "seed", "group"],
    observed=True
).captured.sum().reset_index()

subgroups.to_csv(
    OUT / "subgroup_metrics.csv",
    index=False
)

print("\n[Mean captured by prior admissions]")
print(
    subgroups.groupby(
        ["model", "group"],
        observed=True
    ).captured.mean().unstack()
    .reindex(MODELS)
    .round(2).to_string()
)

(OUT / "run_config.json").write_text(
    json.dumps({
        "models": MODELS,
        "seeds": [42, 43, 44],
        "model_config": MODEL_CONFIG,
        "top_k": TOP_K,
        "feature_sets": {
            m: feature_sets[m] for m in MODELS
        }
    }, indent=2)
)

print("\n[Multi-seed validation PASS]")
print("Output:", OUT)
