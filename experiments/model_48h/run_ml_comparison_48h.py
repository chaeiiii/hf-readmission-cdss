from pathlib import Path
from importlib.metadata import version
import ast
import json
import time

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import joblib

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
STRUCT = ROOT / "results/structured_48h_fp32_01"
OUT = ROOT / "results/ml_comparison_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

SEED = 42
N_JOBS = 4
TOP_K = 186

assert not OUT.exists(), OUT

# 1. Reuse S5 feature configuration
cfg = json.loads(
    (STRUCT / "run_config.json").read_text()
)

features = cfg["feature_sets"]["S5"]
g0 = cfg["feature_sets"]["G0"]

added = [c for c in features if c not in g0]

assert len(features) == 72

# 2. Load existing data
clinical = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet"
)

structured = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

df = clinical.merge(
    structured[K + added],
    on=K,
    how="left",
    validate="one_to_one"
)

train = df[df.split.eq("train")].reset_index(drop=True)
val = df[df.split.eq("validation")].reset_index(drop=True)

assert (len(train), len(val)) == (4540, 926)
assert set(train.subject_id).isdisjoint(val.subject_id)

yt = train[TARGET].to_numpy(dtype=int)
yv = val[TARGET].to_numpy(dtype=int)

assert (yt.sum(), yv.sum()) == (1192, 248)

# 3. Reuse S5 input preprocessing
script = ROOT / "experiments/model_48h/train_structured_48h.py"
tree = ast.parse(script.read_text())

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "design"
]

assert len(nodes) == 1

namespace = {
    "pd": pd,
    "np": np,
    "categorical": [
        c for c in added if c.startswith("ecg_")
    ],
    "numeric": [
        c for c in added if not c.startswith("ecg_")
    ]
}

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(script),
        "exec"
    ),
    namespace
)

design = namespace["design"]

xt = design(train, features)
xv = design(val, features)

assert xt.columns.tolist() == features
assert xv.columns.tolist() == features

categorical = [
    c for c in features
    if not pd.api.types.is_numeric_dtype(xt[c])
    or pd.api.types.is_bool_dtype(xt[c])
]

numeric = [
    c for c in features if c not in categorical
]

for frame in [xt, xv]:
    for c in categorical:
        frame[c] = (
            frame[c].astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

    for c in numeric:
        frame[c] = pd.to_numeric(
            frame[c], errors="raise"
        ).astype(float)

print("[Input validation] PASS")
print("Train:", xt.shape)
print("Validation:", xv.shape)
print("Numeric:", len(numeric))
print("Categorical:", len(categorical))
print("Categorical features:", categorical)

# 4. Model-specific preprocessing
def preprocess(scale=False, impute=True):
    numeric_steps = []

    if impute:
        numeric_steps.append((
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ))

    if scale:
        numeric_steps.append((
            "scaler", StandardScaler()
        ))

    num_transformer = (
        Pipeline(numeric_steps)
        if numeric_steps else "passthrough"
    )

    return ColumnTransformer([
        ("num", num_transformer, numeric),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical),
    ])

# 5. Fixed screening configurations
models = {
    "LogisticRegression": Pipeline([
        ("preprocess", preprocess(scale=True)),
        ("model", LogisticRegression(
            C=1.0,
            max_iter=3000,
            random_state=SEED
        ))
    ]),

    "RandomForest": Pipeline([
        ("preprocess", preprocess()),
        ("model", RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=N_JOBS
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocess", preprocess(impute=False)),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=N_JOBS
        ))
    ]),

    "LightGBM": Pipeline([
        ("preprocess", preprocess(impute=False)),
        ("model", LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=-1
        ))
    ]),

    "CatBoost": CatBoostClassifier(
        iterations=500,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        random_seed=SEED,
        task_type="CPU",
        thread_count=N_JOBS,
        verbose=False,
        allow_writing_files=False,
        cat_features=categorical
    )
}

# 6. Load existing TabPFN prediction
old = pd.read_csv(
    STRUCT / "predictions/S5.csv"
)

aligned = val[K + [TARGET]].merge(
    old[K + ["label", "risk_probability"]],
    on=K,
    how="left",
    validate="one_to_one"
)

assert aligned.label.eq(aligned[TARGET]).all()

p0 = aligned.risk_probability.to_numpy()

def select(p):
    order = np.lexsort((
        val.hadm_id.to_numpy(), -p
    ))

    selected = np.zeros(len(p), dtype=bool)
    selected[order[:TOP_K]] = True

    return selected

assert yv[select(p0)].sum() == 86

# 7. Output
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

results = []

def evaluate(name, p, seconds=None):
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    selected = select(p)
    captured = int(yv[selected].sum())

    baseline = select(p0)

    gained = int(yv[selected & ~baseline].sum())
    lost = int(yv[baseline & ~selected].sum())

    assert gained - lost == captured - 86

    metrics = {
        "model": name,
        "n_raw_features": len(features),
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Mean_probability": float(p.mean()),
        "Captured@20": captured,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / yv.sum(),
        "Selected@0.30": int((p >= 0.30).sum()),
        "Captured@0.30": int(yv[p >= 0.30].sum()),
        "Overlap_with_TabPFN": int(
            (selected & baseline).sum()
        ),
        "Gained_readmissions": gained,
        "Lost_readmissions": lost,
        "seconds": seconds
    }

    results.append(metrics)

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUT / "validation_metrics.csv",
        index=False
    )

    print(metrics, flush=True)

# 8. Save baseline
evaluate("TabPFN", p0)

# 9. Train ML models
for i, (name, model) in enumerate(models.items(), 1):
    print(f"\n[{i}/5] Training {name}", flush=True)

    start = time.perf_counter()

    model.fit(xt, yt)

    p = model.predict_proba(xv)[
        :, list(model.classes_).index(1)
    ]

    if name == "CatBoost":
        model.save_model(
            str(OUT / "models/CatBoost.cbm")
        )
    else:
        joblib.dump(
            model,
            OUT / "models" / f"{name}.joblib"
        )

    evaluate(
        name, p,
        time.perf_counter() - start
    )

# 10. Final comparison
result = pd.DataFrame(results).sort_values(
    ["Captured@20", "AUPRC", "AUROC"],
    ascending=False
)

print("\n[Final ML comparison]")
print(result.round(4).to_string(index=False))

config = {
    "cutoff_hours": 48,
    "feature_set": "S5",
    "features": features,
    "categorical_features": categorical,
    "numeric_features": numeric,
    "train_n": len(train),
    "validation_n": len(val),
    "top_k": TOP_K,
    "seed": SEED,
    "cpu_threads": N_JOBS,
    "model_parameters": {
        name: model.get_params()
        for name, model in models.items()
    },
    "versions": {
        pkg: version(pkg)
        for pkg in [
            "scikit-learn",
            "xgboost",
            "lightgbm",
            "catboost"
        ]
    },
    "hyperparameter_tuning": False,
    "test_evaluated": False,
    "calibration": "none"
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2, default=str)
)

print("\nSaved:", OUT)
print("[ALL MODELS COMPLETED]")
