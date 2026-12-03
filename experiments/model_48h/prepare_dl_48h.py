
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
STRUCT = ROOT / "results/structured_48h_fp32_01"
OUT = ROOT / "results/deep_learning/comparison_48h_01"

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


# Train-only preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )),
        ("scaler", StandardScaler())
    ]), numeric),

    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), categorical)
])

X_train = preprocessor.fit_transform(xt).astype(np.float32)
X_val = preprocessor.transform(xv).astype(np.float32)

assert X_train.shape[0] == 4540
assert X_val.shape[0] == 926
assert X_train.shape[1] == X_val.shape[1]

assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

OUT.mkdir(parents=True, exist_ok=False)

joblib.dump({
    "preprocessor": preprocessor,
    "features": features,
    "numeric_features": numeric,
    "categorical_features": categorical
}, OUT / "dl_preprocessor_48h.joblib")

np.savez_compressed(
    OUT / "dl_inputs_48h.npz",
    X_train=X_train,
    X_val=X_val,
    y_train=yt,
    y_val=yv
)

val[K + [TARGET]].to_csv(
    OUT / "validation_index.csv",
    index=False
)

config = {
    "cutoff_hours": 48,
    "feature_set": "S5",
    "raw_features": len(features),
    "input_dim": X_train.shape[1],
    "train_n": len(X_train),
    "validation_n": len(X_val),
    "numeric_features": numeric,
    "categorical_features": categorical,
    "fit_preprocessor_on": "train",
    "test_evaluated": False
}

(OUT / "preprocessing_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[DL preprocessing]")
print("Raw features:", len(features))
print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Train positives:", yt.sum())
print("Validation positives:", yv.sum())
print("Saved:", OUT)
print("[ALL CHECKS] PASS")
