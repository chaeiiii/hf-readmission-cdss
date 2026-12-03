import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))

import hashlib
import json

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from run_tabpfn import make_features, TARGET

DATA = ROOT / "data/processed"
REF = ROOT / "results/clinical_v2/expanded"
G0_REF = ROOT / "results/clinical_v2/embedding_fusion_6h_01"
OUT = ROOT / "results/final_g0"

K = ["subject_id", "hadm_id"]
THRESHOLD = 0.30

cfg = json.loads((REF / "run_config.json").read_text())
gcfg = json.loads((G0_REF / "run_config.json").read_text())

params = cfg["model_config"]
base_cols = cfg["feature_sets"]["C0"]
features = cfg["feature_sets"]["C1"]

assert len(base_cols) == 49
assert len(features) == len(set(features)) == 63
assert features[:49] == base_cols
assert features == gcfg["feature_sets"]["G0"]
assert params == gcfg["model_config"]

assert cfg["cutoff_hours"] == 6
assert tabpfn.__version__ == cfg["tabpfn_version"]
assert torch.__version__ == cfg["torch_version"]
assert torch.cuda.is_available()

assert not OUT.exists(), f"Output already exists: {OUT}"

# 1. 기존 데이터 동일성 확인
source = DATA / "hf_clinical_v2_expanded_cutoff.csv"

assert hashlib.sha256(
    source.read_bytes()
).hexdigest() == gcfg["clinical_sha256"]

df = pd.read_csv(source)

df = df.loc[
    df.cutoff_hours.eq(6)
    & df.eligible
    & df.split.isin(["train", "validation"])
].copy()

assert not df.duplicated(K).any()

order = pd.read_csv(
    DATA / "hf_baseline_merged.csv",
    usecols=K,
)

split = pd.read_csv(
    DATA / "hf_split_index.csv",
    usecols=K + ["split"],
)

df = order.merge(
    df, on=K, sort=False, validate="one_to_one"
).merge(
    split,
    on=K,
    validate="one_to_one",
    suffixes=("", "_check"),
)

assert df.split.equals(df.split_check)

train = df[df.split.eq("train")].reset_index(drop=True)
val = df[df.split.eq("validation")].reset_index(drop=True)

assert (len(train), len(val)) == (5698, 1153)
assert set(train.subject_id).isdisjoint(val.subject_id)

# 2. 기존 G0 입력 전처리 재현
def design(frame):
    m4, _ = make_features(frame, "M4")
    x = m4[base_cols].copy()

    for col in features[len(base_cols):]:
        x[col] = pd.to_numeric(frame[col], errors="raise")

    assert x.columns.tolist() == features
    assert not np.isinf(
        x.select_dtypes("number").to_numpy()
    ).any()

    return x

xt = design(train)
xv = design(val)

assert train[TARGET].isin([0, 1]).all()
assert val[TARGET].isin([0, 1]).all()

yt = train[TARGET].astype(int).to_numpy()
yv = val[TARGET].astype(int).to_numpy()

assert (yt.sum(), yv.sum()) == (1445, 288)

old = pd.read_csv(
    G0_REF / "G0_validation_predictions.csv"
)

ref = val[K + [TARGET]].merge(
    old,
    on=K + [TARGET],
    how="left",
    validate="one_to_one",
)

assert len(ref) == len(old) == 1153
assert ref.risk_probability.notna().all()

p_old = ref.risk_probability.to_numpy()

print("[Input validation] PASS", flush=True)

# 3. G0 재학습
print("[Training G0]", flush=True)

clf = TabPFNClassifier(**params)
clf.fit(xt, yt)

def predict(model):
    p = model.predict_proba(xv)[
        :, list(model.classes_).index(1)
    ]

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    return p

p = predict(clf)

# 4. 기존 Validation 예측 재현성
def top20(prob):
    rank = np.lexsort((val.hadm_id.to_numpy(), -prob))
    mask = np.zeros(len(prob), dtype=bool)
    mask[rank[:231]] = True
    return mask

def metrics(prob):
    selected = prob >= THRESHOLD

    return {
        "AUROC": roc_auc_score(yv, prob),
        "AUPRC": average_precision_score(yv, prob),
        "Brier": brier_score_loss(yv, prob),
        "Captured@20": int(yv[top20(prob)].sum()),
        "Selected@0.30": int(selected.sum()),
        "Captured@0.30": int(yv[selected].sum()),
    }

diff = np.abs(p - p_old)

print("\n[Validation reproduction]")
print("MAE:", diff.mean())
print("Max absolute difference:", diff.max())
print("Original:", metrics(p_old))
print("Reproduced:", metrics(p))

assert np.allclose(p, p_old, rtol=0, atol=1e-6)
assert np.array_equal(top20(p), top20(p_old))
assert np.array_equal(
    p >= THRESHOLD, p_old >= THRESHOLD
)

print("[Validation reproduction] PASS", flush=True)

# 5. 모델 저장
OUT.mkdir(parents=True, exist_ok=False)

model_path = OUT / "G0.tabpfn_fit"
clf.save_fit_state(model_path)

# 6. 저장된 모델 복원 및 예측 검증
del clf
torch.cuda.empty_cache()

loaded = TabPFNClassifier.load_from_fit_state(
    model_path, device=params["device"]
)

p_reload = predict(loaded)

reload_diff = np.abs(p_reload - p)

print("\n[Reload verification]")
print("MAE:", reload_diff.mean())
print("Max absolute difference:", reload_diff.max())

assert np.allclose(p_reload, p, rtol=0, atol=1e-6)
assert np.array_equal(top20(p_reload), top20(p))
assert np.array_equal(
    p_reload >= THRESHOLD, p >= THRESHOLD
)

print("[Reload verification] PASS")

# 7. 모델 설정 및 검증 결과 저장
final_config = {
    "model": "G0",
    "algorithm": "TabPFN",
    "features": features,
    "n_features": len(features),
    "model_config": params,
    "threshold": THRESHOLD,
    "cutoff_hours": 6,
    "train_n": len(train),
    "validation_n": len(val),
    "tabpfn_version": tabpfn.__version__,
    "torch_version": torch.__version__,
    "calibration": "none",
    "clinical_sha256": gcfg["clinical_sha256"],
    "validation_reproduction_max_diff": float(diff.max()),
    "reload_max_diff": float(reload_diff.max()),
    "validation_metrics": metrics(p),
    "test_evaluated": False,
}

(OUT / "run_config.json").write_text(
    json.dumps(final_config, indent=2)
)

print("\n[Final G0 model saved]")
print(model_path)
print("[ALL CHECKS] PASS")
