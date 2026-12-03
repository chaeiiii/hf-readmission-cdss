import gc
import json
import time
import hashlib
import math

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/hf_clinical_master_48h.parquet"
REF = ROOT / "results/clinical_v2"
G0 = ROOT / "results/g0_48h_candidate_fp32"
OUT = REF / "comparison_48h_fp32_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

assert not OUT.exists(), f"Output already exists: {OUT}"
assert torch.cuda.is_available()

# 1. 기존 설정 및 변수 명세
gcfg = json.loads((G0 / "run_config.json").read_text())
params = gcfg["model_config"].copy()
g0_features = gcfg["features"]

experiments = {}
seen = {tuple(g0_features): "G0"}
duplicates = []

for group in ["ablation_combined", "expanded", "combination"]:
    cfg = json.loads(
        (REF / group / "run_config.json").read_text()
    )

    for name, cols in cfg["feature_sets"].items():
        key = tuple(cols)
        model_name = f"{group}__{name}"

        assert len(cols) == len(set(cols))

        if key in seen:
            duplicates.append({
                "model": model_name,
                "same_as": seen[key],
            })
            continue

        experiments[model_name] = cols
        seen[key] = model_name

# 2. 데이터 로딩
df = pd.read_parquet(DATA)

train = df[df.split.eq("train")].reset_index(drop=True)
val = df[df.split.eq("validation")].reset_index(drop=True)

assert (len(train), len(val)) == (4540, 926)
assert set(train.subject_id).isdisjoint(val.subject_id)
assert not train.duplicated(K).any()
assert not val.duplicated(K).any()

yt = train[TARGET].astype(int).to_numpy()
yv = val[TARGET].astype(int).to_numpy()

assert (yt.sum(), yv.sum()) == (1192, 248)

required = set().union(*experiments.values(), g0_features)
assert required.issubset(df.columns)

del df

# 3. 전처리
def design(frame, cols):
    x = frame[cols].copy()

    for col in cols:
        values = x[col]

        # 이미 전처리된 G0 변수 유지
        if col in g0_features:
            continue

        # 확장 동반질환
        if (
            col.startswith("comorbidity_v2_")
            or col == "comorbidity_count"
        ):
            x[col] = pd.to_numeric(
                values, errors="raise"
            ).mask(frame.has_prior_admission.eq(0), 0)

        # 범주형 입원 정보
        elif col in ["admission_type", "admission_location"]:
            x[col] = values.fillna("Unknown").astype(str)

        # 확장 이진 처방
        elif col.startswith("rx_") and not col.endswith(
            ("_duration_days", "_episode_count")
        ):
            assert values.dropna().isin([0, 1]).all(), col

            x[col] = values.map({
                0: "0", 1: "1"
            }).fillna("Unknown")

        # 기타 수치형 변수
        else:
            x[col] = pd.to_numeric(values, errors="raise")

    assert x.columns.tolist() == cols
    assert not np.isinf(
        x.select_dtypes("number").to_numpy(dtype=float)
    ).any()

    return x

# 4. 평가 함수
N_TOP = math.ceil(len(val) * 0.20)

def evaluate(p):
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    rank = np.lexsort((val.hadm_id.to_numpy(), -p))

    selected = np.zeros(len(p), dtype=bool)
    selected[rank[:N_TOP]] = True

    captured = int(yv[selected].sum())
    selected030 = p >= 0.30

    metrics = {
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Mean_probability": float(p.mean()),
        "Selected@20": N_TOP,
        "Captured@20": captured,
        "Precision@20": captured / N_TOP,
        "Recall@20": captured / yv.sum(),
        "Selected@0.30": int(selected030.sum()),
        "Captured@0.30": int(yv[selected030].sum()),
    }

    return metrics, selected

# 5. 기존 G0 결과 재사용
old = pd.read_csv(G0 / "validation_predictions.csv")

aligned = val[K + [TARGET]].merge(
    old, on=K, how="left", validate="one_to_one"
)

assert len(aligned) == 926
assert aligned["label"].eq(aligned[TARGET]).all()
assert aligned.risk_probability.notna().all()

p0 = aligned.risk_probability.to_numpy()
m0, s0 = evaluate(p0)

assert m0["Captured@20"] == 82

# 6. 결과 저장 준비
OUT.mkdir(parents=True, exist_ok=False)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

config = {
    "cutoff_hours": 48,
    "train_n": len(train),
    "validation_n": len(val),
    "model_config": params,
    "feature_sets": {"G0": g0_features, **experiments},
    "duplicates": duplicates,
    "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
    "tabpfn_version": tabpfn.__version__,
    "torch_version": torch.__version__,
    "test_evaluated": False,
    "calibration": "none",
    "top_k": N_TOP,
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

results = [{
    "model": "G0",
    "n_features": len(g0_features),
    **m0,
}]

def save_metrics():
    pd.DataFrame(results).to_csv(
        OUT / "validation_metrics.csv", index=False
    )

def save_predictions(name, p, selected):
    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = selected
    pred["selected_030"] = p >= 0.30

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

save_metrics()
save_predictions("G0", p0, s0)

print("[Input validation] PASS", flush=True)
print("New models:", len(experiments), flush=True)
print("Duplicates:", duplicates, flush=True)

# 7. 모델별 학습
for i, (name, cols) in enumerate(experiments.items(), 1):
    print(
        f"\n[{i}/{len(experiments)}] "
        f"{name} | features={len(cols)}",
        flush=True
    )

    start = time.perf_counter()

    xt = design(train, cols)
    xv = design(val, cols)

    torch.cuda.reset_peak_memory_stats()

    clf = TabPFNClassifier(**{**params, "inference_precision": torch.float32})
    clf.fit(xt, yt)

    p = clf.predict_proba(xv)[
        :, list(clf.classes_).index(1)
    ]

    metrics, selected = evaluate(p)

    clf.save_fit_state(
        OUT / "models" / f"{name}.tabpfn_fit"
    )

    results.append({
        "model": name,
        "n_features": len(cols),
        **metrics,
        "seconds": time.perf_counter() - start,
        "peak_gpu_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
    })

    save_predictions(name, p, selected)
    save_metrics()

    print(metrics, flush=True)

    del clf, xt, xv
    gc.collect()
    torch.cuda.empty_cache()

# 8. 최종 비교
result = pd.DataFrame(results).sort_values(
    ["Captured@20", "AUPRC", "AUROC"],
    ascending=False
)

print("\n[Final Clinical Comparison]")
print(result.round(4).to_string(index=False))
print("\nSaved:", OUT)
print("[ALL MODELS COMPLETED]")
