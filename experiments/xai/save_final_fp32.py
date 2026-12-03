import gc
import json
import hashlib

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier

from common import (
    ROOT,
    load_data,
    predict,
    metrics,
    top20,
)

OUT = ROOT / "results/final_g0_fp32"

assert not OUT.exists(), (
    f"Output already exists: {OUT}"
)

BENCHMARK = (
    ROOT / "results/xai"
    / "precision_comparison_20261202_094756"
    / "prediction_comparison.csv"
)

TOL = 1e-5

# 1. 데이터 및 설정 로딩
d = load_data()

xt, yt = d["xt"], d["yt"]
xv, yv = d["xv"], d["yv"]
val = d["val"]

params = d["params"].copy()
params["device"] = "cuda:0"
params["inference_precision"] = torch.float32

assert torch.cuda.device_count() == 1

ref = pd.read_csv(BENCHMARK)

assert len(ref) == len(xv)
assert np.array_equal(
    ref["val_position"].to_numpy(),
    np.arange(len(xv)),
)

np.testing.assert_allclose(
    ref["reference"].to_numpy(),
    d["p_ref"],
    atol=1e-6,
    rtol=0,
)

p_ref = ref["fp32"].to_numpy()

print("[Input validation] PASS")

# 2. FP32 입력 맥락 구성
print("\n[Preparing G0-FP32]", flush=True)

model = TabPFNClassifier(**params)
model.fit(xt, yt)

p = predict(model, xv)

def verify(actual, expected, name):
    diff = np.abs(actual - expected)

    print(f"\n[{name}]")
    print("MAE:", diff.mean())
    print("Max difference:", diff.max())

    assert np.isfinite(actual).all()

    np.testing.assert_allclose(
        actual,
        expected,
        atol=TOL,
        rtol=0,
    )

    assert np.array_equal(
        top20(actual, val),
        top20(expected, val),
    )

    assert np.array_equal(
        actual >= 0.30,
        expected >= 0.30,
    )

    print(f"[{name}] PASS")

    return float(diff.max())

reproduction_diff = verify(
    p,
    p_ref,
    "FP32 benchmark reproduction",
)

print("\n[Validation metrics]")
print(metrics(p, yv, val))

# 3. 모델 저장
OUT.mkdir(parents=True, exist_ok=False)

model_path = OUT / "G0_FP32.tabpfn_fit"

model.save_fit_state(model_path)

print("\n[Model saved]")
print(model_path)

del model
gc.collect()
torch.cuda.empty_cache()

# 4. 저장 모델 복원
loaded = TabPFNClassifier.load_from_fit_state(
    model_path,
    device="cuda:0",
)

print("\n[Reloaded model]")
print("Precision:", loaded.inference_precision)
print("Fit mode:", loaded.fit_mode)

assert loaded.inference_precision == torch.float32

p_reload = predict(loaded, xv)

reload_diff = verify(
    p_reload,
    p,
    "Reload reproduction",
)

# 5. 복원 모델 배치 일관성
p_batch = np.concatenate([
    predict(loaded, xv.iloc[i:i + 256])
    for i in range(0, len(xv), 256)
])

batch_diff = verify(
    p_batch,
    p_reload,
    "Reloaded batch consistency",
)

# 6. Validation 예측 결과 저장
pred = val[["subject_id", "hadm_id"]].copy()

pred["label"] = yv
pred["risk_probability"] = p_reload
pred["selected_top20"] = top20(p_reload, val)
pred["selected_030"] = p_reload >= 0.30

pred.to_csv(
    OUT / "validation_predictions.csv",
    index=False,
)

# 7. 설정 저장
config = d["config"].copy()

config.update({
    "model": "G0_FP32",
    "parent_model": "G0",
    "model_config": {
        **params,
        "inference_precision": "float32",
    },
    "inference_precision": "float32",
    "tabpfn_version": tabpfn.__version__,
    "torch_version": torch.__version__,
    "validation_metrics": metrics(
        p_reload, yv, val
    ),
    "validation_reproduction_max_diff":
        reproduction_diff,
    "reload_max_diff": reload_diff,
    "batch256_max_diff": batch_diff,
    "verification_tolerance": TOL,
    "benchmark_reference": str(BENCHMARK),
    "fit_state_sha256": hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest(),
    "test_evaluated": False,
})

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Final G0-FP32 metrics]")
print(metrics(p_reload, yv, val))

print("\n[Output]")
print(OUT)

print("\n[ALL CHECKS] PASS")
