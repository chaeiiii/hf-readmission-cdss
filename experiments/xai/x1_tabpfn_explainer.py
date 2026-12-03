import gc
import json
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from tabpfn import TabPFNClassifier
from shapiq.explainer import TabPFNExplainer
from importlib.metadata import version

from common_fp32 import ROOT, load_data, predict

parser = argparse.ArgumentParser()
parser.add_argument("--n-patients", type=int, default=1)
parser.add_argument("--start-patient", type=int, default=0)
args = parser.parse_args()

SEED = 42
BUDGET = 128
TOL = 1e-3

X0_DIR = ROOT / "results/xai/pilot_20261202_095801"

OUT = (
    ROOT / "results/xai"
    / f"X1_{datetime.now():%Y%m%d_%H%M%S}"
)

# 1. 공통 데이터 로딩
d = load_data()

xt, yt = d["xt"], d["yt"]
xv = d["xv"]
val = d["val"]
features = d["features"]

manifest = pd.read_csv(
    X0_DIR / "patient_manifest.csv"
)

assert len(manifest) == 5
assert 1 <= args.n_patients <= len(manifest)

assert 0 <= args.start_patient < len(manifest)
assert args.start_patient + args.n_patients <= len(manifest)
manifest = manifest.iloc[
    args.start_patient:args.start_patient + args.n_patients
].copy()

positions = manifest.val_position.to_numpy(dtype=int)

sample = xv.iloc[positions].copy()

assert np.array_equal(
    manifest.hadm_id.to_numpy(),
    val.iloc[positions].hadm_id.to_numpy()
)

assert len(features) == 63

xt_np = xt.to_numpy()
xs_np = sample.to_numpy()

baseline = float(yt.mean())

print("[Experiment configuration]")
print("Model: G0_FP32")
print("Method: TabPFNExplainer")
print("Index: SV")
print("Max order: 1")
print("Budget:", BUDGET)
print("Context:", xt_np.shape)
print("Patients:", len(sample))
print("Empty prediction:", baseline)

# 2. 설명 전용 모델 생성
params = d["params"].copy()
params["device"] = "cuda:0"

model = TabPFNClassifier(**params)
model.fit(xt_np, yt)

assert model.inference_precision == torch.float32

expected = predict(model, xs_np)

np.testing.assert_allclose(
    expected,
    manifest.risk_probability.to_numpy(),
    atol=1e-5,
    rtol=0,
)

print("\n[Prediction reproduction] PASS")

# 3. TabPFNExplainer 초기화
torch.cuda.synchronize()
start = time.perf_counter()

explainer = TabPFNExplainer(
    model=model,
    data=xt_np,
    labels=yt,
    index="SV",
    max_order=1,
    empty_prediction=baseline,
    class_index=list(model.classes_).index(1),
    approximator="auto",
    verbose=False,
)

torch.cuda.synchronize()
init_seconds = time.perf_counter() - start


# Force probability-scale explanations.
def probability_predictor(model, data):
    return predict(model, data)

model._shapiq_predict_function = probability_predictor
explainer.imputer._predict_function = probability_predictor

print("[Probability-scale override] Applied")

assert len(explainer.imputer.x_train) == 5698


print("\n[Explainer initialization] PASS")
print("Seconds:", init_seconds)
print("Approximator:", type(explainer.approximator).__name__)

# 4. Empty / Full coalition 검증
explainer.imputer.fit(xs_np[[0]])

coalitions = np.array([
    np.zeros(63, dtype=bool),
    np.ones(63, dtype=bool),
])

coalition_predictions = explainer.imputer.value_function(
    coalitions
)

print("\n[Coalition verification]")
print("Empty:", coalition_predictions[0])
print("Full:", coalition_predictions[1])
print("Expected:", expected[0])

np.testing.assert_allclose(
    coalition_predictions,
    [baseline, expected[0]],
    atol=1e-5,
    rtol=0,
)

assert model.inference_precision == torch.float32

print("[Coalition verification] PASS")

# 5. 결과 저장 경로
OUT.mkdir(parents=True, exist_ok=False)

manifest.to_csv(
    OUT / "patient_manifest.csv",
    index=False,
)

all_rows = []
summary_rows = []

# 6. 환자별 설명 생성
for i, position in enumerate(positions):

    print(
        f"\n[Patient {i + 1}/{len(positions)}]",
        flush=True,
    )

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    memory_before = (
        torch.cuda.memory_allocated() / 1024**3
    )

    start = time.perf_counter()

    values = explainer.explain_function(
        x=xs_np[[i]],
        budget=BUDGET,
        random_state=SEED,
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    # 변수별 1차 Shapley value
    phi = np.array([
        values[(j,)]
        for j in range(len(features))
    ], dtype=float)

    base = float(values.baseline_value)
    prob = float(expected[i])

    reconstructed = base + phi.sum()
    error = abs(prob - reconstructed)

    assert phi.shape == (63,)
    assert np.isfinite(phi).all()
    assert np.isfinite(base)

    # 설명 이후 전체 변수 모델 복원 확인
    p_after = float(
        predict(model, xs_np[[i]])[0]
    )

    np.testing.assert_allclose(
        p_after,
        prob,
        atol=1e-5,
        rtol=0,
    )

    assert model.inference_precision == torch.float32

    patient = val.iloc[position]

    result = pd.DataFrame({
        "method": "X1_TabPFNExplainer",
        "model": "G0_FP32",
        "val_position": position,
        "subject_id": patient.subject_id,
        "hadm_id": patient.hadm_id,
        "feature": features,
        "feature_value": sample.iloc[i].astype(str).tolist(),
        "attribution_pp": phi * 100,
        "abs_attribution_pp": np.abs(phi) * 100,
        "direction": np.where(
            phi > 0,
            "increase",
            np.where(phi < 0, "decrease", "neutral"),
        ),
        "base_probability": base,
        "predicted_probability": prob,
        "reconstructed_probability": reconstructed,
        "reconstruction_error": error,
    })

    result = result.sort_values(
        "abs_attribution_pp",
        ascending=False,
    )

    all_rows.append(result)

    passed = bool(
        error <= TOL
        and abs(base - baseline) <= TOL
    )

    summary_rows.append({
        "val_position": int(position),
        "risk_probability": prob,
        "base_probability": base,
        "reconstructed_probability": reconstructed,
        "reconstruction_error": error,
        "explanation_seconds": elapsed,
        "gpu_memory_before_gb": memory_before,
        "gpu_peak_allocated_gb": peak_memory,
        "gpu_additional_peak_gb": max(
            0.0, peak_memory - memory_before
        ),
        "budget": BUDGET,
        "verification_pass": passed,
    })

    # 중간 결과 저장
    pd.concat(
        all_rows,
        ignore_index=True,
    ).to_csv(
        OUT / "X1_attributions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(summary_rows).to_csv(
        OUT / "X1_summary.csv",
        index=False,
    )

    print("Prediction:", prob)
    print("Base:", base)
    print("Reconstructed:", reconstructed)
    print("Error:", error)
    print("Seconds:", elapsed)
    print("Peak GPU GiB:", peak_memory)

    print("\n[Top 5 attribution]")
    print(
        result[
            ["feature", "attribution_pp"]
        ].head(5).to_string(index=False)
    )

    print(
        "[Explanation verification]",
        "PASS" if passed else "FAIL",
    )

# 7. 최종 결과 검증
summary = pd.DataFrame(summary_rows)
attributions = pd.concat(all_rows, ignore_index=True)

assert len(attributions) == len(positions) * 63

assert not attributions.duplicated(
    ["val_position", "feature"]
).any()

config = {
    "model": "G0_FP32",
    "method": "TabPFNExplainer",
    "index": "SV",
    "max_order": 1,
    "approximator": type(explainer.approximator).__name__,
    "budget": BUDGET,
    "seed": SEED,
    "n_features": 63,
    "n_context": len(xt),
    "n_patients": len(positions),
    "empty_prediction": baseline,
    "baseline_definition": "train_prevalence",
    "initialization_seconds": init_seconds,
    "reconstruction_tolerance": TOL,
    "shapiq_version": version("shapiq"),
    "test_evaluated": False,
}

(OUT / "X1_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Final summary]")
print(summary.to_string(index=False))

print("\nMean explanation seconds:",
      summary.explanation_seconds.mean())

print("Max reconstruction error:",
      summary.reconstruction_error.max())

print("Total attribution rows:", len(attributions))
print("Output:", OUT)

assert summary.verification_pass.all(), (
    "Explanation verification failed. Review saved results."
)

print("[ALL CHECKS] PASS")
