import argparse
import json
import time
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from shapiq.explainer import TabularExplainer
from importlib.metadata import version

from common_fp32 import ROOT, load_data, load_model, predict

parser = argparse.ArgumentParser()
parser.add_argument("--n-patients", type=int, default=1)
parser.add_argument("--budget", type=int, default=4096)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--start-patient", type=int, default=0)
args = parser.parse_args()

SEED = args.seed
BUDGET = args.budget
BATCH_SIZE = 1024
TOL = 1e-3

X0_DIR = ROOT / "results/xai/pilot_20261202_095801"

OUT = (
    ROOT / "results/xai"
    / f"X2_{datetime.now():%Y%m%d_%H%M%S}"
)

# 1. 공통 데이터 및 모델
d = load_data()
model = load_model()

xt = d["xt"]
xv = d["xv"]
val = d["val"]
features = d["features"]

N = len(features)

assert N == 63
assert model.inference_precision == torch.float32
assert BUDGET >= 2017

# 2. 기존 X0의 환자와 Background 재사용
manifest = pd.read_csv(
    X0_DIR / "patient_manifest.csv"
)

assert 1 <= args.n_patients <= len(manifest)

assert 0 <= args.start_patient < len(manifest)
assert args.start_patient + args.n_patients <= len(manifest)
manifest = manifest.iloc[
    args.start_patient:args.start_patient + args.n_patients
].copy()

positions = manifest.val_position.to_numpy(dtype=int)

background_manifest = pd.read_csv(
    X0_DIR / "background_manifest.csv"
)

bg_positions = background_manifest[
    "train_position"
].to_numpy(dtype=int)

background = xt.iloc[bg_positions].copy()
sample = xv.iloc[positions].copy()

assert len(background) == 8

assert np.array_equal(
    manifest.hadm_id.to_numpy(),
    val.iloc[positions].hadm_id.to_numpy()
)

# 3. X0와 동일한 범주형 인코딩
categories = {}

for col in features:
    if not pd.api.types.is_numeric_dtype(xt[col]):
        categories[col] = pd.Index(
            sorted(xt[col].dropna().unique())
        )

def encode(frame):
    encoded = frame.copy()

    for col, levels in categories.items():
        cat = pd.Categorical(
            frame[col],
            categories=levels,
        )

        assert not (
            frame[col].notna()
            & (cat.codes == -1)
        ).any()

        encoded[col] = cat.codes

    return encoded.astype(float).to_numpy()

def decode(values):
    frame = pd.DataFrame(
        np.asarray(values),
        columns=features,
    )

    for col, levels in categories.items():
        codes = frame[col].to_numpy()

        assert np.isfinite(codes).all()
        assert np.equal(codes, np.round(codes)).all()
        assert (
            (codes >= -1) & (codes < len(levels))
        ).all()

        frame[col] = pd.Categorical.from_codes(
            codes.astype(int),
            categories=levels,
        )

    return frame.astype(xt.dtypes)

bg = encode(background)
xs = encode(sample)

# 4. 확률 척도 예측 함수
# 모델 객체 대신 callable을 전달
counter = {
    "calls": 0,
    "rows": 0,
}

def predict_risk(values):
    frame = decode(values)

    counter["calls"] += 1
    counter["rows"] += len(frame)

    result = []

    for start in range(0, len(frame), BATCH_SIZE):
        batch = frame.iloc[start:start + BATCH_SIZE]
        result.append(predict(model, batch))

    p = np.concatenate(result)

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    return p

# 5. 인코딩 복원 및 예측 재현
for original, encoded in [
    (background, bg),
    (sample, xs),
]:
    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        decode(encoded).reset_index(drop=True),
        check_dtype=True,
    )

expected = predict(model, sample)

np.testing.assert_allclose(
    predict_risk(xs),
    expected,
    atol=1e-5,
    rtol=0,
)

np.testing.assert_allclose(
    expected,
    manifest.risk_probability.to_numpy(),
    atol=1e-5,
    rtol=0,
)

expected_base = float(
    predict_risk(bg).mean()
)

print("[Experiment configuration]")
print("Model: G0_FP32")
print("Method: SHAP-IQ")
print("Index: k-SII")
print("Max order: 2")
print("Features:", N)
print("Background:", len(bg))
print("Patients:", len(xs))
print("Budget:", BUDGET)
print("Inference batch:", BATCH_SIZE)

print("\n[Encoding verification] PASS")
print("[Prediction reproduction] PASS")

# 6. Explainer 초기화
torch.cuda.synchronize()
start = time.perf_counter()

explainer = TabularExplainer(
    model=predict_risk,
    data=bg,
    imputer="marginal",
    approximator="auto",
    index="k-SII",
    max_order=2,
    sample_size=None,
    joint_marginal_distribution=True,
    random_state=SEED,
    verbose=False,
)

torch.cuda.synchronize()
init_seconds = time.perf_counter() - start

print("\n[Explainer initialization]")
print("Approximator:", type(explainer.approximator).__name__)
print("Seconds:", init_seconds)

# 7. Coalition 검증
explainer.imputer.fit(xs[[0]])

masks = np.array([
    np.zeros(N, dtype=bool),
    np.ones(N, dtype=bool),
    np.arange(N) % 2 == 0,
])

actual = explainer.imputer.value_function(masks)

# 직접 Background 대체한 결과와 비교
manual = np.array([
    predict_risk(
        np.where(mask, xs[0], bg)
    ).mean()
    for mask in masks
])

print("\n[Coalition verification]")
print("Empty:", actual[0])
print("Full:", actual[1])
print("Partial:", actual[2])
print("Manual:", manual)

np.testing.assert_allclose(
    actual,
    manual,
    atol=1e-5,
    rtol=0,
)

np.testing.assert_allclose(
    actual[:2],
    [expected_base, expected[0]],
    atol=1e-5,
    rtol=0,
)

print("[Coalition verification] PASS")

# 8. 결과 저장 준비
OUT.mkdir(parents=True, exist_ok=False)

manifest.to_csv(
    OUT / "patient_manifest.csv",
    index=False,
)

all_main = []
all_interactions = []
summaries = []

pairs = list(combinations(range(N), 2))

assert len(pairs) == 1953

# 9. 환자별 설명 계산
for i, position in enumerate(positions):

    print(
        f"\n[Patient {i + 1}/{len(positions)}]",
        flush=True,
    )

    counter["calls"] = 0
    counter["rows"] = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    memory_before = (
        torch.cuda.memory_allocated() / 1024**3
    )

    start = time.perf_counter()

    values = explainer.explain_function(
        x=xs[[i]],
        budget=BUDGET,
        random_state=SEED,
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    phi = np.array([
        values[(j,)]
        for j in range(N)
    ], dtype=float)

    interactions = np.array([
        values[(j, k)]
        for j, k in pairs
    ], dtype=float)

    base = float(values.baseline_value)
    prob = float(expected[i])

    reconstructed = (
        base + phi.sum() + interactions.sum()
    )

    error = abs(prob - reconstructed)

    assert phi.shape == (63,)
    assert interactions.shape == (1953,)

    assert np.isfinite(phi).all()
    assert np.isfinite(interactions).all()

    # 2차 k-SII를 변수 단위로 재집계
    # 각 pair 기여도의 절반을 두 변수에 배분
    aggregated = phi.copy()

    for (j, k), interaction in zip(
        pairs, interactions
    ):
        aggregated[j] += interaction / 2
        aggregated[k] += interaction / 2

    np.testing.assert_allclose(
        aggregated.sum(),
        phi.sum() + interactions.sum(),
        atol=1e-10,
        rtol=0,
    )

    main_df = pd.DataFrame({
        "method": "X2_SHAPIQ",
        "model": "G0_FP32",
        "val_position": position,
        "feature": features,
        "feature_value":
            sample.iloc[i].astype(str).tolist(),
        "main_effect_pp": phi * 100,
        "aggregated_attribution_pp":
            aggregated * 100,
        "abs_aggregated_attribution_pp":
            np.abs(aggregated) * 100,
        "base_probability": base,
        "predicted_probability": prob,
    })

    pair_df = pd.DataFrame({
        "method": "X2_SHAPIQ",
        "val_position": position,
        "feature_1": [
            features[j] for j, k in pairs
        ],
        "feature_2": [
            features[k] for j, k in pairs
        ],
        "interaction_pp": interactions * 100,
        "abs_interaction_pp":
            np.abs(interactions) * 100,
    })

    main_df = main_df.sort_values(
        "abs_aggregated_attribution_pp",
        ascending=False,
    )

    pair_df = pair_df.sort_values(
        "abs_interaction_pp",
        ascending=False,
    )

    all_main.append(main_df)
    all_interactions.append(pair_df)

    passed = bool(
        error <= TOL
        and abs(base - expected_base) <= TOL
    )

    summaries.append({
        "val_position": int(position),
        "risk_probability": prob,
        "base_probability": base,
        "main_effect_sum": phi.sum(),
        "interaction_sum": interactions.sum(),
        "reconstructed_probability": reconstructed,
        "reconstruction_error": error,
        "explanation_seconds": elapsed,
        "gpu_peak_allocated_gib": peak_memory,
        "gpu_additional_peak_gib":
            max(0.0, peak_memory - memory_before),
        "prediction_calls": counter["calls"],
        "prediction_rows": counter["rows"],
        "budget": BUDGET,
        "verification_pass": passed,
    })

    pd.concat(
        all_main,
        ignore_index=True,
    ).to_csv(
        OUT / "X2_attributions.csv",
        index=False,
    )

    pd.concat(
        all_interactions,
        ignore_index=True,
    ).to_csv(
        OUT / "X2_interactions.csv",
        index=False,
    )

    pd.DataFrame(summaries).to_csv(
        OUT / "X2_summary.csv",
        index=False,
    )

    print("Index:", values.index)
    print("Prediction:", prob)
    print("Base:", base)
    print("Main effect sum:", phi.sum())
    print("Interaction sum:", interactions.sum())
    print("Reconstructed:", reconstructed)
    print("Error:", error)
    print("Seconds:", elapsed)
    print("Peak GPU GiB:", peak_memory)
    print("Prediction rows:", counter["rows"])

    print("\n[Top 5 aggregated attributions]")
    print(
        main_df[
            [
                "feature",
                "main_effect_pp",
                "aggregated_attribution_pp",
            ]
        ].head(5).to_string(index=False)
    )

    print("\n[Top 10 pair interactions]")
    print(
        pair_df[
            [
                "feature_1",
                "feature_2",
                "interaction_pp",
            ]
        ].head(10).to_string(index=False)
    )

    print(
        "[Explanation verification]",
        "PASS" if passed else "FAIL",
    )

# 10. 최종 검증
summary = pd.DataFrame(summaries)

assert len(pd.concat(all_main)) == len(positions) * 63
assert len(pd.concat(all_interactions)) == len(positions) * 1953

config = {
    "model": "G0_FP32",
    "method": "SHAP-IQ",
    "index": "k-SII",
    "max_order": 2,
    "imputer": "marginal",
    "joint_marginal_distribution": True,
    "approximator":
        type(explainer.approximator).__name__,
    "budget": BUDGET,
    "seed": SEED,
    "inference_batch_size": BATCH_SIZE,
    "n_features": 63,
    "n_interactions": 1953,
    "n_background": len(bg),
    "n_patients": len(positions),
    "initialization_seconds": init_seconds,
    "reconstruction_tolerance": TOL,
    "shapiq_version": version("shapiq"),
    "test_evaluated": False,
}

(OUT / "X2_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Final summary]")
print(summary.to_string(index=False))

print("\nOutput:", OUT)

assert summary.verification_pass.all()

print("[ALL CHECKS] PASS")
