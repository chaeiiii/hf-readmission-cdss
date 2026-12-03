import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import shap
import torch

from common_fp32 import ROOT, load_data, load_model, predict

SEED = 42
N_BACKGROUND = 8
N_PATIENTS = 5
N_PERMUTATIONS = 5
TOL = 1e-3

OUT = (
    ROOT / "results/xai"
    / datetime.now().strftime("pilot_%Y%m%d_%H%M%S")
)

# 1. 공통 데이터 및 G0 모델 로딩
d = load_data()
model = load_model()

xt = d["xt"]
xv = d["xv"]
val = d["val"]
features = d["features"]
p_ref = d["p_ref"]

assert len(features) == 63

MAX_EVALS = N_PERMUTATIONS * (2 * len(features) + 1)

# 2. 설명 대상 선정
# 예측 확률을 정렬한 후 5개 구간별 중앙에
# 위치하는 입원 1건씩 선정
rank = np.lexsort(
    (val.hadm_id.to_numpy(), p_ref)
)

groups = np.array_split(rank, N_PATIENTS)

positions = np.array([
    group[len(group) // 2]
    for group in groups
])

sample = xv.iloc[positions].copy()

background = xt.sample(
    n=N_BACKGROUND,
    random_state=SEED,
)

print("[Experiment configuration]")
print("Model: G0")
print("Method: Permutation SHAP")
print("Features:", len(features))
print("Background:", len(background))
print("Patients:", len(sample))
print("Max evaluations:", MAX_EVALS)

# 3. 범주형 변수 인코딩
# Train 전체 범주를 기준으로 고정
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

    return encoded.astype(float)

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

def predict_risk(values):
    frame = decode(values)
    return predict(model, frame)

# 4. 인코딩 및 복원 검증
for original, encoded in [
    (background, bg),
    (sample, xs),
]:
    restored = decode(encoded)

    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        restored.reset_index(drop=True),
        check_dtype=True,
    )

print("\n[Encoding round-trip] PASS")

expected = predict(model, sample)
restored_prob = predict_risk(xs)

np.testing.assert_allclose(
    restored_prob,
    expected,
    atol=1e-5,
    rtol=0,
)

np.testing.assert_allclose(
    expected,
    p_ref[positions],
    atol=1e-5,
    rtol=0,
)

print("[Prediction reproduction] PASS")

# 5. 실험 결과 저장 경로 생성
OUT.mkdir(parents=True, exist_ok=False)

manifest = val.iloc[positions][
    ["subject_id", "hadm_id"]
].copy()

manifest.insert(0, "val_position", positions)
manifest["risk_group"] = np.arange(1, N_PATIENTS + 1)
manifest["risk_probability"] = expected

manifest.to_csv(
    OUT / "patient_manifest.csv",
    index=False,
)

pd.DataFrame({
    "train_position": background.index.to_numpy()
}).to_csv(
    OUT / "background_manifest.csv",
    index=False,
)

# 6. Permutation SHAP 초기화
torch.cuda.synchronize()

init_start = time.perf_counter()

explainer = shap.PermutationExplainer(
    predict_risk,
    bg.to_numpy(),
    seed=SEED,
)

torch.cuda.synchronize()

init_seconds = time.perf_counter() - init_start

expected_base = float(
    predict_risk(bg).mean()
)

print("\n[SHAP initialization]")
print("Seconds:", init_seconds)
print("Background mean probability:", expected_base)

# 7. 환자별 SHAP 계산
all_rows = []
summary_rows = []

for i, position in enumerate(positions):

    print(
        f"\n[Patient {i + 1}/{N_PATIENTS}]",
        flush=True,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    memory_before = (
        torch.cuda.memory_allocated() / 1024**3
    )

    start = time.perf_counter()

    values = explainer(
        xs.iloc[[i]].to_numpy(),
        max_evals=MAX_EVALS,
        silent=True,
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    phi = np.asarray(
        values.values[0],
        dtype=float,
    )

    base = float(
        np.asarray(values.base_values).reshape(-1)[0]
    )

    prob = float(expected[i])
    reconstructed = base + phi.sum()
    error = abs(prob - reconstructed)

    assert phi.shape == (63,)
    assert np.isfinite(phi).all()
    assert np.isfinite(base)

    np.testing.assert_allclose(
        base,
        expected_base,
        atol=TOL,
        rtol=0,
    )

    np.testing.assert_allclose(
        reconstructed,
        prob,
        atol=TOL,
        rtol=0,
    )

    patient = val.iloc[position]

    result = pd.DataFrame({
        "method": "X0_Permutation_SHAP",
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
    })

    # 중간 결과 저장
    pd.concat(
        all_rows,
        ignore_index=True,
    ).to_csv(
        OUT / "X0_attributions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(summary_rows).to_csv(
        OUT / "X0_summary.csv",
        index=False,
    )

    print("Prediction:", prob)
    print("Base:", base)
    print("Reconstructed:", reconstructed)
    print("Error:", error)
    print("Seconds:", elapsed)
    print("Peak GPU GB:", peak_memory)

    print("\n[Top 5 attribution]")

    print(
        result[
            ["feature", "attribution_pp"]
        ].head(5).to_string(index=False)
    )

    print("[SHAP verification] PASS")

# 8. 최종 결과 검증
attributions = pd.concat(
    all_rows,
    ignore_index=True,
)

summary = pd.DataFrame(summary_rows)

assert len(attributions) == N_PATIENTS * len(features)

assert not attributions.duplicated(
    ["val_position", "feature"]
).any()

assert len(summary) == N_PATIENTS

assert (
    summary.reconstruction_error <= TOL
).all()

config = {
    "method": "Permutation SHAP",
    "model": "G0_FP32",
    "seed": SEED,
    "n_features": len(features),
    "n_background": N_BACKGROUND,
    "n_patients": N_PATIENTS,
    "max_evals": MAX_EVALS,
    "reconstruction_tolerance": TOL,
    "initialization_seconds": init_seconds,
    "shap_version": shap.__version__,
    "test_evaluated": False,
    "categorical_mapping": {
        col: levels.tolist()
        for col, levels in categories.items()
    },
}

(OUT / "X0_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Final summary]")

print(summary.to_string(index=False))

print("\nMean explanation seconds:",
      summary.explanation_seconds.mean())

print("Median explanation seconds:",
      summary.explanation_seconds.median())

print("Max reconstruction error:",
      summary.reconstruction_error.max())

print("Total attribution rows:", len(attributions))
print("Output:", OUT)
print("[ALL CHECKS] PASS")
