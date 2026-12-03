import gc
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from tabpfn import TabPFNClassifier

from common import ROOT, load_data, predict, metrics, top20

SEED = 42
REPEATS = 5
BATCH_SIZES = [1, 5, 32, 128, 1153]

OUT = (
    ROOT / "results/xai"
    / f"precision_comparison_{datetime.now():%Y%m%d_%H%M%S}"
)

d = load_data()

xt, yt = d["xt"], d["yt"]
xv, yv = d["xv"], d["yv"]
val = d["val"]
p_ref = d["p_ref"]

assert torch.cuda.device_count() == 1, (
    "Expose only one GPU using CUDA_VISIBLE_DEVICES"
)

device = torch.device("cuda:0")

print("[Environment]")
print("GPU:", torch.cuda.get_device_name(device))
print("PyTorch:", torch.__version__)
print("Train:", xt.shape)
print("Validation:", xv.shape)

# 모든 정밀도에서 동일한 비교 표본 사용
rng = np.random.default_rng(SEED)
positions = rng.permutation(len(xv))

timing_rows = []
metric_rows = []
consistency_rows = []
predictions = {}

OUT.mkdir(parents=True, exist_ok=False)

for precision_name, precision in [
    ("Auto", "auto"),
    ("FP32", torch.float32),
]:
    print(f"\n{'=' * 50}")
    print(f"[{precision_name}]")
    print(f"{'=' * 50}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    params = d["params"].copy()
    params["device"] = "cuda:0"
    params["inference_precision"] = precision

    model = TabPFNClassifier(**params)

    fit_start = time.perf_counter()
    model.fit(xt, yt)
    torch.cuda.synchronize(device)
    fit_seconds = time.perf_counter() - fit_start

    print("Fit seconds:", fit_seconds)

    # 전체 Validation 예측
    p_full = predict(model, xv)
    predictions[precision_name] = p_full.copy()

    diff = np.abs(p_full - p_ref)

    row = metrics(p_full, yv, val)
    row.update({
        "precision": precision_name,
        "fit_seconds": fit_seconds,
        "reference_mae": diff.mean(),
        "reference_max_difference": diff.max(),
        "reference_p95_difference": np.quantile(diff, 0.95),
        "top20_overlap": int(
            (top20(p_full, val) & top20(p_ref, val)).sum()
        ),
        "threshold_changed": int(
            ((p_full >= 0.30) != (p_ref >= 0.30)).sum()
        ),
    })

    metric_rows.append(row)

    for batch_size in BATCH_SIZES:

        idx = positions[:batch_size]
        batch = xv.iloc[idx]

        print(
            f"\n[{precision_name} | Batch {batch_size}]",
            flush=True,
        )

        # Warm-up
        p_warmup = predict(model, batch)
        torch.cuda.synchronize(device)

        batch_diff = np.abs(p_warmup - p_full[idx])

        consistency_rows.append({
            "precision": precision_name,
            "batch_size": batch_size,
            "mae_vs_full": batch_diff.mean(),
            "max_difference_vs_full": batch_diff.max(),
            "threshold_changed_vs_full": int(
                (
                    (p_warmup >= 0.30)
                    != (p_full[idx] >= 0.30)
                ).sum()
            ),
        })

        # 반복 추론 측정
        for repeat in range(REPEATS):

            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            memory_before = (
                torch.cuda.memory_allocated(device)
                / 1024**3
            )

            start = time.perf_counter()

            p = predict(model, batch)

            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start

            peak_allocated = (
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved(device)
                / 1024**3
            )

            repeat_diff = np.max(
                np.abs(p - p_warmup)
            )

            timing_rows.append({
                "precision": precision_name,
                "batch_size": batch_size,
                "repeat": repeat + 1,
                "seconds": elapsed,
                "ms_per_patient": elapsed * 1000 / batch_size,
                "patients_per_second": batch_size / elapsed,
                "gpu_memory_before_gib": memory_before,
                "gpu_peak_allocated_gib": peak_allocated,
                "gpu_peak_reserved_gib": peak_reserved,
                "gpu_additional_peak_gib": max(
                    0.0,
                    peak_allocated - memory_before,
                ),
                "repeat_max_difference": repeat_diff,
            })

            print(
                f"Repeat {repeat + 1}: "
                f"{elapsed:.4f}s | "
                f"Peak {peak_allocated:.3f} GiB | "
                f"Diff {repeat_diff:.3e}",
                flush=True,
            )

        pd.DataFrame(timing_rows).to_csv(
            OUT / "timing_raw.csv",
            index=False,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

# 결과 집계
timing = pd.DataFrame(timing_rows)
metric_df = pd.DataFrame(metric_rows)
consistency = pd.DataFrame(consistency_rows)

summary = timing.groupby(
    ["precision", "batch_size"],
    sort=False,
).agg(
    mean_seconds=("seconds", "mean"),
    median_seconds=("seconds", "median"),
    std_seconds=("seconds", "std"),
    mean_ms_per_patient=("ms_per_patient", "mean"),
    mean_patients_per_second=("patients_per_second", "mean"),
    peak_allocated_gib=("gpu_peak_allocated_gib", "max"),
    peak_reserved_gib=("gpu_peak_reserved_gib", "max"),
    max_repeat_difference=("repeat_max_difference", "max"),
).reset_index()

comparison = summary.pivot(
    index="batch_size",
    columns="precision",
    values="median_seconds",
).reset_index()

comparison["FP32_over_Auto"] = (
    comparison["FP32"] / comparison["Auto"]
)

p_auto = predictions["Auto"]
p_fp32 = predictions["FP32"]

diff = np.abs(p_auto - p_fp32)

print("\n[Prediction performance]")
print(metric_df.to_string(index=False))

print("\n[Inference speed and GPU memory]")
print(summary.to_string(index=False))

print("\n[Speed ratio]")
print(comparison.to_string(index=False))

print("\n[Batch consistency]")
print(consistency.to_string(index=False))

print("\n[Auto vs FP32]")
print("MAE:", diff.mean())
print("Max difference:", diff.max())
print("P95 difference:", np.quantile(diff, 0.95))

print(
    "Top20 overlap:",
    int(
        (top20(p_auto, val) & top20(p_fp32, val)).sum()
    ),
    "/ 231",
)

print(
    "Threshold changed:",
    int(
        ((p_auto >= 0.30) != (p_fp32 >= 0.30)).sum()
    ),
)

metric_df.to_csv(
    OUT / "prediction_metrics.csv", index=False
)

summary.to_csv(
    OUT / "timing_summary.csv", index=False
)

comparison.to_csv(
    OUT / "speed_comparison.csv", index=False
)

consistency.to_csv(
    OUT / "batch_consistency.csv", index=False
)

pd.DataFrame({
    "val_position": np.arange(len(xv)),
    "reference": p_ref,
    "auto": p_auto,
    "fp32": p_fp32,
    "absolute_difference": diff,
}).to_csv(
    OUT / "prediction_comparison.csv",
    index=False,
)

config = {
    "seed": SEED,
    "repeats": REPEATS,
    "warmup_per_batch": 1,
    "batch_sizes": BATCH_SIZES,
    "gpu": torch.cuda.get_device_name(device),
    "train_n": len(xt),
    "validation_n": len(xv),
    "test_evaluated": False,
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

assert len(timing) == 2 * len(BATCH_SIZES) * REPEATS

print("\nOutput:", OUT)
print("[ALL CHECKS] PASS")
