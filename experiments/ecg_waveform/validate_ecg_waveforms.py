from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm


BASE = Path(__file__).resolve().parents[2]

CSV_PATH = BASE / "data/ecg/ecg_waveform_download_list.csv"
WAVEFORM_DIR = BASE / "data/ecg/waveforms"
RESULT_DIR = BASE / "results/ecg_waveform"

EXPECTED_LEADS = [
    "I", "II", "III", "aVR", "aVF", "aVL",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

df = pd.read_csv(CSV_PATH)

results = []
lead_orders = Counter()

assert not df["path"].duplicated().any()
assert len(df) == 7092

for row in tqdm(
    df.itertuples(index=False),
    total=len(df),
    desc="ECG quality check"
):
    path = WAVEFORM_DIR / row.path

    result = {
        "subject_id": row.subject_id,
        "study_id": row.study_id,
        "path": row.path,
        "load_success": False,
        "quality_pass": False
    }

    try:
        record = wfdb.rdrecord(str(path))
        signal = record.p_signal

        lead_orders[tuple(record.sig_name)] += 1

        finite = np.isfinite(signal).all()

        result.update({
            "load_success": True,
            "n_samples": signal.shape[0],
            "n_leads": signal.shape[1],
            "sampling_rate": record.fs,
            "shape_valid": signal.shape == (5000, 12),
            "fs_valid": record.fs == 500,
            "leads_valid": (
                sorted(record.sig_name) == sorted(EXPECTED_LEADS)
            ),
            "lead_order_valid": record.sig_name == EXPECTED_LEADS,
            "units_valid": all(u == "mV" for u in record.units),
            "nan_count": int(np.isnan(signal).sum()),
            "inf_count": int(np.isinf(signal).sum())
        })

        if finite:
            lead_std = np.std(signal, axis=0)

            result.update({
                "constant_leads": int(
                    (np.ptp(signal, axis=0) == 0).sum()
                ),
                "signal_min": float(signal.min()),
                "signal_max": float(signal.max()),
                "max_abs_amplitude": float(np.abs(signal).max()),
                "mean_lead_std": float(lead_std.mean()),
                "min_lead_std": float(lead_std.min()),
                "max_lead_std": float(lead_std.max())
            })

            for i, lead in enumerate(record.sig_name):
                result[f"{lead}_min"] = float(signal[:, i].min())
                result[f"{lead}_max"] = float(signal[:, i].max())
                result[f"{lead}_mean"] = float(signal[:, i].mean())
                result[f"{lead}_std"] = float(lead_std[i])

        result["quality_pass"] = all([
            result["shape_valid"],
            result["fs_valid"],
            result["leads_valid"],
            result["units_valid"],
            finite,
            result.get("constant_leads") == 0
        ])

    except Exception as e:
        result["error"] = str(e)

    results.append(result)


quality = pd.DataFrame(results)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

quality.to_csv(
    RESULT_DIR / "ecg_waveform_quality.csv",
    index=False
)

failed = quality.loc[~quality["quality_pass"]]

failed.to_csv(
    RESULT_DIR / "ecg_waveform_quality_failed.csv",
    index=False
)

print("\n[Overall quality summary]")
print("Total:", len(quality))
print("Loaded:", quality["load_success"].sum())
print("Passed:", quality["quality_pass"].sum())
print("Failed:", len(failed))

print("\n[Structural validation]")

for col in [
    "shape_valid",
    "fs_valid",
    "leads_valid",
    "lead_order_valid",
    "units_valid"
]:
    if col in quality:
        print(col, quality[col].eq(True).sum())

print("\n[Signal quality]")

for col in ["nan_count", "inf_count", "constant_leads"]:
    if col in quality:
        print(col, quality[col].gt(0).sum())

print("\n[Lead orders]")

for order, count in lead_orders.items():
    print(order, count)

print("\n[Signal distribution]")

cols = [
    "signal_min",
    "signal_max",
    "max_abs_amplitude",
    "mean_lead_std",
    "min_lead_std",
    "max_lead_std"
]

available_cols = [c for c in cols if c in quality]

if available_cols:
    print(
        quality[available_cols].describe(
            percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]
        ).round(4).to_string()
    )
