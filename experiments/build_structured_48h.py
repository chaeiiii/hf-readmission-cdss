import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "experiments/cutoff_sensitivity"))
sys.path.insert(0, str(ROOT / "experiments/cutoff_m4_validation"))

import imaging
import prepare_updates

# Use local source directory
imaging.C = ROOT
prepare_updates.C = ROOT

K = ["subject_id", "hadm_id"]
OUT = ROOT / "data/processed/hf_multimodal_structured_48h.parquet"

assert not OUT.exists(), f"Already exists: {OUT}"

# 1. Cohort and split
base = pd.read_csv(
    ROOT / "hf_baseline_merged.csv",
    usecols=K + ["admittime", "dischtime"],
    parse_dates=["admittime", "dischtime"]
)

split = pd.read_csv(
    ROOT / "hf_split_index.csv",
    usecols=K + ["split"]
)

df = base.merge(
    split, on=K, validate="one_to_one"
)

df["prediction_time"] = (
    df.dischtime - pd.Timedelta(hours=48)
)

df = df.loc[
    df.prediction_time.ge(df.admittime)
].copy()

df = df.set_index("hadm_id", drop=False)

assert len(df) == 6456
assert df.index.is_unique
assert df.groupby("split").size().to_dict() == {
    "train": 4540,
    "validation": 926,
    "test": 990
}

assert df.groupby("subject_id").split.nunique().eq(1).all()

print("[Cohort] PASS", flush=True)

# 2. Select source examinations
print("[Loading examination candidates]", flush=True)

records = imaging.candidates(df)
selected = imaging.selected_at(df, records, 48)

print("[48h examination selection] PASS", flush=True)

# 3. Numeric features
result = df[
    ["subject_id", "hadm_id", "split", "prediction_time"]
].copy()

result["cutoff_hours"] = 48

numeric = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen"
]

for col in numeric:
    result[col] = selected[col].value

# 4. ECG report features
print("[ECG report features]", flush=True)

eid = selected["ECG_study"].event
ecg = prepare_updates.reports(set(eid.tolist()))

for col in ecg.columns:
    result[col] = eid.map(ecg[col]).reindex(
        df.index, fill_value="no_ecg"
    )

# 5. CXR report features
print("[CXR report features]", flush=True)

cxnames = {
    "Cardiomegaly": "cxr_cardiomegaly",
    "Pleural Effusion": "cxr_pleural_effusion",
    "Edema": "cxr_edema"
}

cxr = pd.read_csv(
    ROOT / "cxr/mimic-cxr-2.0.0-chexpert.csv.gz",
    usecols=["study_id"] + list(cxnames)
).set_index("study_id")

cid = selected["CXR_study"].event

assert cxr.index.is_unique
assert cid.isin(cxr.index).all()

for label, col in cxnames.items():
    result[col] = (
        cid.map(cxr[label])
        .map({
            1: "positive",
            0: "negative",
            -1: "uncertain"
        })
        .fillna("unmentioned")
        .reindex(df.index, fill_value="no_cxr")
    )

# 6. Examination IDs and timestamps
for name, raw, ids in [
    ("ecg", records[0], eid),
    ("cxr", records[1], cid)
]:
    lookup = raw.set_index(["hadm_id", "study_id"])
    keys = pd.MultiIndex.from_arrays(
        [ids.index, ids.to_numpy()]
    )

    times = lookup["time"].reindex(keys)
    times.index = ids.index

    assert times.notna().all()

    result[f"{name}_study_id"] = ids
    result[f"{name}_acquisition_time"] = times

for col in ["lvef", "lvedd", "la_dimen"]:
    name = "echo_" + col
    ids = selected[name].event

    raw = records[2].loc[
        records[2].measurement.eq(col)
    ]

    lookup = raw.set_index(
        ["hadm_id", "measurement_id"]
    )

    keys = pd.MultiIndex.from_arrays(
        [ids.index, ids.to_numpy()]
    )

    times = lookup["time"].reindex(keys)
    times.index = ids.index

    assert times.notna().all()

    result[name + "_measurement_id"] = ids
    result[name + "_acquisition_time"] = times

# 7. Temporal validation
time_cols = [
    c for c in result.columns
    if c.endswith("_acquisition_time")
]

for col in time_cols:
    available = result[col].notna()

    assert result.loc[available, col].le(
        result.loc[available, "prediction_time"]
    ).all(), col

assert len(result) == 6456
assert not result.duplicated(K).any()

features = numeric + [
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema"
]

assert len(features) == 12

assert not np.isinf(
    result[numeric].to_numpy(dtype=float)
).any()

print("[Temporal validation] PASS")

# 8. Coverage
coverage = pd.DataFrame({
    "ECG": result.ecg_study_id.notna(),
    "CXR": result.cxr_study_id.notna(),
    "Echo": result[
        ["echo_lvef", "echo_lvedd", "echo_la_dimen"]
    ].notna().any(axis=1)
})

print("\n[Modality coverage counts]")
print(coverage.groupby(result.split).sum())

print("\n[Modality coverage percentages]")
print(
    (coverage.groupby(result.split).mean() * 100)
    .round(2)
)

print("\n[Feature missing rates (%)]")
print(
    (result[features].isna().mean() * 100)
    .round(2)
)

# 9. Save and reload
OUT.parent.mkdir(parents=True, exist_ok=True)

result = result.reset_index(drop=True)
result.to_parquet(OUT, index=False)

pd.testing.assert_frame_equal(
    result,
    pd.read_parquet(OUT),
    check_exact=True
)

print("\n[Reload validation] PASS")
print("Shape:", result.shape)
print("Saved:", OUT)
print("[ALL CHECKS] PASS")
