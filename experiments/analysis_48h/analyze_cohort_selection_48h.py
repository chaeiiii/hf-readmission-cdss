from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/cohort_selection_48h_01"

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

NUMERIC = [
    "age",
    "los_days",
    "prior_admission_count",
    "prior_admission_count_365d"
]

COMORBIDITIES = [
    "has_af_prior",
    "has_ihd_prior",
    "has_htn_prior",
    "has_vhd_prior",
    "has_ckd_prior",
    "has_dm_prior",
    "has_copd_prior"
]

assert not OUT.exists()

# 1. Load original cohort
base = pd.read_csv(
    DATA / "hf_clinical_v2_cutoff.csv",
    low_memory=False
)

base = base.loc[
    base.cutoff_hours.eq(0)
].copy()

included = pd.read_parquet(
    DATA / "hf_clinical_master_48h.parquet",
    columns=K + ["split", TARGET]
)

assert len(base) == 8077
assert len(included) == 6456
assert not base.duplicated(K).any()
assert not included.duplicated(K).any()
assert base[TARGET].sum() == 2047

# 2. Define included/excluded groups
base = base.merge(
    included.rename(columns={
        TARGET: "label_48h",
        "split": "split_48h"
    }),
    on=K,
    how="left",
    validate="one_to_one",
    indicator=True
)

base["included_48h"] = base["_merge"].eq("both")

a = base.loc[base.included_48h].copy()
b = base.loc[~base.included_48h].copy()

assert len(a) == 6456
assert len(b) == 1621

assert a[TARGET].eq(a.label_48h).all()
assert a.split.eq(a.split_48h).all()

assert a[TARGET].sum() == 1692
assert b[TARGET].sum() == 355

print("[Cohort validation] PASS")

# 3. Exclusion reason
base["actual_los_hours"] = (
    pd.to_datetime(base.dischtime, errors="raise")
    - pd.to_datetime(base.admittime, errors="raise")
).dt.total_seconds() / 3600

assert base.actual_los_hours.notna().all()
assert base.actual_los_hours.ge(0).all()

base["eligibility_status"] = np.select(
    [
        base.included_48h,
        base.actual_los_hours.lt(48),
        base.actual_los_hours.eq(48)
    ],
    [
        "included",
        "LOS_under_48h",
        "LOS_exactly_48h"
    ],
    default="other_exclusion"
)

a = base.loc[base.included_48h].copy()
b = base.loc[~base.included_48h].copy()

assert a.actual_los_hours.ge(48).all()

reasons = (
    b.eligibility_status.value_counts()
    .rename_axis("reason")
    .reset_index(name="admissions")
)

reasons["percentage"] = (
    reasons.admissions / len(b) * 100
)

# 4. Cohort summary
def summarize(df, name):
    return {
        "group": name,
        "admissions": len(df),
        "patients": df.subject_id.nunique(),
        "readmissions": int(df[TARGET].sum()),
        "readmission_rate": df[TARGET].mean(),
        "mean_LOS_hours": df.actual_los_hours.mean(),
        "median_LOS_hours": df.actual_los_hours.median()
    }

summary = pd.DataFrame([
    summarize(base, "original"),
    summarize(a, "included"),
    summarize(b, "excluded")
])

patient_overlap = len(
    set(a.subject_id) & set(b.subject_id)
)

# 5. Standardized mean difference
def smd_numeric(x, y):
    x = x.dropna()
    y = y.dropna()

    if len(x) < 2 or len(y) < 2:
        return np.nan

    pooled = np.sqrt(
        (x.var(ddof=1) + y.var(ddof=1)) / 2
    )

    if pooled == 0:
        return 0.0 if x.mean() == y.mean() else np.nan

    return (x.mean() - y.mean()) / pooled

def smd_binary(x, y):
    p = x.dropna().mean()
    q = y.dropna().mean()

    pooled = np.sqrt(
        (p * (1-p) + q * (1-q)) / 2
    )

    if pooled == 0:
        return 0.0 if p == q else np.nan

    return (p - q) / pooled

def describe_numeric(x):
    x = x.dropna()

    return (
        f"{x.median():.2f} "
        f"[{x.quantile(.25):.2f}, "
        f"{x.quantile(.75):.2f}]"
    )

def describe_binary(x):
    valid = x.dropna()
    n = int(valid.sum())

    return (
        f"{n}/{len(valid)} "
        f"({valid.mean()*100:.2f}%)"
    )

def binary_series(s):
    mapping = {
        "0": 0, "1": 1,
        "0.0": 0, "1.0": 1,
        "false": 0, "true": 1,
        "no": 0, "yes": 1
    }

    raw = s.astype("string").str.strip().str.lower()
    x = raw.map(mapping)

    unknown = ~raw.isin([
        "unknown", "nan", "none", ""
    ]) & raw.notna() & x.isna()

    assert not unknown.any(), (
        s.name, raw[unknown].value_counts().to_dict()
    )

    return x.astype(float)

rows = []

def add_row(name, x, y, binary=False):
    fn = smd_binary if binary else smd_numeric
    desc = describe_binary if binary else describe_numeric

    smd = fn(x, y)

    rows.append({
        "variable": name,
        "included": desc(x),
        "excluded": desc(y),
        "included_missing": int(x.isna().sum()),
        "excluded_missing": int(y.isna().sum()),
        "SMD": smd,
        "abs_SMD": abs(smd)
    })

for col in NUMERIC:
    add_row(
        col,
        pd.to_numeric(a[col], errors="raise"),
        pd.to_numeric(b[col], errors="raise")
    )

def male(s):
    x = s.astype("string").str.upper()
    assert x.dropna().isin(["M", "F"]).all()
    return x.map({"M": 1, "F": 0}).astype(float)

add_row(
    "male",
    male(a.gender),
    male(b.gender),
    binary=True
)

for col in COMORBIDITIES:
    add_row(
        col,
        binary_series(a[col]),
        binary_series(b[col]),
        binary=True
    )

add_row(
    TARGET,
    a[TARGET].astype(float),
    b[TARGET].astype(float),
    binary=True
)

comparison = pd.DataFrame(rows)

# 6. Split-level distribution
split_summary = (
    base.groupby(["split", "included_48h"])
    .agg(
        admissions=("hadm_id", "size"),
        patients=("subject_id", "nunique"),
        readmissions=(TARGET, "sum"),
        readmission_rate=(TARGET, "mean")
    )
    .reset_index()
)

# 7. Save
OUT.mkdir(parents=True)

summary.to_csv(
    OUT / "cohort_summary.csv", index=False
)

comparison.to_csv(
    OUT / "characteristic_comparison.csv", index=False
)

reasons.to_csv(
    OUT / "exclusion_reasons.csv", index=False
)

split_summary.to_csv(
    OUT / "split_summary.csv", index=False
)

config = {
    "original_admissions": len(base),
    "included_admissions": len(a),
    "excluded_admissions": len(b),
    "patient_overlap": patient_overlap,
    "comparison_features": "original_0h",
    "smd_direction": "included_minus_excluded",
    "missing_policy": "available_case",
    "model_retraining": False,
    "test_prediction_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

# 8. Print
print("\n[Cohort summary]")
print(summary.round(4).to_string(index=False))

print("\n[Patient overlap]")
print("Patients in both groups:", patient_overlap)

print("\n[Exclusion reasons]")
print(reasons.round(4).to_string(index=False))

print("\n[Characteristic comparison]")
print(comparison.round(4).to_string(index=False))

print("\n[Characteristics with |SMD| >= 0.1]")
print(
    comparison.loc[
        comparison.abs_SMD.ge(0.1),
        ["variable", "SMD", "abs_SMD"]
    ].sort_values(
        "abs_SMD", ascending=False
    ).round(4).to_string(index=False)
)

print("\n[Split summary]")
print(split_summary.round(4).to_string(index=False))

print("\nSaved:", OUT)
print("[ALL COHORT ANALYSES COMPLETED]")
