
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = DATA / "clinical_v2_sequences.npz"

KEYS = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

LAB_MAX = 256
PRIOR_MAX = 64

assert not OUT.exists()

# 1. 기준 데이터
base = pd.read_csv(
    DATA / "hf_clinical_v2_expanded_cutoff.csv"
)

base = base.loc[
    base.cutoff_hours.eq(6)
    & base.eligible
    & base.split.isin(["train", "validation"])
].reset_index(drop=True)

assert len(base) == 6851
assert not base.duplicated(KEYS).any()
assert base.split.eq("train").sum() == 5698
assert base.split.eq("validation").sum() == 1153

if "prediction_time" in base:
    cutoff = pd.to_datetime(base.prediction_time)
elif "cutoff_time" in base:
    cutoff = pd.to_datetime(base.cutoff_time)
else:
    cutoff = (
        pd.to_datetime(base.dischtime)
        - pd.Timedelta(hours=6)
    )

meta = base[KEYS + ["split"]].copy()
meta["cutoff"] = cutoff
meta["row"] = np.arange(len(base))

assert meta.cutoff.notna().all()

# 2. Lab 데이터
LAB_IDS = [
    50912, 51006, 50983, 50971,
    51222, 51301, 50882, 50931,
    51277, 50960, 50893, 50862,
    50963, 51003, 50885, 50878,
    50861
]

lab = pd.read_parquet(
    DATA / "lab_timeseries_18_v2.parquet"
)

lab = lab.merge(
    meta,
    on=KEYS,
    validate="many_to_one"
)

lab = lab.loc[
    lab.itemid.isin(LAB_IDS)
    & lab.charttime.le(lab.cutoff)
    & lab.storetime.le(lab.cutoff)
    & np.isfinite(lab.valuenum)
].copy()

# 기존 총칼슘 0 제외 규칙 유지
lab = lab.loc[
    ~(lab.itemid.eq(50893)
      & lab.valuenum.eq(0))
]

lab = lab.sort_values([
    "row", "charttime",
    "itemid", "storetime", "labevent_id"
])

lab = lab.drop_duplicates(
    ["row", "charttime", "itemid"],
    keep="last"
)

# Train 검사별 정규화
lab_stats = (
    lab.loc[lab.split.eq("train")]
    .groupby("itemid").valuenum
    .agg(["mean", "std"])
)

assert set(LAB_IDS).issubset(lab_stats.index)

lab_stats["std"] = (
    lab_stats["std"].replace(0, 1).fillna(1)
)

lab["z"] = (
    lab.valuenum
    - lab.itemid.map(lab_stats["mean"])
) / lab.itemid.map(lab_stats["std"])

# 17개 검사값 + 17개 관측 마스크 + 시간
lab_x = np.zeros(
    (len(base), LAB_MAX, 35),
    dtype=np.float32
)

lab_len = np.zeros(len(base), dtype=np.int32)
lab_truncated = 0

for row, g in lab.groupby("row"):

    values = g.pivot(
        index="charttime",
        columns="itemid",
        values="z"
    ).reindex(columns=LAB_IDS).sort_index()

    if len(values) > LAB_MAX:
        lab_truncated += 1

    values = values.tail(LAB_MAX)

    mask = values.notna().to_numpy()

    recency = (
        meta.loc[row, "cutoff"] - values.index
    ).total_seconds().to_numpy() / 86400

    assert (recency >= 0).all()

    x = np.column_stack([
        values.fillna(0).to_numpy(),
        mask.astype(float),
        np.log1p(recency)
    ])

    lab_x[row, :len(x)] = x
    lab_len[row] = len(x)

# 3. 과거 입원 데이터
prior = pd.read_csv(
    DATA / "prior_admissions_comorbidities_v2.csv",
    parse_dates=[
        "index_admittime",
        "prior_admittime",
        "prior_dischtime"
    ]
)

prior = prior.merge(
    meta,
    on=KEYS,
    validate="many_to_one"
)

assert prior.prior_hadm_id.ne(prior.hadm_id).all()

assert prior.prior_admittime.lt(
    prior.index_admittime
).all()

assert prior.prior_dischtime.lt(
    prior.index_admittime
).all()

assert prior.index_admittime.le(
    prior.cutoff
).all()

assert not prior.duplicated(
    KEYS + ["prior_hadm_id"]
).any()

PRIOR_COLS = [
    "prior_los_days",
    "prior_is_hf",
    "prior_diagnosis_count",
    "prior_has_icu",
    "prior_icu_los_days"
] + [
    c for c in prior.columns
    if c.startswith("has_")
    and c.endswith("_prior")
]

assert len(PRIOR_COLS) == 17

# Train 기준 정규화
tr = prior.loc[
    prior.split.eq("train"), PRIOR_COLS
]

mean = tr.mean()
std = tr.std().replace(0, 1).fillna(1)

assert mean.notna().all()

prior_x = np.zeros(
    (len(base), PRIOR_MAX, 35),
    dtype=np.float32
)

prior_len = np.zeros(
    len(base), dtype=np.int32
)

prior_truncated = 0

for row, g in prior.groupby("row"):

    g = g.sort_values([
        "prior_admittime", "prior_hadm_id"
    ])

    if len(g) > PRIOR_MAX:
        prior_truncated += 1

    g = g.tail(PRIOR_MAX)

    values = g[PRIOR_COLS]
    mask = values.notna().to_numpy()

    z = ((values - mean) / std).fillna(0)

    recency = (
        g.index_admittime - g.prior_dischtime
    ).dt.total_seconds().to_numpy() / 86400

    assert (recency > 0).all()

    x = np.column_stack([
        z.to_numpy(),
        mask.astype(float),
        np.log1p(recency)
    ])

    prior_x[row, :len(x)] = x
    prior_len[row] = len(x)

# 4. 품질 검증
assert np.isfinite(lab_x).all()
assert np.isfinite(prior_x).all()

assert set(
    base.loc[base.split.eq("train"), "subject_id"]
).isdisjoint(
    base.loc[base.split.eq("validation"), "subject_id"]
)

for name, lengths, truncated in [
    ("Lab", lab_len, lab_truncated),
    ("Prior", prior_len, prior_truncated)
]:

    print(f"\n[{name}]")
    print("Available:", (lengths > 0).sum())
    print("Empty:", (lengths == 0).sum())
    print("Truncated:", truncated)

    print(
        pd.Series(lengths)
        .describe().round(2).to_string()
    )

# 5. 저장
payload = {
    "subject_id": base.subject_id.to_numpy(),
    "hadm_id": base.hadm_id.to_numpy(),
    "split": base.split.to_numpy(dtype=str),
    "y": base[TARGET].to_numpy(dtype=np.int64),
    "lab_x": lab_x,
    "lab_len": lab_len,
    "prior_x": prior_x,
    "prior_len": prior_len,
    "lab_ids": np.array(LAB_IDS),
    "prior_columns": np.array(PRIOR_COLS),
    "lab_mean": lab_stats.loc[LAB_IDS, "mean"].to_numpy(),
    "lab_std": lab_stats.loc[LAB_IDS, "std"].to_numpy(),
    "prior_mean": mean.to_numpy(),
    "prior_std": std.to_numpy()
}

np.savez_compressed(OUT, **payload)

with np.load(OUT, allow_pickle=False) as saved:

    for key, value in payload.items():
        assert np.array_equal(saved[key], value)

print("\n[Sequence validation PASS]")
print("Lab shape:", lab_x.shape)
print("Prior shape:", prior_x.shape)
print("Output:", OUT)
