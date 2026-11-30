"""Trace development-split outliers to machine landmarks; write aggregate evidence."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["subject_id", "hadm_id"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    split_path = args.cohort / "hf_split_index.csv"
    features_path = args.cohort / "data/processed/hf_multimodal_features.csv"
    for path, expected in [
        (split_path, "0682cb984a43e691d81286dbfc3f25905b3c52e38badabf58ae8f7964f0405aa"),
        (features_path, "92e077bb6e5739055632478b7acc696f6e989daf23d3ccf3ee670afb50eb67d8"),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    split = pd.read_csv(split_path)
    split = split[split.split.isin(["train", "validation"])]
    features = pd.read_csv(features_path, usecols=KEYS + ["qrs_duration"])
    data = split.merge(features, on=KEYS, validate="one_to_one")
    selected = pd.read_csv(args.cohort / "ecg/features/ecg_features_180d_v3.csv",
                           usecols=KEYS + ["ecg_study_id", "qrs_duration"])
    data = data.merge(selected, on=KEYS, validate="one_to_one", suffixes=("", "_source"))
    assert len(data) == len(split) == 6858
    np.testing.assert_equal(data.qrs_duration.to_numpy(), data.qrs_duration_source.to_numpy())
    invalid = data[data.qrs_duration.gt(1000)].rename(columns={"ecg_study_id": "study_id"})
    keys = ["subject_id", "study_id"]
    wanted = invalid[keys].drop_duplicates()
    matches = []
    for raw in pd.read_csv(args.cohort / "ecg/machine_measurements.csv", chunksize=80000,
                           usecols=keys + ["qrs_onset", "qrs_end", "t_end", "rr_interval"]):
        matches.append(raw.merge(wanted, on=keys, validate="many_to_one"))
    matched = invalid.merge(pd.concat(matches), on=keys, validate="many_to_one")
    assert len(matched) == len(invalid)
    np.testing.assert_equal((matched.qrs_end - matched.qrs_onset).to_numpy(),
                            matched.qrs_duration.to_numpy())
    args.out.mkdir(parents=True, exist_ok=True)
    counts = data.groupby("split").qrs_duration.agg(
        admissions="size", missing_before=lambda x: x.isna().sum(),
        invalid=lambda x: x.gt(1000).sum(), missing_after=lambda x: x.mask(x.gt(1000)).isna().sum())
    counts.to_csv(args.out / "qrs_counts.csv", mode="x")
    evidence = matched.groupby(["split", "qrs_onset", "qrs_end", "qrs_duration",
                                "t_end", "rr_interval"], dropna=False).agg(
        admissions=("hadm_id", "size"), studies=("study_id", "nunique"))
    evidence.to_csv(args.out / "qrs_source.csv", mode="x")
    print(counts.to_string())
    print(evidence.to_string())


if __name__ == "__main__":
    main()
