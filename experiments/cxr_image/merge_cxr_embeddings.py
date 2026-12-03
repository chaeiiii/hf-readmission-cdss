"""Merge CXR study embeddings into the HF admission cohort."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path("data/processed")
KEYS = ["subject_id", "hadm_id"]
STUDY_KEYS = ["subject_id", "cxr_study_id"]

COLS = [
    f"cxr_emb_{i:04d}"
    for i in range(1024)
]


def main():
    output = DATA / "hf_cxr_image_embeddings.csv"

    if output.exists():
        raise FileExistsError(output)

    cohort = pd.read_csv(
        DATA / "hf_baseline_merged.csv",
        usecols=KEYS
    )

    cxr = pd.read_csv(
        "data/cxr/cxr_features_14labels.csv",
        usecols=KEYS + ["cxr_study_id", "has_cxr"],
        dtype={"cxr_study_id": "Int64"}
    )

    emb = pd.read_csv(
        "results/cxr_image/cxr_study_embeddings.csv",
        usecols=["subject_id", "study_id"] + COLS
    ).rename(
        columns={"study_id": "cxr_study_id"}
    )

    emb["cxr_study_id"] = (
        emb["cxr_study_id"].astype("Int64")
    )

    split = pd.read_csv(
        DATA / "hf_split_index.csv"
    )

    assert len(cohort) == 8077
    assert len(cxr) == 8077
    assert len(split) == 8077
    assert len(emb) == 3312

    for frame in [cohort, cxr, split]:
        assert not frame.duplicated(KEYS).any()

    assert not emb.duplicated(STUDY_KEYS).any()
    assert emb[STUDY_KEYS].notna().all().all()
    assert np.isfinite(emb[COLS].to_numpy()).all()

    assert cxr["has_cxr"].isin([0, 1]).all()

    assert cxr["cxr_study_id"].notna().eq(
        cxr["has_cxr"].eq(1)
    ).all()

    df = cohort.merge(
        cxr,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
        sort=False
    )

    assert df["_merge"].eq("both").all()

    df = df.drop(columns="_merge").merge(
        emb,
        on=STUDY_KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
        sort=False
    )

    df["has_cxr_embedding"] = (
        df["_merge"].eq("both").astype("int8")
    )

    df = df.drop(columns="_merge")

    result = df[
        KEYS
        + [
            "cxr_study_id",
            "has_cxr",
            "has_cxr_embedding"
        ]
        + COLS
    ].copy()

    assert result.shape == (8077, 1029)
    assert not result.duplicated(KEYS).any()

    pd.testing.assert_frame_equal(
        cohort.reset_index(drop=True),
        result[KEYS].reset_index(drop=True)
    )

    assert result["has_cxr"].eq(
        result["has_cxr_embedding"]
    ).all()

    mask = result["has_cxr_embedding"].eq(1)

    assert mask.sum() == 3312
    assert (~mask).sum() == 4765

    assert np.isfinite(
        result.loc[mask, COLS].to_numpy()
    ).all()

    assert result.loc[
        ~mask, COLS
    ].isna().all().all()

    used_keys = result.loc[
        mask, STUDY_KEYS
    ]

    assert not used_keys.duplicated(STUDY_KEYS).any()

    assert set(map(tuple, used_keys.to_numpy())) == set(
        map(tuple, emb[STUDY_KEYS].to_numpy())
    )

    audit = result[
        KEYS + ["has_cxr_embedding"]
    ].merge(
        split,
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    assert audit["_merge"].eq("both").all()

    assert audit.groupby(
        "subject_id"
    )["split"].nunique().max() == 1

    summary = audit.groupby("split").agg(
        admissions=("hadm_id", "size"),
        available=("has_cxr_embedding", "sum")
    )

    expected = {
        "train": 2274,
        "validation": 454,
        "test": 584
    }

    assert summary["available"].to_dict() == expected

    summary["coverage_pct"] = (
        summary["available"]
        / summary["admissions"] * 100
    ).round(2)

    print("[Merged dataset]")
    print("Shape:", result.shape)
    print("Available:", mask.sum())
    print("Unavailable:", (~mask).sum())
    print("Coverage (%):", round(mask.mean()*100, 2))
    print("Unused study embeddings: 0")
    print("Patient split overlap: 0")

    print("\n[Coverage by split]")
    print(summary.to_string())

    result.to_csv(
        output,
        index=False,
        mode="x"
    )

    saved = pd.read_csv(
        output,
        dtype={"cxr_study_id": "Int64"}
    )

    metadata = KEYS + [
        "cxr_study_id",
        "has_cxr",
        "has_cxr_embedding"
    ]

    pd.testing.assert_frame_equal(
        result[metadata],
        saved[metadata],
        check_dtype=False
    )

    np.testing.assert_allclose(
        result[COLS].to_numpy(dtype=np.float32),
        saved[COLS].to_numpy(dtype=np.float32),
        rtol=1e-6,
        atol=1e-7,
        equal_nan=True
    )

    print("\nSave/reload validation: PASS")
    print("Saved:", output)
    print("Cohort merge: PASS")


if __name__ == "__main__":
    main()
