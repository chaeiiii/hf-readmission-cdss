"""Aggregate unique CXR image embeddings by study."""

from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("results/cxr_image")
KEYS = ["subject_id", "study_id"]

COLS = [
    f"cxr_emb_{i:04d}"
    for i in range(1024)
]


def main():
    output = OUT / "cxr_study_embeddings.csv"

    if output.exists():
        raise FileExistsError(output)

    df = pd.read_csv(
        OUT / "cxr_embeddings_strict.csv"
    )

    assert len(df) == 3654
    assert df["dicom_id"].is_unique
    assert df["study_id"].nunique() == 3312

    df[COLS] = df[COLS].astype(np.float32)

    assert np.isfinite(df[COLS].to_numpy()).all()

    # Record original image counts.
    original_counts = (
        df.groupby(KEYS)
        .size()
        .rename("n_images_original")
    )

    # Remove the audited duplicate within the same study.
    unique = (
        df.sort_values(KEYS + ["dicom_id"])
        .drop_duplicates(
            subset=KEYS + COLS,
            keep="first"
        )
        .copy()
    )

    assert len(df) - len(unique) == 1
    assert len(unique) == 3653

    used_counts = (
        unique.groupby(KEYS)
        .size()
        .rename("n_images_used")
    )

    # Mean pooling across unique frontal images.
    pooled = (
        unique.groupby(KEYS)[COLS]
        .mean()
    )

    study = (
        original_counts.to_frame()
        .join(used_counts)
        .join(pooled)
        .reset_index()
    )

    assert len(study) == 3312
    assert not study.duplicated(KEYS).any()

    assert study["n_images_original"].sum() == 3654
    assert study["n_images_used"].sum() == 3653

    assert (
        study["n_images_used"]
        <= study["n_images_original"]
    ).all()

    z = study[COLS].to_numpy(dtype=np.float32)

    assert z.shape == (3312, 1024)
    assert np.isfinite(z).all()
    assert (np.ptp(z, axis=1) > 0).all()

    # Single-image studies must preserve their embeddings.
    single = study.loc[
        study["n_images_used"].eq(1),
        KEYS + COLS
    ]

    single_images = unique[KEYS + COLS].merge(
        single[KEYS],
        on=KEYS,
        how="inner",
        validate="many_to_one"
    )

    assert len(single_images) == len(single)
    assert not single_images.duplicated(KEYS).any()

    check = single.merge(
        single_images,
        on=KEYS,
        validate="one_to_one",
        suffixes=("_study", "_image")
    )

    assert len(check) == len(single)

    np.testing.assert_array_equal(
        check[[c + "_study" for c in COLS]].to_numpy(),
        check[[c + "_image" for c in COLS]].to_numpy()
    )

    print("[Aggregation summary]")
    print("Original images:", len(df))
    print("Duplicate images removed:", len(df) - len(unique))
    print("Unique images used:", len(unique))
    print("Unique studies:", len(study))
    print("Embedding shape:", z.shape)
    print("Output shape:", study.shape)

    print("\n[Original image count per study]")
    print(study["n_images_original"].value_counts().sort_index())

    print("\n[Used image count per study]")
    print(study["n_images_used"].value_counts().sort_index())

    print("\n[Embedding quality]")
    print("NaN:", np.isnan(z).sum())
    print("Inf:", np.isinf(z).sum())
    print("Constant embeddings:", (np.ptp(z, axis=1) == 0).sum())
    print("Constant dimensions:", (np.ptp(z, axis=0) == 0).sum())
    print("Duplicate embeddings:", len(z) - len(np.unique(z, axis=0)))

    print("\nSingle-image preservation: PASS")

    study.to_csv(output, index=False, mode="x")

    saved = pd.read_csv(output)

    pd.testing.assert_frame_equal(
        study[KEYS].reset_index(drop=True),
        saved[KEYS].reset_index(drop=True)
    )

    np.testing.assert_allclose(
        z,
        saved[COLS].to_numpy(dtype=np.float32),
        rtol=1e-6,
        atol=1e-7
    )

    print("Save/reload validation: PASS")
    print("Saved:", output)
    print("Study aggregation: PASS")


if __name__ == "__main__":
    main()
