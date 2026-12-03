"""Extract frozen DenseNet121 embeddings from validated CXR images."""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from tqdm import tqdm

from cxr_encoder_utils import (
    preprocess_cxr,
    load_encoder,
    EMBEDDING_DIM,
)


ROOT = Path("data/cxr/images")
OUT = Path("results/cxr_image")

QUALITY = OUT / "cxr_image_quality.csv"

BATCH_SIZE = 32

KEYS = [
    "subject_id",
    "study_id",
    "dicom_id",
    "ViewPosition",
]


def main():
    quality = pd.read_csv(QUALITY)

    assert len(quality) == 3654
    assert quality["dicom_id"].is_unique

    df = quality.loc[
        quality["status"].eq("PASS")
    ].reset_index(drop=True)

    assert len(df) == 3654
    assert df["study_id"].nunique() == 3312
    assert df["path"].is_unique

    output_path = OUT / "cxr_embeddings_strict.csv"
    failure_path = OUT / "cxr_embedding_failures_strict.csv"

    for path in [output_path, failure_path]:
        if path.exists():
            raise FileExistsError(path)

    assert all(
        (ROOT / p).is_file()
        for p in df["path"]
    )

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")
    model = load_encoder(device)

    assert not model.training
    assert not any(
        p.requires_grad for p in model.parameters()
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    embeddings = []
    metadata = []
    failures = []

    for offset in tqdm(
        range(0, len(df), BATCH_SIZE),
        desc="CXR embedding extraction"
    ):
        batch_df = df.iloc[
            offset:offset + BATCH_SIZE
        ]

        images = []
        valid_rows = []

        for _, row in batch_df.iterrows():
            try:
                image = preprocess_cxr(
                    ROOT / row["path"]
                )

                images.append(image)
                valid_rows.append(row)

            except Exception as e:
                failures.append({
                    **row[KEYS].to_dict(),
                    "reason": str(e),
                })

        if not images:
            continue

        x = torch.stack(images).to(device)

        with torch.inference_mode():
            z = model.features2(x).cpu().numpy()

        assert z.shape == (
            len(valid_rows), EMBEDDING_DIM
        )

        for row, vector in zip(valid_rows, z):
            if not np.isfinite(vector).all():
                failures.append({
                    **row[KEYS].to_dict(),
                    "reason": "non_finite_embedding",
                })

            elif np.ptp(vector) == 0:
                failures.append({
                    **row[KEYS].to_dict(),
                    "reason": "constant_embedding",
                })

            else:
                embeddings.append(vector)
                metadata.append(row[KEYS].to_dict())

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    assert embeddings, "No embeddings extracted"

    z = np.stack(embeddings).astype(np.float32)

    meta = pd.DataFrame(metadata, columns=KEYS)

    cols = [
        f"cxr_emb_{i:04d}"
        for i in range(EMBEDDING_DIM)
    ]

    result = pd.concat(
        [
            meta,
            pd.DataFrame(z, columns=cols),
        ],
        axis=1,
    )

    failed = pd.DataFrame(
        failures,
        columns=KEYS + ["reason"]
    )

    assert len(result) + len(failed) == len(df)
    assert result["dicom_id"].is_unique
    assert np.isfinite(z).all()

    constant_dims = int(
        (np.ptp(z, axis=0) == 0).sum()
    )

    duplicate_embeddings = (
        len(z) - len(np.unique(z, axis=0))
    )

    result.to_csv(
        output_path, index=False, mode="x"
    )

    failed.to_csv(
        failure_path, index=False, mode="x"
    )

    print("\n[Extraction summary]")
    print("Target:", len(df))
    print("Successful:", len(result))
    print("Failed:", len(failed))
    print("Unique studies:", result["study_id"].nunique())
    print("Embedding shape:", z.shape)
    print("Output shape:", result.shape)
    print("Dtype:", z.dtype)

    print("\n[Embedding quality]")
    print("NaN:", np.isnan(z).sum())
    print("Inf:", np.isinf(z).sum())
    print("Min:", z.min())
    print("Max:", z.max())
    print("Mean:", z.mean())
    print("Std:", z.std())
    print("Constant embeddings:",
          (np.ptp(z, axis=1) == 0).sum())
    print("Constant dimensions:", constant_dims)
    print("Duplicate embeddings:", duplicate_embeddings)

    print("\n[Extraction by view]")
    print(result["ViewPosition"].value_counts())

    print("\n[Performance]")
    print("Elapsed seconds:", round(elapsed, 3))
    print("Images per second:", round(len(z)/elapsed, 3))
    print("Peak GPU allocated (MiB):",
          round(torch.cuda.max_memory_allocated(device)/1024**2, 2))

    print("\nSaved:", output_path)
    print("Saved:", failure_path)

    if len(failed):
        print("Full extraction: REVIEW REQUIRED")
    else:
        print("Full extraction: PASS")


if __name__ == "__main__":
    main()
