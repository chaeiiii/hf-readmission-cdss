import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ecgfounder_utils import preprocess_ecg, load_encoder


BASE = Path(__file__).resolve().parents[2]

QUALITY_PATH = (
    BASE / "results/ecg_waveform/ecg_waveform_quality.csv"
)

WAVEFORM_DIR = BASE / "data/ecg/waveforms"
RESULT_DIR = BASE / "results/ecg_waveform"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    quality = pd.read_csv(QUALITY_PATH)

    valid = quality.loc[
        quality["quality_pass"]
    ].copy()

    assert not valid["study_id"].duplicated().any()

    if args.limit is not None:
        valid = valid.sample(
            n=min(args.limit, len(valid)),
            random_state=42
        )

    valid = valid.reset_index(drop=True)

    device = torch.device("cuda:0")
    model = load_encoder(device)

    print("[Extraction settings]")
    print("Target ECG:", len(valid))
    print("Batch size:", args.batch_size)
    print("Device:", device)

    embeddings = []
    metadata = []
    failures = []

    start = time.perf_counter()

    for start_idx in tqdm(
        range(0, len(valid), args.batch_size),
        desc="ECG embedding extraction"
    ):
        batch = valid.iloc[
            start_idx:start_idx + args.batch_size
        ]

        signals = []
        batch_meta = []

        for row in batch.itertuples(index=False):
            try:
                x = preprocess_ecg(
                    WAVEFORM_DIR / row.path
                )

                signals.append(x)

                batch_meta.append({
                    "subject_id": row.subject_id,
                    "study_id": row.study_id
                })

            except Exception as e:
                failures.append({
                    "study_id": row.study_id,
                    "stage": "preprocessing",
                    "error": str(e)
                })

        if not signals:
            continue

        x = torch.stack(signals).to(device)

        with torch.inference_mode():
            _, features = model(x)

        features = features.cpu().numpy()

        assert features.shape == (
            len(signals), 1024
        )

        for meta, feature in zip(batch_meta, features):

            if not np.isfinite(feature).all():
                failures.append({
                    "study_id": meta["study_id"],
                    "stage": "embedding",
                    "error": "NaN or Inf"
                })
                continue

            if np.ptp(feature) == 0:
                failures.append({
                    "study_id": meta["study_id"],
                    "stage": "embedding",
                    "error": "Constant embedding"
                })
                continue

            metadata.append(meta)
            embeddings.append(feature)

    elapsed = time.perf_counter() - start

    if not embeddings:
        raise RuntimeError("No valid embeddings extracted")

    embeddings = np.stack(embeddings)

    meta_df = pd.DataFrame(metadata)

    feature_df = pd.DataFrame(
        embeddings,
        columns=[
            f"ecg_emb_{i:04d}"
            for i in range(1024)
        ]
    )

    result = pd.concat(
        [meta_df, feature_df],
        axis=1
    )

    assert len(result) + len(failures) == len(valid)

    mode = "test" if args.limit is not None else "strict"

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        RESULT_DIR / f"ecg_embeddings_{mode}.csv",
        index=False
    )

    pd.DataFrame(
        failures,
        columns=["study_id", "stage", "error"]
    ).to_csv(
        RESULT_DIR / f"embedding_failures_{mode}.csv",
        index=False
    )

    print("\n[Extraction summary]")
    print("Target:", len(valid))
    print("Success:", len(result))
    print("Failed:", len(failures))
    print("Embedding shape:", embeddings.shape)
    print("NaN:", np.isnan(embeddings).sum())
    print("Inf:", np.isinf(embeddings).sum())
    print("Duplicate study IDs:",
          result["study_id"].duplicated().sum())
    print("Duplicate embeddings:",
          feature_df.duplicated().sum())
    print("Constant dimensions:",
          (np.ptp(embeddings, axis=0) == 0).sum())

    print("\n[Embedding distribution]")
    print("Mean:", embeddings.mean())
    print("Std:", embeddings.std())
    print("Min:", embeddings.min())
    print("Max:", embeddings.max())

    print("\n[Processing time]")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Seconds per ECG: {elapsed / len(valid):.4f}")
    print(
        f"Estimated full extraction: "
        f"{elapsed / len(valid) * 6935 / 60:.2f} minutes"
    )


if __name__ == "__main__":
    main()
