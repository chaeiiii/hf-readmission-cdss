from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RES = ROOT / "results"

K = ["subject_id", "hadm_id"]
SK = ["subject_id", "study_id"]

base = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet"
)

assert len(base) == 6456
assert not base.duplicated(K).any()

assert base.split.value_counts().to_dict() == {
    "train": 4540,
    "validation": 926,
    "test": 990
}

base["prediction_time"] = pd.to_datetime(
    base["prediction_time"], errors="raise"
)

configs = {
    "ecg": {
        "files": [
            RES / "ecg_waveform/ecg_embeddings_6h_combined.csv",
            RES / "ecg_waveform/additional_48h/ecg_embeddings_strict.csv"
        ],
        "study": "ecg_study_id",
        "time": "ecg_acquisition_time",
        "expected": 5634,
        "expected_available": 5510,
        "output": "hf_ecg_waveform_embeddings_48h.csv"
    },
    "cxr": {
        "files": [
            RES / "cxr_image/cxr_study_embeddings_6h_combined.csv",
            RES / "cxr_image/additional_48h/cxr_study_embeddings.csv"
        ],
        "study": "cxr_study_id",
        "time": "cxr_acquisition_time",
        "expected": 2769,
        "expected_available": 2769,
        "output": "hf_cxr_image_embeddings_48h.csv"
    }
}

outputs = {}
summary = []

for mod, cfg in configs.items():
    print(f"\n[{mod.upper()} integration]")

    study = cfg["study"]
    time_col = cfg["time"]

    selected = base[
        K + ["split", "prediction_time", study, time_col]
    ].copy()

    selected[time_col] = pd.to_datetime(
        selected[time_col], errors="raise"
    )

    has_exam = selected[study].notna()

    assert selected.loc[
        has_exam, time_col
    ].notna().all()

    assert (
        selected.loc[has_exam, time_col]
        <= selected.loc[has_exam, "prediction_time"]
    ).all()

    selected[study] = selected[study].astype("Int64")

    unique = selected.loc[
        has_exam, ["subject_id", study]
    ].drop_duplicates()

    assert len(unique) == cfg["expected"]

    cols = [
        f"{mod}_emb_{i:04d}"
        for i in range(1024)
    ]

    frames = []

    for source, path in zip(
        ["reused", "new"], cfg["files"]
    ):
        df = pd.read_csv(path)

        assert set(SK + cols).issubset(df.columns)
        assert not df.duplicated(SK).any()

        df = df[SK + cols].copy()
        df[SK] = df[SK].astype("int64")

        z = df[cols].to_numpy(dtype=np.float32)

        assert z.shape[1] == 1024
        assert np.isfinite(z).all()
        assert (np.ptp(z, axis=1) > 0).all()

        df["embedding_source"] = source
        frames.append(df)

        print(source, "pool:", len(df))

    pool = pd.concat(frames, ignore_index=True)

    assert not pool.duplicated(SK).any()

    pool = pool.rename(
        columns={"study_id": study}
    )

    joined = selected.merge(
        pool,
        on=["subject_id", study],
        how="left",
        validate="many_to_one",
        sort=False
    )

    assert len(joined) == 6456
    assert joined[K].equals(selected[K])

    available = joined["embedding_source"].notna()

    assert not (available & ~has_exam).any()

    assert joined.loc[
        available, cols
    ].notna().all().all()

    assert joined.loc[
        ~available, cols
    ].isna().all().all()

    if mod == "ecg":
        quality = pd.read_csv(
            RES / "ecg_waveform/additional_48h/ecg_waveform_quality.csv"
        )

        failed = quality.loc[
            ~quality["quality_pass"], SK
        ].copy()

        failed_keys = set(
            failed.itertuples(index=False, name=None)
        )

        missing_keys = set(
            joined.loc[
                has_exam & ~available,
                ["subject_id", study]
            ].itertuples(index=False, name=None)
        )

        assert missing_keys == failed_keys

    n_available = len(
        joined.loc[
            available, ["subject_id", study]
        ].drop_duplicates()
    )

    assert n_available == cfg["expected_available"]

    joined[f"has_{mod}"] = has_exam.astype(int)
    joined[f"has_{mod}_embedding"] = available.astype(int)

    joined["embedding_status"] = np.select(
        [
            ~has_exam,
            has_exam & ~available,
            joined.embedding_source.eq("reused"),
            joined.embedding_source.eq("new")
        ],
        [
            "no_exam",
            "quality_failed",
            "reused",
            "new"
        ],
        default="unexpected"
    )

    assert not joined.embedding_status.eq(
        "unexpected"
    ).any()

    counts = pd.crosstab(
        joined.split,
        joined.embedding_status
    ).reindex(
        index=["train", "validation", "test"],
        columns=[
            "no_exam", "quality_failed",
            "reused", "new"
        ],
        fill_value=0
    )

    counts["available"] = (
        counts["reused"] + counts["new"]
    )

    counts["total"] = counts[
        ["no_exam", "quality_failed", "reused", "new"]
    ].sum(axis=1)

    counts["coverage_pct"] = (
        counts.available / counts.total * 100
    )

    print("\n[Admission-level coverage]")
    print(counts.round(2))

    print("\n[Study-level coverage]")
    print("Required:", cfg["expected"])
    print("Available:", n_available)
    print("Missing:", cfg["expected"] - n_available)

    output = joined[
        K + [
            study,
            f"has_{mod}",
            f"has_{mod}_embedding"
        ] + cols
    ].copy()

    assert output.shape == (6456, 1029)

    outputs[DATA / cfg["output"]] = output

    audit = joined[
        K + [
            "split", study, time_col,
            "prediction_time", "embedding_status"
        ]
    ]

    outputs[
        DATA / f"hf_{mod}_embedding_audit_48h.csv"
    ] = audit

    counts = counts.reset_index()
    counts.insert(0, "modality", mod)
    summary.append(counts)

    print("[Integration validation] PASS")

out = RES / "embedding_integration_48h_01"

assert not out.exists()
assert all(not p.exists() for p in outputs)

out.mkdir(parents=True)

for path, df in outputs.items():
    df.to_csv(path, index=False, mode="x")
    print("Saved:", path, df.shape)

pd.concat(summary, ignore_index=True).to_csv(
    out / "coverage_summary.csv",
    index=False
)

print("\n[ALL INTEGRATION CHECKS] PASS")
