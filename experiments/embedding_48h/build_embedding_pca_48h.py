from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/embedding_pca_48h"

K = ["subject_id", "hadm_id"]

base = pd.read_parquet(
    DATA / "hf_multimodal_structured_48h.parquet",
    columns=K + ["split"]
)

configs = {
    "ecg": {
        "input": "hf_ecg_waveform_embeddings_48h.csv",
        "output": "hf_ecg_waveform_pca64_48h.csv",
        "n_components": 64,
        "expected_train": 3891
    },
    "cxr": {
        "input": "hf_cxr_image_embeddings_48h.csv",
        "output": "hf_cxr_image_pca32_48h.csv",
        "n_components": 32,
        "expected_train": 1896
    }
}

assert not OUT.exists()
assert all(
    not (DATA / cfg["output"]).exists()
    for cfg in configs.values()
)

outputs = {}
models = {}
summary = []

for mod, cfg in configs.items():
    print(f"\n[{mod.upper()} PCA]")

    df = pd.read_csv(DATA / cfg["input"])

    df = base.merge(
        df, on=K, how="left",
        validate="one_to_one"
    )

    study = f"{mod}_study_id"
    flag = f"has_{mod}_embedding"

    cols = [
        f"{mod}_emb_{i:04d}"
        for i in range(1024)
    ]

    n = cfg["n_components"]

    available = df[flag].eq(1)

    train = df.loc[
        df.split.eq("train") & available
    ].copy()

    assert len(train) == cfg["expected_train"]

    # 동일 study의 중복 연결 제거
    unique_train = train.drop_duplicates(
        ["subject_id", study]
    )

    x_train = unique_train[cols].to_numpy(
        dtype=np.float32
    )

    assert np.isfinite(x_train).all()

    # Train 고유 study에서만 PCA 학습
    pca = PCA(
        n_components=n,
        svd_solver="randomized",
        whiten=False,
        random_state=42
    )

    pca.fit(x_train)

    # 모든 split의 확보군에 transform만 적용
    x_all = df.loc[
        available, cols
    ].to_numpy(dtype=np.float32)

    z = pca.transform(x_all)

    assert z.shape == (available.sum(), n)
    assert np.isfinite(z).all()

    # 임베딩 미확보 입원은 NaN 유지
    pc_cols = [
        f"{mod}_pca_{i:03d}"
        for i in range(n)
    ]

    values = np.full(
        (len(df), n),
        np.nan,
        dtype=np.float32
    )

    values[available.to_numpy()] = z

    result = pd.concat([
        df[K + [
            study,
            f"has_{mod}",
            flag
        ]].reset_index(drop=True),

        pd.DataFrame(
            values,
            columns=pc_cols
        )
    ], axis=1)

    assert len(result) == 6456
    assert result[K].equals(base[K])
    assert result.loc[
        available, pc_cols
    ].notna().all().all()

    assert result.loc[
        ~available, pc_cols
    ].isna().all().all()

    variance = float(
        pca.explained_variance_ratio_.sum()
    )

    print("Train admissions:", len(train))
    print("Train unique studies:", len(unique_train))
    print("Original dimension:", 1024)
    print("PCA dimension:", n)
    print("Explained variance:", round(variance, 6))
    print("Available admissions:", int(available.sum()))
    print("Missing admissions:", int((~available).sum()))
    print("Output shape:", result.shape)

    outputs[DATA / cfg["output"]] = result

    models[f"{mod}_pca{n}.joblib"] = {
        "pca": pca,
        "input_features": cols,
        "output_features": pc_cols,
        "fit_split": "train",
        "fit_unit": "unique_study",
        "cutoff_hours": 48
    }

    summary.append({
        "modality": mod,
        "original_dim": 1024,
        "pca_dim": n,
        "train_admissions": len(train),
        "train_unique_studies": len(unique_train),
        "available_admissions": int(available.sum()),
        "missing_admissions": int((~available).sum()),
        "explained_variance_ratio": variance
    })

    print("[PCA validation] PASS")

OUT.mkdir(parents=True)

for path, result in outputs.items():
    result.to_csv(path, index=False, mode="x")
    print("Saved:", path)

for name, obj in models.items():
    path = OUT / name

    joblib.dump(obj, path)

    loaded = joblib.load(path)

    np.testing.assert_array_equal(
        obj["pca"].components_,
        loaded["pca"].components_
    )

    print("Saved/reloaded:", path)

pd.DataFrame(summary).to_csv(
    OUT / "pca_summary.csv",
    index=False
)

config = {
    "cutoff_hours": 48,
    "fit_split": "train",
    "fit_unit": "unique_study",
    "standard_scaler": False,
    "whiten": False,
    "svd_solver": "randomized",
    "random_state": 42,
    "missing_policy": "retain_nan",
    "sklearn_version": sklearn.__version__,
    "test_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\n[Final PCA summary]")
print(pd.DataFrame(summary).to_string(index=False))

print("\n[ALL PCA CHECKS] PASS")
