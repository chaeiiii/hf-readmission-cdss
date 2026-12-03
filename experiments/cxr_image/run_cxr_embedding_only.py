"""C3: CXR image embedding-only prediction."""

from pathlib import Path
import argparse
import gc
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from sklearn.decomposition import PCA
from tabpfn import TabPFNClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from run_tabpfn import evaluate

DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "cxr_image"

KEYS = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
COLS = [f"cxr_emb_{i:04d}" for i in range(1024)]

SEED = 42
BATCH_SIZE = 32
DIMS = [8, 16, 32, 64, 128, 256, 1024]

MODEL_PARAMS = {
    "device": "cuda",
    "n_estimators": 4,
    "random_state": SEED,
    "fit_mode": "low_memory",
    "memory_saving_mode": "auto",
    "ignore_pretraining_limits": False,
}


def load_data():
    emb = pd.read_csv(
        DATA / "hf_cxr_image_embeddings.csv",
        usecols=KEYS + ["has_cxr_embedding"] + COLS,
    )

    split = pd.read_csv(DATA / "hf_split_index.csv")

    baseline = pd.read_csv(
        DATA / "hf_baseline_merged.csv",
        usecols=KEYS + [TARGET],
    )

    df = emb.merge(
        split, on=KEYS, validate="one_to_one"
    )

    assert len(df) == 8077
    assert df.groupby("subject_id")["split"].nunique().max() == 1

    df = df.loc[
        df["split"].isin(["train", "validation"])
        & df["has_cxr_embedding"].eq(1)
    ].merge(
        baseline,
        on=KEYS,
        validate="one_to_one",
    )

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "validation"].copy()

    assert len(train) == 2274
    assert len(val) == 454
    assert train[TARGET].sum() == 582
    assert val[TARGET].sum() == 122
    assert not set(train["subject_id"]) & set(val["subject_id"])

    assert train[TARGET].isin([0, 1]).all()
    assert val[TARGET].isin([0, 1]).all()

    return train, val


def predict_batched(model, x):
    positive_index = list(model.classes_).index(1)

    return np.concatenate([
        model.predict_proba(
            x[start:start + BATCH_SIZE]
        )[:, positive_index]
        for start in range(0, len(x), BATCH_SIZE)
    ])


def evaluate_top20(y, p, hadm_ids):
    k = int(np.ceil(len(y) * 0.20))

    # 동일 확률이면 hadm_id 순으로 결정
    order = np.lexsort((hadm_ids, -p))
    selected = order[:k]

    captured = int(y[selected].sum())

    return {
        "Selected@20": k,
        "Captured@20": captured,
        "Precision@20": captured / k,
        "Recall@20": captured / y.sum(),
        "Threshold@20": float(p[selected[-1]]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dims",
        nargs="+",
        type=int,
        choices=DIMS,
        default=DIMS,
    )
    args = parser.parse_args()

    assert torch.cuda.is_available()

    train, val = load_data()

    x_train = train[COLS].to_numpy(dtype=np.float64)
    x_val = val[COLS].to_numpy(dtype=np.float64)

    y_train = train[TARGET].to_numpy(dtype=int)
    y_val = val[TARGET].to_numpy(dtype=int)

    assert np.isfinite(x_train).all()
    assert np.isfinite(x_val).all()

    print("[Dataset]")
    print("Train:", x_train.shape)
    print("Train readmissions:", y_train.sum())
    print("Validation:", x_val.shape)
    print("Validation readmissions:", y_val.sum())

    pca_dims = [n for n in args.dims if n < 1024]

    if pca_dims:
        pca = PCA(
            n_components=max(pca_dims),
            svd_solver="full",
        )

        z_train = pca.fit_transform(x_train)
        z_val = pca.transform(x_val)

        cumulative = np.cumsum(
            pca.explained_variance_ratio_
        )

    metrics = []

    for dim in args.dims:
        variant = (
            f"C3_PCA{dim}"
            if dim < 1024
            else "C3_Raw1024"
        )

        print(f"\n[{variant}]", flush=True)

        metric_path = OUT / f"{variant}_metrics.csv"
        pred_path = OUT / f"{variant}_predictions.csv"

        if metric_path.exists() or pred_path.exists():
            raise FileExistsError(
                f"Existing result: {variant}"
            )

        if dim == 1024:
            xt = x_train.astype(np.float32)
            xv = x_val.astype(np.float32)
            explained = 1.0
        else:
            xt = z_train[:, :dim].astype(np.float32)
            xv = z_val[:, :dim].astype(np.float32)
            explained = float(cumulative[dim - 1])

        assert xt.shape == (2274, dim)
        assert xv.shape == (454, dim)

        print("Train:", xt.shape)
        print("Validation:", xv.shape)
        print("Explained variance:", explained)

        start = time.perf_counter()

        model = None

        try:
            model = TabPFNClassifier(**MODEL_PARAMS)

            model.fit(xt, y_train)
            fit_seconds = time.perf_counter() - start

            predict_start = time.perf_counter()
            prob = predict_batched(model, xv)

            predict_seconds = (
                time.perf_counter() - predict_start
            )

            assert len(prob) == len(y_val)
            assert np.isfinite(prob).all()
            assert ((prob >= 0) & (prob <= 1)).all()

            result = evaluate(
                y_val, prob, variant
            )

            result.update(
                evaluate_top20(
                    y_val,
                    prob,
                    val["hadm_id"].to_numpy(),
                )
            )

            result.update({
                "input_dimensions": dim,
                "explained_variance": explained,
                "train_samples": len(train),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            })

            pred = val[KEYS + [TARGET]].copy()
            pred["model"] = result["model"]
            pred["risk_probability"] = prob

            pred.to_csv(
                pred_path, index=False, mode="x"
            )

            pd.DataFrame([result]).to_csv(
                metric_path, index=False, mode="x"
            )

            metrics.append(result)

            print(
                pd.DataFrame([result])[[
                    "model",
                    "AUROC",
                    "AUPRC",
                    "Brier_Score",
                    "Precision@20",
                    "Recall@20",
                    "Captured@20",
                ]].round(4).to_string(index=False),
                flush=True,
            )

        finally:
            del model, xt, xv
            gc.collect()
            torch.cuda.empty_cache()

    config = {
        "model_params": MODEL_PARAMS,
        "predict_batch_size": BATCH_SIZE,
        "dimensions": args.dims,
        "pca_fit_split": "train",
        "pca_solver": "full",
        "standardization": False,
        "test_evaluated": False,
        "top20_rounding": "ceil",
        "top20_tie_break": "hadm_id_ascending",
    }

    config_path = OUT / (
        "C3_config_"
        + "_".join(map(str, args.dims))
        + ".json"
    )

    with config_path.open("x", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\n[Validation comparison]")

    print(
        pd.DataFrame(metrics)[[
            "model",
            "input_dimensions",
            "AUROC",
            "AUPRC",
            "Brier_Score",
            "Precision@20",
            "Recall@20",
            "Captured@20",
            "fit_seconds",
            "predict_seconds",
        ]].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
