"""Joint ECG/CXR embedding fusion experiments."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from tabpfn import TabPFNClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
OUT = ROOT / "results/joint_embedding"

sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(
    0, str(ROOT / "experiments/ecg_waveform")
)

from run_tabpfn import make_features
from run_ecg_embedding_only import (
    MODEL_PARAMS,
    predict_batched,
)

KEYS = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

ECG = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status",
]

CXR = [
    "cxr_cardiomegaly",
    "cxr_pleural_effusion",
    "cxr_edema",
]

ECHO = [
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen",
]

ALL_EXTRA = ECG + CXR + ECHO

NUMERIC_EXTRA = [
    "heart_rate",
    "qrs_duration",
    "qtc_bazett",
] + ECHO

ECG_COLS = [
    f"ecg_emb_{i:04d}" for i in range(1024)
]

CXR_COLS = [
    f"cxr_emb_{i:04d}" for i in range(1024)
]

EXPERIMENTS = {
    "J0": ([], 0, 0),
    "J1": ([], 32, 32),
    "J2": ([], 32, 256),
    "J3": ([], 64, 32),
    "J4": ([], 64, 256),
    "J5": (ECHO, 0, 0),
    "J6": (ECHO, 32, 32),
    "J7": (ECHO, 32, 256),
    "J8": (ECHO, 64, 32),
    "J9": (ECHO, 64, 256),
    "J10": (ALL_EXTRA, 0, 0),
    "J11": (ALL_EXTRA, 32, 32),
    "J12": (ALL_EXTRA, 32, 256),
    "J13": (ALL_EXTRA, 64, 32),
    "J14": (ALL_EXTRA, 64, 256),
}


def load_data():

    split = pd.read_csv(
        DATA / "hf_split_index.csv"
    )

    assert len(split) == 8077
    assert not split.duplicated(KEYS).any()
    assert split.groupby("subject_id")[
        "split"
    ].nunique().max() == 1

    # Exclude Test from experiment inputs.
    dev = split[
        split["split"].isin(["train", "validation"])
    ].copy()

    assert len(dev) == 6858

    sources = [
        pd.read_csv(
            DATA / "hf_baseline_merged.csv"
        ),
        pd.read_csv(
            DATA / "hf_multimodal_features.csv",
            usecols=KEYS + ALL_EXTRA,
        ),
        pd.read_csv(
            DATA / "hf_ecg_waveform_embeddings.csv",
            usecols=KEYS + [
                "has_ecg_embedding"
            ] + ECG_COLS,
        ),
        pd.read_csv(
            DATA / "hf_cxr_image_embeddings.csv",
            usecols=KEYS + [
                "has_cxr_embedding"
            ] + CXR_COLS,
        ),
    ]

    df = dev

    for source in sources:

        assert len(source) == 8077
        assert not source.duplicated(KEYS).any()

        df = df.merge(
            source,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        assert df["_merge"].eq("both").all()
        df = df.drop(columns="_merge")

    assert len(df) == 6858

    df = df[
        df["has_ecg_embedding"].eq(1)
        & df["has_cxr_embedding"].eq(1)
    ].copy()

    train = df[
        df["split"].eq("train")
    ].reset_index(drop=True)

    val = df[
        df["split"].eq("validation")
    ].reset_index(drop=True)

    assert len(train) == 2189
    assert len(val) == 436

    assert train[TARGET].isin([0, 1]).all()
    assert val[TARGET].isin([0, 1]).all()

    assert train[TARGET].sum() == 559
    assert val[TARGET].sum() == 118

    assert train["subject_id"].nunique() == 1487
    assert val["subject_id"].nunique() == 297

    assert set(train.subject_id).isdisjoint(
        set(val.subject_id)
    )

    for frame in [train, val]:
        for cols in [ECG_COLS, CXR_COLS]:
            assert np.isfinite(
                frame[cols].to_numpy(dtype=float)
            ).all()

    return train, val


def fit_pca(train, val, cols, dimensions):

    pca = PCA(
        n_components=dimensions,
        svd_solver="full",
    )

    x_train = train[cols].to_numpy(dtype=np.float64)
    x_val = val[cols].to_numpy(dtype=np.float64)

    train_pca = pca.fit_transform(x_train)
    val_pca = pca.transform(x_val)

    assert np.isfinite(train_pca).all()
    assert np.isfinite(val_pca).all()

    return (
        train_pca.astype(np.float32),
        val_pca.astype(np.float32),
        np.cumsum(pca.explained_variance_ratio_),
    )


def build_features(
    clinical, frame, extra,
    ecg_pca, cxr_pca, e_dim, c_dim,
):

    x = clinical.copy().reset_index(drop=True)

    for col in extra:

        if col in NUMERIC_EXTRA:
            x[col] = pd.to_numeric(
                frame[col], errors="raise"
            ).astype(float)

        else:
            x[col] = (
                frame[col]
                .astype("string")
                .fillna("Unknown")
                .astype(str)
            )

    for prefix, array, dim in [
        ("ecg", ecg_pca, e_dim),
        ("cxr", cxr_pca, c_dim),
    ]:

        if dim:

            emb = pd.DataFrame(
                array[:, :dim],
                columns=[
                    f"{prefix}_pc_{i+1:03d}"
                    for i in range(dim)
                ],
            )

            x = pd.concat([x, emb], axis=1)

    expected = 54 + len(extra) + e_dim + c_dim

    assert x.shape == (len(frame), expected)
    assert not x.columns.duplicated().any()

    return x


def evaluate_predictions(y, p, ids):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    assert p.shape == y.shape
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    k = int(np.ceil(len(y) * 0.2))

    order = np.lexsort((ids, -p))
    captured = int(y[order[:k]].sum())

    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier_Score": brier_score_loss(y, p),
        "Precision@20": captured / k,
        "Recall@20": captured / y.sum(),
        "Captured@20": captured,
        "Selected@20": k,
        "Threshold@20": float(p[order[k-1]]),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS),
        required=True,
    )

    args = parser.parse_args()

    assert len(args.experiments) == len(
        set(args.experiments)
    )

    for name in args.experiments:
        for suffix in [
            "metrics.csv",
            "predictions.csv",
            "config.json",
        ]:
            path = OUT / f"{name}_{suffix}"

            if path.exists():
                raise FileExistsError(path)

    train, val = load_data()

    base_train, train_features = make_features(
        train, "M4"
    )

    base_val, val_features = make_features(
        val, "M4"
    )

    assert base_train.shape == (2189, 54)
    assert base_val.shape == (436, 54)

    assert list(train_features) == list(val_features)

    assert list(base_train.columns) == list(
        base_val.columns
    )

    print("[Joint cohort]")
    print("Train:", len(train))
    print("Validation:", len(val))
    print("Train readmissions:", train[TARGET].sum())
    print("Validation readmissions:", val[TARGET].sum())
    print("Clinical features:", base_train.shape[1])
    print("Common cohort validation: PASS")

    max_e = max(
        EXPERIMENTS[n][1] for n in args.experiments
    )

    max_c = max(
        EXPERIMENTS[n][2] for n in args.experiments
    )

    et = ev = ecg_variance = None
    ct = cv = cxr_variance = None

    if max_e:
        et, ev, ecg_variance = fit_pca(
            train, val, ECG_COLS, max_e
        )

    if max_c:
        ct, cv, cxr_variance = fit_pca(
            train, val, CXR_COLS, max_c
        )

    OUT.mkdir(parents=True, exist_ok=True)

    results = []

    for name in args.experiments:

        extra, e_dim, c_dim = EXPERIMENTS[name]

        xt = build_features(
            base_train, train, extra,
            et, ct, e_dim, c_dim
        )

        xv = build_features(
            base_val, val, extra,
            ev, cv, e_dim, c_dim
        )

        assert list(xt.columns) == list(xv.columns)

        print(f"\n[{name}]")
        print("Train:", xt.shape)
        print("Validation:", xv.shape)

        model = TabPFNClassifier(**MODEL_PARAMS)

        start = time.perf_counter()

        model.fit(
            xt,
            train[TARGET].to_numpy(dtype=int)
        )

        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()
        p = predict_batched(model, xv)
        predict_seconds = time.perf_counter() - start

        metrics = evaluate_predictions(
            val[TARGET].to_numpy(),
            p,
            val["hadm_id"].to_numpy(),
        )

        row = {
            "model": f"{name}_TabPFN",
            "input_dimensions": xt.shape[1],
            **metrics,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
        }

        predictions = val[KEYS + [TARGET]].copy()

        predictions["model"] = row["model"]
        predictions["risk_probability"] = p

        config = {
            "experiment": name,
            "train_samples": len(train),
            "validation_samples": len(val),
            "ecg_pca_dimensions": e_dim,
            "cxr_pca_dimensions": c_dim,
            "ecg_explained_variance": (
                float(ecg_variance[e_dim-1])
                if e_dim else None
            ),
            "cxr_explained_variance": (
                float(cxr_variance[c_dim-1])
                if c_dim else None
            ),
            "pca_fit_scope": "joint_train_only",
            "features": list(xt.columns),
            "dtypes": {
                col: str(dtype)
                for col, dtype in xt.dtypes.items()
            },
            "model_params": MODEL_PARAMS,
        }

        pd.DataFrame([row]).to_csv(
            OUT / f"{name}_metrics.csv",
            index=False,
            mode="x",
        )

        predictions.to_csv(
            OUT / f"{name}_predictions.csv",
            index=False,
            mode="x",
        )

        with (OUT / f"{name}_config.json").open(
            "x", encoding="utf-8"
        ) as f:
            json.dump(
                config, f, indent=2, default=str
            )

        results.append(row)

        print(
            pd.DataFrame([row])
            .round(4)
            .to_string(index=False)
        )

        del model

    print("\n[Validation comparison]")

    print(
        pd.DataFrame(results)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
