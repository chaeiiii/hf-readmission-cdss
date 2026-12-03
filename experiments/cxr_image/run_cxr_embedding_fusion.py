"""CXR embedding fusion experiments on the common cohort."""

import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import torch

from sklearn.decomposition import PCA
from tabpfn import TabPFNClassifier

from run_cxr_embedding_only import (
    DATA,
    OUT,
    KEYS,
    TARGET,
    COLS,
    MODEL_PARAMS,
    BATCH_SIZE,
    load_data,
    predict_batched,
    evaluate_top20,
    evaluate,
)

from run_tabpfn import make_features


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
    "echo_lvef",
    "echo_lvedd",
    "echo_la_dimen",
]

CATEGORICAL_EXTRA = [
    c for c in ALL_EXTRA
    if c not in NUMERIC_EXTRA
]

EXPERIMENTS = {
    "C1": ([], 0),
    "C2": (CXR, 0),
    "C4_PCA32": ([], 32),
    "C4_PCA256": ([], 256),
    "C5_PCA32": (CXR, 32),
    "C5_PCA256": (CXR, 256),
    "C6_Baseline": (ALL_EXTRA, 0),
    "C6_PCA32": (ALL_EXTRA, 32),
    "C6_PCA256": (ALL_EXTRA, 256),
}


def load_common_data():
    train, val = load_data()

    clinical = pd.read_csv(
        DATA / "hf_baseline_merged.csv"
    )

    modal = pd.read_csv(
        DATA / "hf_multimodal_features.csv"
    )

    assert len(clinical) == 8077
    assert len(modal) == 8077

    assert not clinical.duplicated(KEYS).any()
    assert not modal.duplicated(KEYS).any()

    features = clinical.drop(columns=[TARGET]).merge(
        modal[KEYS + ALL_EXTRA],
        on=KEYS,
        validate="one_to_one",
    )

    assert len(features) == 8077

    def attach(frame):
        original_keys = frame[KEYS].reset_index(drop=True)

        merged = frame.merge(
            features,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True,
            sort=False,
        )

        assert (merged["_merge"] == "both").all()

        pd.testing.assert_frame_equal(
            original_keys,
            merged[KEYS].reset_index(drop=True),
        )

        return merged.drop(columns="_merge").reset_index(drop=True)

    train = attach(train)
    val = attach(val)

    assert len(train) == 2274
    assert len(val) == 454

    assert train[TARGET].sum() == 582
    assert val[TARGET].sum() == 122

    assert not set(train["subject_id"]) & set(val["subject_id"])

    reference = pd.read_csv(
        OUT / "C3_PCA32_predictions.csv"
    )

    pd.testing.assert_frame_equal(
        val[KEYS + [TARGET]].reset_index(drop=True),
        reference[KEYS + [TARGET]].reset_index(drop=True),
        check_dtype=False,
    )

    print("Common cohort and C3 alignment: PASS")

    return train, val


def build_features(frame, base, extra, embedding, dim):
    x = base.copy()

    for col in extra:
        if col in NUMERIC_EXTRA:
            x[col] = pd.to_numeric(
                frame[col], errors="raise"
            ).astype(float)

            assert not np.isinf(x[col]).any()

        elif col in CATEGORICAL_EXTRA:
            x[col] = (
                frame[col]
                .astype("string")
                .fillna("Unknown")
                .astype(str)
            )

        else:
            raise ValueError(col)

    if dim:
        pc = pd.DataFrame(
            embedding[:, :dim].astype(np.float32),
            columns=[
                f"cxr_pc_{i:03d}"
                for i in range(1, dim + 1)
            ],
            index=x.index,
        )

        x = pd.concat([x, pc], axis=1)

    assert x.shape[1] == 54 + len(extra) + dim
    assert x.columns.is_unique

    return x


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS),
        required=True,
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()
    assert len(args.experiments) == len(set(args.experiments))

    # Prevent overwriting previous results.
    for name in args.experiments:
        for suffix in ["metrics.csv", "predictions.csv", "config.json"]:
            path = OUT / f"{name}_{suffix}"

            if path.exists():
                raise FileExistsError(path)

    train, val = load_common_data()

    base_train, train_features = make_features(
        train, "M4"
    )

    base_val, val_features = make_features(
        val, "M4"
    )

    assert train_features == val_features
    assert len(train_features) == 54

    y_train = train[TARGET].to_numpy(dtype=int)
    y_val = val[TARGET].to_numpy(dtype=int)

    print("\n[Dataset]")
    print("Train:", len(train))
    print("Validation:", len(val))
    print("Clinical features:", len(train_features))

    need_pca = any(
        EXPERIMENTS[name][1] > 0
        for name in args.experiments
    )

    z_train = None
    z_val = None
    cumulative = None

    if need_pca:
        raw_train = train[COLS].to_numpy(dtype=np.float64)
        raw_val = val[COLS].to_numpy(dtype=np.float64)

        assert np.isfinite(raw_train).all()
        assert np.isfinite(raw_val).all()

        pca = PCA(
            n_components=256,
            svd_solver="full",
        )

        z_train = pca.fit_transform(raw_train)
        z_val = pca.transform(raw_val)

        cumulative = np.cumsum(
            pca.explained_variance_ratio_
        )

        print("\n[PCA]")
        print("PCA32 variance:", cumulative[31])
        print("PCA256 variance:", cumulative[255])

    metrics = []

    for name in args.experiments:
        extra, dim = EXPERIMENTS[name]

        print(f"\n[{name}]", flush=True)

        xt = build_features(
            train, base_train, extra, z_train, dim
        )

        xv = build_features(
            val, base_val, extra, z_val, dim
        )

        assert xt.columns.tolist() == xv.columns.tolist()

        assert len(xt) == len(y_train)
        assert len(xv) == len(y_val)

        print("Train:", xt.shape)
        print("Validation:", xv.shape)

        model = None

        try:
            model = TabPFNClassifier(**MODEL_PARAMS)

            start = time.perf_counter()

            model.fit(xt, y_train)

            fit_seconds = time.perf_counter() - start

            start = time.perf_counter()

            prob = predict_batched(model, xv)

            predict_seconds = time.perf_counter() - start

            assert len(prob) == len(y_val)
            assert np.isfinite(prob).all()
            assert ((prob >= 0) & (prob <= 1)).all()

            result = evaluate(y_val, prob, name)

            result.update(
                evaluate_top20(
                    y_val,
                    prob,
                    val["hadm_id"].to_numpy(),
                )
            )

            result.update({
                "input_dimensions": xt.shape[1],
                "embedding_dimensions": dim,
                "explained_variance": (
                    float(cumulative[dim - 1])
                    if dim else None
                ),
                "train_samples": len(train),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            })

            pred = val[KEYS + [TARGET]].copy()

            pred["model"] = result["model"]
            pred["risk_probability"] = prob

            config = {
                "experiment": name,
                "model_params": MODEL_PARAMS,
                "predict_batch_size": BATCH_SIZE,
                "feature_columns": xt.columns.tolist(),
                "feature_dtypes": {
                    c: str(t)
                    for c, t in xt.dtypes.items()
                },
                "extra_features": extra,
                "embedding_dimensions": dim,
                "pca_fit_split": "train" if dim else None,
                "pca_solver": "full" if dim else None,
                "standardization": False,
                "cohort": "cxr_embedding_available",
                "test_evaluated": False,
                "top20_rounding": "ceil",
                "top20_tie_break": "hadm_id_ascending",
            }

            pred.to_csv(
                OUT / f"{name}_predictions.csv",
                index=False,
                mode="x",
            )

            pd.DataFrame([result]).to_csv(
                OUT / f"{name}_metrics.csv",
                index=False,
                mode="x",
            )

            with (OUT / f"{name}_config.json").open(
                "x", encoding="utf-8"
            ) as f:
                json.dump(config, f, indent=2)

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
