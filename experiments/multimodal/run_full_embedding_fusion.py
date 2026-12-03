"""Full-cohort multimodal fusion with missing embeddings."""

import argparse
import json
import time

import numpy as np
import pandas as pd

from run_joint_embedding_fusion import (
    ROOT, DATA, KEYS, TARGET,
    ECG_COLS, CXR_COLS, ECHO, ALL_EXTRA,
    MODEL_PARAMS, make_features,
    fit_pca, build_features,
    evaluate_predictions,
    TabPFNClassifier, predict_batched,
)

OUT = ROOT / "results/full_embedding"

E = "has_ecg_embedding"
C = "has_cxr_embedding"

# extra features, ECG dimensions, CXR dimensions, flags
EXPERIMENTS = {
    "F0":  ([], 0, 0, []),
    "F1":  ([], 64, 0, [E]),
    "F2":  ([], 0, 32, [C]),
    "F3":  ([], 64, 32, [E, C]),
    "F4":  (ECHO, 64, 32, [E, C]),
    "F5":  (ALL_EXTRA, 0, 0, []),
    "F6":  (ALL_EXTRA, 64, 0, [E]),
    "F7":  (ALL_EXTRA, 0, 32, [C]),
    "F8":  (ALL_EXTRA, 64, 32, [E, C]),
    "F9":  ([], 0, 0, [E, C]),
    "F10": (ALL_EXTRA, 0, 0, [E, C]),
    "F11": (ECHO, 0, 0, []),
    "F12": (ECHO, 0, 0, [E, C]),
    "F13": ([], 0, 0, [E]),
    "F14": ([], 0, 0, [C]),
    "F15": (ALL_EXTRA, 0, 0, [E]),
    "F16": (ALL_EXTRA, 0, 0, [C]),
}


def load_data():

    split = pd.read_csv(DATA / "hf_split_index.csv")

    assert len(split) == 8077
    assert not split.duplicated(KEYS).any()
    assert split.groupby("subject_id")[
        "split"
    ].nunique().max() == 1

    df = split[
        split["split"].isin(["train", "validation"])
    ].copy()

    sources = [
        pd.read_csv(DATA / "hf_baseline_merged.csv"),
        pd.read_csv(
            DATA / "hf_multimodal_features.csv",
            usecols=KEYS + ALL_EXTRA,
        ),
        pd.read_csv(
            DATA / "hf_ecg_waveform_embeddings.csv",
            usecols=KEYS + [E] + ECG_COLS,
        ),
        pd.read_csv(
            DATA / "hf_cxr_image_embeddings.csv",
            usecols=KEYS + [C] + CXR_COLS,
        ),
    ]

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
        df = df.drop(columns="_merge").copy()

    train = df[df["split"].eq("train")].reset_index(drop=True)
    val = df[df["split"].eq("validation")].reset_index(drop=True)

    assert len(train) == 5705
    assert len(val) == 1153
    assert train[TARGET].sum() == 1449
    assert val[TARGET].sum() == 288

    assert set(train.subject_id).isdisjoint(set(val.subject_id))

    for frame in [train, val]:
        assert frame[TARGET].isin([0, 1]).all()

        for flag in [E, C]:
            assert frame[flag].isin([0, 1]).all()

    assert train[E].sum() == 4927
    assert val[E].sum() == 971
    assert train[C].sum() == 2274
    assert val[C].sum() == 454

    return train, val


def transform_missing(train, val, cols, flag, dim):

    tm = train[flag].eq(1).to_numpy()
    vm = val[flag].eq(1).to_numpy()

    for frame, mask in [(train, tm), (val, vm)]:

        assert np.isfinite(
            frame.loc[mask, cols].to_numpy(dtype=float)
        ).all()

        assert frame.loc[~mask, cols].isna().all().all()

    t, v, variance = fit_pca(
        train.loc[tm],
        val.loc[vm],
        cols,
        dim,
    )

    full_t = np.full(
        (len(train), dim), np.nan, dtype=np.float32
    )
    full_v = np.full(
        (len(val), dim), np.nan, dtype=np.float32
    )

    full_t[tm] = t
    full_v[vm] = v

    assert np.isfinite(full_t[tm]).all()
    assert np.isfinite(full_v[vm]).all()
    assert np.isnan(full_t[~tm]).all()
    assert np.isnan(full_v[~vm]).all()

    print(flag, "PCA variance:", variance[-1])

    return full_t, full_v, float(variance[-1])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS),
        required=True,
    )

    args = parser.parse_args()

    assert len(args.experiments) == len(set(args.experiments))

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

    base_t, ft = make_features(train, "M4")
    base_v, fv = make_features(val, "M4")

    assert base_t.shape == (5705, 54)
    assert base_v.shape == (1153, 54)
    assert list(ft) == list(fv)
    assert list(base_t.columns) == list(base_v.columns)

    print("[Full cohort]")
    print("Train:", len(train))
    print("Validation:", len(val))
    print("Train readmissions:", train[TARGET].sum())
    print("Validation readmissions:", val[TARGET].sum())
    print("Common cohort validation: PASS")

    et = ev = ct = cv = None
    evar = cvar = None

    if any(EXPERIMENTS[n][1] for n in args.experiments):
        et, ev, evar = transform_missing(
            train, val, ECG_COLS, E, 64
        )

    if any(EXPERIMENTS[n][2] for n in args.experiments):
        ct, cv, cvar = transform_missing(
            train, val, CXR_COLS, C, 32
        )

    OUT.mkdir(parents=True, exist_ok=True)

    results = []

    for name in args.experiments:

        extra, edim, cdim, flags = EXPERIMENTS[name]

        xt = build_features(
            base_t, train, extra,
            et, ct, edim, cdim,
        )

        xv = build_features(
            base_v, val, extra,
            ev, cv, edim, cdim,
        )

        for flag in flags:
            xt[flag] = train[flag].astype(int)
            xv[flag] = val[flag].astype(int)

        expected = (
            54 + len(extra) + edim + cdim + len(flags)
        )

        assert xt.shape == (5705, expected)
        assert xv.shape == (1153, expected)
        assert list(xt.columns) == list(xv.columns)
        assert not xt.columns.duplicated().any()

        print(f"\n[{name}]")
        print("Train:", xt.shape)
        print("Validation:", xv.shape)

        model = TabPFNClassifier(**MODEL_PARAMS)

        start = time.perf_counter()

        model.fit(
            xt,
            train[TARGET].to_numpy(dtype=int),
        )

        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()

        p = np.asarray(predict_batched(model, xv))

        predict_seconds = time.perf_counter() - start

        metrics = evaluate_predictions(
            val[TARGET].to_numpy(),
            p,
            val["hadm_id"].to_numpy(),
        )

        row = {
            "model": f"{name}_TabPFN",
            "input_dimensions": expected,
            **metrics,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
        }

        pred = val[
            KEYS + [TARGET, E, C]
        ].copy()

        pred["model"] = row["model"]
        pred["risk_probability"] = p

        config = {
            "experiment": name,
            "train_samples": len(train),
            "validation_samples": len(val),
            "ecg_pca_dimensions": edim,
            "cxr_pca_dimensions": cdim,
            "ecg_explained_variance": evar if edim else None,
            "cxr_explained_variance": cvar if cdim else None,
            "pca_fit_scope": "modality_available_train_only",
            "missing_embedding_policy": "NaN",
            "availability_flags": flags,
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

        pred.to_csv(
            OUT / f"{name}_predictions.csv",
            index=False,
            mode="x",
        )

        with (OUT / f"{name}_config.json").open(
            "x", encoding="utf-8"
        ) as f:
            json.dump(config, f, indent=2, default=str)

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
