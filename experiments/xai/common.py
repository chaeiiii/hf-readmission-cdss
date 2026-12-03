import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "experiments"))

from run_tabpfn import make_features, TARGET

DATA = ROOT / "data/processed"
REF = ROOT / "results/clinical_v2/expanded"
G0_REF = ROOT / "results/clinical_v2/embedding_fusion_6h_01"
FINAL = ROOT / "results/final_g0"

K = ["subject_id", "hadm_id"]


def load_data():
    cfg = json.loads(
        (REF / "run_config.json").read_text()
    )

    gcfg = json.loads(
        (G0_REF / "run_config.json").read_text()
    )

    final_cfg = json.loads(
        (FINAL / "run_config.json").read_text()
    )

    params = cfg["model_config"]
    base_cols = cfg["feature_sets"]["C0"]
    features = cfg["feature_sets"]["C1"]

    assert len(base_cols) == 49
    assert len(features) == len(set(features)) == 63
    assert features[:49] == base_cols
    assert features == gcfg["feature_sets"]["G0"]
    assert features == final_cfg["features"]

    assert params == gcfg["model_config"]
    assert params == final_cfg["model_config"]

    assert cfg["cutoff_hours"] == 6
    assert final_cfg["cutoff_hours"] == 6
    assert tabpfn.__version__ == final_cfg["tabpfn_version"]
    assert torch.__version__ == final_cfg["torch_version"]
    assert torch.cuda.is_available()

    source = DATA / "hf_clinical_v2_expanded_cutoff.csv"

    source_hash = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    assert source_hash == gcfg["clinical_sha256"]
    assert source_hash == final_cfg["clinical_sha256"]

    df = pd.read_csv(source)

    df = df.loc[
        df.cutoff_hours.eq(6)
        & df.eligible
        & df.split.isin(["train", "validation"])
    ].copy()

    assert not df.duplicated(K).any()

    order = pd.read_csv(
        DATA / "hf_baseline_merged.csv",
        usecols=K,
    )

    split = pd.read_csv(
        DATA / "hf_split_index.csv",
        usecols=K + ["split"],
    )

    df = order.merge(
        df, on=K, sort=False, validate="one_to_one"
    ).merge(
        split,
        on=K,
        validate="one_to_one",
        suffixes=("", "_check"),
    )

    assert df.split.equals(df.split_check)

    train = df[df.split.eq("train")].reset_index(drop=True)
    val = df[df.split.eq("validation")].reset_index(drop=True)

    assert (len(train), len(val)) == (5698, 1153)
    assert set(train.subject_id).isdisjoint(val.subject_id)

    def design(frame):
        m4, _ = make_features(frame, "M4")
        x = m4[base_cols].copy()

        for col in features[len(base_cols):]:
            x[col] = pd.to_numeric(
                frame[col], errors="raise"
            )

        assert x.columns.tolist() == features

        assert not np.isinf(
            x.select_dtypes("number").to_numpy()
        ).any()

        return x

    xt = design(train)
    xv = design(val)

    assert train[TARGET].isin([0, 1]).all()
    assert val[TARGET].isin([0, 1]).all()

    yt = train[TARGET].astype(int).to_numpy()
    yv = val[TARGET].astype(int).to_numpy()

    assert (yt.sum(), yv.sum()) == (1445, 288)

    old = pd.read_csv(
        G0_REF / "G0_validation_predictions.csv"
    )

    ref = val[K + [TARGET]].merge(
        old,
        on=K + [TARGET],
        how="left",
        validate="one_to_one",
    )

    assert len(ref) == len(old) == 1153
    assert ref.risk_probability.notna().all()

    return {
        "xt": xt,
        "xv": xv,
        "yt": yt,
        "yv": yv,
        "train": train,
        "val": val,
        "features": features,
        "params": params,
        "config": final_cfg,
        "p_ref": ref.risk_probability.to_numpy(),
    }


def load_model():
    cfg = json.loads(
        (FINAL / "run_config.json").read_text()
    )

    model = TabPFNClassifier.load_from_fit_state(
        FINAL / "G0.tabpfn_fit",
        device=cfg["model_config"]["device"],
    )

    return model


def predict(model, x):
    p = model.predict_proba(x)[
        :, list(model.classes_).index(1)
    ]

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    return p


def top20(prob, val):
    rank = np.lexsort(
        (val.hadm_id.to_numpy(), -prob)
    )

    mask = np.zeros(len(prob), dtype=bool)
    mask[rank[:231]] = True

    return mask


def metrics(prob, yv, val):
    selected = prob >= 0.30

    return {
        "AUROC": roc_auc_score(yv, prob),
        "AUPRC": average_precision_score(yv, prob),
        "Brier": brier_score_loss(yv, prob),
        "Captured@20": int(yv[top20(prob, val)].sum()),
        "Selected@0.30": int(selected.sum()),
        "Captured@0.30": int(yv[selected].sum()),
    }


if __name__ == "__main__":
    d = load_data()

    print("[Input validation] PASS")

    print("\n[Dataset]")
    print("Train:", d["xt"].shape)
    print("Validation:", d["xv"].shape)
    print("Train positives:", d["yt"].sum())
    print("Validation positives:", d["yv"].sum())

    print("\n[Feature dtypes]")
    print(d["xt"].dtypes.value_counts())

    print("\n[Model configuration]")
    print(json.dumps(d["params"], indent=2))

    model = load_model()

    print("\n[Model loading] PASS")

    p = predict(model, d["xv"])
    p_ref = d["p_ref"]

    diff = np.abs(p - p_ref)

    print("\n[Prediction reproduction]")
    print("MAE:", diff.mean())
    print("Max absolute difference:", diff.max())

    assert np.allclose(
        p, p_ref, rtol=0, atol=1e-6
    )

    assert np.array_equal(
        top20(p, d["val"]),
        top20(p_ref, d["val"]),
    )

    assert np.array_equal(
        p >= 0.30,
        p_ref >= 0.30,
    )

    print("\n[Validation metrics]")

    for k, v in metrics(
        p, d["yv"], d["val"]
    ).items():
        print(f"{k}: {v}")

    print("\n[ALL CHECKS] PASS")
