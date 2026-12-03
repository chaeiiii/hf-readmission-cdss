
"""6h retrospective multimodal embedding fusion."""
import argparse
import gc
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
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))

from run_tabpfn import make_features, TARGET

DATA = ROOT / "data/processed"
REFERENCE = ROOT / "results/clinical_v2/expanded"
STRUCTURED = (
    ROOT / "results/clinical_v2/multimodal_7_7_retrospective_01"
)
SOURCE = (
    ROOT / "results/clinical_v2/multimodal_7_7_01/"
    "acquisition_time_only.csv"
)
OUT = ROOT / "results/clinical_v2/availability_control_6h_01"

K = ["subject_id", "hadm_id"]

ECG = [
    "heart_rate", "qrs_duration", "qtc_bazett",
    "ecg_af_status", "ecg_lbbb_status", "ecg_lvh_status"
]
CXR = [
    "cxr_cardiomegaly", "cxr_pleural_effusion", "cxr_edema"
]
ECHO = ["echo_lvef", "echo_lvedd", "echo_la_dimen"]

EXTRA = ECG + CXR + ECHO

E_PC = [f"ecg_pc_{i:03d}" for i in range(1, 65)]
C_PC = [f"cxr_pc_{i:03d}" for i in range(1, 33)]

E_EMB = E_PC + ["has_ecg_embedding"]
C_EMB = C_PC + ["has_cxr_embedding"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[f"G{i}" for i in range(8, 14)],
        default=[f"G{i}" for i in range(8, 14)]
    )
    args = parser.parse_args()

    cfg = json.loads(
        (REFERENCE / "run_config.json").read_text()
    )
    scfg = json.loads(
        (STRUCTURED / "run_config.json").read_text()
    )

    params = cfg["model_config"]
    base_cols = cfg["feature_sets"]["C0"]
    c1 = cfg["feature_sets"]["C1"]

    assert len(base_cols) == 49
    assert len(c1) == 63
    assert c1[:49] == base_cols

    assert scfg["feature_sets"]["E0"] == c1
    assert scfg["feature_sets"]["E4"] == c1 + EXTRA
    assert scfg["model_config"] == params

    assert digest(SOURCE) == scfg["source_sha256"]
    assert digest(
        REFERENCE / "run_config.json"
    ) == scfg["C1_config_sha256"]

    assert cfg["cutoff_hours"] == 6
    assert cfg["top_k"] == 231
    assert params["random_state"] == 42
    assert tabpfn.__version__ == cfg["tabpfn_version"]
    assert torch.__version__ == cfg["torch_version"]

    features = {
        "G0": c1,
        "G1": c1 + EXTRA,
        "G2": c1 + E_EMB,
        "G3": c1 + C_EMB,
        "G4": c1 + E_EMB + C_EMB,
        "G5": c1 + EXTRA + E_EMB,
        "G6": c1 + EXTRA + C_EMB,
        "G7": c1 + EXTRA + E_EMB + C_EMB,
        "G8": c1 + ["has_ecg_embedding"],
        "G9": c1 + ["has_cxr_embedding"],
        "G10": c1 + ["has_ecg_embedding", "has_cxr_embedding"],
        "G11": c1 + EXTRA + ["has_ecg_embedding"],
        "G12": c1 + EXTRA + ["has_cxr_embedding"],
        "G13": c1 + EXTRA + [
            "has_ecg_embedding", "has_cxr_embedding"
        ],
    }

    expected = [63, 75, 128, 96, 161, 140, 108, 173, 64, 64, 65, 76, 76, 77]

    for name, n in zip(features, expected):
        assert len(features[name]) == n
        assert len(set(features[name])) == n

    def usable(frame):
        return frame.loc[
            frame.cutoff_hours.eq(6)
            & frame.eligible
            & frame.split.isin(["train", "validation"])
        ].copy()

    clinical = usable(pd.read_csv(
        DATA / "hf_clinical_v2_expanded_cutoff.csv"
    ))
    imaging = usable(pd.read_csv(SOURCE))

    df = clinical.merge(
        imaging[K + ["split"] + EXTRA],
        on=K + ["split"],
        validate="one_to_one"
    )

    assert len(df) == len(clinical) == len(imaging) == 6851

    order = pd.read_csv(
        DATA / "hf_baseline_merged.csv",
        usecols=K
    )

    split = pd.read_csv(
        DATA / "hf_split_index.csv",
        usecols=K + ["split"]
    )

    df = order.merge(
        df, on=K, sort=False, validate="one_to_one"
    ).merge(
        split, on=K, validate="one_to_one",
        suffixes=("", "_check")
    )

    assert df.split.equals(df.split_check)

    # PCA 데이터 결합
    for filename, cols, flag in [
        (
            "hf_ecg_waveform_pca64_6h.csv",
            E_PC, "has_ecg_embedding"
        ),
        (
            "hf_cxr_image_pca32_6h.csv",
            C_PC, "has_cxr_embedding"
        )
    ]:
        pca = pd.read_csv(DATA / filename)

        assert len(pca) == 6851
        assert not pca.duplicated(K).any()
        assert set(map(tuple, pca[K].to_numpy())) == \
               set(map(tuple, df[K].to_numpy()))

        df = df.merge(
            pca, on=K, how="left",
            sort=False, validate="one_to_one"
        )

        assert df[flag].isin([0, 1]).all()

        valid = df[flag].eq(1)

        assert np.isfinite(
            df.loc[valid, cols].to_numpy()
        ).all()

        assert df.loc[~valid, cols].isna().all().all()

    train = df[df.split.eq("train")].reset_index(drop=True)
    val = df[df.split.eq("validation")].reset_index(drop=True)

    assert (len(train), len(val)) == (5698, 1153)
    assert set(train.subject_id).isdisjoint(val.subject_id)

    ytrain = train[TARGET].astype(int).to_numpy()
    y = val[TARGET].astype(int).to_numpy()

    assert (ytrain.sum(), y.sum()) == (1445, 288)

    def design(frame):
        m4, _ = make_features(frame, "M4")
        x = m4[base_cols].copy()

        for col in c1[len(base_cols):]:
            x[col] = pd.to_numeric(
                frame[col], errors="raise"
            )

        assert x.columns.tolist() == c1

        for col in EXTRA:
            if col in CXR + ECG[3:]:
                x[col] = (
                    frame[col].astype("string")
                    .fillna("Unknown").astype(str)
                )
            else:
                x[col] = pd.to_numeric(
                    frame[col], errors="raise"
                ).astype(float)

        pc = frame[E_PC + C_PC].astype(np.float32)
        flags = frame[
            ["has_ecg_embedding", "has_cxr_embedding"]
        ].astype(int)

        x = pd.concat([x, pc, flags], axis=1)

        assert not np.isinf(
            x.select_dtypes("number").to_numpy()
        ).any()

        return x

    xt, xv = design(train), design(val)

    def select(p):
        rank = np.lexsort(
            (val.hadm_id.to_numpy(), -p)
        )
        mask = np.zeros(len(p), dtype=bool)
        mask[rank[:231]] = True
        return mask

    def load_reference(name):
        old = pd.read_csv(
            STRUCTURED / f"{name}_validation_predictions.csv"
        )

        check = val[K + [TARGET]].merge(
            old, on=K + [TARGET],
            how="left", validate="one_to_one"
        )

        assert len(old) == len(check) == 1153
        assert check.risk_probability.notna().all()

        p = check.risk_probability.to_numpy()
        assert np.array_equal(
            select(p), check.selected_top20.to_numpy()
        )
        return p

    refs = {
        "G0": load_reference("E0"),
        "G1": load_reference("E4")
    }

    hist = pd.cut(
        val.prior_admission_count_365d,
        [-1, 0, 2, 5, np.inf],
        labels=["0", "1-2", "3-5", "6+"]
    )
    assert hist.notna().all()

    def metrics(mask, p, selected):
        yy = y[mask]
        pp = p[mask]
        ss = selected[mask]
        cap = int(yy[ss].sum())

        return dict(
            n=len(yy),
            readmissions=int(yy.sum()),
            AUROC=roc_auc_score(yy, pp),
            AUPRC=average_precision_score(yy, pp),
            Brier=brier_score_loss(yy, pp),
            selected=int(ss.sum()),
            captured=cap,
            precision=cap / ss.sum() if ss.any() else np.nan,
            recall=cap / yy.sum()
        )

    full = np.ones(len(y), dtype=bool)

    # 기준 모델 성능 재현 검증
    old_metrics = pd.read_csv(STRUCTURED / "metrics.csv")

    for g, e in [("G0", "E0"), ("G1", "E4")]:
        m = metrics(full, refs[g], select(refs[g]))
        old = old_metrics.query("model == @e").iloc[0]

        for col in [
            "AUROC", "AUPRC", "Brier",
            "precision", "recall", "captured"
        ]:
            assert np.isclose(
                m[col], float(old[col]),
                rtol=0, atol=1e-7
            )

    OUT.mkdir(parents=True, exist_ok=True)

    run_config = dict(
        acquisition_only=True,
        scope="6h retrospective Train/Validation",
        limitations=scfg["limitations"],
        model_config=params,
        feature_sets=features,
        top_k=231,
        train_n=len(train),
        validation_n=len(val),
        ecg_pca=64,
        cxr_pca=32,
        missing_embedding_policy="NaN",
        pca_fit_scope="available_train_only",
        tabpfn_version=tabpfn.__version__,
        torch_version=torch.__version__,
        source_sha256=digest(SOURCE),
        structured_config_sha256=digest(
            STRUCTURED / "run_config.json"
        ),
        clinical_sha256=digest(
            DATA / "hf_clinical_v2_expanded_cutoff.csv"
        ),
        ecg_pca_sha256=digest(
            DATA / "hf_ecg_waveform_pca64_6h.csv"
        ),
        cxr_pca_sha256=digest(
            DATA / "hf_cxr_image_pca32_6h.csv"
        )
    )

    config_path = OUT / "run_config.json"

    if config_path.exists():
        assert json.loads(
            config_path.read_text()
        ) == run_config
    else:
        with config_path.open("x") as f:
            json.dump(run_config, f, indent=2)

    print("[Input validation] PASS", flush=True)

    for name in args.experiments:

        paths = [
            OUT / f"{name}_validation_predictions.csv",
            OUT / f"{name}_metrics.csv",
            OUT / f"{name}_subgroup_metrics.csv"
        ]

        assert not any(p.exists() for p in paths), name

        cols = features[name]

        if name in refs:
            p = refs[name]

        else:
            assert torch.cuda.is_available()

            print(
                "Fitting:", name,
                "features:", len(cols),
                flush=True
            )

            clf = TabPFNClassifier(**params)
            clf.fit(xt[cols], ytrain)

            p = clf.predict_proba(
                xv[cols]
            )[:, list(clf.classes_).index(1)]

            del clf
            gc.collect()
            torch.cuda.empty_cache()

        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        selected = select(p)

        pred = val[K + [TARGET]].copy()
        pred["risk_probability"] = p
        pred["selected_top20"] = selected

        row = dict(
            model=name,
            n_features=len(cols),
            **metrics(full, p, selected)
        )

        sub = [
            dict(
                model=name,
                group=group,
                **metrics(
                    hist.eq(group).to_numpy(),
                    p, selected
                )
            )
            for group in hist.cat.categories
        ]

        assert sum(
            r["captured"] for r in sub
        ) == row["captured"]

        pred.to_csv(paths[0], mode="x", index=False)
        pd.DataFrame([row]).to_csv(
            paths[1], mode="x", index=False
        )
        pd.DataFrame(sub).to_csv(
            paths[2], mode="x", index=False
        )

        print(
            name,
            {k: round(float(row[k]), 5)
             for k in ["AUROC", "AUPRC", "Brier", "captured"]},
            flush=True
        )


if __name__ == "__main__":
    main()
