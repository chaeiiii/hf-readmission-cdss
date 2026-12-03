"""Validation follow-up. Run from a new results directory with the project environment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/deep_learning"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/tabpfn"))

import argparse
import importlib
import json

import numpy as np
import pandas as pd
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
import preprocessing_dl as prep
import run_mlp

KEYS = ["subject_id", "hadm_id"]
SEEDS = (42, 43, 97)
DL = {"MLP": "mlp", "TabM": "tabm", "FTTransformer": "ft_transformer"}


def development_data():
    split = pd.read_csv(prep.SPLIT, usecols=KEYS + ["split"])
    assert split.hadm_id.is_unique and not split.isna().any().any()
    assert split.groupby("subject_id").split.nunique().eq(1).all()
    keep = split.loc[split.split.isin(["train", "validation"])]
    frame = pd.read_csv(prep.CLINICAL).merge(keep, on=KEYS, validate="one_to_one")
    extra = pd.read_csv(prep.MULTIMODAL, usecols=KEYS + prep.EXTRA_COLS)
    frame = frame.merge(extra, on=KEYS, validate="one_to_one")
    for part, size, events in (("train", 5705, 1449), ("validation", 1153, 288)):
        labels = frame.loc[frame.split.eq(part), prep.TARGET]
        assert len(labels) == size and labels.isin([0, 1]).all() and labels.sum() == events
    return frame


def fit_tabpfn(frame, seed, qc, dest):
    from tabpfn import TabPFNClassifier
    from tabpfn.model_loading import save_fitted_tabpfn_model
    from run_tabpfn_multimodal import FEATURES_PATH, predict_positive_batched

    columns = json.loads(FEATURES_PATH.read_text())
    train = frame.loc[frame.split.eq("train")]
    val = frame.loc[frame.split.eq("validation")]
    matrices = []
    for part in (train, val):
        # Exactly the historical 66 columns, with the common QRS rule applied before prediction.
        x = prep.prepare_features(part).loc[:, columns].copy()
        if not qc:
            x["qrs_duration"] = part.qrs_duration.astype(float)
        assert len(columns) == 66
        matrices.append(x)
    model = TabPFNClassifier(device="cuda", n_estimators=4, random_state=seed,
                             fit_mode="low_memory", memory_saving_mode="auto")
    model.fit(matrices[0], train[prep.TARGET].to_numpy(dtype=int))
    save_fitted_tabpfn_model(model, dest / "M4_All_TabPFN.tabpfn_fit")
    p = predict_positive_batched(model, matrices[1], list(model.classes_).index(1))
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    pred = val[KEYS + [prep.TARGET]].copy()
    pred["risk_probability"] = p
    pred.to_csv(dest / "tabpfn_predictions.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("model", choices=[*DL, "TabPFN_QC", "TabPFN_raw"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    dest = args.out.resolve() / f"seed_{args.seed}" / args.model
    dest.mkdir(parents=True, exist_ok=False)
    frame = development_data()
    if args.model in DL:
        runner = importlib.import_module("run_" + DL[args.model])
        # TabM and FT import the data loader defined by run_mlp, which reads its own SEED.
        run_mlp.SEED = runner.SEED = args.seed
        runner.OUT = dest
        runner.load_data = lambda: frame
        runner.main()
    else:
        fit_tabpfn(frame, args.seed, args.model == "TabPFN_QC", dest)
    (dest / "complete").touch(exist_ok=False)


if __name__ == "__main__":
    main()
