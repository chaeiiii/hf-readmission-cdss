import hashlib
import json

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier

from common import (
    ROOT,
    load_data as load_original_data,
    predict,
    metrics,
    top20,
)

FINAL = ROOT / "results/final_g0_fp32"
TOL = 1e-5


def load_data():
    d = load_original_data()

    cfg = json.loads(
        (FINAL / "run_config.json").read_text()
    )

    assert cfg["model"] == "G0_FP32"
    assert cfg["features"] == d["features"]
    assert cfg["n_features"] == 63
    assert cfg["cutoff_hours"] == 6
    assert cfg["inference_precision"] == "float32"
    assert cfg["clinical_sha256"] == d["config"]["clinical_sha256"]
    assert cfg["tabpfn_version"] == tabpfn.__version__
    assert cfg["torch_version"] == torch.__version__

    ref = pd.read_csv(
        FINAL / "validation_predictions.csv"
    )

    assert len(ref) == 1153

    keys = ["subject_id", "hadm_id"]

    pd.testing.assert_frame_equal(
        ref[keys].reset_index(drop=True),
        d["val"][keys].reset_index(drop=True),
        check_dtype=False,
    )

    assert np.array_equal(
        ref["label"].to_numpy(),
        d["yv"],
    )

    d["p_ref_auto"] = d["p_ref"].copy()
    d["p_ref"] = ref["risk_probability"].to_numpy()

    assert np.isfinite(d["p_ref"]).all()

    assert np.array_equal(
        top20(d["p_ref"], d["val"]),
        ref["selected_top20"].to_numpy(),
    )

    assert np.array_equal(
        d["p_ref"] >= 0.30,
        ref["selected_030"].to_numpy(),
    )

    d["config"] = cfg
    d["params"] = cfg["model_config"].copy()
    d["params"]["inference_precision"] = torch.float32

    return d


def load_model():
    cfg = json.loads(
        (FINAL / "run_config.json").read_text()
    )

    path = FINAL / "G0_FP32.tabpfn_fit"

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == cfg["fit_state_sha256"]

    model = TabPFNClassifier.load_from_fit_state(
        path,
        device="cuda:0",
    )

    assert model.inference_precision == torch.float32

    return model


if __name__ == "__main__":
    d = load_data()
    model = load_model()

    print("[Data validation] PASS")
    print("[Model loading] PASS")
    print("Precision:", model.inference_precision)
    print("Train:", d["xt"].shape)
    print("Validation:", d["xv"].shape)

    p = predict(model, d["xv"])
    diff = np.abs(p - d["p_ref"])

    print("\n[Prediction reproduction]")
    print("MAE:", diff.mean())
    print("Max difference:", diff.max())

    np.testing.assert_allclose(
        p, d["p_ref"],
        atol=TOL,
        rtol=0,
    )

    assert np.array_equal(
        top20(p, d["val"]),
        top20(d["p_ref"], d["val"]),
    )

    assert np.array_equal(
        p >= 0.30,
        d["p_ref"] >= 0.30,
    )

    print("\n[Validation metrics]")
    print(metrics(p, d["yv"], d["val"]))

    print("\n[ALL CHECKS] PASS")
