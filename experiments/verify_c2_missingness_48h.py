import json
import os
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    brier_score_loss
)
from tabpfn.model_loading import load_fitted_tabpfn_model

import run_s5_history_48h as s5
import analyze_s5_c2_repeat_misses_48h as repeat

ROOT = s5.ROOT
MODEL = ROOT / "results/s5_history_48h_01/C2"
CAL = ROOT / "results/s5_c2_calibration_48h_01"
OUT = ROOT / "results/c2_missingness_48h_01"


def main():
    assert not OUT.exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert s5.torch.cuda.device_count() == 1

    cfg = json.loads((MODEL/"config.json").read_text())
    features = pd.read_csv(MODEL/"feature_order.csv").feature.tolist()
    assert features == cfg["features"]
    assert len(features) == 49

    model_path = MODEL/"model.tabpfn_fit"
    pred_path = MODEL/"validation_predictions.csv"

    assert json.loads((MODEL/"complete.json").read_text()) == {
        "model_sha256": s5.sha(model_path),
        "predictions_sha256": s5.sha(pred_path)
    }

    source = ROOT/"experiments/train_structured_48h.py"
    assert cfg["provenance"]["design_sha256"] == s5.sha(source)

    for name, signature in cfg["provenance"]["inputs"].items():
        info = (s5.DATA/name).stat()
        assert signature == {
            "bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns
        }

    frame, _ = repeat.load()
    x = s5.design_function(source)(frame, features)
    y = frame[s5.TARGET].to_numpy(dtype=int)
    ids = frame.hadm_id.to_numpy()

    assert x.shape == (926, 49)
    assert x.columns.tolist() == features
    assert frame.subject_id.nunique() == 631
    assert y.sum() == 248

    model = load_fitted_tabpfn_model(
        model_path, device="cuda:0"
    )

    assert model.random_state == 42
    assert model.n_estimators == 4
    assert model.inference_precision == s5.torch.float32
    assert list(model.feature_names_in_) == features

    positive = list(model.classes_).index(1)

    obj = joblib.load(CAL/"C2_platt_calibrator.joblib")
    calibrator = obj["calibrator"]
    eps = obj["epsilon"]

    operating = json.loads(
        (CAL/"C2_operating_candidate.json").read_text()
    )
    threshold = operating["threshold"]

    assert operating["seed"] == 42
    assert threshold == 0.3318370701379372

    def predict(matrix):
        p = model.predict_proba(matrix)[:,positive].astype(float)
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()
        return p

    def calibrate(p):
        p = np.clip(p, eps, 1-eps)
        logits = np.log(p/(1-p)).reshape(-1,1)
        return calibrator.predict_proba(logits)[:,1]

    saved = s5.probability(pred_path, frame)[0]
    base = predict(x)

    assert np.max(np.abs(base-saved)) <= 1e-5

    base_top = s5.rank_mask(base, ids, .25)
    base_fixed = calibrate(base) >= threshold

    assert np.array_equal(base_top, s5.rank_mask(saved,ids,.25))
    assert np.array_equal(base_top, base_fixed)
    assert base_top.sum() == 232
    assert y[base_top].sum() == 95

    print("[Baseline reproduction] PASS", flush=True)

    ecg = {
        **dict.fromkeys(s5.ECG[:3], np.nan),
        **dict.fromkeys(s5.ECG[3:], "no_ecg")
    }
    echo = dict.fromkeys(s5.ECHO, np.nan)
    rx = dict.fromkeys(
        [c for c in features if c.startswith("rx_")],
        "Unknown"
    )

    def lab_mask(suffix):
        cols = [c for c in features if c.endswith(suffix)]
        return {
            **dict.fromkeys(cols, np.nan),
            **dict.fromkeys([c+"_missing" for c in cols], 1)
        }

    first = lab_mask("_first")
    last = lab_mask("_last")

    scenarios = {
        "R0": {},
        "R1_ECG": ecg,
        "R2_Echo": echo,
        "R3_Medication": rx,
        "R7_Last_Lab": last,
        "R8_First_Lab": first,
        "R9_ECG_Echo": ecg | echo,
        "R10_ECG_Echo_Rx": ecg | echo | rx,
        "R16_All_Lab": first | last,
        "R17_Extreme": first | last | ecg | echo | rx
    }

    assert [len(m) for m in scenarios.values()] == [
        0,6,3,5,16,16,9,14,32,46
    ]

    rows = []

    for name, mask in scenarios.items():
        changed = x.copy(deep=True)

        for col, value in mask.items():
            changed[col] = pd.Series(
                value, index=x.index, dtype=x[col].dtype
            )
            assert (
                changed[col].isna().all()
                if pd.isna(value)
                else changed[col].eq(value).all()
            )

        assert changed.dtypes.equals(x.dtypes)

        pd.testing.assert_frame_equal(
            changed.drop(columns=list(mask)),
            x.drop(columns=list(mask))
        )

        p = predict(changed) if mask else base
        q = calibrate(p)

        top = s5.rank_mask(p, ids, .25)
        fixed = q >= threshold

        row = {
            "scenario": name,
            "masked_features": len(mask),
            "AUROC": roc_auc_score(y,p),
            "AUPRC": average_precision_score(y,p),
            "Brier_raw": brier_score_loss(y,p),
            "Brier_calibrated": brier_score_loss(y,q),
            "MAE": np.abs(p-base).mean(),
            "Spearman": spearmanr(p,base).statistic,
            "Top25_captured": int(y[top].sum()),
            "Top25_precision": y[top].mean(),
            "Top25_recall": y[top].sum()/y.sum(),
            "Top25_retention": (top & base_top).sum()/232,
            "Fixed_selected": int(fixed.sum()),
            "Fixed_captured": int(y[fixed].sum()),
            "Fixed_precision": y[fixed].mean() if fixed.any() else np.nan,
            "Fixed_recall": y[fixed].sum()/y.sum(),
            "Fixed_retention": (fixed & base_fixed).sum()/232
        }

        rows.append(row)
        print(name, "PASS", flush=True)

    results = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=False)

    results.to_csv(OUT/"scenario_metrics.csv",index=False)

    s5.save_json(OUT/"verification.json", {
        "model": "C2",
        "seed": 42,
        "validation_n": 926,
        "features": 49,
        "threshold": threshold,
        "baseline_max_error": float(np.abs(base-saved).max()),
        "model_sha256": s5.sha(model_path)
    })

    print(results.round(4).to_string(index=False))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
