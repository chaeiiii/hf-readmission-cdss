from pathlib import Path
import gc
import json
import time

# Reuse H1 data loading and preprocessing
source = Path(__file__).with_name(
    "run_h1_estimators_48h.py"
)

code = source.read_text()

assert code.count("# 5. Output directories") == 1

prefix = code.split("# 5. Output directories")[0]

prefix = prefix.replace(
    'OUT = RES / "hyperparameter_h1_48h_01"',
    'OUT = RES / "hyperparameter_h2_h8_48h_01"'
)

exec(compile(prefix, str(source), "exec"))

# Explicit categorical feature indices
categorical_names = [
    "gender",
    "rx_loop_diuretic_pre24h_enteral",
    "rx_beta_blocker_pre24h_enteral",
    "rx_acei_pre24h_enteral",
    "rx_arb_pre24h_enteral",
    "rx_mra_pre24h_enteral",
    "ecg_af_status",
    "ecg_lbbb_status",
    "ecg_lvh_status"
]

categorical_indices = [
    features.index(c)
    for c in categorical_names
]

assert categorical_indices == [
    27, 28, 29, 30, 31, 32, 66, 67, 68
]

# One parameter at a time
EXPERIMENTS = {
    "H2_outlier_none": {
        "inference_config": {
            "OUTLIER_REMOVAL_STD": None
        }
    },
    "H2_outlier_3": {
        "inference_config": {
            "OUTLIER_REMOVAL_STD": 3.0
        }
    },
    "H2_outlier_6": {
        "inference_config": {
            "OUTLIER_REMOVAL_STD": 6.0
        }
    },
    "H3_feature_none": {
        "inference_config": {
            "FEATURE_SHIFT_METHOD": None
        }
    },
    "H3_feature_rotate": {
        "inference_config": {
            "FEATURE_SHIFT_METHOD": "rotate"
        }
    },
    "H4_class_none": {
        "inference_config": {
            "CLASS_SHIFT_METHOD": None
        }
    },
    "H4_class_rotate": {
        "inference_config": {
            "CLASS_SHIFT_METHOD": "rotate"
        }
    },
    "H5_temperature_08": {
        "softmax_temperature": 0.8
    },
    "H5_temperature_12": {
        "softmax_temperature": 1.2
    },
    "H5_temperature_15": {
        "softmax_temperature": 1.5
    },
    "H6_balance": {
        "balance_probabilities": True
    },
    "H7_average_before_softmax": {
        "average_before_softmax": True
    },
    "H8_explicit_categorical": {
        "categorical_features_indices":
            categorical_indices
    }
}

assert len(EXPERIMENTS) == 13
assert params["n_estimators"] == 4
assert params["random_state"] == 42

OUT.mkdir(parents=True)
(OUT / "models").mkdir()
(OUT / "predictions").mkdir()

rows = []
failures = []
effective_configs = {}

def evaluate(name, p, fit_sec=None,
             pred_sec=None, peak_gpu=None):

    s20 = select(p, .20)
    s25 = select(p, .25)

    cap20 = int(yv[s20].sum())
    cap25 = int(yv[s25].sum())

    row = {
        "model": name,
        "AUROC": roc_auc_score(yv, p),
        "AUPRC": average_precision_score(yv, p),
        "Brier": brier_score_loss(yv, p),
        "LogLoss": log_loss(yv, p),
        "Mean_probability": p.mean(),
        "Captured@20": cap20,
        "Precision@20": cap20 / 186,
        "Recall@20": cap20 / 248,
        "Captured@25": cap25,
        "Precision@25": cap25 / 232,
        "Recall@25": cap25 / 248,
        "Overlap@25": int((s25 & ref25).sum()),
        "Gained@25": int(
            yv[s25 & ~ref25].sum()
        ),
        "Lost@25": int(
            yv[ref25 & ~s25].sum()
        ),
        "MAE_vs_baseline": float(
            np.abs(p-p_ref).mean()
        ),
        "Fit_seconds": fit_sec,
        "Predict_seconds": pred_sec,
        "Peak_GPU_GiB": peak_gpu
    }

    rows.append(row)

    pred = val[K].copy()
    pred["label"] = yv
    pred["risk_probability"] = p
    pred["selected_top20"] = s20
    pred["selected_top25"] = s25

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

    pd.DataFrame(rows).to_csv(
        OUT / "validation_metrics.csv",
        index=False
    )

    print(row, flush=True)

# Existing baseline reuse
evaluate("S5_baseline", p_ref)

# Parameter search
for name, override in EXPERIMENTS.items():

    print(f"\n[Training {name}]", flush=True)
    print("Override:", override)

    model = None

    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        run_params = {
            **params,
            **override
        }

        start = time.perf_counter()

        model = TabPFNClassifier(**run_params)
        model.fit(xt, yt)

        torch.cuda.synchronize()
        fit_sec = time.perf_counter() - start

        # Verify actual parameter application
        assert len(model.ensemble_configs_) == 4

        actual = {
            "n_estimators": len(
                model.ensemble_configs_
            ),
            "softmax_temperature": float(
                model.softmax_temperature_
            ),
            "balance_probabilities":
                model.balance_probabilities,
            "average_before_softmax":
                model.average_before_softmax,
            "categorical_features_indices":
                model.categorical_features_indices,
            "OUTLIER_REMOVAL_STD":
                model.inference_config_.OUTLIER_REMOVAL_STD,
            "FEATURE_SHIFT_METHOD":
                model.inference_config_.FEATURE_SHIFT_METHOD,
            "CLASS_SHIFT_METHOD":
                model.inference_config_.CLASS_SHIFT_METHOD,
            "PREPROCESS_TRANSFORMS": str(
                model.inference_config_.PREPROCESS_TRANSFORMS
            ),
            "ensemble_configs": str(
                model.ensemble_configs_
            )
        }

        for key, expected in override.items():

            if key == "inference_config":
                for field, value in expected.items():

                    applied = getattr(
                        model.inference_config_,
                        field
                    )

                    assert applied == value, (
                        field, value, applied
                    )

            elif key == "softmax_temperature":

                assert np.isclose(
                    model.softmax_temperature_,
                    expected
                )

            else:
                assert getattr(
                    model, key
                ) == expected

        effective_configs[name] = actual

        print("[Parameter application] PASS")

        # Validation prediction
        start = time.perf_counter()

        positive = list(model.classes_).index(1)

        p = model.predict_proba(xv)[:, positive]

        torch.cuda.synchronize()
        pred_sec = time.perf_counter() - start

        peak_gpu = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        assert len(p) == 926
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        model.save_fit_state(
            OUT / "models" / f"{name}.tabpfn_fit"
        )

        evaluate(
            name, p,
            fit_sec, pred_sec, peak_gpu
        )

    except Exception as e:

        failures.append({
            "model": name,
            "error_type": type(e).__name__,
            "error": str(e)
        })

        print(
            f"[FAILED: {name}] "
            f"{type(e).__name__}: {e}",
            flush=True
        )

    finally:

        del model
        gc.collect()
        torch.cuda.empty_cache()

# Summary
metrics = pd.DataFrame(rows)

baseline = metrics.loc[
    metrics.model.eq("S5_baseline")
].iloc[0]

delta = metrics[["model"]].copy()

for metric in [
    "AUROC", "AUPRC", "Brier", "LogLoss",
    "Captured@20", "Captured@25"
]:

    delta[f"Delta_{metric}"] = (
        metrics[metric] - baseline[metric]
    )

delta.to_csv(
    OUT / "comparison_vs_baseline.csv",
    index=False
)

config = {
    "model": "S5_TabPFN",
    "cutoff_hours": 48,
    "feature_order": features,
    "baseline_params": params,
    "experiments": EXPERIMENTS,
    "effective_configs": effective_configs,
    "completed": metrics.model.tolist(),
    "failures": failures,
    "seed": 42,
    "primary_capacity": 0.25,
    "calibration_applied": False,
    "existing_model_modified": False,
    "test_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(
        config,
        indent=2,
        default=str
    )
)

cols = [
    "model",
    "AUROC",
    "AUPRC",
    "Brier",
    "LogLoss",
    "Captured@20",
    "Captured@25",
    "Precision@25",
    "Recall@25",
    "Overlap@25",
    "Predict_seconds",
    "Peak_GPU_GiB"
]

print("\n[H2-H8 Performance comparison]")
print(
    metrics[cols].round(4).to_string(index=False)
)

print("\n[Difference vs baseline]")
print(delta.round(4).to_string(index=False))

print("\n[Failed configurations]")
print(json.dumps(
    failures, indent=2, default=str
))

print("\nCompleted:", len(metrics)-1, "/ 13")
print("Saved:", OUT)
print("[H2-H8 PARAMETER SEARCH FINISHED]")
