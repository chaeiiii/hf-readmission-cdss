from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import matthews_corrcoef

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"

FINAL = RES / "final_s5_48h_fp32"
CAL = RES / "calibration_48h_01"
OUT = RES / "threshold_optimization_48h_01"

assert not OUT.exists()

K = ["subject_id", "hadm_id"]

# Load existing predictions
df = pd.read_csv(
    FINAL / "validation_reference_predictions.csv",
    float_precision="round_trip"
)

oof = pd.read_csv(
    CAL / "calibration_oof_predictions.csv"
)

cfg = json.loads(
    (FINAL / "final_config.json").read_text()
)

df = df.merge(
    oof[K + ["label", "Original", "Platt"]],
    on=K,
    validate="one_to_one",
    suffixes=("", "_oof")
)

assert len(df) == 926
assert df.subject_id.nunique() == 631
assert df.label.sum() == 248
assert not df.duplicated(K).any()
assert df.label.eq(df.label_oof).all()

np.testing.assert_allclose(
    df.raw_probability,
    df.Original,
    atol=1e-10,
    rtol=0
)

y = df.label.to_numpy(dtype=int)
hadm = df.hadm_id.to_numpy()

N = len(y)
POS = int(y.sum())
NEG = N - POS

PROBS = {
    "Original": df.raw_probability.to_numpy(),
    "Platt_OOF": df.Platt.to_numpy(),
    "Platt_Final": df.calibrated_probability.to_numpy()
}

for p in PROBS.values():
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

CURRENT = cfg["individual_selection"]["threshold"]

assert np.isclose(CURRENT, 0.36900315888543084)

print("[Input validation] PASS")

def divide(a, b):
    return a / b if b else np.nan

def evaluate(selected):

    selected = np.asarray(selected, dtype=bool)

    tp = int(y[selected].sum())
    fp = int(selected.sum() - tp)
    fn = POS - tp
    tn = NEG - fp

    precision = divide(tp, tp + fp)
    recall = tp / POS
    specificity = tn / NEG

    return {
        "selected": tp + fp,
        "selected_pct": (tp + fp) / N,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": (tp + tn) / N,
        "BalancedAccuracy": (
            recall + specificity
        ) / 2,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "NPV": divide(tn, tn + fn),
        "F1": divide(
            2 * tp, 2 * tp + fp + fn
        ),
        "F2": divide(
            5 * tp, 5 * tp + fp + 4 * fn
        ),
        "MCC": matthews_corrcoef(
            y, selected.astype(int)
        ),
        "Youden": recall + specificity - 1,
        "intensive_readmission_rate": precision,
        "standard_readmission_rate": divide(
            fn, tn + fn
        )
    }

# T1. All attainable threshold decisions
sweep_rows = []

for method, p in PROBS.items():

    thresholds = np.unique(np.r_[
        0.0,
        p,
        1.0,
        0.30,
        CURRENT,
        np.arange(0.05, 0.96, 0.01)
    ])

    for threshold in thresholds:

        row = {
            "method": method,
            "threshold": float(threshold)
        }

        row.update(evaluate(p >= threshold))
        sweep_rows.append(row)

sweep = pd.DataFrame(sweep_rows)

print("[T1 Full threshold sweep] PASS")

# T2-T4. Metric-specific optimum
candidates = []

def add_candidate(method, policy, row):

    result = row.to_dict()
    result["method"] = method
    result["policy"] = policy
    candidates.append(result)

for method in PROBS:

    table = sweep.loc[
        sweep.method.eq(method)
    ].copy()

    # Include both groups for meaningful comparison
    valid = table.loc[
        table.selected.between(1, N-1)
    ]

    for metric in ["Youden", "F1", "F2", "MCC"]:

        # Tie-break: fewer selected admissions,
        # then higher threshold.
        best = valid.sort_values(
            [metric, "selected", "threshold"],
            ascending=[False, True, False]
        ).iloc[0]

        add_candidate(
            method, f"Max_{metric}", best
        )

print("[T2-T4 Metric optimization] PASS")

# T5. Minimum workload achieving target recall
for method in PROBS:

    table = sweep.loc[
        sweep.method.eq(method)
    ]

    for target in [.50, .60, .70, .80]:

        feasible = table.loc[
            table.Recall.ge(target)
        ]

        best = feasible.sort_values(
            ["selected", "threshold"],
            ascending=[True, False]
        ).iloc[0]

        add_candidate(
            method,
            f"Recall_at_least_{int(target*100)}",
            best
        )

print("[T5 Target recall] PASS")

# T6. Capacity-based top fraction
capacity = []

for method, p in PROBS.items():

    order = np.lexsort((hadm, -p))

    for fraction in [
        .10, .15, .20, .25, .30, .40, .50
    ]:

        k = int(np.ceil(N * fraction))

        selected = np.zeros(N, dtype=bool)
        selected[order[:k]] = True

        threshold = float(p[order[k-1]])

        fixed = p >= threshold

        row = {
            "method": method,
            "policy": f"Top_{int(fraction*100)}",
            "threshold": threshold,
            "fixed_threshold_selected": int(
                fixed.sum()
            ),
            "fixed_matches_top_k": bool(
                np.array_equal(fixed, selected)
            )
        }

        row.update(evaluate(selected))

        capacity.append(row)
        candidates.append(row.copy())

capacity = pd.DataFrame(capacity)

print("[T6 Capacity analysis] PASS")

# Existing and conventional thresholds
for method, p in PROBS.items():

    for name, threshold in [
        ("Fixed_0.30", .30),
        ("Fixed_0.50", .50),
        ("Existing_0.369", CURRENT)
    ]:

        row = {
            "method": method,
            "policy": name,
            "threshold": float(threshold)
        }

        row.update(evaluate(p >= threshold))
        candidates.append(row)

# T7. Decision Curve Analysis
dca_rows = []

for threshold in np.arange(.05, .601, .01):

    odds = threshold / (1 - threshold)

    nb_all = POS / N - NEG / N * odds

    for method, p in PROBS.items():

        m = evaluate(p >= threshold)

        net_benefit = (
            m["TP"] / N
            - m["FP"] / N * odds
        )

        dca_rows.append({
            "method": method,
            "threshold": float(threshold),
            "net_benefit": net_benefit,
            "treat_all": nb_all,
            "treat_none": 0.0,
            "better_than_all": net_benefit > nb_all,
            "better_than_none": net_benefit > 0
        })

dca = pd.DataFrame(dca_rows)

print("[T7 Decision Curve Analysis] PASS")

# T8. Candidate comparison
candidates = pd.DataFrame(candidates)

# Map OOF-selected thresholds to the frozen Platt model.
# Keep OOF performance and final-fit replay separate.
oof_candidates = candidates.loc[
    candidates.method.eq("Platt_OOF")
].copy()

replay_rows = []

for _, row in oof_candidates.iterrows():

    if row.policy.startswith("Top_"):
        continue

    threshold = float(row.threshold)

    replay = evaluate(
        PROBS["Platt_Final"] >= threshold
    )

    result = {
        "policy": row.policy,
        "threshold": threshold
    }

    for metric in [
        "selected", "selected_pct",
        "TP", "FP", "FN", "TN",
        "Precision", "Recall", "Specificity",
        "F1", "F2", "MCC", "Youden"
    ]:
        result[f"OOF_{metric}"] = row[metric]
        result[f"Final_{metric}"] = replay[metric]

    replay_rows.append(result)

replay = pd.DataFrame(replay_rows)

# Check previously frozen threshold
existing = evaluate(
    PROBS["Platt_Final"] >= CURRENT
)

assert existing["selected"] == 186
assert existing["TP"] == 86
assert existing["FP"] == 100
assert existing["FN"] == 162

print("[Existing threshold reproduction] PASS")

# Save outputs
OUT.mkdir(parents=True)

sweep.to_csv(
    OUT / "threshold_sweep_all.csv",
    index=False
)

candidates.to_csv(
    OUT / "threshold_candidates.csv",
    index=False
)

capacity.to_csv(
    OUT / "capacity_comparison.csv",
    index=False
)

dca.to_csv(
    OUT / "decision_curve.csv",
    index=False
)

replay.to_csv(
    OUT / "oof_threshold_final_replay.csv",
    index=False
)

# Save comparison at regular threshold intervals
regular = []

for method, p in PROBS.items():

    for t in np.arange(.10, .501, .025):

        row = {
            "method": method,
            "threshold": round(float(t), 3)
        }

        row.update(
            evaluate(p >= row["threshold"])
        )

        regular.append(row)

pd.DataFrame(regular).to_csv(
    OUT / "threshold_grid_comparison.csv",
    index=False
)

config = {
    "model": "S5_TabPFN",
    "cutoff_hours": 48,
    "split": "validation",
    "admissions": N,
    "patients": int(df.subject_id.nunique()),
    "readmissions": POS,
    "methods": list(PROBS),
    "existing_threshold": CURRENT,
    "threshold_search": "all_unique_probabilities",
    "optimization_metrics": [
        "Youden", "F1", "F2", "MCC"
    ],
    "tie_breaker": [
        "fewer_selected",
        "higher_threshold"
    ],
    "dca_threshold_range": [.05, .60],
    "model_retrained": False,
    "calibrator_retrained": False,
    "final_config_modified": False,
    "test_evaluated": False
}

(OUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

# Report
cols = [
    "policy", "threshold",
    "selected", "selected_pct",
    "TP", "FP", "FN",
    "Precision", "Recall", "Specificity",
    "F1", "F2", "Youden"
]

for method in PROBS:

    print(f"\n[Threshold candidates: {method}]")

    print(
        candidates.loc[
            candidates.method.eq(method),
            cols
        ].round(4).to_string(index=False)
    )

print("\n[OOF threshold replay on frozen model]")

print(
    replay[[
        "policy", "threshold",
        "OOF_selected", "Final_selected",
        "OOF_TP", "Final_TP",
        "OOF_Recall", "Final_Recall",
        "OOF_Precision", "Final_Precision"
    ]].round(4).to_string(index=False)
)

print("\n[Decision curve: selected thresholds]")

dca_display = dca.loc[
    dca.threshold.round(2).isin([
        .10, .15, .20, .25, .30,
        .35, .37, .40, .45, .50
    ])
]

print(
    dca_display.round(4).to_string(index=False)
)

print("\nSaved:", OUT)
print("[ALL THRESHOLD ANALYSES COMPLETED]")
