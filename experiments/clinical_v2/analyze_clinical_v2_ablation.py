
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)


# 1. 경로 설정
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/hf_clinical_v2_cutoff.csv"

REF = ROOT / "results/clinical_v2/ablation_combined"
OUT = ROOT / "results/clinical_v2/ablation_analysis"

KEYS = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

MODELS = ["B0", "B1", "B2", "B3", "B4"]
TOP_K = 231

if OUT.exists():
    raise FileExistsError(OUT)


# 2. Validation 데이터 로드
df = pd.read_csv(DATA)

val = df.loc[
    df.cutoff_hours.eq(6)
    & df.eligible
    & df.split.eq("validation"),
    KEYS + [
        TARGET,
        "prior_admission_count_365d"
    ]
].copy()

assert len(val) == 1153
assert val[TARGET].sum() == 288
assert not val.duplicated(KEYS).any()

history = val["prior_admission_count_365d"]

assert history.notna().all()
assert history.ge(0).all()

val["history_group"] = pd.cut(
    history,
    bins=[-1, 0, 2, 5, np.inf],
    labels=["0", "1-2", "3-5", "6+"]
)

assert val.history_group.notna().all()

print("[Validation cohort]")

print(
    val.groupby(
        "history_group", observed=True
    )[TARGET].agg(["size", "sum"])
)


# 3. 기존 예측 결과 연결
pred = pd.read_csv(REF / "predictions.csv")

assert set(pred.model) == set(MODELS)
assert len(pred) == 5765

assert not pred.duplicated(
    ["model"] + KEYS
).any()

assert pred["selected_top20"].isin(
    [True, False]
).all()

assert pred.risk_probability.between(0, 1).all()

frames = {}

for model in MODELS:

    current = pred.loc[
        pred.model.eq(model)
    ].copy()

    merged = val.merge(
        current,
        on=KEYS,
        how="outer",
        indicator=True,
        suffixes=("", "_pred"),
        validate="one_to_one"
    )

    assert merged["_merge"].eq("both").all()

    assert merged[TARGET].eq(
        merged[f"{TARGET}_pred"]
    ).all()

    assert len(merged) == 1153
    assert merged.selected_top20.sum() == TOP_K

    # 기존 상위 231건 선정 규칙 검증
    ranked = np.lexsort((
        merged.hadm_id.to_numpy(),
        -merged.risk_probability.to_numpy()
    ))

    expected = np.zeros(len(merged), dtype=bool)
    expected[ranked[:TOP_K]] = True

    assert np.array_equal(
        expected,
        merged.selected_top20.to_numpy()
    )

    frames[model] = merged.drop(
        columns=["_merge", f"{TARGET}_pred"]
    )

print("\n[Prediction alignment PASS]")


# 4. 환자군별 평가 함수
def evaluate_group(group, model, name):

    y = group[TARGET].to_numpy()
    p = group.risk_probability.to_numpy()
    selected = group.selected_top20.to_numpy()

    n = len(group)
    positives = int(y.sum())
    selected_n = int(selected.sum())
    captured = int(y[selected].sum())

    return {
        "model": model,
        "group": name,
        "admissions": n,
        "patients": group.subject_id.nunique(),
        "readmissions": positives,

        "AUROC": (
            roc_auc_score(y, p)
            if len(np.unique(y)) == 2
            else np.nan
        ),

        "AUPRC": (
            average_precision_score(y, p)
            if positives > 0
            else np.nan
        ),

        "Brier_Score": brier_score_loss(y, p),

        "selected": selected_n,
        "selection_rate_pct": 100 * selected_n / n,

        "captured": captured,
        "missed": positives - captured,

        "precision_pct": (
            100 * captured / selected_n
            if selected_n else np.nan
        ),

        "recall_pct": (
            100 * captured / positives
            if positives else np.nan
        ),
    }


# 5. 환자군별 성능 평가
rows = []

for model, frame in frames.items():

    rows.append(
        evaluate_group(frame, model, "All")
    )

    for name, group in frame.groupby(
        "history_group", observed=True
    ):
        rows.append(
            evaluate_group(group, model, str(name))
        )

    low = frame.loc[
        frame.prior_admission_count_365d.le(2)
    ]

    rows.append(
        evaluate_group(low, model, "0-2")
    )

group_metrics = pd.DataFrame(rows)

# 전체 및 개별 4개 그룹 합계 검증
for model in MODELS:

    individual = group_metrics.loc[
        group_metrics.model.eq(model)
        & group_metrics.group.isin(
            ["0", "1-2", "3-5", "6+"]
        )
    ]

    assert individual.admissions.sum() == 1153
    assert individual.readmissions.sum() == 288
    assert individual.selected.sum() == TOP_K

    total = group_metrics.loc[
        group_metrics.model.eq(model)
        & group_metrics.group.eq("All")
    ].iloc[0]

    assert individual.captured.sum() == total.captured
    assert individual.missed.sum() == total.missed


# 6. 모델 간 집중관리 대상 선정 변화
PAIRS = [
    ("B0", "B1"),
    ("B0", "B2"),
    ("B0", "B3"),
    ("B0", "B4"),
    ("B3", "B4"),
]

transition_rows = []

for old_model, new_model in PAIRS:

    old = frames[old_model][
        KEYS + ["selected_top20"]
    ]

    new = frames[new_model][
        KEYS + ["selected_top20"]
    ]

    paired = val.merge(
        old, on=KEYS, validate="one_to_one"
    ).merge(
        new,
        on=KEYS,
        suffixes=("_old", "_new"),
        validate="one_to_one"
    )

    assert len(paired) == 1153

    scopes = [
        ("All", paired),
        *[
            (str(name), group)
            for name, group in paired.groupby(
                "history_group", observed=True
            )
        ],
        (
            "0-2",
            paired.loc[
                paired.prior_admission_count_365d.le(2)
            ]
        )
    ]

    for name, group in scopes:

        a = group.selected_top20_old
        b = group.selected_top20_new

        common = a & b
        added = ~a & b
        removed = a & ~b
        union = a | b

        added_positive = int(
            group.loc[added, TARGET].sum()
        )

        removed_positive = int(
            group.loc[removed, TARGET].sum()
        )

        assert (
            int(group.loc[b, TARGET].sum())
            - int(group.loc[a, TARGET].sum())
            == added_positive - removed_positive
        )

        if name == "All":
            assert added.sum() == removed.sum()

        transition_rows.append({
            "reference": old_model,
            "model": new_model,
            "group": name,
            "common_selected": int(common.sum()),
            "newly_selected": int(added.sum()),
            "removed": int(removed.sum()),

            "newly_captured_readmissions":
                added_positive,

            "lost_readmissions":
                removed_positive,

            "net_captured_change":
                added_positive - removed_positive,

            "retention_pct": (
                100 * common.sum() / a.sum()
                if a.sum() else np.nan
            ),

            "jaccard": (
                common.sum() / union.sum()
                if union.sum() else np.nan
            ),
        })

transitions = pd.DataFrame(transition_rows)


# 7. B0 대비 환자군별 성능 변화
reference = group_metrics.loc[
    group_metrics.model.eq("B0")
].drop(columns="model")

delta = group_metrics.merge(
    reference,
    on="group",
    suffixes=("", "_base"),
    validate="many_to_one"
)

COMPARE = [
    "AUROC",
    "AUPRC",
    "Brier_Score",
    "selected",
    "selection_rate_pct",
    "captured",
    "missed",
    "precision_pct",
    "recall_pct"
]

delta_result = delta[
    ["model", "group"]
].copy()

for col in COMPARE:

    delta_result[f"delta_{col}"] = (
        delta[col] - delta[f"{col}_base"]
    )


# 8. 결과 출력
print("\n[Performance by history group]")

print(
    group_metrics[
        [
            "model",
            "group",
            "AUROC",
            "AUPRC",
            "selected",
            "selection_rate_pct",
            "captured",
            "missed",
            "recall_pct"
        ]
    ].round(4).to_string(index=False)
)

print("\n[Low admission history: 0-2]")

print(
    group_metrics.loc[
        group_metrics.group.eq("0-2"),
        [
            "model",
            "admissions",
            "readmissions",
            "selected",
            "captured",
            "missed",
            "recall_pct"
        ]
    ].round(4).to_string(index=False)
)

print("\n[Selection transitions: all]")

print(
    transitions.loc[
        transitions.group.eq("All")
    ].round(4).to_string(index=False)
)

print("\n[Selection transitions: 0-2]")

print(
    transitions.loc[
        transitions.group.eq("0-2")
    ].round(4).to_string(index=False)
)


# 9. 결과 저장
OUT.mkdir(parents=True, exist_ok=False)

group_metrics.to_csv(
    OUT / "metrics_by_history.csv",
    index=False,
    mode="x"
)

transitions.to_csv(
    OUT / "selection_transitions.csv",
    index=False,
    mode="x"
)

delta_result.to_csv(
    OUT / "delta_by_history.csv",
    index=False,
    mode="x"
)

print("\n[Validation PASS]")
print("Output:", OUT)
