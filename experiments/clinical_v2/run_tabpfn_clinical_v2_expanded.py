import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import json
import gc

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_tabpfn import make_features, evaluate, TARGET


# 1. 경로 및 기존 설정
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/processed/hf_clinical_v2_expanded_cutoff.csv"
BASE = ROOT / "data/processed/hf_baseline_merged.csv"
OLD = ROOT / "data/processed/hf_clinical_v2_cutoff.csv"

REF = ROOT / "results/clinical_v2/ablation_combined"
OUT = ROOT / "results/clinical_v2/combination"

KEYS = ["subject_id", "hadm_id"]

assert not OUT.exists()
assert torch.cuda.is_available()

config = json.loads(
    (REF / "run_config.json").read_text()
)

MODEL_CONFIG = config["model_config"]
B4 = config["feature_sets"]["B4"]
TOP_K = config["top_k"]

assert len(B4) == 49
assert TOP_K == 231
assert config["tabpfn_version"] == tabpfn.__version__
assert config["torch_version"] == torch.__version__

print("[Model configuration]")
print(MODEL_CONFIG)


# 2. 데이터 로드 및 정렬
df = pd.read_csv(DATA)

old_cols = pd.read_csv(
    OLD, nrows=0
).columns.tolist()

new_cols = [
    c for c in df.columns
    if c not in old_cols
]

assert len(new_cols) == 229

df = df.loc[
    df.cutoff_hours.eq(6)
    & df.eligible
    & df.split.isin(["train", "validation"])
].copy()

baseline = pd.read_csv(BASE, usecols=KEYS)

order = {
    hadm: i
    for i, hadm in enumerate(baseline.hadm_id)
}

df["_order"] = df.hadm_id.map(order)

assert df["_order"].notna().all()
assert not df.duplicated(KEYS).any()

df = df.sort_values("_order")

train = df.loc[
    df.split.eq("train")
].reset_index(drop=True)

val = df.loc[
    df.split.eq("validation")
].reset_index(drop=True)

assert len(train) == 5698
assert len(val) == 1153

assert set(train.subject_id).isdisjoint(
    val.subject_id
)

y_train = train[TARGET].astype(int).to_numpy()
y_val = val[TARGET].astype(int).to_numpy()

assert y_train.sum() == 1445
assert y_val.sum() == 288


# 3. B4 전처리 재사용
X_train_base, features = make_features(train, "M4")
X_val_base, val_features = make_features(val, "M4")

assert features == val_features
assert features == config["feature_sets"]["B0"]

X_train_base = X_train_base[B4].copy()
X_val_base = X_val_base[B4].copy()


# 4. 신규 변수 그룹 정의
HISTORY = [
    c for c in new_cols
    if c.startswith((
        "prior_", "last_prior_",
        "days_since_last_discharge"
    ))
]

OLD_COMORBIDITY = [
    c for c in B4
    if c.startswith("has_")
    and c.endswith("_prior")
]

REPLACE_COMORBIDITY = {
    c: f"comorbidity_v2_{c}"
    for c in OLD_COMORBIDITY
}

NEW_COMORBIDITY = [
    "has_anemia_prior",
    "has_cardiomyopathy_prior",
    "has_thyroid_disorder_prior",
    "has_peripheral_artery_disease_prior",
    "has_cerebrovascular_disease_prior"
]

LAB_NEW = [
    f"{name}_{stat}"
    for name in [
        "rdw", "magnesium", "total_calcium"
    ]
    for stat in ["first", "last"]
] + [
    f"{name}_last"
    for name in [
        "albumin", "ntprobnp", "troponin_t",
        "total_bilirubin", "ast", "alt"
    ]
]

LAB_SUMMARY = [
    c for c in new_cols
    if c.endswith((
        "_delta", "_min", "_max",
        "_count", "_time_since_last_days"
    ))
    and c.split("_")[0] in [
        "creatinine", "bun", "sodium",
        "potassium", "hemoglobin", "wbc",
        "bicarbonate", "glucose", "rdw",
        "magnesium", "total", "albumin",
        "ntprobnp", "troponin", "ast", "alt"
    ]
]

# 혈소판 제외 유지
LAB_SUMMARY = [
    c for c in LAB_SUMMARY
    if not c.startswith("platelet_")
]

RX_B = [
    c for c in new_cols
    if c.startswith("rx_")
    and c.endswith((
        "_first24h", "_last24h", "_any"
    ))
]

RX_C = [
    c for c in new_cols
    if c.startswith("rx_")
    and c.endswith((
        "_added", "_discontinued",
        "_duration_days", "_episode_count",
        "_iv_to_enteral"
    ))
    and c != "rx_sglt2i_discontinued"
]

VITAL = [
    c for c in new_cols
    if c.startswith("vital_")
]

ADMISSION = [
    "admission_type",
    "admission_location"
]

ICU = [
    "has_icu",
    "icu_los_days",
    "icu_stay_count",
    "icu_los_ratio",
    "days_since_icu_discharge"
]

assert len(HISTORY) == 14
assert len(OLD_COMORBIDITY) == 7
assert len(NEW_COMORBIDITY) == 5
assert len(LAB_NEW) == 12
assert len(LAB_SUMMARY) == 67
assert len(RX_B) == 36
assert len(RX_C) == 44
assert len(VITAL) == 30
assert len(ICU) == 5


# 5. 신규 변수 전처리
def preprocess_new(frame, col):

    values = frame[col].copy()

    # 동반질환: 과거 입원 없음만 0 처리
    if (
        col.startswith("comorbidity_v2_")
        or col in NEW_COMORBIDITY
        or col == "comorbidity_count"
    ):
        values = pd.to_numeric(
            values, errors="raise"
        )

        return values.mask(
            frame.has_prior_admission.eq(0), 0
        )

    # 범주형 입원 정보
    if col in ADMISSION:
        return (
            values.fillna("Unknown")
            .astype(str)
        )

    # 처방 이진 변수: Unknown 별도 범주
    if (
        col.startswith("rx_")
        and not col.endswith((
            "_duration_days", "_episode_count"
        ))
    ):
        assert values.dropna().isin([0, 1]).all()

        return values.map({
            0: "0", 1: "1"
        }).fillna("Unknown")

    # 나머지 수치형: NaN 유지
    values = pd.to_numeric(
        values, errors="raise"
    )

    assert not np.isinf(
        values.to_numpy(dtype=float)
    ).any()

    return values


# 6. 실험 구성
# 이름, 기존 동반질환 교체 여부, 추가 변수
EXPERIMENTS = {
    "C0": (False, []),

    "C8-a": (
        False, HISTORY + VITAL
    ),

    "C8-b": (
        False, HISTORY + ADMISSION
    ),

    "C8-c": (
        False, VITAL + ADMISSION
    ),

    "C8-d": (
        False, HISTORY + VITAL + ADMISSION
    )
}

EXPECTED = {
    "C0": 49,
    "C8-a": 93,
    "C8-b": 65,
    "C8-c": 81,
    "C8-d": 95
}


def build_input(frame, base, replace, extra):

    X = base.copy()

    if replace:

        for old, new in REPLACE_COMORBIDITY.items():

            X[old] = preprocess_new(frame, new)

        X = X.rename(
            columns=REPLACE_COMORBIDITY
        )

    assert not set(extra).intersection(X.columns)

    added = {
        col: preprocess_new(frame, col)
        for col in extra
    }

    if added:
        X = pd.concat(
            [X, pd.DataFrame(added)],
            axis=1
        )

    assert not X.columns.duplicated().any()

    return X


# 7. 실험 전 입력 검증
feature_sets = {}

for name, (replace, extra) in EXPERIMENTS.items():

    Xtr = build_input(
        train, X_train_base, replace, extra
    )

    Xva = build_input(
        val, X_val_base, replace, extra
    )

    assert Xtr.columns.tolist() == Xva.columns.tolist()
    assert Xtr.shape == (5698, EXPECTED[name])
    assert Xva.shape == (1153, EXPECTED[name])

    feature_sets[name] = Xtr.columns.tolist()

    print(name, Xtr.shape, Xva.shape)

print("\n[Input validation PASS]")


# 8. 결과 저장 폴더
OUT.mkdir(parents=True, exist_ok=False)

(OUT / "run_config.json").write_text(
    json.dumps({
        "model_config": MODEL_CONFIG,
        "top_k": TOP_K,
        "feature_sets": feature_sets,
        "tabpfn_version": tabpfn.__version__,
        "torch_version": torch.__version__,
        "cutoff_hours": 6,
        "rx_endtime_dependent": []
    }, indent=2),
    encoding="utf-8"
)

old_predictions = pd.read_csv(
    REF / "predictions.csv"
)

old_b4 = val[KEYS + [TARGET]].merge(
    old_predictions.loc[
        old_predictions.model.eq("B4"),
        KEYS + [TARGET, "risk_probability"]
    ],
    on=KEYS + [TARGET],
    how="left",
    validate="one_to_one"
)

assert old_b4.risk_probability.notna().all()

metrics_rows = []
prediction_rows = []
subgroup_rows = []

groups = pd.cut(
    val.prior_admission_count_365d,
    bins=[-1, 0, 2, 5, np.inf],
    labels=["0", "1-2", "3-5", "6+"]
)


# 9. 모델 학습 및 평가
for name, (replace, extra) in EXPERIMENTS.items():

    print(f"\n[Training {name}]", flush=True)

    Xtr = build_input(
        train, X_train_base, replace, extra
    )

    Xva = build_input(
        val, X_val_base, replace, extra
    )

    clf = TabPFNClassifier(**MODEL_CONFIG)
    clf.fit(Xtr, y_train)

    p = clf.predict_proba(Xva)[
        :, list(clf.classes_).index(1)
    ]

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    # C0 기존 B4 재현 검증
    if name == "C0":

        reference = (
            old_b4.risk_probability.to_numpy()
        )

        max_diff = np.max(
            np.abs(reference - p)
        )

        print("B4 max probability diff:", max_diff)

        assert np.allclose(
            reference, p,
            atol=1e-6, rtol=0
        ), "B4 reproduction failed"

        print("[B4 reproduction PASS]")

    ranked = np.lexsort((
        val.hadm_id.to_numpy(),
        -p
    ))

    selected = np.zeros(
        len(p), dtype=bool
    )

    selected[ranked[:TOP_K]] = True

    captured = int(y_val[selected].sum())

    metrics = evaluate(y_val, p, name)

    metrics.update({
        "model": name,
        "n_features": Xtr.shape[1],
        "Selected@20": TOP_K,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / y_val.sum(),
        "Captured@20": captured,
        "Threshold@20": float(
            p[ranked[TOP_K - 1]]
        )
    })

    metrics_rows.append(metrics)

    prediction_rows.append(
        pd.DataFrame({
            "model": name,
            "subject_id": val.subject_id,
            "hadm_id": val.hadm_id,
            TARGET: y_val,
            "risk_probability": p,
            "selected_top20": selected
        })
    )

    for group in ["0", "1-2", "3-5", "6+"]:
        mask = groups.eq(group).to_numpy()

        positives = int(y_val[mask].sum())

        caught = int(
            y_val[mask & selected].sum()
        )

        subgroup_rows.append({
            "model": name,
            "group": group,
            "admissions": int(mask.sum()),
            "readmissions": positives,
            "selected": int(
                (mask & selected).sum()
            ),
            "captured": caught,
            "recall": (
                caught / positives
                if positives else np.nan
            )
        })

    # 중간 결과 저장
    pd.DataFrame(metrics_rows).to_csv(
        OUT / "metrics.csv", index=False
    )

    pd.concat(
        prediction_rows, ignore_index=True
    ).to_csv(
        OUT / "predictions.csv", index=False
    )

    pd.DataFrame(subgroup_rows).to_csv(
        OUT / "subgroup_metrics.csv",
        index=False
    )

    print(pd.DataFrame([metrics]).to_string(
        index=False
    ))

    del clf, Xtr, Xva

    gc.collect()
    torch.cuda.empty_cache()


# 10. 최종 비교
metrics_df = pd.DataFrame(metrics_rows)

COLS = [
    "AUROC", "AUPRC", "Brier_Score",
    "Precision@20", "Recall@20",
    "Captured@20"
]

c0 = metrics_df.loc[
    metrics_df.model.eq("C0")
].iloc[0]

delta = metrics_df[
    ["model", "n_features"]
].copy()

for col in COLS:
    delta[f"delta_{col}"] = (
        metrics_df[col] - c0[col]
    )

delta.to_csv(
    OUT / "delta_vs_c0.csv",
    index=False
)

predictions = pd.concat(
    prediction_rows, ignore_index=True
)

assert len(metrics_df) == len(EXPERIMENTS)
assert len(predictions) == 1153 * len(EXPERIMENTS)

assert not predictions.duplicated(
    ["model"] + KEYS
).any()

assert predictions.groupby(
    "model"
).selected_top20.sum().eq(TOP_K).all()

print("\n[Final comparison]")
print(
    metrics_df[
        ["model", "n_features"] + COLS
    ].round(6).to_string(index=False)
)

print("\n[Delta vs C0]")
print(delta.round(6).to_string(index=False))

subgroups = pd.DataFrame(subgroup_rows)

print("\n[Captured by prior admissions]")
print(
    subgroups.pivot(
        index="model",
        columns="group",
        values="captured"
    ).reindex(metrics_df.model).to_string()
)

print("\n[All experiments completed]")
print("Output:", OUT)
