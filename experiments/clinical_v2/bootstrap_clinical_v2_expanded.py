
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "results/clinical_v2/expanded_multiseed"
OUT = ROOT / "results/clinical_v2/expanded_bootstrap"

TARGET = "readmission_30d_unplanned"
KEYS = ["subject_id", "hadm_id"]

MODELS = ["C0", "C1", "C8-a"]
SEEDS = [42, 43, 44]

PAIRS = [
    ("C1", "C0"),
    ("C8-a", "C0"),
    ("C8-a", "C1")
]

METRICS = [
    "AUROC", "AUPRC", "Brier",
    "Precision@20", "Recall@20"
]

N_BOOT = 2000
TOP_K = 231
rng = np.random.default_rng(2026)

assert not OUT.exists()


# 1. 예측 결과 로드 및 정렬
df = pd.read_csv(REF / "predictions.csv")

df = df.loc[df.model.isin(MODELS)]

assert not df.duplicated(
    ["model", "seed"] + KEYS
).any()

base = (
    df.loc[
        df.model.eq("C0") & df.seed.eq(42),
        KEYS + [TARGET]
    ]
    .sort_values(KEYS)
    .reset_index(drop=True)
)

assert len(base) == 1153
assert base[TARGET].sum() == 288

y = base[TARGET].to_numpy(dtype=int)
hadm = base.hadm_id.to_numpy()

prob = {}

for model in MODELS:
    for seed in SEEDS:

        sub = df.loc[
            df.model.eq(model) & df.seed.eq(seed)
        ]

        aligned = base.merge(
            sub[KEYS + [TARGET, "risk_probability"]],
            on=KEYS + [TARGET],
            how="outer",
            validate="one_to_one",
            indicator=True
        )

        assert aligned["_merge"].eq("both").all()

        aligned = base[KEYS].merge(
            aligned,
            on=KEYS,
            validate="one_to_one",
            sort=False
        )

        p = aligned.risk_probability.to_numpy()

        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

        prob[model, seed] = p


# 2. 환자별 입원 인덱스
patient_rows = list(
    base.groupby("subject_id").indices.values()
)

n_patients = len(patient_rows)

assert n_patients == 742

print("[Input validation PASS]")
print("Admissions:", len(base))
print("Patients:", n_patients)


# 3. 평가 함수
def evaluate_sample(idx, p, k):

    yt = y[idx]
    pt = p[idx]

    ranked = np.lexsort((
        hadm[idx], -pt
    ))

    captured = yt[ranked[:k]].sum()

    return np.array([
        roc_auc_score(yt, pt),
        average_precision_score(yt, pt),
        brier_score_loss(yt, pt),
        captured / k,
        captured / yt.sum()
    ])


def mean_metrics(idx, k):

    return {
        model: np.mean([
            evaluate_sample(
                idx, prob[model, seed], k
            )
            for seed in SEEDS
        ], axis=0)
        for model in MODELS
    }


# 4. 원본 Validation 지표 차이
original = mean_metrics(
    np.arange(len(base)), TOP_K
)

observed = {
    (a, b): original[a] - original[b]
    for a, b in PAIRS
}

boot = {
    pair: []
    for pair in PAIRS
}


# 5. 환자 단위 paired bootstrap
completed = 0

while completed < N_BOOT:

    sampled = rng.integers(
        0, n_patients, size=n_patients
    )

    idx = np.concatenate([
        patient_rows[i]
        for i in sampled
    ])

    if np.unique(y[idx]).size < 2:
        continue

    # Bootstrap 표본 크기에 맞춰 상위 20% 선정
    k = max(1, int(np.ceil(len(idx) * 0.2)))

    scores = mean_metrics(idx, k)

    for a, b in PAIRS:
        boot[a, b].append(
            scores[a] - scores[b]
        )

    completed += 1

    if completed % 500 == 0:
        print(f"Bootstrap: {completed}/{N_BOOT}")


# 6. 95% 신뢰구간
rows = []

for a, b in PAIRS:

    arr = np.asarray(boot[a, b])

    assert arr.shape == (N_BOOT, len(METRICS))

    for j, metric in enumerate(METRICS):

        low, high = np.percentile(
            arr[:, j], [2.5, 97.5]
        )

        rows.append({
            "comparison": f"{a} vs {b}",
            "metric": metric,
            "observed_delta": observed[a, b][j],
            "bootstrap_mean": arr[:, j].mean(),
            "ci_lower": low,
            "ci_upper": high,
            "ci_includes_zero": low <= 0 <= high
        })

result = pd.DataFrame(rows)

assert len(result) == 15

OUT.mkdir(parents=True, exist_ok=False)

result.to_csv(
    OUT / "bootstrap_summary.csv",
    index=False
)

np.savez_compressed(
    OUT / "bootstrap_deltas.npz",
    **{
        f"{a}_vs_{b}": np.asarray(values)
        for (a, b), values in boot.items()
    }
)

print("\n[Paired bootstrap results]")
print(result.round(6).to_string(index=False))

print("\n[Bootstrap validation PASS]")
print("Output:", OUT)
