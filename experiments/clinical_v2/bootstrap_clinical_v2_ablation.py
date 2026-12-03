import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_tabpfn import TARGET


# 1. 경로 및 실험 설정
ROOT = Path(__file__).resolve().parents[2]

REF = ROOT / "results/clinical_v2/ablation_multiseed"
OUT = ROOT / "results/clinical_v2/ablation_bootstrap"

KEYS = ["subject_id", "hadm_id"]

MODELS = ["B0", "B3", "B4"]
SEEDS = [42, 43, 44]

PAIRS = [
    ("B0", "B3"),
    ("B0", "B4"),
    ("B3", "B4"),
]

METRICS = [
    "AUROC",
    "AUPRC",
    "Brier_Score",
    "Precision@20",
    "Recall@20",
    "Captured@20",
]

N_BOOT = 2000
BOOT_SEED = 2026
TOP_RATIO = 0.20

rng = np.random.default_rng(BOOT_SEED)

if OUT.exists():
    raise FileExistsError(OUT)


# 2. 기존 예측 결과 로드
pred = pd.read_csv(
    REF / "predictions_by_seed.csv"
)

ref_metrics = pd.read_csv(
    REF / "metrics_by_seed.csv"
)

assert len(pred) == 10377

assert set(pred.model) == set(MODELS)
assert set(pred.seed) == set(SEEDS)

assert not pred.duplicated(
    ["model", "seed"] + KEYS
).any()

assert pred.risk_probability.between(0, 1).all()

assert pred[TARGET].isin([0, 1]).all()

assert pred.selected_top20.isin(
    [True, False]
).all()


# 3. 기준 Validation 데이터 구성
base = pred.loc[
    pred.model.eq("B0")
    & pred.seed.eq(42),
    KEYS + [TARGET]
].reset_index(drop=True)

assert len(base) == 1153
assert base.subject_id.nunique() == 742
assert base[TARGET].sum() == 288

assert not base.duplicated(KEYS).any()

y = base[TARGET].to_numpy(dtype=int)
hadm_ids = base.hadm_id.to_numpy()

probabilities = {}
selected_masks = {}


# 4. 모델·Seed별 예측 순서 정렬
for model in MODELS:

    for seed in SEEDS:

        part = pred.loc[
            pred.model.eq(model)
            & pred.seed.eq(seed)
        ].copy()

        aligned = base.merge(
            part[
                KEYS + [
                    TARGET,
                    "risk_probability",
                    "selected_top20"
                ]
            ],
            on=KEYS,
            how="left",
            sort=False,
            validate="one_to_one",
            suffixes=("", "_ref"),
            indicator=True,
        )

        assert len(part) == len(base)
        assert len(aligned) == len(base)

        assert aligned["_merge"].eq("both").all()

        assert aligned[KEYS].equals(
            base[KEYS]
        )

        assert aligned[TARGET].eq(
            aligned[f"{TARGET}_ref"]
        ).all()

        p = aligned.risk_probability.to_numpy(
            dtype=np.float64
        )

        selected = aligned.selected_top20.to_numpy(
            dtype=bool
        )

        assert np.isfinite(p).all()
        assert selected.sum() == 231

        probabilities[(model, seed)] = p
        selected_masks[(model, seed)] = selected

print("[Prediction alignment PASS]")
print("Patients:", base.subject_id.nunique())
print("Admissions:", len(base))
print("Readmissions:", y.sum())


# 5. 환자별 입원 행 인덱스
patient_groups = base.groupby(
    "subject_id", sort=False
).indices

patient_ids = list(patient_groups.keys())

patient_rows = [
    np.asarray(
        patient_groups[pid],
        dtype=np.int64
    )
    for pid in patient_ids
]

N_PATIENTS = len(patient_rows)

assert N_PATIENTS == 742

assert sum(
    len(rows) for rows in patient_rows
) == 1153


# 6. 성능 계산 함수
def evaluate_sample(y_sample, p_sample, hadm_sample):

    n = len(y_sample)
    positives = int(y_sample.sum())

    # 원래 실험과 동일하게 상위 20%를 올림
    top_k = int(np.ceil(n * TOP_RATIO))

    # 동일 확률에서는 hadm_id 기준 정렬
    ranked = np.lexsort((
        hadm_sample,
        -p_sample
    ))

    selected = ranked[:top_k]

    captured = int(
        y_sample[selected].sum()
    )

    return np.array([
        roc_auc_score(y_sample, p_sample),
        average_precision_score(
            y_sample, p_sample
        ),
        brier_score_loss(
            y_sample, p_sample
        ),
        captured / top_k,
        captured / positives,
        captured,
    ], dtype=np.float64)


# 7. 원래 Validation 성능 재현
original_scores = {}

for model in MODELS:

    for seed in SEEDS:

        p = probabilities[(model, seed)]

        ranked = np.lexsort((
            hadm_ids,
            -p
        ))

        selected = np.zeros(
            len(y), dtype=bool
        )

        selected[ranked[:231]] = True

        assert np.array_equal(
            selected,
            selected_masks[(model, seed)]
        )

        score = evaluate_sample(
            y, p, hadm_ids
        )

        original_scores[(model, seed)] = score

        ref = ref_metrics.loc[
            ref_metrics.model.eq(model)
            & ref_metrics.seed.eq(seed)
        ]

        assert len(ref) == 1

        expected = ref[
            METRICS
        ].iloc[0].to_numpy(dtype=float)

        tolerances = np.array([
            1e-10,
            1e-10,
            1e-7,
            1e-10,
            1e-10,
            1e-10,
        ])

        assert np.allclose(
            score,
            expected,
            rtol=1e-10,
            atol=tolerances,
        ), (model, seed)

print("\n[Original metrics reproduction PASS]")


# 8. 원래 표본의 Seed 평균 성능 차이
observed = {}

for reference, model in PAIRS:

    differences = [
        original_scores[(model, seed)]
        - original_scores[(reference, seed)]
        for seed in SEEDS
    ]

    observed[(reference, model)] = np.mean(
        differences, axis=0
    )


# 9. 환자 단위 Paired Bootstrap
boot_differences = {
    pair: np.empty(
        (N_BOOT, len(METRICS)),
        dtype=np.float64
    )
    for pair in PAIRS
}

sample_records = []

completed = 0
skipped = 0

print("\n[Bootstrap started]", flush=True)

while completed < N_BOOT:

    # 환자 742명을 복원 추출
    sampled_patients = rng.integers(
        0,
        N_PATIENTS,
        size=N_PATIENTS
    )

    # 선택된 환자의 모든 입원 기록 포함
    indices = np.concatenate([
        patient_rows[i]
        for i in sampled_patients
    ])

    y_sample = y[indices]
    hadm_sample = hadm_ids[indices]

    # 단일 클래스 표본은 AUROC 계산 불가
    if np.unique(y_sample).size < 2:
        skipped += 1
        continue

    scores = {}

    # 모든 모델과 Seed에 동일 표본 적용
    for model in MODELS:

        for seed in SEEDS:

            p_sample = probabilities[
                (model, seed)
            ][indices]

            scores[(model, seed)] = (
                evaluate_sample(
                    y_sample,
                    p_sample,
                    hadm_sample
                )
            )

    # 동일 Seed끼리 차이를 계산한 뒤 평균
    for reference, model in PAIRS:

        differences = [
            scores[(model, seed)]
            - scores[(reference, seed)]
            for seed in SEEDS
        ]

        boot_differences[
            (reference, model)
        ][completed] = np.mean(
            differences, axis=0
        )

    sample_records.append({
        "iteration": completed + 1,
        "sampled_patients": N_PATIENTS,
        "unique_patients": len(
            np.unique(sampled_patients)
        ),
        "admissions": len(indices),
        "readmissions": int(y_sample.sum()),
        "top_k": int(
            np.ceil(len(indices) * TOP_RATIO)
        ),
    })

    completed += 1

    if completed % 200 == 0:

        print(
            f"Completed: {completed}/{N_BOOT}",
            flush=True
        )

assert completed == N_BOOT

for values in boot_differences.values():

    assert values.shape == (
        N_BOOT, len(METRICS)
    )

    assert np.isfinite(values).all()


# 10. 95% 신뢰구간 계산
summary_rows = []
distribution_rows = []

for reference, model in PAIRS:

    values = boot_differences[
        (reference, model)
    ]

    for j, metric in enumerate(METRICS):

        distribution = values[:, j]

        lower, upper = np.percentile(
            distribution,
            [2.5, 97.5]
        )

        point = observed[
            (reference, model)
        ][j]

        # Brier Score는 낮을수록 개선
        if metric == "Brier_Score":

            improved = upper < 0
            worse = lower > 0

        else:

            improved = lower > 0
            worse = upper < 0

        if improved:
            conclusion = "improved"

        elif worse:
            conclusion = "worse"

        else:
            conclusion = "inconclusive"

        summary_rows.append({
            "reference": reference,
            "model": model,
            "metric": metric,
            "observed_delta": point,
            "bootstrap_mean_delta": (
                distribution.mean()
            ),
            "bootstrap_std": (
                distribution.std(ddof=1)
            ),
            "ci95_lower": lower,
            "ci95_upper": upper,
            "contains_zero": (
                lower <= 0 <= upper
            ),
            "conclusion": conclusion,
        })

        for i, value in enumerate(distribution):

            distribution_rows.append({
                "iteration": i + 1,
                "reference": reference,
                "model": model,
                "metric": metric,
                "delta": value,
            })


# 11. 결과 통합 및 검증
summary = pd.DataFrame(summary_rows)

distributions = pd.DataFrame(
    distribution_rows
)

samples = pd.DataFrame(sample_records)

assert len(summary) == 18
assert len(distributions) == 36000
assert len(samples) == N_BOOT

assert summary.ci95_lower.le(
    summary.ci95_upper
).all()

assert not summary.duplicated(
    ["reference", "model", "metric"]
).any()


# 12. 결과 저장
OUT.mkdir(parents=True, exist_ok=False)

summary.to_csv(
    OUT / "bootstrap_summary.csv",
    index=False,
    mode="x"
)

distributions.to_csv(
    OUT / "bootstrap_distributions.csv",
    index=False,
    mode="x"
)

samples.to_csv(
    OUT / "bootstrap_sample_sizes.csv",
    index=False,
    mode="x"
)

(OUT / "run_config.json").write_text(
    json.dumps({
        "models": MODELS,
        "seeds": SEEDS,
        "pairs": PAIRS,
        "metrics": METRICS,
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "resampling_unit": "subject_id",
        "confidence_level": 0.95,
        "ci_method": "percentile",
        "top_ratio": TOP_RATIO,
        "top_k_rule": "ceil",
        "seed_aggregation": "mean_paired_delta",
        "n_patients": N_PATIENTS,
        "n_admissions": len(base),
        "n_readmissions": int(y.sum()),
        "skipped_samples": skipped,
        "retrained": False,
        "test_used": False,
    }, indent=2),
    encoding="utf-8"
)


# 13. 결과 출력
print("\n[Bootstrap summary]")

print(
    summary[
        [
            "reference",
            "model",
            "metric",
            "observed_delta",
            "bootstrap_mean_delta",
            "ci95_lower",
            "ci95_upper",
            "contains_zero",
            "conclusion",
        ]
    ].round(6).to_string(index=False)
)

print("\n[Sample size distribution]")

print(
    samples[
        [
            "unique_patients",
            "admissions",
            "readmissions",
            "top_k",
        ]
    ].describe().round(2).to_string()
)

print("\n[Conclusion counts]")

print(
    summary.groupby(
        ["reference", "model", "conclusion"]
    ).size().to_string()
)

print("\nSkipped samples:", skipped)

print("\n[Validation PASS]")
print("Output:", OUT)
