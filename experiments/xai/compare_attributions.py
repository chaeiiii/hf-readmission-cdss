from pathlib import Path
from itertools import combinations
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path("results/xai")

DIRS = {
    "X0": [
        ROOT / "pilot_20261202_095801",
    ],
    "X1": [
        ROOT / "X1_20261202_100532",
        ROOT / "X1_20261202_104916",
    ],
    "X2": [
        ROOT / "X2_20261202_103051",
        ROOT / "X2_20261202_104344",
    ],
}

POSITIONS = [521, 693, 543, 776, 443]
KEYS = ["val_position", "feature"]

tables = {}
summaries = {}
manifests = {}

# 1. 기존 실험 결과 통합
for method, paths in DIRS.items():

    attrs = pd.concat([
        pd.read_csv(p / f"{method}_attributions.csv")
        for p in paths
    ], ignore_index=True)

    summary = pd.concat([
        pd.read_csv(p / f"{method}_summary.csv")
        for p in paths
    ], ignore_index=True)

    manifest = pd.concat([
        pd.read_csv(p / "patient_manifest.csv")
        for p in paths
    ], ignore_index=True)

    assert len(attrs) == 315
    assert len(summary) == 5
    assert len(manifest) == 5

    assert not attrs.duplicated(KEYS).any()
    assert not summary.val_position.duplicated().any()
    assert not manifest.val_position.duplicated().any()

    assert set(attrs.val_position) == set(POSITIONS)
    assert set(summary.val_position) == set(POSITIONS)
    assert set(manifest.val_position) == set(POSITIONS)

    assert attrs.groupby(
        "val_position"
    ).feature.nunique().eq(63).all()

    attribution_col = (
        "aggregated_attribution_pp"
        if method == "X2"
        else "attribution_pp"
    )

    attrs = attrs.rename(columns={
        attribution_col: method
    })

    assert np.isfinite(attrs[method]).all()

    tables[method] = attrs[
        KEYS + [method]
    ].copy()

    summaries[method] = summary

    manifests[method] = manifest.sort_values(
        "val_position"
    ).reset_index(drop=True)

    print(f"[{method}] 5 patients / 315 rows PASS")

# 2. 환자 키 및 예측 확률 확인
for method in ["X1", "X2"]:

    for col in ["val_position", "subject_id", "hadm_id"]:
        np.testing.assert_array_equal(
            manifests["X0"][col],
            manifests[method][col],
        )

    np.testing.assert_allclose(
        manifests["X0"].risk_probability,
        manifests[method].risk_probability,
        atol=1e-5,
        rtol=0,
    )

merged = tables["X0"].merge(
    tables["X1"],
    on=KEYS,
    validate="one_to_one",
).merge(
    tables["X2"],
    on=KEYS,
    validate="one_to_one",
)

assert len(merged) == 315

print("\n[Patient and feature alignment] PASS")

# 3. 비교 함수
def top_features(frame, col, k):

    ranked = frame.assign(
        abs_value=frame[col].abs()
    ).sort_values(
        ["abs_value", "feature"],
        ascending=[False, True],
    )

    return set(ranked.feature.head(k))

rows = []

# 4. 환자별 기여도 비교
for q, position in enumerate(POSITIONS, start=1):

    frame = merged[
        merged.val_position == position
    ].copy()

    assert len(frame) == 63

    for a, b in combinations(
        ["X0", "X1", "X2"], 2
    ):

        va = frame[a].to_numpy()
        vb = frame[b].to_numpy()

        row = {
            "risk_group": f"Q{q}",
            "val_position": position,
            "comparison": f"{a}_vs_{b}",
            "pearson": pearsonr(va, vb).statistic,
            "spearman_signed": spearmanr(
                va, vb
            ).statistic,
            "spearman_absolute": spearmanr(
                np.abs(va),
                np.abs(vb),
            ).statistic,
            "sign_agreement": np.mean(
                np.sign(va) == np.sign(vb)
            ),
            "mae_pp": np.mean(np.abs(va - vb)),
            "rmse_pp": np.sqrt(
                np.mean((va - vb) ** 2)
            ),
        }

        for k in [5, 10]:

            sa = top_features(frame, a, k)
            sb = top_features(frame, b, k)

            overlap = len(sa & sb)

            row[f"top{k}_common"] = overlap
            row[f"top{k}_overlap"] = overlap / k
            row[f"top{k}_jaccard"] = (
                overlap / len(sa | sb)
            )

            common = frame[
                frame.feature.isin(sa & sb)
            ]

            row[f"top{k}_common_sign_agreement"] = (
                np.mean(
                    np.sign(common[a])
                    == np.sign(common[b])
                )
                if overlap else np.nan
            )

        rows.append(row)

comparison = pd.DataFrame(rows)

assert len(comparison) == 15

# 5. 전체 환자 평균 비교
mean_comparison = (
    comparison
    .drop(columns=["risk_group", "val_position"])
    .groupby("comparison")
    .mean()
    .reset_index()
)

# 6. 계산 비용 비교
cost_rows = []

for method, summary in summaries.items():

    gpu_col = (
        "gpu_peak_allocated_gib"
        if method == "X2"
        else "gpu_peak_allocated_gb"
    )

    assert (
        summary.reconstruction_error <= 1e-3
    ).all()

    cost_rows.append({
        "method": method,
        "n_patients": len(summary),
        "mean_seconds":
            summary.explanation_seconds.mean(),
        "median_seconds":
            summary.explanation_seconds.median(),
        "min_seconds":
            summary.explanation_seconds.min(),
        "max_seconds":
            summary.explanation_seconds.max(),
        "max_gpu_gib":
            summary[gpu_col].max(),
        "max_reconstruction_error":
            summary.reconstruction_error.max(),
    })

cost = pd.DataFrame(cost_rows)

x0_time = cost.loc[
    cost.method == "X0", "mean_seconds"
].iloc[0]

cost["time_ratio_vs_X0"] = (
    cost.mean_seconds / x0_time
)

# 7. 결과 저장
OUT = ROOT / (
    f"comparison_{datetime.now():%Y%m%d_%H%M%S}"
)

OUT.mkdir(parents=True, exist_ok=False)

merged.to_csv(
    OUT / "merged_attributions.csv", index=False
)

comparison.to_csv(
    OUT / "patient_comparison.csv", index=False
)

mean_comparison.to_csv(
    OUT / "mean_comparison.csv", index=False
)

cost.to_csv(
    OUT / "computational_cost.csv", index=False
)

# 8. 출력
cols = [
    "risk_group",
    "comparison",
    "pearson",
    "spearman_absolute",
    "sign_agreement",
    "top5_overlap",
    "top10_overlap",
    "mae_pp",
]

print("\n[Patient-level comparison]")
print(
    comparison[cols]
    .round(4)
    .to_string(index=False)
)

print("\n[Mean comparison]")
print(
    mean_comparison
    .round(4)
    .to_string(index=False)
)

print("\n[Computational cost]")
print(cost.to_string(index=False))

print("\nOutput:", OUT)
print("[ALL CHECKS] PASS")
