
"""기존 TabPFN 및 딥러닝 모델 비교 분석."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))



import numpy as np
import pandas as pd

from run_tabpfn import m4_predictions_path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)


# ============================================================
# 0. 기본 설정
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

OUT = RESULTS / "deep_learning" / "comparison"

TARGET = "readmission_30d_unplanned"

KEYS = ["subject_id", "hadm_id"]

PRIOR_GROUPS = [
    "0회",
    "1~2회",
    "3~5회",
    "6회 이상",
]

MODEL_PATHS = {
    "TabPFN": (
        RESULTS / "tabpfn_multimodal"
        / "tabpfn_multimodal_predictions.csv"
    ),
    "MLP": (
        RESULTS / "deep_learning" / "mlp"
        / "mlp_predictions.csv"
    ),
    "TabM": (
        RESULTS / "deep_learning" / "tabm"
        / "tabm_predictions.csv"
    ),
    "FTTransformer": (
        RESULTS / "deep_learning" / "ft_transformer"
        / "ft_transformer_predictions.csv"
    ),
}

MODEL_NAMES = list(MODEL_PATHS)

PROB_COLS = [
    f"prob_{name}"
    for name in MODEL_NAMES
]


# ============================================================
# 1. 모델별 예측 결과 불러오기
# ============================================================

def load_predictions(model_name, path):

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    # TabPFN은 M4_All 실험 결과만 사용
    if model_name == "TabPFN":

        df = df.loc[
            df["model"].eq("M4_All_TabPFN")
        ].copy()

    required = KEYS + [
        TARGET,
        "risk_probability",
    ]

    assert set(required).issubset(df.columns)
    assert len(df) == 1153
    assert df["subject_id"].nunique() == 742
    assert df["hadm_id"].is_unique
    assert df[KEYS].notna().all().all()

    assert df[TARGET].isin([0, 1]).all()
    assert df[TARGET].sum() == 288

    p = df["risk_probability"].to_numpy()

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    df = df[required].copy()

    df = df.rename(columns={
        "risk_probability": f"prob_{model_name}"
    })

    print(
        f"{model_name}: "
        f"{len(df)}건 / "
        f"재입원 {df[TARGET].sum()}건"
    )

    return df


# ============================================================
# 2. 모델별 예측 결과 통합
# ============================================================

def merge_predictions(paths=None):
    # The historical audit calls this function with its original file manifest.
    if paths is None:
        paths = MODEL_PATHS

    merged = None

    for model_name, path in paths.items():

        current = load_predictions(
            model_name,
            path,
        )

        if merged is None:

            merged = current

        else:

            merged = merged.merge(
                current,
                on=KEYS,
                how="outer",
                validate="one_to_one",
                suffixes=("", "_check"),
                indicator=True,
            )

            # 모든 모델에서 동일 입원 존재 확인
            assert merged["_merge"].eq("both").all()

            # 실제 재입원 레이블 일치 확인
            assert merged[TARGET].eq(
                merged[f"{TARGET}_check"]
            ).all()

            merged = merged.drop(columns=[
                "_merge",
                f"{TARGET}_check",
            ])

    assert len(merged) == 1153
    assert merged["subject_id"].nunique() == 742
    assert merged["hadm_id"].is_unique
    assert merged[TARGET].sum() == 288

    return merged


# ============================================================
# 3. 기존 임상 정보 추가
# ============================================================

def merge_clinical(merged):

    clinical = pd.read_csv(
        DATA / "hf_baseline_merged.csv"
    )

    clinical_cols = KEYS + [
        "prior_admission_count",
        "prior_admission_count_365d",
        "has_prior_admission",
    ]

    assert set(clinical_cols).issubset(
        clinical.columns
    )

    assert clinical["hadm_id"].is_unique

    merged = merged.merge(
        clinical[clinical_cols],
        on=KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    assert merged["_merge"].eq("both").all()

    merged = merged.drop(columns="_merge")

    assert len(merged) == 1153

    assert merged[
        clinical_cols
    ].notna().all().all()

    return merged


# ============================================================
# 4. Validation 데이터 검증
# ============================================================

def validate_comparison_data(merged):

    split = pd.read_csv(
        DATA / "hf_split_index.csv"
    )

    split_names = (
        split["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    val_split = split.loc[
        split_names.isin([
            "val",
            "valid",
            "validation",
        ])
    ]

    if set(KEYS).issubset(val_split.columns):

        merged_keys = set(
            merged[KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        validation_keys = set(
            val_split[KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        assert merged_keys == validation_keys

    elif "hadm_id" in val_split.columns:

        assert set(merged["hadm_id"]) == set(
            val_split["hadm_id"]
        )

    else:

        assert set(merged["subject_id"]) == set(
            val_split["subject_id"]
        )

    assert len(merged) == 1153
    assert merged["subject_id"].nunique() == 742
    assert merged[TARGET].sum() == 288
    assert merged["hadm_id"].is_unique
    assert merged.isna().sum().sum() == 0

    print("\n[통합 데이터 검증]")

    print(
        "환자 수:",
        merged["subject_id"].nunique(),
    )

    print(
        "입원 건수:",
        len(merged),
    )

    print(
        "재입원 건수:",
        merged[TARGET].sum(),
    )

    print(
        "중복 입원:",
        merged["hadm_id"].duplicated().sum(),
    )

    print(
        "결측값:",
        merged.isna().sum().sum(),
    )

    print("\n예측 결과 통합 검증 PASS")


# ============================================================
# 5. 상위 위험 입원 선정
# ============================================================

def get_topk_indices(probabilities, percent):

    probabilities = np.asarray(
        probabilities
    )

    k = int(np.ceil(
        len(probabilities) * percent / 100
    ))

    indices = np.argsort(
        -probabilities,
        kind="stable",
    )[:k]

    return indices


# ============================================================
# 6. 전체 모델 성능 비교
# ============================================================

def evaluate_models(df):

    y = df[TARGET].to_numpy()

    results = []

    for model_name in MODEL_NAMES:

        p = df[
            f"prob_{model_name}"
        ].to_numpy()

        result = {
            "model": model_name,
            "n_samples": len(y),
            "AUROC": roc_auc_score(y, p),
            "AUPRC": average_precision_score(y, p),
            "Brier_Score": brier_score_loss(y, p),
        }

        for percent in [10, 20, 30]:

            indices = get_topk_indices(
                p,
                percent,
            )

            k = len(indices)

            captured = int(
                y[indices].sum()
            )

            result[f"Selected@{percent}"] = k

            result[f"Captured@{percent}"] = (
                captured
            )

            result[f"Precision@{percent}"] = (
                captured / k
            )

            result[f"Recall@{percent}"] = (
                captured / y.sum()
            )

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# 7. 실제 레이블별 예측 확률 분포
# ============================================================

def analyze_probability_by_label(df):

    label_results = []

    for model_name in MODEL_NAMES:

        prob_col = f"prob_{model_name}"

        for label in [0, 1]:

            values = df.loc[
                df[TARGET].eq(label),
                prob_col,
            ]

            label_results.append({
                "model": model_name,
                "label": label,
                "n_samples": len(values),
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "Q1": values.quantile(0.25),
                "median": values.median(),
                "Q3": values.quantile(0.75),
                "max": values.max(),
            })

    label_summary = pd.DataFrame(
        label_results
    )

    print("\n[실제 레이블별 예측 확률 분포]")

    print(
        label_summary.round(4)
        .to_string(index=False)
    )

    # 실제 재입원/비재입원 평균 확률 비교
    mean_comparison = label_summary.pivot(
        index="model",
        columns="label",
        values="mean",
    )

    mean_comparison = mean_comparison.rename(
        columns={
            0: "non_readmission_mean",
            1: "readmission_mean",
        }
    )

    mean_comparison = mean_comparison.reindex(
        MODEL_NAMES
    )

    mean_comparison["mean_difference"] = (
        mean_comparison["readmission_mean"]
        - mean_comparison["non_readmission_mean"]
    )

    print(
        "\n[재입원 및 비재입원 평균 "
        "예측 확률 차이]"
    )

    print(
        mean_comparison.round(4)
        .to_string()
    )

    return label_summary, mean_comparison


# ============================================================
# 8. 모델 간 예측 확률 상관관계
# ============================================================

def analyze_model_correlations(df):

    pearson = df[PROB_COLS].corr(
        method="pearson"
    )

    spearman = df[PROB_COLS].corr(
        method="spearman"
    )

    print("\n[모델 간 Pearson 상관계수]")

    print(
        pearson.round(4)
        .to_string()
    )

    print("\n[모델 간 Spearman 순위 상관계수]")

    print(
        spearman.round(4)
        .to_string()
    )

    return pearson, spearman


# ============================================================
# 9. 과거 입원 횟수별 모델 성능 비교
# ============================================================

def evaluate_prior_admission_groups(df):

    df = df.copy()

    # 최근 365일 이내 과거 입원 횟수 검증
    counts = df["prior_admission_count_365d"]

    assert counts.notna().all()
    assert counts.ge(0).all()
    assert counts.mod(1).eq(0).all()

    # 과거 입원 횟수별 그룹 생성
    df["prior_group"] = pd.cut(
        counts,
        bins=[-1, 0, 2, 5, np.inf],
        labels=PRIOR_GROUPS,
    )

    assert df["prior_group"].notna().all()

    # 그룹별 기본 정보
    group_summary = (
        df.groupby(
            "prior_group",
            observed=True,
        )
        .agg(
            n_admissions=(TARGET, "size"),
            n_readmissions=(TARGET, "sum"),
        )
        .reset_index()
    )

    group_summary["prevalence"] = (
        group_summary["n_readmissions"]
        / group_summary["n_admissions"]
    )

    print("\n[과거 입원 횟수별 기본 정보]")

    print(
        group_summary.round(4)
        .to_string(index=False)
    )

    # 기존 TabPFN 분석 그룹과 일치하는지 확인
    assert group_summary[
        "n_admissions"
    ].tolist() == [
        464,
        391,
        224,
        74,
    ]

    assert group_summary[
        "n_readmissions"
    ].tolist() == [
        83,
        94,
        70,
        41,
    ]

    results = []

    for model_name in MODEL_NAMES:

        prob_col = f"prob_{model_name}"

        p = df[prob_col].to_numpy()

        # 전체 Validation 기준 상위 20% 선정
        selected_indices = get_topk_indices(
            p,
            percent=20,
        )

        selected = np.zeros(
            len(df),
            dtype=bool,
        )

        selected[selected_indices] = True

        df["selected"] = selected

        assert df["selected"].sum() == 231

        for group_name in PRIOR_GROUPS:

            subset = df.loc[
                df["prior_group"].eq(group_name)
            ]

            y_group = subset[
                TARGET
            ].to_numpy()

            p_group = subset[
                prob_col
            ].to_numpy()

            n = len(subset)

            n_positive = int(
                y_group.sum()
            )

            prevalence = n_positive / n

            # 그룹 내부의 구별 능력 평가
            if np.unique(y_group).size == 2:

                auroc = roc_auc_score(
                    y_group,
                    p_group,
                )

                auprc = average_precision_score(
                    y_group,
                    p_group,
                )

            else:

                auroc = np.nan
                auprc = np.nan

            # 그룹별 재입원율을 고려한 AUPRC
            ap_lift = (
                auprc / prevalence
                if prevalence > 0
                else np.nan
            )

            # 전체 상위 20%에 포함된 그룹 사례
            selected_subset = subset.loc[
                subset["selected"]
            ]

            n_selected = len(
                selected_subset
            )

            n_captured = int(
                selected_subset[TARGET].sum()
            )

            precision = (
                n_captured / n_selected
                if n_selected > 0
                else np.nan
            )

            recall = (
                n_captured / n_positive
                if n_positive > 0
                else np.nan
            )

            results.append({
                "model": model_name,
                "prior_group": group_name,
                "n_admissions": n,
                "n_readmissions": n_positive,
                "prevalence": prevalence,
                "AUROC": auroc,
                "AUPRC": auprc,
                "AP_Lift": ap_lift,
                "Brier_Score": brier_score_loss(
                    y_group,
                    p_group,
                ),
                "Mean_Probability": p_group.mean(),
                "Selected@20": n_selected,
                "Captured@20": n_captured,
                "Missed@20": (
                    n_positive - n_captured
                ),
                "Selection_Rate@20": (
                    n_selected / n
                ),
                "Precision@20": precision,
                "Recall@20": recall,
            })

    group_metrics = pd.DataFrame(results)

    # 모델별 그룹 집계 검증
    assert len(group_metrics) == 16

    for model_name in MODEL_NAMES:

        subset = group_metrics.loc[
            group_metrics["model"].eq(model_name)
        ]

        assert len(subset) == 4

        assert (
            subset["n_admissions"].sum()
            == 1153
        )

        assert (
            subset["n_readmissions"].sum()
            == 288
        )

        assert (
            subset["Selected@20"].sum()
            == 231
        )

        assert (
            subset["Captured@20"].sum()
            + subset["Missed@20"].sum()
            == 288
        )

    print("\n[과거 입원 횟수별 모델 성능]")

    print(
        group_metrics.round(4)
        .to_string(index=False)
    )

    return group_summary, group_metrics


# ============================================================
# 10. 그룹별 포착 건수 검증
# ============================================================

def validate_group_metrics(
    group_metrics,
    overall_metrics,
):

    for model_name in MODEL_NAMES:

        overall = overall_metrics.loc[
            overall_metrics["model"].eq(
                model_name
            )
        ].iloc[0]

        subset = group_metrics.loc[
            group_metrics["model"].eq(
                model_name
            )
        ]

        overall_selected = int(
            overall["Selected@20"]
        )

        overall_captured = int(
            overall["Captured@20"]
        )

        group_selected = int(
            subset["Selected@20"].sum()
        )

        group_captured = int(
            subset["Captured@20"].sum()
        )

        assert (
            overall_selected
            == group_selected
        )

        assert (
            overall_captured
            == group_captured
        )

        print(
            f"{model_name}: "
            f"선정 {group_selected}건 / "
            f"포착 {group_captured}건 / PASS"
        )

    print("\n입원 횟수별 성능 검증 PASS")


# ============================================================
# 11. 그룹별 모델 성능 비교표
# ============================================================

def make_group_comparison(group_metrics, metric):

    comparison = group_metrics.pivot(
        index="prior_group",
        columns="model",
        values=metric,
    )

    comparison = comparison.reindex(
        index=PRIOR_GROUPS,
        columns=MODEL_NAMES,
    )

    return comparison


# ============================================================
# 12. 메인 실행
# ============================================================

def main():

    # --------------------------------------------------------
    # 12-1. 데이터 통합 및 검증
    # --------------------------------------------------------

    print("[모델별 예측 결과 불러오기]")

    paths = {**MODEL_PATHS, "TabPFN": m4_predictions_path(RESULTS / "tabpfn_multimodal")}
    merged = merge_predictions(paths)

    merged = merge_clinical(merged)

    validate_comparison_data(merged)

    # --------------------------------------------------------
    # 12-2. 전체 모델 성능 비교
    # --------------------------------------------------------

    metrics = evaluate_models(merged)

    columns = [
        "model",
        "AUROC",
        "AUPRC",
        "Brier_Score",
        "Precision@20",
        "Recall@20",
        "Captured@20",
    ]

    print("\n[전체 모델 성능 비교]")

    print(
        metrics[columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 12-3. 전체 예측 확률 분포
    # --------------------------------------------------------

    print("\n[모델별 예측 확률 분포]")

    print(
        merged[PROB_COLS]
        .describe()
        .T
        .round(4)
        .to_string()
    )

    # --------------------------------------------------------
    # 12-4. 실제 레이블별 예측 확률 분포
    # --------------------------------------------------------

    label_summary, mean_comparison = (
        analyze_probability_by_label(merged)
    )

    # --------------------------------------------------------
    # 12-5. 모델 간 상관관계
    # --------------------------------------------------------

    pearson, spearman = (
        analyze_model_correlations(merged)
    )

    # --------------------------------------------------------
    # 12-6. 과거 입원 횟수별 성능
    # --------------------------------------------------------

    group_summary, group_metrics = (
        evaluate_prior_admission_groups(merged)
    )

    print("\n[그룹별 성능 집계 검증]")

    validate_group_metrics(
        group_metrics,
        metrics,
    )

    # --------------------------------------------------------
    # 12-7. 그룹별 AUROC 비교
    # --------------------------------------------------------

    auroc_comparison = make_group_comparison(
        group_metrics,
        "AUROC",
    )

    print("\n[과거 입원 횟수별 AUROC]")

    print(
        auroc_comparison.round(4)
        .to_string()
    )

    # --------------------------------------------------------
    # 12-8. 그룹별 AP Lift 비교
    # --------------------------------------------------------

    ap_lift_comparison = make_group_comparison(
        group_metrics,
        "AP_Lift",
    )

    print("\n[과거 입원 횟수별 AP Lift]")

    print(
        ap_lift_comparison.round(4)
        .to_string()
    )

    # --------------------------------------------------------
    # 12-9. 그룹별 Recall 비교
    # --------------------------------------------------------

    recall_comparison = make_group_comparison(
        group_metrics,
        "Recall@20",
    )

    print("\n[과거 입원 횟수별 Recall@20 (%)]")

    print(
        (recall_comparison * 100)
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # 12-10. 그룹별 집중관리 선정 건수
    # --------------------------------------------------------

    selection_comparison = make_group_comparison(
        group_metrics,
        "Selected@20",
    )

    print(
        "\n[과거 입원 횟수별 "
        "집중관리 선정 건수]"
    )

    print(
        selection_comparison
        .to_string()
    )

    # --------------------------------------------------------
    # 12-11. 그룹별 집중관리 선정률
    # --------------------------------------------------------

    selection_rate_comparison = (
        make_group_comparison(
            group_metrics,
            "Selection_Rate@20",
        )
    )

    print(
        "\n[과거 입원 횟수별 "
        "집중관리 선정률 (%)]"
    )

    print(
        (selection_rate_comparison * 100)
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # 12-12. 그룹별 실제 재입원 포착 건수
    # --------------------------------------------------------

    captured_comparison = make_group_comparison(
        group_metrics,
        "Captured@20",
    )

    print(
        "\n[과거 입원 횟수별 "
        "실제 재입원 포착 건수]"
    )

    print(
        captured_comparison.to_string()
    )

    # --------------------------------------------------------
    # 12-13. 그룹별 실제 재입원 미포착 건수
    # --------------------------------------------------------

    missed_comparison = make_group_comparison(
        group_metrics,
        "Missed@20",
    )

    print(
        "\n[과거 입원 횟수별 "
        "실제 재입원 미포착 건수]"
    )

    print(
        missed_comparison.to_string()
    )

    # --------------------------------------------------------
    # 12-14. 결과 저장
    # --------------------------------------------------------

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 기존 통합 예측 결과
    merged.to_csv(
        OUT / "dl_comparison_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 전체 성능 비교
    metrics.to_csv(
        OUT / "dl_comparison_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 실제 레이블별 확률 분포
    label_summary.to_csv(
        OUT / "dl_probability_by_label.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mean_comparison.to_csv(
        OUT / "dl_probability_mean_difference.csv",
        encoding="utf-8-sig",
    )

    # 상관관계 분석
    pearson.to_csv(
        OUT / "dl_pearson_correlation.csv",
        encoding="utf-8-sig",
    )

    spearman.to_csv(
        OUT / "dl_spearman_correlation.csv",
        encoding="utf-8-sig",
    )

    # 과거 입원 횟수별 기본 정보
    group_summary.to_csv(
        OUT / "dl_prior_group_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 과거 입원 횟수별 상세 성능
    group_metrics.to_csv(
        OUT / "dl_prior_group_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 그룹별 Recall 비교
    recall_comparison.to_csv(
        OUT / "dl_prior_group_recall_comparison.csv",
        encoding="utf-8-sig",
    )

    # 그룹별 선정 건수 비교
    selection_comparison.to_csv(
        OUT / "dl_prior_group_selection_comparison.csv",
        encoding="utf-8-sig",
    )

    print("\n[분석 완료]")
    print("저장 경로:", OUT)


if __name__ == "__main__":

    main()
