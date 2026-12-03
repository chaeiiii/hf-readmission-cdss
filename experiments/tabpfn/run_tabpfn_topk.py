"""Compare Top-K readmission capture for M2/M4 TabPFN on validation data."""
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "tabpfn_validation_predictions.csv"
OUTPUT = ROOT / "results" / "tabpfn_topk_comparison.csv"
MODELS = ("M2_TabPFN", "M4_TabPFN")
FRACTIONS = (0.10, 0.20, 0.30)
TARGET = "readmission_30d_unplanned"


def main() -> None:
    df = pd.read_csv(INPUT)
    cols = ["model", "subject_id", "hadm_id", TARGET, "risk_probability"]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"필수 컬럼 없음: {sorted(missing)}")
    if df[cols].isna().any().any():
        raise ValueError("필수 컬럼에 결측값이 있습니다.")
    if set(df["model"].unique()) != set(MODELS):
        raise ValueError(f"모델 이름 불일치: {df['model'].unique().tolist()}")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("레이블이 0/1이 아닙니다.")
    if not df["risk_probability"].between(0, 1).all():
        raise ValueError("예측 확률이 0~1을 벗어났습니다.")

    frames = {}
    for model in MODELS:
        part = df.loc[df["model"] == model].copy()
        if len(part) != 1153:
            raise ValueError(f"{model} Validation 입원 수: {len(part)} (기대 1153)")
        if part["hadm_id"].duplicated().any():
            raise ValueError(f"{model} 중복 hadm_id 발견")
        if part[TARGET].sum() != 288:
            raise ValueError(f"{model} 재입원 건수: {part[TARGET].sum()} (기대 288)")
        frames[model] = part

    left = frames[MODELS[0]][["subject_id", "hadm_id", TARGET]].sort_values("hadm_id").reset_index(drop=True)
    right = frames[MODELS[1]][["subject_id", "hadm_id", TARGET]].sort_values("hadm_id").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("두 모델의 환자·입원 ID 또는 실제 레이블이 일치하지 않습니다.")

    records = []
    for model in MODELS:
        part = frames[model]
        ranked = part.sort_values(["risk_probability", "hadm_id"], ascending=[False, True])
        n = len(ranked)
        positives = int(ranked[TARGET].sum())
        prevalence = positives / n
        for fraction in FRACTIONS:
            k = math.ceil(n * fraction)
            selected = ranked.head(k)
            tp = int(selected[TARGET].sum())
            fp = k - tp
            precision = tp / k
            recall = tp / positives
            records.append({
                "model": model,
                "top_fraction": fraction,
                "n_validation": n,
                "n_selected": k,
                "n_actual_readmission": positives,
                "TP": tp,
                "FP": fp,
                "FN": positives - tp,
                "Recall_at_K": recall,
                "Precision_at_K": precision,
                "Lift_at_K": precision / prevalence,
            })
    result = pd.DataFrame(records)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print("\n[TabPFN Top-K Validation 비교]")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n저장 완료: {OUTPUT}")


if __name__ == "__main__":
    main()
