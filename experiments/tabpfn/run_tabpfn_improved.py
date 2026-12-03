"""C 담당 M4 TabPFN: CV 선정 설정(8)으로 Validation 평가."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import gc
import json
import time

import numpy as np
import pandas as pd
import torch
import tabpfn

from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    brier_score_loss, precision_score,
    recall_score, f1_score,
)

from run_tabpfn import (
    ROOT, DATA, SPLIT, TARGET, SEED,
    load_split, make_features,
)

OUT = ROOT / "results"
MODEL_ID = "M4_TabPFN_tuned_n8"
N_ESTIMATORS = 8


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier_Score": brier_score_loss(y, p),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 필요합니다.")

    OUT.mkdir(exist_ok=True, parents=True)

    # CV 결과에서 설정 선정이 정상 완료되었는지 확인
    summary = pd.read_csv(OUT / "tabpfn_tuning_summary.csv")
    if set(summary["n_estimators"]) != {4, 8, 16}:
        raise ValueError("튜닝 설정 목록 불일치")
    if not summary["folds"].eq(5).all():
        raise ValueError("미완료 CV 설정이 있습니다.")
    selected = summary.sort_values(
        ["AP_mean", "n_estimators"],
        ascending=[False, True],
    ).iloc[0]
    if int(selected["n_estimators"]) != N_ESTIMATORS:
        raise ValueError("CV 선정 설정과 실행 설정 불일치")

    data = pd.read_csv(DATA)
    if (
        len(data), data["subject_id"].nunique(),
        int(data[TARGET].sum())
    ) != (8077, 4949, 2047):
        raise ValueError("기존 코호트 불일치")

    df = load_split(data, pd.read_csv(SPLIT))
    train = df.loc[df["split"].eq("train")].copy()
    val = df.loc[df["split"].eq("validation")].copy()

    if set(train.subject_id) & set(val.subject_id):
        raise ValueError("Train / Validation 환자 중복")

    X_train, names = make_features(train, "M4")
    X_val, val_names = make_features(val, "M4")

    if names != val_names:
        raise ValueError("학습/검증 변수 불일치")
    if X_train.shape != (5705, 54):
        raise ValueError("Train M4 크기 불일치")
    if X_val.shape != (1153, 54):
        raise ValueError("Validation M4 크기 불일치")

    y_train = train[TARGET].astype(int).to_numpy()
    y_val = val[TARGET].astype(int).to_numpy()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    clf = TabPFNClassifier(
        device="cuda",
        n_estimators=N_ESTIMATORS,
        random_state=SEED,
        fit_mode="low_memory",
        memory_saving_mode="auto",
    )

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = clf.predict_proba(X_val)
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - t1

    p = proba[:, list(clf.classes_).index(1)]

    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("예측 확률 이상")

    # 제출 파일: A 담당의 공통 컬럼 형식
    pred_df = pd.DataFrame({
        "model_id": MODEL_ID,
        "variant": "M4",
        "algorithm": "TabPFN",
        "split": "validation",
        "subject_id": val.subject_id.to_numpy(),
        "hadm_id": val.hadm_id.to_numpy(),
        TARGET: y_val,
        "risk_probability": p,
    })

    assert len(pred_df) == 1153
    assert pred_df.hadm_id.is_unique
    assert int(pred_df[TARGET].sum()) == 288

    # 기존 n=4 예측과 동일 대상/정답인지 검증
    old = pd.read_csv(OUT / "tabpfn_validation_predictions.csv")
    old = old.loc[old["model"].eq("M4_TabPFN")].copy()

    required = {"subject_id", "hadm_id", TARGET, "risk_probability"}
    if not required.issubset(old.columns) or len(old) != 1153:
        raise ValueError("기존 M4 예측 파일 불일치")
    if not old.hadm_id.is_unique:
        raise ValueError("기존 M4 입원 ID 중복")

    comparison = pred_df[
        ["subject_id", "hadm_id", TARGET]
    ].merge(
        old[["subject_id", "hadm_id", TARGET]],
        on="hadm_id",
        how="outer",
        suffixes=("_new", "_old"),
        indicator=True,
        validate="one_to_one",
    )

    if not comparison["_merge"].eq("both").all():
        raise ValueError("기존 예측과 입원 목록 불일치")
    for col in ("subject_id", TARGET):
        if not comparison[f"{col}_new"].equals(
            comparison[f"{col}_old"]
        ):
            raise ValueError(f"기존 예측과 {col} 불일치")

    new_metrics = metrics(y_val, p)

    runtime = {
        "model_id": MODEL_ID,
        "n_estimators": N_ESTIMATORS,
        "fit_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "inference_samples": len(X_val),
        "peak_gpu_memory_mb":
            torch.cuda.max_memory_allocated() / 1024**2,
        "gpu": torch.cuda.get_device_name(0),
        "tabpfn_version": tabpfn.__version__,
        "torch_version": torch.__version__,
        "seed": SEED,
        "fit_mode": "low_memory",
        "memory_saving_mode": "auto",
        "test_evaluated": False,
    }

    metrics_df = pd.DataFrame([{
        "model_id": MODEL_ID,
        "variant": "M4",
        "algorithm": "TabPFN",
        "split": "validation",
        "n_samples": len(y_val),
        "events": int(y_val.sum()),
        **new_metrics,
        "threshold": 0.5,
    }])

    pred_df.to_csv(
        OUT / "tabpfn_improved_predictions.csv", index=False
    )
    metrics_df.to_csv(
        OUT / "tabpfn_improved_metrics.csv", index=False
    )
    pd.DataFrame([runtime]).to_csv(
        OUT / "tabpfn_runtime_comparison.csv", index=False
    )

    print("\n=== 기존 vs 개선 Validation 성능 ===")
    old_y = old[TARGET].astype(int).to_numpy()
    old_p = old["risk_probability"].to_numpy()
    old_metrics = metrics(old_y, old_p)

    for metric in ("AUROC", "AUPRC", "Brier_Score"):
        before = old_metrics[metric]
        after = new_metrics[metric]
        print(
            f"{metric}: 기존={before:.6f}, "
            f"개선={after:.6f}, 차이={after-before:+.6f}"
        )

    print("\n=== 실행 효율 ===")
    print(json.dumps(runtime, indent=2, ensure_ascii=False))
    print("\n개선 모델 Validation 평가 및 파일 저장 완료")

    del clf
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
