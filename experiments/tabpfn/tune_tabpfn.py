"""C 담당: M4 TabPFN 공통 5-fold 설정 비교 (Test/Validation 미사용)."""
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
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)

from run_tabpfn import (
    ROOT, DATA, SPLIT, TARGET, SEED,
    load_split, make_features,
)

FOLD_FILE = ROOT / "data/processed/hf_train_cv_folds.csv"
OUT = ROOT / "results"
ESTIMATORS = [4, 8, 16]
FOLD_IDS = [1, 2, 3, 4, 5]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 사용할 수 없습니다.")

    OUT.mkdir(parents=True, exist_ok=True)

    # 기존 코호트 및 분할 사용
    data = pd.read_csv(DATA)
    split = pd.read_csv(SPLIT)
    df = load_split(data, split)
    train = df.loc[df["split"].eq("train")].copy()

    # A 담당의 공통 CV 폴드 연결
    folds = pd.read_csv(FOLD_FILE)

    required = {"subject_id", "hadm_id", "fold_id"}
    if not required.issubset(folds.columns):
        raise ValueError("공통 CV 폴드 필수 컬럼 누락")
    if len(folds) != 5705 or not folds["hadm_id"].is_unique:
        raise ValueError("공통 CV 폴드 행 수/ID 불일치")
    if set(folds["hadm_id"]) != set(train["hadm_id"]):
        raise ValueError("공통 CV 폴드와 Train 입원 목록 불일치")
    if not folds.groupby("subject_id")["fold_id"].nunique().eq(1).all():
        raise ValueError("동일 환자가 여러 폴드에 존재")
    if set(folds["fold_id"]) != set(FOLD_IDS):
        raise ValueError("폴드 번호 불일치")

    train = train.merge(
        folds[["subject_id", "hadm_id", "fold_id"]],
        on=["subject_id", "hadm_id"],
        how="left",
        validate="one_to_one",
    )
    if train["fold_id"].isna().any():
        raise ValueError("폴드 배정 누락")

    # 기존 코드의 M4 변수 및 전처리 그대로 재사용
    X, names = make_features(train, "M4")
    y = train[TARGET].astype(int).to_numpy()
    fold_values = train["fold_id"].to_numpy()

    if X.shape != (5705, 54) or int(y.sum()) != 1449:
        raise ValueError("M4 변수/Train 레이블 기준 불일치")

    print("TabPFN:", tabpfn.__version__)
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))
    print("M4 shape:", X.shape)
    print("설정:", ESTIMATORS)
    print("폴드:", FOLD_IDS)

    records = []

    for n_est in ESTIMATORS:
        for fold_id in FOLD_IDS:
            print(f"\n=== n_estimators={n_est}, Fold={fold_id} ===",
                  flush=True)

            tr_mask = fold_values != fold_id
            cv_mask = fold_values == fold_id

            if tr_mask.sum() != 4564 or cv_mask.sum() != 1141:
                raise ValueError("폴드별 데이터 크기 불일치")

            tr_patients = set(train.loc[tr_mask, "subject_id"])
            cv_patients = set(train.loc[cv_mask, "subject_id"])
            if not tr_patients.isdisjoint(cv_patients):
                raise ValueError("CV 환자 누출")

            X_tr = X.loc[tr_mask].copy()
            X_cv = X.loc[cv_mask].copy()
            y_tr = y[tr_mask]
            y_cv = y[cv_mask]

            clf = None
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            start = time.perf_counter()
            try:
                clf = TabPFNClassifier(
                    device="cuda",
                    n_estimators=n_est,
                    random_state=SEED,
                    fit_mode="low_memory",
                    memory_saving_mode="auto",
                )

                clf.fit(X_tr, y_tr)
                torch.cuda.synchronize()
                fit_seconds = time.perf_counter() - start

                infer_start = time.perf_counter()
                proba = clf.predict_proba(X_cv)
                torch.cuda.synchronize()
                inference_seconds = time.perf_counter() - infer_start

                positive_idx = list(clf.classes_).index(1)
                p = proba[:, positive_idx]

                if not np.isfinite(p).all():
                    raise ValueError("예측 확률에 NaN/Inf 존재")
                if not ((p >= 0) & (p <= 1)).all():
                    raise ValueError("예측 확률 범위 오류")

                result = {
                    "variant": "M4",
                    "algorithm": "TabPFN",
                    "n_estimators": n_est,
                    "fold_id": fold_id,
                    "n_train": int(tr_mask.sum()),
                    "n_cv": int(cv_mask.sum()),
                    "cv_events": int(y_cv.sum()),
                    "AP": average_precision_score(y_cv, p),
                    "AUROC": roc_auc_score(y_cv, p),
                    "Brier": brier_score_loss(y_cv, p),
                    "fit_seconds": fit_seconds,
                    "inference_seconds": inference_seconds,
                    "peak_gpu_memory_mb": (
                        torch.cuda.max_memory_allocated() / 1024**2
                    ),
                    "status": "success",
                }
                records.append(result)
                print(result, flush=True)

            except Exception as e:
                records.append({
                    "variant": "M4",
                    "algorithm": "TabPFN",
                    "n_estimators": n_est,
                    "fold_id": fold_id,
                    "status": "failed",
                    "error": repr(e),
                })
                print("실험 실패:", repr(e), flush=True)
                raise

            finally:
                # 각 폴드가 끝날 때마다 중간 결과 저장
                pd.DataFrame(records).to_csv(
                    OUT / "tabpfn_tuning_results.csv",
                    index=False,
                )
                del clf
                gc.collect()
                torch.cuda.empty_cache()

    results = pd.DataFrame(records)

    # A 담당 기준: 5개 폴드 AP 단순 평균
    summary = results.groupby("n_estimators").agg(
        AP_mean=("AP", "mean"),
        AP_std=("AP", "std"),
        AUROC_mean=("AUROC", "mean"),
        Brier_mean=("Brier", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"),
        inference_seconds_mean=("inference_seconds", "mean"),
        peak_gpu_memory_mb_max=("peak_gpu_memory_mb", "max"),
        folds=("fold_id", "count"),
    ).reset_index()

    if not summary["folds"].eq(5).all():
        raise ValueError("5-fold 미완료 설정 존재")

    summary = summary.sort_values(
        ["AP_mean", "n_estimators"],
        ascending=[False, True],
    )
    summary.to_csv(
        OUT / "tabpfn_tuning_summary.csv",
        index=False,
    )

    config = {
        "variant": "M4",
        "algorithm": "TabPFN",
        "tabpfn_version": tabpfn.__version__,
        "torch_version": torch.__version__,
        "seed": SEED,
        "n_estimators": ESTIMATORS,
        "fold_ids": FOLD_IDS,
        "fold_file": str(FOLD_FILE.relative_to(ROOT)),
        "selection_metric": "mean of five fold AP scores",
        "fit_mode": "low_memory",
        "memory_saving_mode": "auto",
        "feature_names": names,
        "test_evaluated": False,
        "validation_used_for_tuning": False,
    }
    (OUT / "tabpfn_tuning_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== 5-fold 설정별 비교 ===")
    print(summary.to_string(index=False))
    print("\n선택 설정 n_estimators:",
          int(summary.iloc[0]["n_estimators"]))


if __name__ == "__main__":
    main()
