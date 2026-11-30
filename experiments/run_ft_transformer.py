"""M4_All 기반 FT-Transformer 재입원 예측 실험."""

from pathlib import Path
from importlib.metadata import version
import copy
import json

import joblib
import numpy as np
import pandas as pd

import torch
from torch import nn

from rtdl_revisiting_models import FTTransformer

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from preprocessing_dl import (
    load_data,
    prepare_features,
    validate_transformed,
    TARGET,
)

from run_mlp import (
    set_seed,
    make_loader,
    train_one_epoch,
    predict,
    evaluate,
    DEVICE,
)

ROOT = Path(__file__).resolve().parents[1]

PREPROCESSOR_PATH = (
    ROOT / "results" / "deep_learning"
    / "dl_preprocessor.joblib"
)

OUT = (
    ROOT / "results" / "deep_learning"
    / "ft_transformer"
)

MODEL_NAME = "M4_All_FTTransformer"

SEED = 42
N_BLOCKS = 2
D_BLOCK = 64
N_HEADS = 8

ATTENTION_DROPOUT = 0.2
FFN_DROPOUT = 0.2
RESIDUAL_DROPOUT = 0.0
FFN_MULTIPLIER = 4 / 3

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

MAX_EPOCHS = 100
PATIENCE = 10


# 1. FT-Transformer 모델 구조
class ReadmissionFTTransformer(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.model = FTTransformer(
            n_cont_features=input_dim,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=N_BLOCKS,
            d_block=D_BLOCK,
            attention_n_heads=N_HEADS,
            attention_dropout=ATTENTION_DROPOUT,
            ffn_d_hidden=None,
            ffn_d_hidden_multiplier=FFN_MULTIPLIER,
            ffn_dropout=FFN_DROPOUT,
            residual_dropout=RESIDUAL_DROPOUT,
        )

    def forward(self, x):

        logits = self.model(x, None)

        return logits.squeeze(-1)


def main():

    set_seed(SEED)

    print("[실행 환경]")
    print("PyTorch:", torch.__version__)
    print(
        "RTDL:",
        version("rtdl-revisiting-models"),
    )
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(PREPROCESSOR_PATH)

    # 2. 기존 데이터 불러오기
    df = load_data()

    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()

    X_train_raw = prepare_features(train)
    X_val_raw = prepare_features(val)

    # 3. 저장된 전처리 객체 재사용
    saved = joblib.load(PREPROCESSOR_PATH)

    preprocessor = saved["preprocessor"]
    feature_names = saved["feature_names"]

    assert X_train_raw.columns.tolist() == (
        saved["raw_feature_names"]
    )

    assert X_val_raw.columns.tolist() == (
        saved["raw_feature_names"]
    )

    X_train = preprocessor.transform(
        X_train_raw
    ).astype(np.float32)

    X_val = preprocessor.transform(
        X_val_raw
    ).astype(np.float32)

    validate_transformed(
        X_train, X_train_raw, feature_names
    )

    validate_transformed(
        X_val, X_val_raw, feature_names
    )

    y_train = train[TARGET].to_numpy(
        dtype=np.float32
    )

    y_val = val[TARGET].to_numpy(
        dtype=np.float32
    )

    assert X_train.shape == (5705, 104)
    assert X_val.shape == (1153, 104)

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)

    assert y_train.sum() == 1449
    assert y_val.sum() == 288

    print("\n[모델 입력 데이터]")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    # 4. DataLoader 생성
    train_loader = make_loader(
        X_train, y_train, shuffle=True
    )

    val_loader = make_loader(
        X_val, y_val, shuffle=False
    )

    # 5. 모델 및 학습 설정
    model = ReadmissionFTTransformer(
        input_dim=X_train.shape[1]
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    # FT-Transformer의 권장 파라미터 그룹 사용
    optimizer = torch.optim.AdamW(
        model.model.make_parameter_groups(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print("\n[FT-Transformer 모델 구조]")
    print(model)

    print(
        "학습 가능 파라미터:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # 6. 모델 학습 및 Early Stopping
    best_auprc = -np.inf
    best_epoch = 0
    best_state = None
    wait = 0

    history = []

    print("\n[FT-Transformer 학습 시작]")

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        y, p, val_loss = predict(
            model,
            val_loader,
            criterion,
        )

        np.testing.assert_array_equal(y, y_val)

        auroc = roc_auc_score(y, p)
        auprc = average_precision_score(y, p)
        brier = brier_score_loss(y, p)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_AUROC": auroc,
            "val_AUPRC": auprc,
            "val_Brier": brier,
        })

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss={train_loss:.4f} | "
            f"Val Loss={val_loss:.4f} | "
            f"AUROC={auroc:.4f} | "
            f"AUPRC={auprc:.4f} | "
            f"Brier={brier:.4f}"
        )

        if auprc > best_auprc:

            best_auprc = auprc
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            wait = 0

        else:
            wait += 1

        if wait >= PATIENCE:
            print("\nEarly Stopping")
            break

    # 7. 최적 모델 복원
    assert best_state is not None

    model.load_state_dict(best_state)

    print("\n[최적 모델]")
    print("Best Epoch:", best_epoch)
    print("Best AUPRC:", best_auprc)

    # 8. 최종 Validation 평가
    y, p, val_loss = predict(
        model,
        val_loader,
        criterion,
    )

    np.testing.assert_array_equal(y, y_val)

    result = evaluate(y, p)

    result["model"] = MODEL_NAME
    result["best_epoch"] = best_epoch
    result["input_columns"] = X_train.shape[1]
    result["validation_loss"] = val_loss

    metrics = pd.DataFrame([result])

    print("\n[최종 Validation 성능]")
    print(metrics.T.to_string(header=False))

    # 9. 입원별 예측 확률 구성
    predictions = pd.DataFrame({
        "model": MODEL_NAME,
        "subject_id": val["subject_id"].to_numpy(),
        "hadm_id": val["hadm_id"].to_numpy(),
        TARGET: y.astype(int),
        "risk_probability": p,
    })

    # 10. 결과 저장
    OUT.mkdir(parents=True, exist_ok=True)

    model_path = OUT / "M4_All_FTTransformer.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "feature_names": feature_names,
        "best_epoch": best_epoch,
        "n_blocks": N_BLOCKS,
        "d_block": D_BLOCK,
        "attention_n_heads": N_HEADS,
        "attention_dropout": ATTENTION_DROPOUT,
        "ffn_dropout": FFN_DROPOUT,
        "residual_dropout": RESIDUAL_DROPOUT,
        "ffn_multiplier": FFN_MULTIPLIER,
    }, model_path)

    metrics.to_csv(
        OUT / "ft_transformer_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions.to_csv(
        OUT / "ft_transformer_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(history).to_csv(
        OUT / "ft_transformer_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "model": MODEL_NAME,
        "rtdl_version": version(
            "rtdl-revisiting-models"
        ),
        "torch_version": str(torch.__version__),
        "seed": SEED,
        "input_dim": X_train.shape[1],
        "n_blocks": N_BLOCKS,
        "d_block": D_BLOCK,
        "attention_n_heads": N_HEADS,
        "attention_dropout": ATTENTION_DROPOUT,
        "ffn_dropout": FFN_DROPOUT,
        "residual_dropout": RESIDUAL_DROPOUT,
        "ffn_multiplier": FFN_MULTIPLIER,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer_parameter_groups": "RTDL",
        "batch_size": train_loader.batch_size,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "best_epoch": best_epoch,
        "selection_metric": "Validation AUPRC",
        "loss": "BCEWithLogitsLoss",
        "class_weight": None,
        "device": str(DEVICE),
        "test_evaluated": False,
        "qrs_invalid_threshold": 1000,
        "preprocessor": PREPROCESSOR_PATH.relative_to(ROOT).as_posix(),
        "categorical_encoding": "one_hot",
    }

    (OUT / "ft_transformer_run_config.json").write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 11. 모델 저장 및 재로딩 검증
    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )

    restored = ReadmissionFTTransformer(
        checkpoint["input_dim"]
    ).to(DEVICE)

    restored.load_state_dict(
        checkpoint["model_state_dict"]
    )

    _, p_reload, _ = predict(
        restored,
        val_loader,
        criterion,
    )

    np.testing.assert_allclose(
        p,
        p_reload,
        rtol=1e-5,
        atol=1e-6,
    )

    print("\n모델 저장 및 재로딩 검증 PASS")
    print("저장 경로:", OUT)


if __name__ == "__main__":
    main()