"""M4_All 기반 TabM 재입원 예측 실험."""

from pathlib import Path
from importlib.metadata import version
import copy
import json

import joblib
import numpy as np
import pandas as pd

import torch
from torch import nn

from tabm import TabM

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
    evaluate,
)

ROOT = Path(__file__).resolve().parents[1]

PREPROCESSOR_PATH = (
    ROOT / "results" / "deep_learning"
    / "dl_preprocessor.joblib"
)

OUT = ROOT / "results" / "deep_learning" / "tabm"

MODEL_NAME = "M4_All_TabM"

SEED = 42
K = 32
N_BLOCKS = 2
D_BLOCK = 64
DROPOUT = 0.2

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 100
PATIENCE = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 1. TabM 모델 생성
def build_model(input_dim):

    return TabM.make(
        n_num_features=input_dim,
        d_out=1,
        k=K,
        n_blocks=N_BLOCKS,
        d_block=D_BLOCK,
        dropout=DROPOUT,
        arch_type="tabm",
    ).to(DEVICE)


# 2. 한 Epoch 학습
def train_one_epoch(
    model, loader, criterion, optimizer
):

    model.train()

    total_loss = 0.0

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        # (batch, 32, 1) -> (batch, 32)
        logits = model(X).squeeze(-1)

        assert logits.shape == (len(y), K)

        # 각 입원의 레이블을 앙상블 멤버에 적용
        targets = y.unsqueeze(1).expand_as(logits)

        # 개별 앙상블 예측의 평균 Loss
        loss = criterion(logits, targets)

        if not torch.isfinite(loss):
            raise RuntimeError("학습 Loss 비정상")

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)

    return total_loss / len(loader.dataset)


# 3. Validation 예측
@torch.no_grad()
def predict(model, loader, criterion):

    model.eval()

    probabilities = []
    labels = []
    total_loss = 0.0

    probability_loss = nn.BCELoss()

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(X).squeeze(-1)

        assert logits.shape == (len(y), K)

        # 각 멤버의 확률을 계산한 후 평균
        member_probabilities = torch.sigmoid(logits)

        probability = member_probabilities.mean(dim=1)

        # 최종 앙상블 확률 기준 Validation Loss
        loss = probability_loss(probability, y)

        total_loss += loss.item() * len(y)

        probabilities.append(
            probability.cpu().numpy()
        )

        labels.append(y.cpu().numpy())

    p = np.concatenate(probabilities)
    y = np.concatenate(labels)

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    return y, p, total_loss / len(loader.dataset)


def main():

    set_seed(SEED)

    print("[실행 환경]")
    print("PyTorch:", torch.__version__)
    print("TabM:", version("tabm"))
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(PREPROCESSOR_PATH)

    # 4. 기존 데이터 불러오기
    df = load_data()

    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()

    X_train_raw = prepare_features(train)
    X_val_raw = prepare_features(val)

    # 5. 기존 전처리 객체 재사용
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

    # 6. DataLoader 생성
    train_loader = make_loader(
        X_train, y_train, shuffle=True
    )

    val_loader = make_loader(
        X_val, y_val, shuffle=False
    )

    # 7. 모델 및 학습 설정
    model = build_model(X_train.shape[1])

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print("\n[TabM 모델 구조]")
    print(model)

    print(
        "학습 가능 파라미터:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # 8. 모델 학습 및 Early Stopping
    best_auprc = -np.inf
    best_epoch = 0
    best_state = None
    wait = 0

    history = []

    print("\n[TabM 학습 시작]")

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

    # 9. 최적 모델 복원
    assert best_state is not None

    model.load_state_dict(best_state)

    print("\n[최적 모델]")
    print("Best Epoch:", best_epoch)
    print("Best AUPRC:", best_auprc)

    # 10. 최종 Validation 평가
    y, p, val_loss = predict(
        model, val_loader, criterion
    )

    np.testing.assert_array_equal(y, y_val)

    # 기존 MLP 평가 함수 재사용
    result = evaluate(y, p)

    result["model"] = MODEL_NAME
    result["best_epoch"] = best_epoch
    result["input_columns"] = X_train.shape[1]
    result["validation_loss"] = val_loss

    metrics = pd.DataFrame([result])

    print("\n[최종 Validation 성능]")
    print(metrics.T.to_string(header=False))

    # 11. 입원별 예측 확률 저장
    predictions = pd.DataFrame({
        "model": MODEL_NAME,
        "subject_id": val["subject_id"].to_numpy(),
        "hadm_id": val["hadm_id"].to_numpy(),
        TARGET: y.astype(int),
        "risk_probability": p,
    })

    OUT.mkdir(parents=True, exist_ok=True)

    model_path = OUT / "M4_All_TabM.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "feature_names": feature_names,
        "best_epoch": best_epoch,
        "k": K,
        "n_blocks": N_BLOCKS,
        "d_block": D_BLOCK,
        "dropout": DROPOUT,
    }, model_path)

    metrics.to_csv(
        OUT / "tabm_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions.to_csv(
        OUT / "tabm_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(history).to_csv(
        OUT / "tabm_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "model": MODEL_NAME,
        "tabm_version": version("tabm"),
        "torch_version": str(torch.__version__),
        "seed": SEED,
        "input_dim": X_train.shape[1],
        "arch_type": "tabm",
        "k": K,
        "n_blocks": N_BLOCKS,
        "d_block": D_BLOCK,
        "dropout": DROPOUT,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": train_loader.batch_size,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "best_epoch": best_epoch,
        "selection_metric": "Validation AUPRC",
        "loss": "BCEWithLogitsLoss",
        "aggregation": "mean_of_probabilities",
        "class_weight": None,
        "device": str(DEVICE),
        "test_evaluated": False,
        "qrs_invalid_threshold": 1000,
        "preprocessor": PREPROCESSOR_PATH.relative_to(ROOT).as_posix(),
    }

    (OUT / "tabm_run_config.json").write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 12. 모델 저장 및 재로딩 검증
    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )

    restored = build_model(
        checkpoint["input_dim"]
    )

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
        rtol=1e-6,
        atol=1e-7,
    )

    print("\n모델 저장 및 재로딩 검증 PASS")
    print("저장 경로:", OUT)


if __name__ == "__main__":
    main()