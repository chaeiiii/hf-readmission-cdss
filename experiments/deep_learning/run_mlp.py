"""M4_All 기반 MLP 재입원 예측 실험."""

from pathlib import Path
import copy
import json
import random

import joblib
import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from preprocessing_dl import (
    load_data,
    prepare_features,
    validate_transformed,
    TARGET,
)

ROOT = Path(__file__).resolve().parents[2]

PREPROCESSOR_PATH = (
    ROOT / "results" / "deep_learning"
    / "dl_preprocessor.joblib"
)

OUT = ROOT / "results" / "deep_learning" / "mlp"

SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
DROPOUT = 0.2

MODEL_NAME = "M4_All_MLP"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 1. 재현성 설정
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 2. MLP 모델 구조
class MLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


# 3. DataLoader 생성
def make_loader(X, y, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y),
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


# 4. 한 Epoch 학습
def train_one_epoch(
    model, loader, criterion, optimizer
):

    model.train()

    total_loss = 0.0

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        logits = model(X)
        loss = criterion(logits, y)

        if not torch.isfinite(loss):
            raise RuntimeError("학습 Loss 비정상")

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)

    return total_loss / len(loader.dataset)


# 5. Validation 예측
@torch.no_grad()
def predict(model, loader, criterion):

    model.eval()

    probabilities = []
    labels = []
    total_loss = 0.0

    for X, y in loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(X)
        loss = criterion(logits, y)

        probability = torch.sigmoid(logits)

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


# 6. 상위 K% 집중관리 대상자 평가
def evaluate_topk(y, p, fraction):

    k = int(np.ceil(len(y) * fraction))

    indices = np.argsort(
        -p, kind="stable"
    )[:k]

    captured = int(y[indices].sum())

    return {
        "selected": k,
        "captured": captured,
        "precision": captured / k,
        "recall": captured / y.sum(),
    }


# 7. 최종 평가
def evaluate(y, p):

    pred = (p >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    result = {
        "model": MODEL_NAME,
        "n_samples": len(y),
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier_Score": brier_score_loss(y, p),
        "Precision": precision_score(
            y, pred, zero_division=0
        ),
        "Recall": recall_score(
            y, pred, zero_division=0
        ),
        "F1": f1_score(
            y, pred, zero_division=0
        ),
        "threshold": 0.5,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    for percent in [10, 20, 30]:

        topk = evaluate_topk(
            y, p, percent / 100
        )

        result[f"Selected@{percent}"] = (
            topk["selected"]
        )

        result[f"Captured@{percent}"] = (
            topk["captured"]
        )

        result[f"Precision@{percent}"] = (
            topk["precision"]
        )

        result[f"Recall@{percent}"] = (
            topk["recall"]
        )

    return result


def main():

    set_seed(SEED)

    print("[실행 환경]")
    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(PREPROCESSOR_PATH)

    # 8. 기존 데이터 불러오기
    df = load_data()

    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()

    X_train_raw = prepare_features(train)
    X_val_raw = prepare_features(val)

    # 9. 저장된 전처리 객체 재사용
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

    # 10. DataLoader 생성
    train_loader = make_loader(
        X_train, y_train, shuffle=True
    )

    val_loader = make_loader(
        X_val, y_val, shuffle=False
    )

    # 11. 모델 및 학습 설정
    model = MLP(
        input_dim=X_train.shape[1]
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print("\n[MLP 모델 구조]")
    print(model)

    print(
        "학습 가능 파라미터:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
    )

    # 12. 모델 학습 및 Early Stopping
    best_auprc = -np.inf
    best_epoch = 0
    best_state = None
    wait = 0

    history = []

    print("\n[MLP 학습 시작]")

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

    # 13. 최적 모델 복원
    assert best_state is not None

    model.load_state_dict(best_state)

    print("\n[최적 모델]")
    print("Best Epoch:", best_epoch)
    print("Best AUPRC:", best_auprc)

    # 14. 최종 Validation 평가
    y, p, val_loss = predict(
        model, val_loader, criterion
    )

    np.testing.assert_array_equal(y, y_val)

    result = evaluate(y, p)

    result["best_epoch"] = best_epoch
    result["input_columns"] = X_train.shape[1]
    result["validation_loss"] = val_loss

    metrics = pd.DataFrame([result])

    print("\n[최종 Validation 성능]")
    print(metrics.T.to_string(header=False))

    # 15. 환자별 예측 확률 구성
    predictions = pd.DataFrame({
        "model": MODEL_NAME,
        "subject_id": val["subject_id"].to_numpy(),
        "hadm_id": val["hadm_id"].to_numpy(),
        TARGET: y.astype(int),
        "risk_probability": p,
    })

    # 16. 결과 저장
    OUT.mkdir(parents=True, exist_ok=True)

    model_path = OUT / "M4_All_MLP.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "feature_names": feature_names,
        "best_epoch": best_epoch,
        "dropout": DROPOUT,
    }, model_path)

    metrics.to_csv(
        OUT / "mlp_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions.to_csv(
        OUT / "mlp_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(history).to_csv(
        OUT / "mlp_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "model": MODEL_NAME,
        "seed": SEED,
        "input_dim": X_train.shape[1],
        "hidden_dims": [64, 32],
        "activation": "ReLU",
        "dropout": DROPOUT,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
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
    }

    (OUT / "mlp_run_config.json").write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 17. 모델 저장 및 재로딩 검증
    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )

    restored = MLP(
        checkpoint["input_dim"]
    ).to(DEVICE)

    restored.load_state_dict(
        checkpoint["model_state_dict"]
    )

    _, p_reload, _ = predict(
        restored, val_loader, criterion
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