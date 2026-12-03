from pathlib import Path
from copy import deepcopy
import gc
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tabm import TabM
from rtdl_revisiting_models import FTTransformer

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "results/deep_learning/comparison_48h_01"
OUT = ROOT / "results/multiseed_48h_01/TabM_seed97"
OUT.mkdir(parents=True, exist_ok=False)
STRUCT = ROOT / "results/structured_48h_fp32_01"

SEED = 97
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10
LR = 0.001
WEIGHT_DECAY = 0.0001
TOP_K = 186

DEVICE = torch.device("cuda:0")

assert torch.cuda.is_available()

# 1. Load verified inputs
data = np.load(INPUT / "dl_inputs_48h.npz")

X_train = data["X_train"].astype(np.float32)
X_val = data["X_val"].astype(np.float32)

y_train = data["y_train"].astype(np.float32)
y_val = data["y_val"].astype(np.float32)

val = pd.read_csv(INPUT / "validation_index.csv")

K = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"

assert X_train.shape == (4540, 92)
assert X_val.shape == (926, 92)
assert len(val) == 926
assert val[TARGET].eq(y_val).all()

assert (y_train.sum(), y_val.sum()) == (1192, 248)
assert np.isfinite(X_train).all()
assert np.isfinite(X_val).all()

INPUT_DIM = X_train.shape[1]

print("[Input validation] PASS")
print("Device:", DEVICE)
print("Input dimension:", INPUT_DIM)

# 2. Reproducibility
def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_loader(X, y, shuffle):
    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(y)
        ),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0
    )

# 3. Existing architecture settings
class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

class FTModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = FTTransformer(
            n_cont_features=INPUT_DIM,
            cat_cardinalities=[],
            d_out=1,
            n_blocks=2,
            d_block=64,
            attention_n_heads=8,
            attention_dropout=0.2,
            ffn_dropout=0.2,
            residual_dropout=0.0,
            ffn_d_hidden_multiplier=4/3
        )

    def forward(self, x):
        return self.model(x, None).squeeze(-1)

def build_model(name):
    if name == "MLP":
        return MLP()

    if name == "TabM":
        return TabM.make(
            n_num_features=INPUT_DIM,
            d_out=1,
            arch_type="tabm",
            k=32,
            n_blocks=2,
            d_block=64,
            dropout=0.2
        )

    if name == "FTTransformer":
        return FTModel()

    raise ValueError(name)

# 4. Forward and loss
criterion = nn.BCEWithLogitsLoss()

def forward(model, x, name):
    if name == "TabM":
        return model(x).squeeze(-1)

    return model(x)

def compute_loss(logits, y, name):
    if name == "TabM":
        target = y[:, None].expand_as(logits)
        return criterion(logits, target)

    return criterion(logits, y)

@torch.no_grad()
def predict(model, loader, name):
    model.eval()
    probabilities = []

    for x, y in loader:
        x = x.to(DEVICE)

        logits = forward(model, x, name)

        p = torch.sigmoid(logits)

        if name == "TabM":
            p = p.mean(dim=1)

        probabilities.append(p.cpu().numpy())

    return np.concatenate(probabilities)

# 5. Metrics
def select(p):
    order = np.lexsort((
        val.hadm_id.to_numpy(), -p
    ))

    selected = np.zeros(len(p), dtype=bool)
    selected[order[:TOP_K]] = True

    return selected

old = pd.read_csv(STRUCT / "predictions/S5.csv")

aligned = val[K + [TARGET]].merge(
    old[K + ["label", "risk_probability"]],
    on=K,
    how="left",
    validate="one_to_one"
)

assert aligned.label.eq(aligned[TARGET]).all()

p0 = aligned.risk_probability.to_numpy()

assert np.isfinite(p0).all()

s0 = select(p0)

assert y_val[s0].sum() == 86

results = []

for folder in ["models", "predictions", "histories"]:
    (OUT / folder).mkdir(exist_ok=False)

def evaluate(name, p, best_epoch=None, seconds=None):
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    selected = select(p)
    captured = int(y_val[selected].sum())

    gained = int(y_val[selected & ~s0].sum())
    lost = int(y_val[s0 & ~selected].sum())

    assert gained - lost == captured - 86

    row = {
        "model": name,
        "n_raw_features": 72,
        "input_dim": INPUT_DIM if name != "TabPFN" else 72,
        "AUROC": roc_auc_score(y_val, p),
        "AUPRC": average_precision_score(y_val, p),
        "Brier": brier_score_loss(y_val, p),
        "LogLoss": log_loss(y_val, p),
        "Mean_probability": float(p.mean()),
        "Captured@20": captured,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / y_val.sum(),
        "Selected@0.30": int((p >= 0.30).sum()),
        "Captured@0.30": int(y_val[p >= 0.30].sum()),
        "Overlap_with_TabPFN": int((selected & s0).sum()),
        "Gained_readmissions": gained,
        "Lost_readmissions": lost,
        "best_epoch": best_epoch,
        "seconds": seconds
    }

    results.append(row)

    pred = val[K].copy()
    pred["label"] = y_val.astype(int)
    pred["risk_probability"] = p
    pred["selected_top20"] = selected

    pred.to_csv(
        OUT / "predictions" / f"{name}.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUT / "validation_metrics.csv",
        index=False
    )

    print(row, flush=True)

# 6. Reuse TabPFN
evaluate("TabPFN", p0)

# 7. Train DL models
for name in ["TabM"]:
    print(f"\n[Training {name}]", flush=True)

    set_seed()
    start = time.perf_counter()

    model = build_model(name).to(DEVICE)

    if name == "FTTransformer":
        params = model.model.make_parameter_groups()
    else:
        params = model.parameters()

    optimizer = torch.optim.AdamW(
        params,
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    train_loader = make_loader(
        X_train, y_train, True
    )

    val_loader = make_loader(
        X_val, y_val, False
    )

    best_score = -np.inf
    best_epoch = 0
    best_state = None
    wait = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total_n = 0

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = forward(model, x, name)

            loss = compute_loss(logits, y, name)

            assert torch.isfinite(loss)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            total_n += len(y)

        p = predict(model, val_loader, name)

        ap = average_precision_score(y_val, p)
        auc = roc_auc_score(y_val, p)

        history.append({
            "epoch": epoch,
            "train_loss": total_loss / total_n,
            "val_AUPRC": ap,
            "val_AUROC": auc,
            "val_Brier": brier_score_loss(y_val, p),
            "val_LogLoss": log_loss(y_val, p),
            "val_Captured@20": int(
                y_val[select(p)].sum()
            )
        })

        print(
            f"Epoch {epoch:03d} | "
            f"AUPRC={ap:.4f} | AUROC={auc:.4f}",
            flush=True
        )

        if ap > best_score:
            best_score = ap
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            wait = 0
        else:
            wait += 1

        if wait >= PATIENCE:
            print("[Early stopping]", flush=True)
            break

    assert best_state is not None

    model.load_state_dict(best_state)

    p = predict(model, val_loader, name)

    torch.save({
        "model": name,
        "input_dim": INPUT_DIM,
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "seed": SEED
    }, OUT / "models" / f"{name}.pt")

    pd.DataFrame(history).to_csv(
        OUT / "histories" / f"{name}.csv",
        index=False
    )

    evaluate(
        name, p, best_epoch,
        time.perf_counter() - start
    )

    del model, optimizer, best_state
    gc.collect()
    torch.cuda.empty_cache()

# 8. Final comparison
result = pd.DataFrame(results).sort_values(
    ["Captured@20", "AUPRC", "AUROC"],
    ascending=False
)

print("\n[Final DL comparison]")
print(result.round(4).to_string(index=False))

config = {
    "cutoff_hours": 48,
    "feature_set": "S5",
    "raw_features": 72,
    "input_dim": INPUT_DIM,
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "learning_rate": LR,
    "weight_decay": WEIGHT_DECAY,
    "optimizer": "AdamW",
    "selection_metric": "Validation AUPRC",
    "loss": "BCEWithLogitsLoss",
    "test_evaluated": False,
    "calibration": "none",
    "device": str(DEVICE)
}

(OUT / "training_config.json").write_text(
    json.dumps(config, indent=2)
)

print("\nSaved:", OUT)
print("[ALL MODELS COMPLETED]")
