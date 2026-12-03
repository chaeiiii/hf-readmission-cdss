import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))


import copy
import gc
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_tabpfn import make_features, evaluate, TARGET


# 1. 설정
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed"
RESULT = ROOT / "results/clinical_v2"
OUT = RESULT / "sequence_models"

SEED = 42
BATCH = 128
EPOCHS = 50
PATIENCE = 7
TOP_K = 231
HIDDEN = 64
LR = 0.001

KEYS = ["subject_id", "hadm_id"]

assert not OUT.exists()
assert torch.cuda.is_available()

DEVICE = torch.device("cuda")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# 2. 시퀀스 로드
with np.load(
    DATA / "clinical_v2_sequences.npz",
    allow_pickle=False
) as f:

    subject = f["subject_id"]
    hadm = f["hadm_id"]
    split = f["split"]
    y = f["y"]

    lab_x = f["lab_x"]
    lab_len = f["lab_len"]

    prior_x = f["prior_x"]
    prior_len = f["prior_len"]

assert len(y) == 6851

# 실제 사용 길이까지만 유지
lab_x = lab_x[:, :lab_len.max()].copy()
prior_x = prior_x[:, :prior_len.max()].copy()


# 3. 정형 데이터 연결
base = pd.read_csv(
    DATA / "hf_clinical_v2_expanded_cutoff.csv"
)

base = base.loc[
    base.cutoff_hours.eq(6)
    & base.eligible
    & base.split.isin(["train", "validation"])
].copy()

order = pd.DataFrame({
    "subject_id": subject,
    "hadm_id": hadm
})

base = order.merge(
    base,
    on=KEYS,
    how="left",
    validate="one_to_one",
    sort=False
)

assert np.array_equal(
    base[TARGET].to_numpy(), y
)

assert np.array_equal(
    base.split.to_numpy(), split
)

train_idx = np.flatnonzero(split == "train")
val_idx = np.flatnonzero(split == "validation")

assert len(train_idx) == 5698
assert len(val_idx) == 1153
assert y[val_idx].sum() == 288

assert set(subject[train_idx]).isdisjoint(
    subject[val_idx]
)


# 4. Train 내부 early stopping 분할
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=SEED
)

a, b = next(gss.split(
    train_idx,
    y[train_idx],
    groups=subject[train_idx]
))

fit_idx = train_idx[a]
stop_idx = train_idx[b]

assert set(subject[fit_idx]).isdisjoint(
    subject[stop_idx]
)

assert np.unique(y[fit_idx]).size == 2
assert np.unique(y[stop_idx]).size == 2

print("[Data split]")
print("Internal train:", len(fit_idx))
print("Early stopping:", len(stop_idx))
print("Validation:", len(val_idx))


# 5. C1 정형 변수 전처리
config = json.loads(
    (RESULT / "expanded/run_config.json").read_text()
)

C1 = config["feature_sets"]["C1"]

assert len(C1) == 63

X, _ = make_features(base, "M4")

for col in C1:
    if col not in X.columns:
        X[col] = pd.to_numeric(
            base[col], errors="raise"
        )

X = X[C1].copy()

categorical = [
    c for c in X.columns
    if not pd.api.types.is_numeric_dtype(X[c])
]

numeric = [
    c for c in X.columns
    if c not in categorical
]


def prepare_static(indices):

    n = X[numeric].copy()

    # 결측 대체 및 스케일링은 학습 부분 기준
    missing = n.isna().astype(np.float32)

    medians = n.iloc[indices].median().fillna(0)
    n = n.fillna(medians)

    scaler = StandardScaler()

    scaler.fit(n.iloc[indices])

    scaled = scaler.transform(n)

    parts = [scaled, missing.to_numpy()]

    for col in categorical:

        values = X[col].fillna("Unknown").astype(str)

        categories = sorted(
            values.iloc[indices].unique()
        )

        categories = list(dict.fromkeys(
            categories + ["Unknown"]
        ))

        values = values.where(
            values.isin(categories), "Unknown"
        )

        encoded = np.column_stack([
            values.eq(cat).to_numpy()
            for cat in categories
        ])

        parts.append(encoded)

    result = np.concatenate(
        parts, axis=1
    ).astype(np.float32)

    assert np.isfinite(result).all()

    return result


# 6. 시계열 정규화 재설정
# 기존 NPZ는 전체 Train 기준으로 정규화됨.
# 내부 early stopping에서는 내부 Train 기준으로
# 다시 정규화하여 정보 혼입을 방지한다.
def prepare_sequence(x, lengths, indices):

    out = x.copy()
    d = (x.shape[-1] - 1) // 2

    fit = out[indices]

    for j in range(d):

        observed = fit[:, :, d + j].eq(1) \
            if isinstance(fit, torch.Tensor) \
            else fit[:, :, d + j] == 1

        values = fit[:, :, j][observed]

        if len(values) == 0:
            mu, sd = 0.0, 1.0
        else:
            mu = values.mean(dtype=np.float64)
            sd = values.std(dtype=np.float64)
            if sd < 1e-8:
                sd = 1.0

        mask = out[:, :, d + j] == 1

        out[:, :, j] = np.where(
            mask,
            (out[:, :, j] - mu) / sd,
            0
        )

    assert np.isfinite(out).all()

    return out


# 7. Dataset
class ClinicalDataset(Dataset):

    def __init__(
        self, indices, static,
        lab, prior
    ):
        self.indices = indices
        self.static = static
        self.lab = lab
        self.prior = prior

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        i = self.indices[index]

        return (
            torch.from_numpy(self.static[i]),
            torch.from_numpy(self.lab[i]),
            torch.tensor(lab_len[i], dtype=torch.long),
            torch.from_numpy(self.prior[i]),
            torch.tensor(prior_len[i], dtype=torch.long),
            torch.tensor(y[i], dtype=torch.float32)
        )


def make_loader(
    indices, static, lab, prior, shuffle
):

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        ClinicalDataset(
            indices, static, lab, prior
        ),
        batch_size=BATCH,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=True
    )


# 8. GRU 인코더
class GRUEncoder(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=HIDDEN,
            num_layers=1,
            batch_first=True
        )

    def forward(self, x, lengths):

        available = lengths.gt(0)

        packed = pack_padded_sequence(
            x,
            lengths.clamp(min=1).cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, h = self.gru(packed)

        embedding = h[-1]

        embedding = embedding * (
            available.unsqueeze(1)
            .to(embedding.dtype)
        )

        return torch.cat([
            embedding,
            available.float().unsqueeze(1)
        ], dim=1)


# 9. 통합 모델
class ClinicalModel(nn.Module):

    def __init__(
        self, static_dim,
        use_static, use_lab, use_prior
    ):

        super().__init__()

        self.use_static = use_static
        self.use_lab = use_lab
        self.use_prior = use_prior

        dim = 0

        if use_static:

            self.static_encoder = nn.Sequential(
                nn.Linear(static_dim, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, HIDDEN),
                nn.ReLU()
            )

            dim += HIDDEN

        if use_lab:
            self.lab_encoder = GRUEncoder(35)
            dim += HIDDEN + 1

        if use_prior:
            self.prior_encoder = GRUEncoder(35)
            dim += HIDDEN + 1

        self.head = nn.Sequential(
            nn.Linear(dim, HIDDEN),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN, 1)
        )

    def forward(
        self, static, lab, ll,
        prior, pl
    ):

        parts = []

        if self.use_static:
            parts.append(
                self.static_encoder(static)
            )

        if self.use_lab:
            parts.append(
                self.lab_encoder(lab, ll)
            )

        if self.use_prior:
            parts.append(
                self.prior_encoder(prior, pl)
            )

        return self.head(
            torch.cat(parts, dim=1)
        ).squeeze(1)


# 10. 학습 및 추론 함수
criterion = nn.BCEWithLogitsLoss()


def train_epoch(model, loader, optimizer):

    model.train()

    for batch in loader:

        s, l, ll, p, pl, target = [
            t.to(DEVICE) for t in batch
        ]

        optimizer.zero_grad(set_to_none=True)

        logits = model(s, l, ll, p, pl)

        loss = criterion(logits, target)

        assert torch.isfinite(loss)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()


@torch.no_grad()
def predict(model, loader):

    model.eval()
    outputs = []

    for batch in loader:

        s, l, ll, p, pl, _ = [
            t.to(DEVICE) for t in batch
        ]

        logits = model(s, l, ll, p, pl)

        outputs.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    return np.concatenate(outputs)


# 11. 내부 학습용 전처리
static_inner = prepare_static(fit_idx)

lab_inner = prepare_sequence(
    lab_x, lab_len, fit_idx
)

prior_inner = prepare_sequence(
    prior_x, prior_len, fit_idx
)

fit_loader = make_loader(
    fit_idx, static_inner,
    lab_inner, prior_inner, True
)

stop_loader = make_loader(
    stop_idx, static_inner,
    lab_inner, prior_inner, False
)


# 12. 전체 Train 재학습용 전처리
static_full = prepare_static(train_idx)

lab_full = prepare_sequence(
    lab_x, lab_len, train_idx
)

prior_full = prepare_sequence(
    prior_x, prior_len, train_idx
)

full_loader = make_loader(
    train_idx, static_full,
    lab_full, prior_full, True
)

val_loader = make_loader(
    val_idx, static_full,
    lab_full, prior_full, False
)


# 13. 결과 저장 준비
OUT.mkdir(parents=True, exist_ok=False)

metrics_rows = []
prediction_rows = []
history_rows = []


def record_result(name, prob, epoch):

    assert len(prob) == 1153
    assert np.isfinite(prob).all()

    yt = y[val_idx]

    ranked = np.lexsort((
        hadm[val_idx], -prob
    ))

    selected = np.zeros(
        len(prob), dtype=bool
    )

    selected[ranked[:TOP_K]] = True

    captured = int(yt[selected].sum())

    m = evaluate(yt, prob, name)

    m.update({
        "model": name,
        "best_epoch": epoch,
        "Selected@20": TOP_K,
        "Precision@20": captured / TOP_K,
        "Recall@20": captured / yt.sum(),
        "Captured@20": captured,
        "Threshold@20": float(
            prob[ranked[TOP_K - 1]]
        )
    })

    metrics_rows.append(m)

    prediction_rows.append(
        pd.DataFrame({
            "model": name,
            "subject_id": subject[val_idx],
            "hadm_id": hadm[val_idx],
            TARGET: yt,
            "risk_probability": prob,
            "selected_top20": selected
        })
    )

    pd.DataFrame(metrics_rows).to_csv(
        OUT / "metrics.csv", index=False
    )

    pd.concat(
        prediction_rows, ignore_index=True
    ).to_csv(
        OUT / "predictions.csv", index=False
    )

    pd.DataFrame(history_rows).to_csv(
        OUT / "training_history.csv", index=False
    )

    print(pd.DataFrame([m]).to_string(index=False))


# 14. D0: 기존 TabPFN C1 결과
ref = pd.read_csv(
    RESULT / "expanded/predictions.csv"
)

ref = ref.loc[ref.model.eq("C1")]

aligned = base.iloc[val_idx][KEYS + [TARGET]].merge(
    ref[KEYS + [TARGET, "risk_probability"]],
    on=KEYS + [TARGET],
    how="left",
    validate="one_to_one",
    sort=False
)

assert aligned.risk_probability.notna().all()

record_result(
    "D0",
    aligned.risk_probability.to_numpy(),
    None
)


# 15. D1~D6 실험
EXPERIMENTS = {
    "D1": (False, True, False),
    "D2": (False, False, True),
    "D3": (True, False, False),
    "D4": (True, True, False),
    "D5": (True, False, True),
    "D6": (True, True, True)
}

for name, flags in EXPERIMENTS.items():

    print(f"\n[Training {name}]", flush=True)

    set_seed(SEED)

    model = ClinicalModel(
        static_inner.shape[1], *flags
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    best_ap = -np.inf
    best_epoch = 1
    wait = 0

    # 내부 Train에서 epoch 선정
    fit_loader.generator.manual_seed(SEED)

    for epoch in range(1, EPOCHS + 1):

        train_epoch(
            model, fit_loader, optimizer
        )

        prob = predict(model, stop_loader)

        ap = average_precision_score(
            y[stop_idx], prob
        )

        history_rows.append({
            "model": name,
            "epoch": epoch,
            "internal_auprc": ap
        })

        if ap > best_ap:

            best_ap = ap
            best_epoch = epoch
            wait = 0

        else:
            wait += 1

        if wait >= PATIENCE:
            break

    print("Best epoch:", best_epoch)
    print("Internal AUPRC:", round(best_ap, 6))

    del model, optimizer

    # 선정된 epoch만큼 전체 Train 재학습
    set_seed(SEED)

    full_loader.generator.manual_seed(SEED)

    model = ClinicalModel(
        static_full.shape[1], *flags
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    for _ in range(best_epoch):
        train_epoch(
            model, full_loader, optimizer
        )

    prob = predict(model, val_loader)

    record_result(
        name, prob, best_epoch
    )

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


# 16. 최종 결과 비교
metrics = pd.DataFrame(metrics_rows)

predictions = pd.concat(
    prediction_rows,
    ignore_index=True
)

assert len(metrics) == 7
assert len(predictions) == 7 * 1153

assert not predictions.duplicated(
    ["model"] + KEYS
).any()

assert predictions.groupby(
    "model"
).selected_top20.sum().eq(TOP_K).all()

COLS = [
    "AUROC", "AUPRC", "Brier_Score",
    "Precision@20", "Recall@20",
    "Captured@20"
]

print("\n[Final comparison]")
print(
    metrics[
        ["model", "best_epoch"] + COLS
    ].round(6).to_string(index=False)
)

# 17. MLP 대비 시계열 추가 효과
d3 = metrics.loc[
    metrics.model.eq("D3")
].iloc[0]

delta = metrics.loc[
    metrics.model.isin(["D4", "D5", "D6"]),
    ["model"]
].copy()

for col in COLS:

    delta[f"delta_{col}"] = (
        metrics.loc[delta.index, col]
        - d3[col]
    )

delta.to_csv(
    OUT / "delta_vs_mlp.csv", index=False
)

print("\n[Delta vs D3 MLP]")
print(delta.round(6).to_string(index=False))


# 18. 입원 이력별 포착 수
predictions = predictions.merge(
    base[KEYS + ["prior_admission_count_365d"]],
    on=KEYS,
    how="left",
    validate="many_to_one"
)

predictions["group"] = pd.cut(
    predictions.prior_admission_count_365d,
    bins=[-1, 0, 2, 5, np.inf],
    labels=["0", "1-2", "3-5", "6+"]
)

predictions["captured"] = (
    predictions[TARGET]
    * predictions.selected_top20
)

subgroups = predictions.groupby(
    ["model", "group"],
    observed=True
).agg(
    admissions=(TARGET, "size"),
    readmissions=(TARGET, "sum"),
    selected=("selected_top20", "sum"),
    captured=("captured", "sum")
).reset_index()

subgroups.to_csv(
    OUT / "subgroup_metrics.csv", index=False
)

print("\n[Captured by prior admissions]")

print(
    subgroups.pivot(
        index="model",
        columns="group",
        values="captured"
    ).to_string()
)

(OUT / "run_config.json").write_text(
    json.dumps({
        "seed": SEED,
        "batch_size": BATCH,
        "max_epochs": EPOCHS,
        "patience": PATIENCE,
        "hidden_size": HIDDEN,
        "learning_rate": LR,
        "top_k": TOP_K,
        "static_features": C1,
        "experiments": EXPERIMENTS,
        "internal_train_n": len(fit_idx),
        "internal_stop_n": len(stop_idx),
        "validation_n": len(val_idx),
        "early_stopping_metric": "AUPRC"
    }, indent=2)
)

print("\n[Sequence model validation PASS]")
print("Output:", OUT)
