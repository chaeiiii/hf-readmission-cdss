"""Run the S5 admission-history ablation on Train and Validation only."""
import ast
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from tabpfn import TabPFNClassifier
from tabpfn.model_loading import load_fitted_tabpfn_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
FINAL = ROOT / "results/final_s5_48h_fp32"
OUT = ROOT / "results/s5_history_48h_01"
KEYS = ["subject_id", "hadm_id"]
TARGET = "readmission_30d_unplanned"
ECG = ["heart_rate", "qrs_duration", "qtc_bazett", "ecg_af_status", "ecg_lbbb_status", "ecg_lvh_status"]
ECHO = ["echo_lvef", "echo_lvedd", "echo_la_dimen"]
HISTORY_COUNTS = ["prior_admission_count", "prior_admission_count_365d"]
SPLITS = {"train": (4540, 1192), "validation": (926, 248)}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, write):
    temp = path.with_name("." + path.name + ".tmp")
    write(temp)
    temp.replace(path)


def save_json(path, value):
    atomic(path, lambda temp: temp.write_text(json.dumps(value, indent=2) + "\n"))


def save_csv(path, frame):
    atomic(path, lambda temp: frame.to_csv(temp, index=False))


def read_panel(path, columns):
    df = pd.read_parquet(path, engine="pyarrow", columns=columns,
                         filters=[("split", "in", list(SPLITS))])
    assert df.groupby("split").size().to_dict() == {split: n for split, (n, _) in SPLITS.items()}
    assert df[KEYS].notna().all().all() and df.hadm_id.is_unique
    return df


def design_function(path):
    node = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "design")
    namespace = dict(pd=pd, np=np, categorical=ECG[3:], numeric=ECG[:3] + ECHO)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["design"]


def restrict_imaging(panel):
    restricted = panel.copy()
    # The original source selects the latest ECG per admission and latest TTE row
    # per measurement through prediction_time. Adding a lower bound retains a
    # selected in-window row, or leaves no eligible row if the latest is earlier.
    groups = [(ECG, "ecg", "ecg_study_id")] + [
        ([column], column, column + "_measurement_id") for column in ECHO]
    for cols, prefix, identifier in groups:
        time_col = prefix + "_acquisition_time"
        times = panel[time_col]
        observed = times.notna()
        assert observed.equals(panel[identifier].notna())
        assert times[observed].le(panel.loc[observed, "prediction_time"]).all()
        before = times.lt(panel.admittime)
        numeric = [col for col in cols if col not in ECG[3:]]
        category = [col for col in cols if col in ECG[3:]]
        assert panel.loc[~observed, numeric].isna().all().all()
        assert panel.loc[~observed, category].eq("no_ecg").all().all()
        restricted.loc[before, numeric + [identifier]] = np.nan
        restricted.loc[before, time_col] = pd.NaT
        if category:
            restricted.loc[before, category] = "no_ecg"
        retained = restricted[time_col].notna()
        assert retained.equals(observed & ~before)
        assert restricted.loc[retained, time_col].ge(panel.loc[retained, "admittime"]).all()
        pd.testing.assert_frame_equal(restricted.loc[~before, cols], panel.loc[~before, cols])
        assert restricted.loc[~retained, numeric].isna().all().all()
        assert restricted.loc[~retained, category].eq("no_ecg").all().all()
    return restricted


def rank_mask(prob, ids, fraction):
    order = np.lexsort((ids, -prob))
    mask = np.zeros(len(prob), dtype=bool)
    mask[order[:math.ceil(len(prob) * fraction)]] = True
    return mask


def probability(path, val):
    ref = pd.read_csv(path, float_precision="round_trip")
    assert len(ref) == len(val)
    ref = val[KEYS + [TARGET]].merge(ref, on=KEYS, how="left", validate="one_to_one")
    assert ref.label.eq(ref[TARGET]).all()
    p = ref.raw_probability.to_numpy(dtype=float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return p, ref


def fit_or_resume(name, panel, columns, design, model_config, provenance):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    model_path = folder / "model.tabpfn_fit"
    pred_path = folder / "validation_predictions.csv"
    config_path = folder / "config.json"
    order_path = folder / "feature_order.csv"
    complete = folder / "complete.json"
    trained = folder / "trained.json"
    train, val = (panel.loc[panel.split.eq(split)].copy() for split in SPLITS)
    xt, xv = (design(df, columns) for df in (train, val))
    assert xt.dtypes.equals(xv.dtypes)
    # Use the same automatic detection as S5, applied to this model's ordered frame.
    from tabpfn.classifier import resolve_categorical_features_indices
    indices = resolve_categorical_features_indices(xt, None)
    setup = dict(model=name, model_config=model_config, features=columns, categorical_indices=indices,
                 provenance=provenance)
    if config_path.exists():
        assert json.loads(config_path.read_text()) == setup
    else:
        save_json(config_path, setup)
    if order_path.exists():
        assert pd.read_csv(order_path).feature.tolist() == columns
    else:
        save_csv(order_path, pd.DataFrame({"feature": columns}))
    if complete.exists():
        checks = json.loads(complete.read_text())
        assert checks == {"model_sha256": sha(model_path), "predictions_sha256": sha(pred_path)}
        print(f"{name} PASS 재사용", flush=True)
        return probability(pred_path, val)[0]
    if trained.exists():
        assert json.loads(trained.read_text()) == {"model_sha256": sha(model_path)}
        model = load_fitted_tabpfn_model(model_path, device="cuda:0")
    else:
        model = TabPFNClassifier(**{**model_config, "inference_precision": torch.float32})
        model.fit(xt, train[TARGET].to_numpy(dtype=int))
        assert model.categorical_features_indices_ == indices
        staging = folder / ".model-staging.tabpfn_fit"
        model.save_fit_state(staging)
        staging.replace(model_path)
        save_json(trained, {"model_sha256": sha(model_path)})
    assert model.categorical_features_indices_ == indices
    raw = model.predict_proba(xv)[:, list(model.classes_).index(1)].astype(float)
    assert np.isfinite(raw).all() and ((raw >= 0) & (raw <= 1)).all()
    predicted = val[KEYS + [TARGET]].rename(columns={TARGET: "label"})
    predicted["raw_probability"] = raw
    save_csv(pred_path, predicted)
    save_json(complete, {"model_sha256": sha(model_path), "predictions_sha256": sha(pred_path)})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"{name} PASS 저장", flush=True)
    return raw


def evaluate(val, predictions):
    y = val[TARGET].to_numpy(dtype=int)
    ids = val.hadm_id.to_numpy()
    overall, subgroups, changes = [], [], []
    baseline = rank_mask(predictions["S5"], ids, .25)
    for name, p in predictions.items():
        row = dict(model=name, AUROC=roc_auc_score(y,p), AUPRC=average_precision_score(y,p),
                   Brier=brier_score_loss(y,p), LogLoss=log_loss(y,p))
        for pct in (20,25):
            selected = rank_mask(p, ids, pct / 100)
            n, captured = int(selected.sum()), int(y[selected].sum())
            row.update({f"Selected@{pct}": n, f"Captured@{pct}": captured,
                        f"Precision@{pct}": captured/n, f"Recall@{pct}": captured/y.sum()})
        overall.append(row)
        new, lost = selected & ~baseline, baseline & ~selected
        changes.append(dict(model=name, overlap=int((baseline & selected).sum()),
                            new=int(new.sum()), excluded=int(lost.sum()),
                            added_capture=int(y[new].sum()), missed_capture=int(y[lost].sum())))
        for column in HISTORY_COUNTS:
            count = val[column]
            assert count.notna().all() and count.ge(0).all() and count.mod(1).eq(0).all()
            for bucket, mask in zip(["0", "1~2", "3~5", "6+"],
                    [count.eq(0), count.between(1,2), count.between(3,5), count.ge(6)]):
                group = mask.to_numpy()
                n, positives = int(group.sum()), int(y[group].sum())
                chosen, caught = int((group & selected).sum()), int(y[group & selected].sum())
                subgroups.append(dict(model=name, history=column, group=bucket,
                                      admissions=n, readmissions=positives, selected=chosen,
                                      captured=caught, selection_rate=chosen/n, capture_rate=caught/positives))
    return tuple(pd.DataFrame(records) for records in (overall, subgroups, changes))


def availability(panels):
    rows = []
    for name, panel in panels.items():
        for split, frame in panel.groupby("split"):
            present = {"ECG": frame.ecg_acquisition_time.notna(),
                       "Echo any": frame[ECHO].notna().any(axis=1),
                       **{column: frame[column].notna() for column in ECHO}}
            for modality, indicator in present.items():
                rows.append(dict(model=name, split=split, modality=modality, total=len(frame),
                                 available=int(indicator.sum()), rate=float(indicator.mean())))
    return pd.DataFrame(rows)


def markdown_table(frame):
    columns = frame.columns.tolist()
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    rows.extend("| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def write_report(metrics, groups, changes, imaging, status):
    def percent(frame, columns):
        return frame.assign(**{col: frame[col].map(lambda value: f"{value:.2%}") for col in columns})

    labels = {"prior_admission_count": "전체 과거", "prior_admission_count_365d": "최근 365일"}
    comparison = groups.assign(
        history=groups.history.map(labels),
        rates=groups.apply(lambda row: f"{row.selection_rate:.1%} / {row.capture_rate:.1%}", axis=1))
    comparison = comparison.pivot(index=["history", "group", "admissions", "readmissions"],
                                  columns="model", values="rates").reset_index()
    comparison = comparison[["history", "group", "admissions", "readmissions"] + metrics.model.tolist()]
    report = [
        "# S5 입원 이력 의존도 개선 실험",
        "## 전체 성능",
        markdown_table(percent(metrics.round(6), ["Precision@20", "Recall@20", "Precision@25", "Recall@25"])),
        "## 하위군 비교",
        "각 모델 열은 전체 상위 25% 기준 선정률 / 재입원 포착률입니다.",
        markdown_table(comparison),
        "## S5 대비 상위 25% 선정 변화",
        markdown_table(changes),
        "## 검사 가용률",
        markdown_table(percent(imaging, ["rate"])),
        "## 검증 결과 및 경로",
        *[f"- {message}" for message in status],
        "- [실험 코드](experiments/run_s5_history_48h.py)",
        "- [실험 산출물](results/s5_history_48h_01)",
        "- [동결 S5 기준 예측](results/final_s5_48h_fp32/validation_reference_predictions.csv)",
    ]
    atomic(ROOT / "codex_result.md", lambda temp: temp.write_text("\n\n".join(report) + "\n"))


def main():
    cfg = json.loads((FINAL / "final_config.json").read_text())
    features = cfg["feature_order"]
    assert len(set(features)) == 72 and pd.read_csv(FINAL / "feature_order.csv").feature.tolist() == features
    source = ROOT / "experiments/train_structured_48h.py"
    original = json.loads((ROOT / "results/structured_48h_fp32_01/run_config.json").read_text())
    assert original["feature_sets"]["S5"] == features and original["model_config"] == cfg["model_config"]
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090"
    metadata = KEYS + ["split", "prediction_time"]
    clinical_path = DATA / "hf_clinical_master_48h.parquet"
    structured_path = DATA / "hf_multimodal_structured_48h.parquet"
    ref_path = FINAL / "validation_reference_predictions.csv"
    clinical = read_panel(clinical_path, metadata + ["admittime", TARGET] +
                          [col for col in features if col not in ECG + ECHO])
    timestamps = [mod + "_acquisition_time" for mod in ["ecg"] + ECHO]
    identifiers = ["ecg_study_id"] + [col + "_measurement_id" for col in ECHO]
    structured = read_panel(structured_path, metadata + ECG + ECHO + timestamps + identifiers)
    panel = clinical.merge(structured, on=metadata, validate="one_to_one")
    assert len(panel) == len(clinical)
    assert panel.groupby("subject_id").split.nunique().eq(1).all()
    assert panel[TARGET].isin([0,1]).all() and panel.admittime.le(panel.prediction_time).all()
    for split, (n, positives) in SPLITS.items():
        part = panel.loc[panel.split.eq(split)]
        assert (len(part), int(part[TARGET].sum())) == (n, positives)
    val = panel.loc[panel.split.eq("validation")]
    assert val.subject_id.nunique() == 631
    baseline, ref = probability(ref_path, val)
    ids = val.hadm_id.to_numpy()
    assert np.array_equal(rank_mask(baseline, ids, .25), ref.selected_top25.to_numpy(dtype=bool))
    assert val.loc[rank_mask(baseline, ids, .20), TARGET].sum() == 86
    assert val.loc[rank_mask(baseline, ids, .25), TARGET].sum() == 100
    print("Validation 기준, Train 분리, 라벨·입원 키 PASS", flush=True)
    history = {col for col in features if col.startswith(("prior_", "last_prior_")) or col == "days_since_last_discharge"}
    dx = {col for col in features if col.startswith("has_") and col.endswith("_prior")}
    assert (len(history), len(dx)) == (16,7)
    removals = {"A": history, "B": history - {HISTORY_COUNTS[1]}, "C1": history | dx, "C2": history | dx}
    status = ["PASS · Train 4,540건(재입원 1,192건), Validation 926건·631명(재입원 248건), 환자 분리 및 입원 키·라벨 검증.",
              "PASS · 물리 GPU 1, hf-xai, TabPFN seed 42·FP32. S5는 동결 원시 예측을 재사용."]
    panels = {"C1": panel}
    try:
        panels["C2"] = restrict_imaging(panel)
    except (AssertionError, KeyError, TypeError) as error:
        status.append(f"C2 구성 실패 · {type(error).__name__} · 검사 시간·결측 검증 실패.")
    else:
        status.append("PASS · C2 양쪽 분할에서 최신 검사 기록의 입원 시각 하한·예측 시각 상한·결측 인코딩 검증.")
    provenance = {
        "inputs": {path.name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                   for path in (clinical_path, structured_path)},
        "reference_sha256": sha(ref_path), "design_sha256": sha(source),
        "experiment_sha256": sha(Path(__file__)),
        "splits": list(SPLITS), "physical_gpu": 1,
    }
    predictions = {"S5": baseline}
    design = design_function(source)
    for (name, excluded), expected in zip(removals.items(), [56,57,49,49]):
        if name == "C2" and name not in panels:
            continue
        columns = [col for col in features if col not in excluded]
        assert len(columns) == expected
        predictions[name] = fit_or_resume(name, panels.get(name, panel), columns, design,
                                          cfg["model_config"], provenance)
        status.append(f"PASS · {name} {expected}열; 모델·설정·열 순서·Validation 예측 저장 검증.")
    metrics, groups, changes = evaluate(val, predictions)
    imaging = availability(panels)
    for name, frame in zip(["validation_metrics", "history_subgroups", "selection_changes", "imaging_availability"],
                           [metrics, groups, changes, imaging]):
        save_csv(OUT / (name + ".csv"), frame)
    save_json(OUT / "verification.json", status)
    write_report(metrics, groups, changes, imaging, status)
    print("최종 집계 및 codex_result.md 저장 PASS", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("동일 실험 실행 중")
        main()
