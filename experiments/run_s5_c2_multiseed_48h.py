"""Validate S5/C2 across the existing seeds and bootstrap seed 42 by patient."""
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_s5_history_48h as s5

ROOT = s5.ROOT
OUT = ROOT / "results/s5_c2_multiseed_48h_01"
OLD = ROOT / "results/multiseed_48h_01"
HISTORY = s5.OUT
SEEDS = [42, 43, 97]
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42
METRICS = ["AUROC", "AUPRC", "Brier", "LogLoss", "Precision@25", "Recall@25", "Captured@25"]
BUCKETS = ["0", "1~2", "3~5", "6+"]
HISTORY_LABEL = dict(zip(s5.HISTORY_COUNTS, ["전체 과거", "최근 365일"]))


def load_inputs(features):
    metadata = s5.KEYS + ["split", "prediction_time"]
    imaging = s5.ECG + s5.ECHO
    fields = [prefix + suffix for prefix, suffix in [
        ("ecg", "_study_id"), ("ecg", "_acquisition_time"),
        *((col, suffix) for col in s5.ECHO for suffix in ("_measurement_id", "_acquisition_time"))
    ]]
    clinical = s5.read_panel(s5.DATA / "hf_clinical_master_48h.parquet",
        metadata + ["admittime", s5.TARGET] + [col for col in features if col not in imaging])
    structured = s5.read_panel(s5.DATA / "hf_multimodal_structured_48h.parquet",
                               metadata + imaging + fields)
    panel = clinical.merge(structured, on=metadata, validate="one_to_one")
    assert len(panel) == len(clinical) and panel[s5.TARGET].isin([0, 1]).all()
    assert panel.groupby("subject_id").split.nunique().eq(1).all()
    for split, (n, positives) in s5.SPLITS.items():
        rows = panel.loc[panel.split.eq(split)]
        assert (len(rows), int(rows[s5.TARGET].sum())) == (n, positives)
    assert panel.loc[panel.split.eq("validation"), "subject_id"].nunique() == 631
    return panel


def buckets(count):
    assert np.isfinite(count).all() and (count >= 0).all() and (count % 1 == 0).all()
    return np.select([count == 0, count <= 2, count <= 5], [0, 1, 2], default=3)


def seed_metrics(y, ids, p):
    mask = s5.rank_mask(p, ids, .25)
    captured = int(y[mask].sum())
    return [s5.roc_auc_score(y, p), s5.average_precision_score(y, p),
            s5.brier_score_loss(y, p), s5.log_loss(y, p),
            captured / mask.sum(), captured / y.sum(), captured]


def old_s5_prediction(val, path, seed, recorded):
    frame = pd.read_csv(path, float_precision="round_trip").rename(columns={"risk_probability": "raw_probability"})
    assert len(frame) == len(val)
    aligned = val[s5.KEYS + [s5.TARGET]].merge(frame, on=s5.KEYS, how="left", validate="one_to_one")
    assert aligned.label.eq(aligned[s5.TARGET]).all()
    p = aligned.raw_probability.to_numpy(dtype=float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    y = val[s5.TARGET].to_numpy(dtype=int)
    ids = val.hadm_id.to_numpy()
    expected = recorded.loc[seed]
    np.testing.assert_allclose(seed_metrics(y, ids, p)[:4], expected[METRICS[:4]].to_numpy(dtype=float),
                               atol=1e-7, rtol=0)
    top20 = s5.rank_mask(p, ids, .20)
    assert np.array_equal(top20, aligned.selected_top20.to_numpy(dtype=bool))
    assert y[top20].sum() == expected["Captured@20"]
    return p


def paired_metrics(y, ids, groups, p):
    selected = s5.rank_mask(p, ids, .25)
    n_positive = y.sum()
    captured = y[selected].sum()
    values = [
        s5.roc_auc_score(y, p) if 0 < n_positive < len(y) else np.nan,
        s5.average_precision_score(y, p) if n_positive else np.nan,
        s5.brier_score_loss(y, p),
        captured / selected.sum(),
        captured / n_positive if n_positive else np.nan,
    ]
    for codes in groups:
        denominator = np.bincount(codes, weights=y, minlength=4)
        numerator = np.bincount(codes, weights=y * selected, minlength=4)
        values.extend(np.divide(numerator, denominator, out=np.full(4, np.nan), where=denominator > 0))
    return np.asarray(values)


def bootstrap(val, y, ids, groups, base, candidate):
    clusters = [np.asarray(ix) for ix in val.groupby("subject_id", sort=True).indices.values()]
    assert len(clusters) == 631
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    def paired(ix):
        args = y[ix], ids[ix], [group[ix] for group in groups]
        return paired_metrics(*args, candidate[ix]) - paired_metrics(*args, base[ix])

    point = paired(np.arange(len(y)))
    samples = []
    for _ in range(N_BOOTSTRAP):
        draws = rng.integers(0, len(clusters), size=len(clusters))
        ix = np.concatenate([clusters[i] for i in draws])
        samples.append(paired(ix))
    samples = np.asarray(samples)
    names = ["AUROC", "AUPRC", "Brier", "Precision@25", "Recall@25"] + [
        f"{label} {bucket}회 포착률" for label in HISTORY_LABEL.values() for bucket in BUCKETS]
    rows = []
    for index, name in enumerate(names):
        column = samples[:, index]
        valid = column[np.isfinite(column)]
        lower, upper = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        rows.append(dict(metric=name, C2_minus_S5=point[index], lower_95=lower, upper_95=upper,
                         valid_iterations=len(valid), excluded_iterations=N_BOOTSTRAP-len(valid)))
    return pd.DataFrame(rows)


def report(scores, summary, groups, intervals):
    scores_display = scores.round(6)
    for field in ["Precision@25", "Recall@25"]:
        scores_display[field] = scores[field].map(lambda value: f"{value:.2%}")
    summary_display = pd.DataFrame({"모델": summary.index})
    for col in METRICS:
        mean, sd = summary[col]["mean"], summary[col]["std"]
        if col in {"Precision@25", "Recall@25"}:
            summary_display[col] = [f"{m:.2%} ± {d:.2%}" for m, d in zip(mean, sd)]
        else:
            summary_display[col] = [f"{m:.4f} ± {d:.4f}" for m, d in zip(mean, sd)]
    pivot = groups.assign(rates=[f"{r:.1%} / {c:.1%}" for r, c in zip(groups.selection_rate, groups.capture_rate)])
    pivot = pivot.pivot(index=["seed", "group", "admissions", "readmissions"], columns="model",
                        values="rates").reset_index()
    parts = [
        "# S5·C2 다중 seed 재현성과 통계적 차이",
        "## Seed별 Validation 성능",
        "Train 4,540건과 Validation 926건·631명(재입원 248건)의 환자 분리, 입원 키 및 라벨 검증 PASS. S5 세 seed와 C2 seed 42를 검증 후 재사용했고, C2 seed 43·97은 물리 GPU 1에서 학습했습니다.",
        s5.markdown_table(scores_display),
        "## 평균 ± 표본 표준편차",
        s5.markdown_table(summary_display),
        "## 최근 365일 입원 횟수별 선정률 / 포착률",
        s5.markdown_table(pivot[["seed", "group", "admissions", "readmissions", "S5", "C2"]]),
        "## Seed 42 paired cluster bootstrap",
        "환자 631명을 복원추출해 중복 환자의 입원을 모두 유지했습니다. 각 반복에서 두 모델의 전체 상위 25%를 각각 다시 선정했습니다. 차이는 C2−S5이며, 구간은 percentile 95% CI입니다. 비율 차이 0.01은 1%p입니다.",
        s5.markdown_table(intervals.round(6)),
        "## 저장 경로",
        "- [실험 코드](experiments/run_s5_c2_multiseed_48h.py)\n- [설정·신규 모델·예측·집계](results/s5_c2_multiseed_48h_01)",
    ]
    s5.atomic(ROOT / "codex_result.md", lambda path: path.write_text("\n\n".join(parts) + "\n"))


def main():
    cfg = json.loads((s5.FINAL / "final_config.json").read_text())
    features = cfg["feature_order"]
    original = json.loads((ROOT / "results/structured_48h_fp32_01/run_config.json").read_text())
    old_cfg = json.loads((OLD / "run_config.json").read_text())
    assert len(set(features)) == 72 and old_cfg["feature_sets"]["S5_TabPFN"] == features
    assert original["feature_sets"]["S5"] == features
    assert old_cfg["seeds"] == SEEDS and old_cfg["fixed_patient_split"]
    assert {key: old_cfg[key] for key in ("train_n", "validation_n")} == {"train_n": 4540, "validation_n": 926}
    assert original["model_config"] == cfg["model_config"]
    assert {**old_cfg["model_config"], "inference_precision": "float32"} == cfg["model_config"]
    assert old_cfg["model_config"]["inference_precision"] in ("torch.float32", "float32")
    panel = load_inputs(features)
    val = panel.loc[panel.split.eq("validation")].reset_index(drop=True)
    c2 = s5.restrict_imaging(panel)
    c2_config = json.loads((HISTORY / "C2/config.json").read_text())
    columns = [col for col in features if not (col.startswith(("prior_", "last_prior_")) or
               col == "days_since_last_discharge" or (col.startswith("has_") and col.endswith("_prior")))]
    assert len(columns) == 49 and c2_config["features"] == columns
    assert pd.read_csv(HISTORY / "C2/feature_order.csv").feature.tolist() == columns
    assert c2_config["model_config"] == cfg["model_config"]
    provenance = c2_config["provenance"]
    assert provenance["experiment_sha256"] == s5.sha(Path(s5.__file__))
    source = ROOT / "experiments/train_structured_48h.py"
    assert provenance["design_sha256"] == s5.sha(source)
    for name, signature in provenance["inputs"].items():
        info = (s5.DATA / name).stat()
        assert signature == {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    c2_pred = HISTORY / "C2/validation_predictions.csv"
    checks = json.loads((HISTORY / "C2/complete.json").read_text())
    assert checks == {"model_sha256": s5.sha(HISTORY / "C2/model.tabpfn_fit"),
                      "predictions_sha256": s5.sha(c2_pred)}
    design = s5.design_function(source)
    from tabpfn.classifier import resolve_categorical_features_indices
    assert resolve_categorical_features_indices(design(c2.loc[c2.split.eq("train")], columns),
                                                None) == c2_config["categorical_indices"]
    frozen = s5.FINAL / "validation_reference_predictions.csv"
    assert provenance["reference_sha256"] == s5.sha(frozen)
    old_metrics = pd.read_csv(OLD / "tabpfn_seed_metrics.csv").query("model == 'S5_TabPFN'").set_index("seed")
    old_paths = {seed: OLD / f"predictions/S5_TabPFN_seed{seed}.csv" for seed in SEEDS}
    predictions = {("S5", seed): old_s5_prediction(val, path, seed, old_metrics)
                   for seed, path in old_paths.items()}
    frozen_prob, frozen_ref = s5.probability(frozen, val)
    np.testing.assert_allclose(frozen_prob, predictions["S5",42], rtol=0, atol=1e-7)
    assert np.array_equal(s5.rank_mask(frozen_prob, val.hadm_id.to_numpy(), .25),
                          frozen_ref.selected_top25.to_numpy(dtype=bool))
    predictions["S5",42] = frozen_prob
    predictions["C2",42] = s5.probability(c2_pred, val)[0]
    assert s5.rank_mask(predictions["C2",42], val.hadm_id.to_numpy(), .25).sum() == 232
    provenance = {**provenance, "multiseed_code_sha256": s5.sha(Path(__file__)),
                  "C2_seed42_config_sha256": s5.sha(HISTORY / "C2/config.json")}
    s5.save_json(OUT / "run_config.json", dict(
        seeds=SEEDS, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repeats=N_BOOTSTRAP,
        model_config=cfg["model_config"], C2_features=columns, S5_features=features,
        train_n=4540, validation_n=926, validation_patients=631, validation_positives=248,
        selection="ceil(0.25 * n), raw descending, hadm_id ascending",
        reused={str(path.relative_to(ROOT)): s5.sha(path) for path in [frozen, c2_pred, *old_paths.values()]},
        provenance=provenance))
    s5.OUT = OUT
    for seed in SEEDS[1:]:
        params = {**cfg["model_config"], "random_state": seed}
        predictions["C2", seed] = s5.fit_or_resume(f"C2_seed{seed}", c2, columns, design, params, provenance)
    y, ids = val[s5.TARGET].to_numpy(dtype=int), val.hadm_id.to_numpy()
    group_codes = [buckets(val[name].to_numpy()) for name in s5.HISTORY_COUNTS]
    recent = group_codes[1]
    scores, groups = [], []
    for model in ("S5", "C2"):
        for seed in SEEDS:
            p = predictions[model,seed]
            scores.append(dict(model=model, seed=seed, **dict(zip(METRICS, seed_metrics(y, ids, p)))))
            selected = s5.rank_mask(p, ids, .25)
            for i, name in enumerate(BUCKETS):
                mask = recent == i
                n, cases = int(mask.sum()), int(y[mask].sum())
                chosen, captured = int((mask & selected).sum()), int(y[mask & selected].sum())
                groups.append(dict(model=model, seed=seed, group=name, admissions=n, readmissions=cases,
                                   selected=chosen, captured=captured, selection_rate=chosen/n,
                                   capture_rate=captured/cases))
    scores, groups = pd.DataFrame(scores), pd.DataFrame(groups)
    summary = scores.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    intervals = bootstrap(val, y, ids, group_codes, predictions["S5",42], predictions["C2",42])
    summary_csv = summary.copy()
    summary_csv.columns = [f"{metric}_{stat}" for metric, stat in summary_csv.columns]
    for name, frame in [("seed_metrics", scores), ("seed_summary", summary_csv.reset_index()),
                        ("recent_history_subgroups", groups), ("paired_bootstrap_95ci", intervals)]:
        s5.save_csv(OUT / (name + ".csv"), frame)
    report(scores, summary, groups, intervals)
    print("다중 seed 및 paired bootstrap 집계 PASS", flush=True)


if __name__ == "__main__":
    import os

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    OUT.mkdir(exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("동일 실험 실행 중")
        main()
