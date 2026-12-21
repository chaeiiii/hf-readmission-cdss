"""Cross-fit Platt calibration and compare S5/C2 policies on Validation only."""
import json
import math

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

import run_s5_history_48h as s5
from run_s5_c2_multiseed_48h import BUCKETS, HISTORY_LABEL, buckets

ROOT = s5.ROOT
OUT = ROOT / "results/s5_c2_calibration_48h_01"
FIXED = (.25, .30, .35, .40)
FOLD_POLICY = "개별 · fold 임계값"
BATCH_POLICY = "배치 · 원시 확률 상위 25%"
EPS = 1e-6
EDGES = np.linspace(0, 1, 11)


def logit(p):
    clipped = np.clip(p, EPS, 1 - EPS)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def platt(p, y):
    reg = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000)
    reg.fit(logit(p), y)
    assert reg.classes_.tolist() == [0, 1] and reg.coef_[0, 0] > 0
    return reg


def midpoint(p, ids):
    rank = np.lexsort((ids, -p))
    cut = math.ceil(len(p) * .25)
    upper, lower = map(float, p[rank[[cut - 1, cut]]])
    threshold = lower + (upper - lower) / 2
    matches = np.array_equal(p >= threshold, s5.rank_mask(p, ids, .25))
    return threshold, upper, lower, matches


def policy_metrics(y, selected):
    tp = int(y[selected].sum())
    fp = int(selected.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    return dict(selected=int(selected.sum()), selection_rate=selected.mean(), captured=tp,
                precision=tp/(tp+fp) if tp+fp else np.nan, recall=tp/(tp+fn) if tp+fn else np.nan,
                specificity=tn/(tn+fp) if tn+fp else np.nan,
                F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)


def probability_metrics(model, name, y, p):
    indices = np.digitize(p, EDGES[1:-1])
    rows = []
    ece = 0.0
    for ix in range(len(EDGES)-1):
        selected = indices == ix
        n = int(selected.sum())
        mean = float(p[selected].mean()) if n else np.nan
        rate = float(y[selected].mean()) if n else np.nan
        if n:
            ece += n / len(y) * abs(mean - rate)
        rows.append(dict(model=model, probability=name, left=EDGES[ix], right=EDGES[ix+1],
                         n=n, mean_prediction=mean, observed_rate=rate))
    evaluation = LogisticRegression(C=1e8, solver="lbfgs", max_iter=1000).fit(logit(p), y)
    return dict(model=model, probability=name, AUROC=s5.roc_auc_score(y,p),
                AUPRC=s5.average_precision_score(y,p), Brier=s5.brier_score_loss(y,p),
                LogLoss=s5.log_loss(y,p), ECE=ece, intercept=float(evaluation.intercept_[0]),
                slope=float(evaluation.coef_[0,0])), rows


def cross_fit(model, p, y, subjects, ids, folds):
    oof = np.full(len(p), np.nan)
    thresholds = np.full(len(p), np.nan)
    details = []
    for fold, (tr, va) in enumerate(folds, 1):
        assert not np.intersect1d(subjects[tr], subjects[va]).size
        assert set(y[tr]) == set(y[va]) == {0,1}
        reg = platt(p[tr], y[tr])
        fitted = reg.predict_proba(logit(p[tr]))[:,1]
        threshold, upper, lower, matches = midpoint(fitted, ids[tr])
        oof[va] = reg.predict_proba(logit(p[va]))[:,1]
        thresholds[va] = threshold
        details.append(dict(model=model, fold=fold, fit_n=len(tr), heldout_n=len(va),
                            heldout_patients=len(np.unique(subjects[va])),
                            heldout_positives=int(y[va].sum()), threshold=threshold,
                            last_selected=upper, first_excluded=lower, exact_training_top25=matches,
                            training_target_selected=math.ceil(len(tr)*.25),
                            training_actual_selected=int((fitted >= threshold).sum()),
                            intercept=float(reg.intercept_[0]), slope=float(reg.coef_[0,0])))
    assert np.isfinite(oof).all() and np.isfinite(thresholds).all()
    return oof, thresholds, details


def reliability_plot(reliability):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True, layout="constrained")
    for ax, model in zip(axes, ["S5", "C2"]):
        ax.plot([0,1], [0,1], color="0.5", linestyle="--", linewidth=1)
        for label, color in [("Raw", "#185ea8"), ("OOF Platt", "#a13a24")]:
            frame = reliability.loc[reliability.model.eq(model) & reliability.probability.eq(label)]
            frame = frame.loc[frame.n.gt(0)]
            ax.plot(frame.mean_prediction, frame.observed_rate, marker="o", label=label, color=color)
        ax.set(xlim=(0,1), ylim=(0,1), xlabel="Mean predicted probability", title=model,
               xticks=np.linspace(0,1,6), yticks=np.linspace(0,1,6), aspect="equal")
        ax.grid(alpha=.25)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Observed readmission rate")
    s5.atomic(OUT / "reliability.png", lambda path: fig.savefig(path, format="png", dpi=180))
    plt.close(fig)


def report(metrics, policies, groups, candidate):
    pol = policies.copy()
    for col in ["selection_rate","precision","recall","specificity","F1"]:
        pol[col] = pol[col].map(lambda x: f"{x:.2%}")
    table = groups.loc[groups.policy.isin([BATCH_POLICY, FOLD_POLICY])].copy()
    table["rates"] = [f"{s:.1%} / {r:.1%}" for s,r in zip(table.selection_rate,table.recall)]
    table["series"] = table.model + " · " + table.policy.map({BATCH_POLICY:"배치",FOLD_POLICY:"개별"})
    keys = ["history","group","n","raw_S5","oof_S5","raw_C2","oof_C2","observed_rate"]
    for col in keys[3:]:
        table[col] = table[col].map(lambda x:f"{x:.2%}")
    table = table.pivot(index=keys, columns="series", values="rates").reset_index()
    lines = [
        "# S5·C2 확률 보정과 운영 임계값",
        "Validation 926건·631명·재입원 248건의 두 모델 키와 라벨이 일치했습니다. 동일한 환자 단위 5-fold를 사용했고, 각 입원의 보정 확률과 학습군 임계값은 해당 환자를 제외한 4개 fold에서 산출했습니다.",
        "## 보정 전후 성능", s5.markdown_table(metrics.round(6)),
        "ECE는 두 모델과 두 확률에 동일한 0.1 폭 구간 10개를 적용했습니다.",
        "## 운영 정책 비교",
        "배치는 원시 확률 상위 25%를 올림하여 선정하고 동률은 hadm_id 오름차순으로 처리했습니다. 개별 정책은 OOF 보정 확률에 해당 fold에서 학습한 임계값 또는 표의 참고 고정값을 적용했습니다.",
        s5.markdown_table(pol),
        "## 입원 이력 하위군",
        "모델별 배치·개별 열은 선정률 / 포착률입니다. 예측률은 원시 및 OOF 보정 확률의 하위군 평균입니다.",
        s5.markdown_table(table),
        "## C2 운영 후보 · 전체 Validation 적합",
        f"- 보정 확률 ≥ `{candidate['threshold']:.16g}`. 경계 양쪽 보정 확률은 `{candidate['last_selected']:.16g}`, `{candidate['first_excluded']:.16g}`입니다.",
        f"- {candidate['selected']}건 선정, {candidate['captured']}건 포착. 보정 확률 상위 25% 명단 및 원시 확률 배치 명단과 일치했습니다.",
        "- [보정기와 설정](results/s5_c2_calibration_48h_01)\n- [Reliability diagram](results/s5_c2_calibration_48h_01/reliability.png)\n- [실험 코드](experiments/compare_s5_c2_calibration_48h.py)",
    ]
    s5.atomic(ROOT / "codex_result.md", lambda path: path.write_text("\n\n".join(lines) + "\n"))


def main():
    config = json.loads((s5.FINAL / "final_config.json").read_text())
    assert config["calibration_epsilon"] == EPS
    keys = s5.KEYS
    target = s5.TARGET
    val = pd.read_parquet(s5.DATA / "hf_clinical_master_48h.parquet", engine="pyarrow",
        columns=keys + [target, "split"] + s5.HISTORY_COUNTS, filters=[("split", "=", "validation")])
    assert len(val) == 926 and val.subject_id.nunique() == 631 and val[target].sum() == 248
    assert val.hadm_id.is_unique and val[keys].notna().all().all()
    assert val.split.eq("validation").all() and val[target].isin([0,1]).all()
    s5_path = s5.FINAL / "validation_reference_predictions.csv"
    c2_folder = ROOT / "results/s5_history_48h_01/C2"
    c2_path = c2_folder / "validation_predictions.csv"
    assert json.loads((c2_folder / "complete.json").read_text())["predictions_sha256"] == s5.sha(c2_path)
    # Preserve the row order used by the existing S5 calibration CV.
    ordered = pd.read_csv(s5_path, usecols=keys)
    val = ordered.merge(val, on=keys, validate="one_to_one")
    assert len(val) == 926
    base, base_ref = s5.probability(s5_path, val)
    c2, _ = s5.probability(c2_path, val)
    y, ids, subjects = val[target].to_numpy(dtype=int), val.hadm_id.to_numpy(), val.subject_id.to_numpy()
    assert np.array_equal(s5.rank_mask(base, ids, .25), base_ref.selected_top25.to_numpy(dtype=bool))

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(cv.split(base.reshape(-1,1), y, subjects))
    fold_id = np.zeros(len(val), dtype=int)
    for fold, (_, va) in enumerate(folds, 1):
        assert not fold_id[va].any()
        fold_id[va] = fold
    assert fold_id.min() == 1 and pd.Series(fold_id).groupby(subjects).nunique().eq(1).all()
    code = {label: buckets(val[column].to_numpy()) for column,label in HISTORY_LABEL.items()}

    metrics, reliability, policies, subgroups, fold_details, row_outputs = [], [], [], [], [], []
    model_probs = {}
    for model, raw in [("S5", base), ("C2", c2)]:
        oof, threshold, details = cross_fit(model, raw, y, subjects, ids, folds)
        fold_details.extend(details)
        model_probs[model] = raw, oof
        for name, p in [("Raw",raw), ("OOF Platt",oof)]:
            row, curve = probability_metrics(model, name, y, p)
            metrics.append(row)
            reliability.extend(curve)
        selections = {BATCH_POLICY:s5.rank_mask(raw, ids, .25), FOLD_POLICY:oof >= threshold,
                      **{f"개별 · {cut:.2f}":oof >= cut for cut in FIXED}}
        row_output = val[keys].assign(model=model, label=y, fold=fold_id, raw_probability=raw,
                                      oof_probability=oof, fold_threshold=threshold,
                                      selected_batch25=selections[BATCH_POLICY],
                                      selected_fold_threshold=selections[FOLD_POLICY])
        row_outputs.append(row_output)
        for label, selected in selections.items():
            policies.append(dict(model=model,policy=label,**policy_metrics(y,selected)))
            for history, codes in code.items():
                for index, bucket in enumerate(BUCKETS):
                    group = codes == index
                    subgroups.append(dict(model=model, policy=label, history=history, group=bucket,
                        n=int(group.sum()), positives=int(y[group].sum()), observed_rate=float(y[group].mean()),
                        raw_mean=float(raw[group].mean()), oof_mean=float(oof[group].mean()),
                        **policy_metrics(y[group], selected[group])))
    for row in subgroups:
        group = code[row["history"]] == BUCKETS.index(row["group"])
        for model, (raw, oof) in model_probs.items():
            row[f"raw_{model}"] = float(raw[group].mean())
            row[f"oof_{model}"] = float(oof[group].mean())

    reg = platt(c2, y)
    fitted = reg.predict_proba(logit(c2))[:,1]
    threshold, upper, lower, matches = midpoint(fitted, ids)
    selection = fitted >= threshold
    assert matches and upper > threshold > lower and np.array_equal(selection, s5.rank_mask(c2,ids,.25))
    candidate = dict(model="C2", seed=42, features=49, fit_split="full_validation",
        epsilon=EPS, threshold=threshold, operator=">=", last_selected=upper, first_excluded=lower,
        ranking_tie_breaker="hadm_id_ascending", exact_top25_match=True,
        intercept=float(reg.intercept_[0]), slope=float(reg.coef_[0,0]), **policy_metrics(y, selection))
    s5.atomic(OUT / "C2_platt_calibrator.joblib",
              lambda temp: joblib.dump({"calibrator":reg, "epsilon":EPS},temp))
    restored = joblib.load(OUT / "C2_platt_calibrator.joblib")
    assert np.array_equal(restored["calibrator"].predict_proba(logit(c2))[:,1], fitted)
    s5.save_json(OUT / "C2_operating_candidate.json", candidate)
    s5.save_json(OUT / "run_config.json", dict(validation_n=926, patients=631, positives=248,
        fold_count=5, shuffle=True, seed=42, estimator=dict(C="inf", solver="lbfgs", max_iter=2000),
        epsilon=EPS, ECE_edges=EDGES.tolist(), fixed_thresholds=FIXED, S5_sha256=s5.sha(s5_path),
        C2_sha256=s5.sha(c2_path), frozen_S5_threshold=config["individual_selection"]["threshold"]))
    metrics, reliability, policies, subgroups, fold_details = map(pd.DataFrame,
        (metrics,reliability,policies,subgroups,fold_details))
    full = val[keys].assign(label=y, raw_probability=c2, fitted_probability=fitted, selected=selection)
    for name, frame in [("probability_metrics",metrics), ("reliability_bins",reliability),
                        ("policy_metrics",policies), ("history_subgroups",subgroups),
                        ("fold_thresholds",fold_details), ("oof_predictions",pd.concat(row_outputs)),
                        ("C2_full_validation_fit",full)]:
        s5.save_csv(OUT / (name+".csv"), frame)
    reliability_plot(reliability)
    report(metrics,policies,subgroups,candidate)
    print("OOF 보정·임계값·C2 운영 후보 저장 PASS", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
