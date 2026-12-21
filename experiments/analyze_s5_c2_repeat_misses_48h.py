"""Aggregate seed 42 Validation misses in repeated-admission subgroups."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_s5_history_48h as s5

ROOT = s5.ROOT
OUT = ROOT / "results/s5_c2_repeat_misses_48h_01"
LABELS = ["양쪽 포착", "S5만 포착", "C2만 포착", "양쪽 미포착"]
CAPACITIES = [20, 25, 30, 35, 40]
HISTORY = dict(zip(s5.HISTORY_COUNTS, ["전체 과거", "최근 365일"]))


def ratio(n, d):
    return n / d if d else np.nan


def quantiles(values):
    p = pd.Series(values).dropna()
    return dict(zip(["q1", "median", "q3"], p.quantile([.25,.5,.75]).to_numpy()))


def load(validation_root=ROOT):
    final = validation_root / "results/final_s5_48h_fp32"
    data = validation_root / "data/processed"
    config = json.loads((final / "final_config.json").read_text())
    features = config["feature_order"]
    extra = s5.ECG + s5.ECHO
    def read(name, cols):
        panel = pd.read_parquet(data / name, engine="pyarrow",
            columns=s5.KEYS + ["split", "prediction_time"] + cols, filters=[("split","=","validation")])
        assert len(panel) == 926 and panel.split.eq("validation").all()
        assert panel.hadm_id.is_unique and panel[s5.KEYS].notna().all().all()
        return panel
    clinical = read("hf_clinical_master_48h.parquet",
                    ["admittime",s5.TARGET] + [col for col in features if col not in extra])
    times = ["ecg_acquisition_time"] + [col + "_acquisition_time" for col in s5.ECHO]
    ids = ["ecg_study_id"] + [col + "_measurement_id" for col in s5.ECHO]
    imaging = read("hf_multimodal_structured_48h.parquet", extra + times + ids)
    raw = clinical.merge(imaging, on=s5.KEYS + ["split","prediction_time"], validate="one_to_one")
    assert len(raw) == 926 and raw.subject_id.nunique() == 631
    assert raw[s5.TARGET].isin([0,1]).all() and raw[s5.TARGET].sum() == 248
    c2_dir = validation_root / "results/s5_history_48h_01/C2"
    c2_path = c2_dir / "validation_predictions.csv"
    assert s5.sha(c2_path) == json.loads((c2_dir / "complete.json").read_text())["predictions_sha256"]
    a, ref = s5.probability(final / "validation_reference_predictions.csv", raw)
    b, _ = s5.probability(c2_path, raw)
    ids = raw.hadm_id.to_numpy()
    assert np.array_equal(s5.rank_mask(a,ids,.25), ref.selected_top25.to_numpy(dtype=bool))
    assert raw.loc[s5.rank_mask(b,ids,.25),s5.TARGET].sum() == 95
    restricted = s5.restrict_imaging(raw)
    columns = pd.read_csv(c2_dir / "feature_order.csv").feature.tolist()
    assert len(columns) == 49
    restricted["C2_input_nan_fraction"] = restricted[columns].isna().mean(axis=1)
    semantic = restricted[columns].isna()
    for col in columns:
        if col.startswith("rx_"):
            semantic[col] |= restricted[col].eq("Unknown")
        elif col in s5.ECG[3:]:
            semantic[col] |= restricted[col].eq("no_ecg")
    restricted["C2_input_unavailable_fraction"] = semantic.mean(axis=1)
    return restricted, {"S5":a,"C2":b}


def selection_summary(y, selected, group):
    n, positives = int(group.sum()), int(y[group].sum())
    chosen = int((group & selected).sum())
    caught = int(y[group & selected].sum())
    return dict(n=n, positives=positives, observed_rate=ratio(positives,n),
                selected=chosen, selection_rate=ratio(chosen,n), captured=caught,
                missed=positives-caught, missed_rate=1-ratio(caught,positives),
                precision=ratio(caught,chosen), recall=ratio(caught,positives))


def standardized(a, b, binary=False):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    p, q = a.mean(), b.mean()
    if binary:
        variance = (p*(1-p) + q*(1-q)) / 2
    elif min(len(a),len(b)) >= 2:
        variance = (a.var(ddof=1) + b.var(ddof=1)) / 2
    else:
        return np.nan
    return (q-p)/np.sqrt(variance) if variance > 0 else (0.0 if p == q else np.nan)


def clinical_comparison(frame, groups, y, selected):
    records = []
    numeric = ["age","los_days"] + [col for col in frame if col.endswith("_last")] + s5.ECG[:3] + s5.ECHO
    numeric += ["C2_input_nan_fraction","C2_input_unavailable_fraction"]
    categorical = ["gender"] + [col for col in frame if col.startswith("rx_")] + s5.ECG[3:]
    categorical += [col for col in frame if col.startswith("has_") and col.endswith("_prior")]
    for (history, bucket), mask in groups.items():
        pos = mask & (y == 1)
        a, b = frame.loc[pos & selected], frame.loc[pos & ~selected]
        for col in numeric + categorical:
            x, z = a[col], b[col]
            is_numeric = col in numeric
            missing_labels = ["Unknown","no_ecg"]
            ax = x.isna() if is_numeric else x.isna() | x.isin(missing_labels)
            bz = z.isna() if is_numeric else z.isna() | z.isin(missing_labels)
            common = dict(history=history,group=bucket,feature=col,captured_n=len(a),missed_n=len(b),
                          captured_missing=float(ax.mean()),missed_missing=float(bz.mean()),
                          missing_SMD=standardized(ax,bz,binary=True))
            if is_numeric:
                records.append(dict(**common,level="수치형", SMD=standardized(x.dropna(),z.dropna()),
                                    **{"captured_"+k:v for k,v in quantiles(x).items()},
                                    **{"missed_"+k:v for k,v in quantiles(z).items()}))
            else:
                # Include missing/status levels in the denominator and report missingness separately.
                x, z = x.astype("string").fillna("(NaN)"), z.astype("string").fillna("(NaN)")
                for level in sorted(set(x) | set(z)):
                    ax, bz = x.eq(level), z.eq(level)
                    records.append(dict(**common, level=level,SMD=standardized(ax,bz,binary=True),
                                        captured_proportion=float(ax.mean()),missed_proportion=float(bz.mean())))
    return pd.DataFrame(records)


def analyze(frame, probs):
    ids = frame.hadm_id.to_numpy()
    y = frame[s5.TARGET].to_numpy(dtype=int)
    groups = {}
    for column, label in HISTORY.items():
        count = frame[column].to_numpy()
        assert np.isfinite(count).all() and (count >= 0).all() and (count % 1 == 0).all()
        groups.update({(label,"3~5회"):(count>=3)&(count<=5),
                       (label,"6회 이상"):count>=6,(label,"3회 이상"):count>=3})
    ranks = {}
    for name, p in probs.items():
        rank = np.empty(len(p),dtype=int)
        rank[np.lexsort((ids,-p))] = np.arange(1,len(p)+1)
        ranks[name] = rank
    sel = {name:rank<=math.ceil(len(y)*.25) for name,rank in ranks.items()}
    both, a, b, neither = sel["S5"]&sel["C2"],sel["S5"]&~sel["C2"],~sel["S5"]&sel["C2"],~sel["S5"]&~sel["C2"]
    summary, cross, distance, capacities = [], [], [], []
    cuts = [25,30,40,50,75,100]
    intervals = ["25~30%","30~40%","40~50%","50~75%","하위 25%"]
    for (history,bucket), group in groups.items():
        for model,p in probs.items():
            summary.append(dict(history=history,group=bucket,model=model,
                **selection_summary(y,sel[model],group),mean_probability=float(p[group].mean()),
                AUROC=s5.roc_auc_score(y[group],p[group]),AUPRC=s5.average_precision_score(y[group],p[group])))
        for label, category in zip(LABELS,[both,a,b,neither]):
            positive = category & group & (y==1)
            row = dict(history=history,group=bucket,capture=label,n=int(positive.sum()),
                       fraction_of_readmissions=ratio(int(positive.sum()),int(y[group].sum())))
            for model,p in probs.items():
                row.update({f"{model}_{key}":value for key,value in quantiles(p[positive]).items()})
                row.update({f"{model}_rank_{key}":value
                    for key,value in quantiles(100*ranks[model][positive]/len(y)).items()})
            cross.append(row)
        s5_only = a & group & (y==1)
        distance.append(dict(history=history,group=bucket,n=int(s5_only.sum()),**{
            label:int((s5_only & (ranks["C2"]>math.ceil(len(y)*lo/100)) &
                       (ranks["C2"]<=math.ceil(len(y)*hi/100))).sum())
            for label,lo,hi in zip(intervals,cuts,cuts[1:])}))
        assert sum(distance[-1][key] for key in intervals) == distance[-1]["n"]
    for pct in CAPACITIES:
        for model,rank in ranks.items():
            selected = rank <= math.ceil(len(y)*pct/100)
            for (history,bucket),group in {("전체 Validation","전체"):np.ones(len(y),bool),**groups}.items():
                capacities.append(dict(capacity=pct,model=model,history=history,group=bucket,
                                       **selection_summary(y,selected,group)))
    clinical = clinical_comparison(frame,groups,y,sel["C2"])
    return dict(subgroup_summary=pd.DataFrame(summary),capture_patterns=pd.DataFrame(cross),
                C2_rank_bands_for_S5_only=pd.DataFrame(distance),clinical_characteristics=clinical,
                capacity_comparison=pd.DataFrame(capacities))


def report(results):
    summary = results["subgroup_summary"].copy()
    for col in ["observed_rate","selection_rate","recall","missed_rate","mean_probability"]:
        summary[col] = summary[col].map(lambda x:f"{x:.1%}")
    summary = summary[["history","group","model","n","positives","observed_rate","selected","selection_rate",
        "captured","recall","missed","missed_rate","AUROC","AUPRC","mean_probability"]].round(4)
    cross = results["capture_patterns"].copy()
    cross["비율"] = cross.fraction_of_readmissions.map(lambda x:f"{x:.1%}")
    for model in ("S5","C2"):
        for kind in ("","rank_"):
            keys = [f"{model}_{kind}{key}" for key in ("median","q1","q3")]
            pattern = ".1f" if kind else ".1%"
            cross[model + (" 순위" if kind else " 확률")] = [
                f"{m:{pattern}} [{a:{pattern}}, {b:{pattern}}]" if pd.notna(m) else "—"
                for m,a,b in cross[keys].itertuples(index=False,name=None)]
    cross = cross[["history","group","capture","n","비율","S5 확률","C2 확률","S5 순위","C2 순위"]]
    clinical = results["clinical_characteristics"]
    clinical = clinical.loc[clinical.group.eq("3회 이상") & clinical.SMD.notna()].copy()
    clinical["abs_SMD"] = clinical.SMD.abs()
    clinical = (clinical.sort_values("abs_SMD",ascending=False).drop_duplicates(["history","feature"])
                .groupby("history", sort=False).head(6))
    def render(row, side):
        if row.level == "수치형":
            return f"{row[side+'_median']:.3g} [{row[side+'_q1']:.3g}, {row[side+'_q3']:.3g}]"
        return f"{row[side+'_proportion']:.1%}"
    clinical["포착"] = clinical.apply(render,axis=1,side="captured")
    clinical["미포착"] = clinical.apply(render,axis=1,side="missed")
    for col in ["captured_missing","missed_missing"]:
        clinical[col] = clinical[col].map(lambda x:f"{x:.1%}")
    clinical = clinical[["history","feature","level","포착","미포착","SMD","captured_missing","missed_missing"]].round(3)
    caps = results["capacity_comparison"].copy()
    caps["선정 / 포착 / 정밀도 / 재현율"] = [
        f"{r.selected} / {r.captured} / {r.precision:.1%} / {r.recall:.1%}" for r in caps.itertuples()]
    pivot = caps.pivot(index=["history","group","capacity"],columns="model",
                       values="선정 / 포착 / 정밀도 / 재현율").reset_index()
    parts = ["# 반복 입원 환자의 재입원 미포착 분석",
        "Validation 926건·631명·재입원 248건의 S5·C2 seed 42 키와 라벨 일치를 확인했습니다. 하위군 선정에는 전체 Validation 순위를 적용했습니다.",
        "## 상위 25% 하위군 성능", s5.markdown_table(summary),
        "## 재입원 포착 유형별 확률과 위험 순위",
        "중앙값 [Q1, Q3]입니다. 순위 백분위수는 전체 위험 1위부터의 위치이며, 낮을수록 위험 순위가 높습니다.",
        s5.markdown_table(cross),
        "## S5만 포착한 재입원의 C2 위험 순위 구간",
        "경계마다 전체 건수에 해당 비율을 곱해 올림했습니다.",
        s5.markdown_table(results["C2_rank_bands_for_S5_only"]),
        "## C2 포착·미포착의 임상 특성",
        "3회 이상 통합군에서 변수별 절대 SMD가 큰 6개를 표시했습니다. SMD 부호는 미포착−포착입니다. 수치형은 관측값의 중앙값 [Q1, Q3], 범주형은 해당 수준의 비율입니다. ECG·Echo는 C2와 동일한 현재 입원 시점 제한을 적용했습니다. 임상 특성 전체 집계에는 각 군의 결측률 및 결측 자체의 SMD도 포함됩니다.",
        s5.markdown_table(clinical),
        "## 전체 관리 용량별 성능",
        "각 모델 열은 선정 / 포착 / 정밀도 / 재현율입니다.", s5.markdown_table(pivot),
        "## 저장 경로",
        "- [분석 코드](experiments/analyze_s5_c2_repeat_misses_48h.py)\n- [집계 CSV](results/s5_c2_repeat_misses_48h_01)",
    ]
    s5.atomic(ROOT/"codex_result.md",lambda path:path.write_text("\n\n".join(parts)+"\n"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    frame, probs = load()
    results = analyze(frame,probs)
    for name, table in results.items():
        s5.save_csv(OUT/(name+".csv"),table)
    s5.save_json(OUT/"run_config.json",dict(split="validation",n=926,patients=631,positives=248,
        seed=42,capacities=CAPACITIES,sort=["raw_probability_desc","hadm_id_asc"],
        rank_percentile="rank / validation_n * 100", clinical_SMD_direction="missed_minus_captured",
        subgroup_selection="global_validation_ranking"))
    report(results)
    print("Validation 반복 입원 미포착 분석 저장 PASS",flush=True)
