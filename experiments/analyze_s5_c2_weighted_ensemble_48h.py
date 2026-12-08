"""Evaluate fixed convex S5/C2 weights using existing seed-level Validation predictions."""
import json

import numpy as np
import pandas as pd

import run_s5_c2_multiseed_48h as multi
import run_s5_history_48h as s5

ROOT = s5.ROOT
OUT = ROOT / "results/s5_c2_weighted_ensemble_48h_01"
VERIFIED = ROOT / "results/s5_c2_final_validation_48h_01"
METRICS = ["AUROC", "AUPRC", "Brier", "Precision@25", "Recall@25", "Captured@25"]
WEIGHTS = np.arange(11) / 10


def inputs():
    verified = json.loads((VERIFIED / "verification.json").read_text())
    config = verified["config"]
    assert config["seeds"] == multi.SEEDS
    for relative, digest in config["reused"].items():
        assert s5.sha(ROOT / relative) == digest
    clinical = s5.DATA / "hf_clinical_master_48h.parquet"
    info = clinical.stat()
    assert config["provenance"]["inputs"][clinical.name] == {
        "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    val = pd.read_parquet(clinical, engine="pyarrow",
        columns=s5.KEYS+[s5.TARGET,"split"]+s5.HISTORY_COUNTS, filters=[("split","=","validation")])
    assert len(val) == 926 and val.subject_id.nunique() == 631 and val[s5.TARGET].sum() == 248
    assert val.hadm_id.is_unique and val[s5.KEYS].notna().all().all()
    assert val.split.eq("validation").all() and val[s5.TARGET].isin([0,1]).all()
    recorded = pd.read_csv(multi.OLD / "tabpfn_seed_metrics.csv").query("model == 'S5_TabPFN'").set_index("seed")
    predictions = {}
    for seed in multi.SEEDS:
        old_path = multi.OLD / f"predictions/S5_TabPFN_seed{seed}.csv"
        a = multi.old_s5_prediction(val, old_path, seed, recorded)
        if seed == 42:
            frozen, ref = s5.probability(s5.FINAL / "validation_reference_predictions.csv", val)
            np.testing.assert_allclose(a,frozen,rtol=0,atol=1e-7)
            a = frozen
            assert np.array_equal(s5.rank_mask(a,val.hadm_id.to_numpy(),.25),
                                  ref.selected_top25.to_numpy(dtype=bool))
        folder = multi.HISTORY / "C2" if seed == 42 else multi.OUT / f"C2_seed{seed}"
        path = folder / "validation_predictions.csv"
        assert s5.sha(path) == verified["C2_artifacts"][str(seed)]["predictions_sha256"]
        predictions[seed] = a,s5.probability(path,val)[0]
    return val,predictions,config


def evaluate(val,predictions):
    y = val[s5.TARGET].to_numpy(dtype=int)
    ids = val.hadm_id.to_numpy()
    overall, subgroups, changes = [], [], []
    masks = {}
    for col,label in multi.HISTORY_LABEL.items():
        code = multi.buckets(val[col].to_numpy())
        masks[label] = {name:code==i for i,name in enumerate(multi.BUCKETS)}
        masks[label]["3+"] = code>=2
    for seed,(a,b) in predictions.items():
        baseline = {name:s5.rank_mask(prob,ids,.25) for name,prob in [("S5",a),("C2",b)]}
        for weight in WEIGHTS:
            p = weight*a + (1-weight)*b
            chosen = s5.rank_mask(p,ids,.25)
            assert chosen.sum() == 232
            metrics = dict(zip(multi.METRICS,multi.seed_metrics(y,ids,p)))
            overall.append(dict(seed=seed,w=weight,**{key:metrics[key] for key in METRICS}))
            for label, groups in masks.items():
                for group, mask in groups.items():
                    n, cases = int(mask.sum()), int(y[mask].sum())
                    selected, caught = int((mask & chosen).sum()), int(y[mask & chosen].sum())
                    subgroups.append(dict(seed=seed,w=weight,history=label,group=group,admissions=n,
                        readmissions=cases,selected=selected,captured=caught,
                        selection_rate=selected/n,capture_rate=caught/cases))
            for model, base in baseline.items():
                new, lost = chosen & ~base, base & ~chosen
                extra, missed = int(y[new].sum()), int(y[lost].sum())
                assert extra-missed == metrics["Captured@25"]-int(y[base].sum())
                changes.append(dict(seed=seed,w=weight,baseline=model,added_capture=extra,
                                    missed_capture=missed,net_capture=extra-missed))
    return tuple(pd.DataFrame(rows) for rows in (overall,subgroups,changes))


def aggregate(frame, keys, measures):
    out = frame.groupby(keys,sort=False)[measures].agg(["mean","std"])
    out.columns = [f"{m}_{s}" for m,s in out.columns]
    return out.reset_index()


def pareto(overall, groups):
    objectives = ["all_captured","zero_captured","repeat_captured"]
    rows = []
    for history, frame in groups.groupby("history", sort=False):
        goals = (frame.loc[frame.group.isin(["0","3+"])].pivot(index=["seed","w"],columns="group",values="captured")
                 .rename(columns={"0":"zero_captured","3+":"repeat_captured"}).reset_index())
        goals = goals.merge(overall[["seed","w","Captured@25"]],on=["seed","w"],validate="one_to_one")
        goals = goals.rename(columns={"Captured@25":"all_captured"})
        # Compare integer summed counts for the three-seed mean frontier.
        avg = goals.groupby("w",sort=True)[objectives].sum().reset_index()
        for scope, data, denom in [("세 seed 평균",avg,3)] + [
                (str(seed),frame,1) for seed,frame in goals.groupby("seed")]:
            value = data[objectives].to_numpy()
            dominates = (value[:,None,:]>=value[None,:,:]).all(axis=2) & (value[:,None,:]>value[None,:,:]).any(axis=2)
            for i, row in enumerate(data.itertuples(index=False)):
                rows.append(dict(scope=scope,history=history,w=row.w,
                    **{key:value[i,j]/denom for j,key in enumerate(objectives)},
                    nondominated=not bool(dominates[:,i].any())))
    return pd.DataFrame(rows)


def report(overall, summary, subgroups, subgroup_avg, changes, changes_avg, frontier):
    table = pd.DataFrame({"w":summary.w})
    for key in METRICS:
        fmt = ".2%" if key in ["Precision@25","Recall@25"] else (".2f" if key=="Captured@25" else ".4f")
        table[key] = [f"{a:{fmt}} ± {b:{fmt}}" for a,b in zip(summary[key+"_mean"],summary[key+"_std"])]
    subgroup = subgroup_avg.copy()
    subgroup["포착 평균 ± SD"] = [f"{a:.2f} ± {b:.2f}" for a,b in zip(subgroup.captured_mean,subgroup.captured_std)]
    recent = subgroup.loc[subgroup.history.eq("최근 365일")].pivot(index="w",columns="group",values="포착 평균 ± SD").reset_index()
    conditions = frontier.loc[frontier.nondominated].drop(columns="nondominated")
    shift = changes_avg.copy()
    shift["신규 / 누락 / 순변화"] = [f"{a:.2f} / {b:.2f} / {n:+.2f}" for a,b,n in
        zip(shift.added_capture_mean,shift.missed_capture_mean,shift.net_capture_mean)]
    shift = shift.pivot(index="w",columns="baseline",values="신규 / 누락 / 순변화").reset_index()
    parts = [
        "# S5·C2 가중 앙상블",
        "기존 seed 42·43·97의 원시 예측을 재사용했습니다. Validation 926건·631명·재입원 248건의 키와 라벨을 대조했습니다. w는 S5의 비중이며 선정은 전체 상위 25% 232건, 동률은 hadm_id 오름차순입니다.",
        "## 가중치별 전체 성능 · 세 seed 평균 ± 표본 표준편차",s5.markdown_table(table),
        "## 최근 365일 입원 횟수별 재입원 포착 건수 · 평균 ± 표본 표준편차",
        s5.markdown_table(recent[["w","0","1~2","3~5","6+","3+"]]),
        "## 기준 모델 대비 재입원 포착 변화",
        "각 셀은 신규 포착 / 누락 / 순변화의 세 seed 평균입니다.",
        s5.markdown_table(shift[["w","S5","C2"]]),
        "## Pareto 비지배 조건",
        "전체 재입원 포착, 입원 0회군 포착, 3회 이상군 포착을 동시에 최대화했습니다. 세 목표 모두 같거나 높고 하나 이상 높은 다른 가중치가 있는 조건을 제외했습니다.",
        s5.markdown_table(conditions.round(2)),
        "## 저장 경로",
        "- [분석 코드](experiments/analyze_s5_c2_weighted_ensemble_48h.py)\n- [seed별 성능·하위군 선정/포착률·기준 모델 대비 변화·Pareto 집계](results/s5_c2_weighted_ensemble_48h_01)",
    ]
    s5.atomic(ROOT/"codex_result.md",lambda path:path.write_text("\n\n".join(parts)+"\n"))


def main():
    OUT.mkdir(exist_ok=True)
    val,predictions,config = inputs()
    overall,groups,changes = evaluate(val,predictions)
    old = pd.read_csv(VERIFIED/"seed_metrics.csv")
    for weight,model in [(0,"C2"),(1,"S5")]:
        actual = overall.loc[overall.w.eq(weight)].set_index("seed")[METRICS]
        expected = old.loc[old.model.eq(model)].set_index("seed")[METRICS]
        pd.testing.assert_frame_equal(actual,expected,check_exact=False)
    summary = aggregate(overall,["w"],METRICS)
    subgroup_avg = aggregate(groups,["w","history","group"],["selected","captured","selection_rate","capture_rate"])
    changes_avg = aggregate(changes,["w","baseline"],["added_capture","missed_capture","net_capture"])
    frontier = pareto(overall,groups)
    for name,frame in [
            ("seed_metrics",overall),("weight_summary",summary),("seed_subgroups",groups),
            ("subgroup_summary",subgroup_avg),("seed_capture_changes",changes),
            ("capture_change_summary",changes_avg),("pareto",frontier)]:
        s5.save_csv(OUT/(name+".csv"),frame)
    s5.save_json(OUT/"run_config.json",dict(weights=WEIGHTS.tolist(),seeds=multi.SEEDS,validation_n=926,
        validation_patients=631,validation_positives=248,selected=232,
        split_filter="validation",rank_order=["raw_probability_desc","hadm_id_asc"],
        endpoint_metrics_verified=True,source_checksums=config["reused"]))
    report(overall,summary,groups,subgroup_avg,changes,changes_avg,frontier)
    print("앙상블 33조건 검증·집계 저장 PASS",flush=True)


if __name__ == "__main__":
    main()
