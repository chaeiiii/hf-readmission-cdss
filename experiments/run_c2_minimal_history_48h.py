"""Train and compare single-feature admission history additions to C2."""
import fcntl
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tabpfn.classifier import resolve_categorical_features_indices
from tabpfn.model_loading import load_fitted_tabpfn_model

import analyze_s5_c2_weighted_ensemble_48h as ensemble
import run_s5_c2_multiseed_48h as multi
import run_s5_history_48h as s5

ROOT = s5.ROOT
OUT = ROOT / "results/c2_minimal_history_48h_01"
N = "prior_admission_count_365d"
SPECS = {
    "F1": (N, "numerical"),
    "F2": ("prior_admission_count_365d_capped3", "numerical"),
    "F3": ("prior_admission_count_365d_ge3", "categorical"),
    "F4": ("prior_admission_count_365d_ge6", "categorical"),
    "F5": ("prior_admission_count_365d_band", "categorical"),
}
REFERENCE = "S5 40% + C2 60%"


def make_variant(panel, base, model, design):
    n = panel[N]
    assert n.notna().all() and n.ge(0).all() and n.mod(1).eq(0).all()
    col, _ = SPECS[model]
    x = panel.copy()
    if model == "F1":
        x[col] = n.astype("float64")
        assert np.array_equal(x[col], n)
    elif model == "F2":
        x[col] = n.clip(upper=3).astype("float64")
        assert x.loc[n.lt(3), col].eq(n[n.lt(3)]).all() and x.loc[n.ge(3), col].eq(3).all()
    elif model in {"F3", "F4"}:
        cut = 3 if model == "F3" else 6
        x[col] = n.ge(cut).astype("int8")
        assert x.loc[n.lt(cut), col].eq(0).all() and x.loc[n.ge(cut), col].eq(1).all()
    else:
        x[col] = pd.Categorical(np.select([n.lt(3), n.lt(6)], [0,1], default=2), categories=[0,1,2])
        for level, mask in enumerate([n.lt(3),n.between(3,5),n.ge(6)]):
            assert x.loc[mask, col].eq(level).all()
    features = base+[col]
    assert len(set(features)) == 50 and not any(c.startswith("has_") and c.endswith("_prior") for c in features)
    assert not any(c.startswith(("prior_","last_prior_")) or c == "days_since_last_discharge" for c in base)
    assert (N in features) == (model == "F1")
    distribution = []
    for split in s5.SPLITS:
        frame = x.loc[x.split.eq(split)]
        matrix = design(frame, features)
        assert matrix.columns.tolist() == features and matrix[col].notna().all()
        pd.testing.assert_frame_equal(matrix[base],design(panel.loc[panel.split.eq(split)],base))
        indices = resolve_categorical_features_indices(matrix,None)
        assert (49 in (indices or [])) == (model == "F5")
        if model in {"F2","F3","F4","F5"}:
            assert set(matrix[col].unique()) == set(range({"F2":4,"F3":2,"F4":2,"F5":3}[model]))
        distribution.extend(dict(model=model,split=split,value=int(value),n=int(count)) for value,count in
                            matrix[col].value_counts().sort_index().items())
    return x,features,distribution


def verify_model(folder, col, modality, seed, expected_indices):
    model = load_fitted_tabpfn_model(folder/"model.tabpfn_fit",device="cuda:0")
    schema = model.inferred_feature_schema_.features
    assert model.n_features_in_ == 50 and model.feature_names_in_[-1] == col
    assert model.random_state == seed and model.inference_precision == s5.torch.float32
    assert model.categorical_features_indices_ == expected_indices
    assert schema[-1].modality.name.lower() == modality, schema[-1].modality.name
    del model
    gc.collect()
    s5.torch.cuda.empty_cache()


def compare(val,predictions):
    y = val[s5.TARGET].to_numpy(dtype=int)
    ids = val.hadm_id.to_numpy()
    groups = {}
    for col,label in multi.HISTORY_LABEL.items():
        code = multi.buckets(val[col].to_numpy())
        groups[label] = {name:code==i for i,name in enumerate(multi.BUCKETS)}
        if col == N:
            groups[label]["3+"] = code>=2
    scores, subgroup, changes = [], [], []
    for (name,seed),p in predictions.items():
        chosen = s5.rank_mask(p,ids,.25)
        assert chosen.sum() == 232
        scores.append(dict(model=name,seed=seed,selected=232,
                           **dict(zip(multi.METRICS,multi.seed_metrics(y,ids,p)))))
        for label,masks in groups.items():
            for bucket,mask in masks.items():
                n, cases = int(mask.sum()),int(y[mask].sum())
                selected, caught = int((chosen&mask).sum()),int(y[chosen&mask].sum())
                subgroup.append(dict(model=name,seed=seed,history=label,group=bucket,n=n,
                    readmissions=cases,observed_rate=cases/n,mean_probability=float(p[mask].mean()),
                    selected=selected,captured=caught,selection_rate=selected/n,capture_rate=caught/cases))
        for base in ["S5","C2"]:
            base_mask = s5.rank_mask(predictions[base,seed],ids,.25)
            new, lost = int(y[chosen&~base_mask].sum()),int(y[base_mask&~chosen].sum())
            changes.append(dict(model=name,seed=seed,baseline=base,added_capture=new,missed_capture=lost,net_capture=new-lost))
    return tuple(pd.DataFrame(rows) for rows in (scores,subgroup,changes))


def candidates(scores,subgroups):
    recent = subgroups.loc[subgroups.history.eq("최근 365일") & subgroups.group.isin(["0","3+"])]
    goals = (recent.pivot(index=["model","seed"],columns="group",values="captured")
             .rename(columns={"0":"zero","3+":"repeat"}).reset_index())
    goals = goals.merge(scores[["model","seed","Captured@25"]],on=["model","seed"],validate="one_to_one")
    goals = goals.rename(columns={"Captured@25":"overall"})
    columns = ["overall","zero","repeat"]
    rows = []
    for scope,group,divisor in [("평균",goals.groupby("model",sort=False)[columns].sum().reset_index(),3)] + [
            (str(seed),frame,1) for seed,frame in goals.groupby("seed")]:
        values = group[columns].to_numpy()
        dom = (values[:,None,:]>=values[None,:,:]).all(2) & (values[:,None,:]>values[None,:,:]).any(2)
        for i,model in enumerate(group.model):
            rows.append(dict(scope=scope,model=model,**dict(zip(columns,values[i]/divisor)),
                             nondominated=not bool(dom[:,i].any())))
    return pd.DataFrame(rows)


def write_report(summary, groups, frontier, changes):
    table = pd.DataFrame({"모델":summary.model})
    for metric in multi.METRICS:
        fmt = ".2%" if metric in ["Precision@25","Recall@25"] else (".2f" if metric=="Captured@25" else ".4f")
        table[metric] = [f"{m:{fmt}} ± {d:{fmt}}" for m,d in zip(summary[metric+"_mean"],summary[metric+"_std"])]
    table.insert(1,"선정@25",232)
    group = groups.loc[groups.history.eq("최근 365일")]
    recent = group.pivot(index="model",columns="group",values="captured_mean").reindex(summary.model).reset_index()
    options = frontier.loc[frontier.scope.eq("평균") & frontier.nondominated].drop(columns=["scope","nondominated"])
    shifts = changes.assign(diff=[f"{a:.2f} / {b:.2f}" for a,b in
                                  zip(changes.added_capture_mean,changes.missed_capture_mean)])
    shifts = shifts.pivot(index="model",columns="baseline",values="diff").reindex(summary.model).reset_index()
    parts = ["# C2 최소 입원 이력 추가 실험",
        "## 평균 성능",
        "Train 4,540건·Validation 926건(631명, 재입원 248건), 환자 분리, 키·라벨, 50열과 변환값을 확인했습니다. 물리 GPU 1·FP32·seed 42/43/97을 적용했습니다. 값은 평균 ± 표본 표준편차입니다.",
        s5.markdown_table(table),
        "## 최근 365일 입원 횟수별 평균 포착",
        s5.markdown_table(recent[["model","0","1~2","3~5","6+","3+"]].round(2)),
        "## 평균 Pareto 비지배 후보",
        "전체 포착, 최근 365일 0회 포착 및 3회 이상 포착을 모두 최대화했습니다.",
        s5.markdown_table(options.round(2)),
        "## S5·C2 대비 평균 신규 포착 / 누락",s5.markdown_table(shifts),
        "## 검증 및 저장 경로",
        "F1/F2 수치형, F3/F4 이진 정수 입력, F5 3수준 범주형을 확인했습니다. TabPFN은 이진 입력을 내부 범주형으로 감지했습니다. 기존 C2 49열은 값과 순서를 유지했습니다.",
        "- [실험 코드](experiments/run_c2_minimal_history_48h.py)\n- [모델·설정·예측·집계](results/c2_minimal_history_48h_01)",
    ]
    s5.atomic(ROOT/"codex_result.md",lambda path:path.write_text("\n\n".join(parts)+"\n"))


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert s5.torch.cuda.device_count() == 1 and s5.torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090"
    val,existing,verified = ensemble.inputs()
    cfg = json.loads((s5.FINAL/"final_config.json").read_text())
    assert verified["model_config"] == cfg["model_config"]
    c2_cols = verified["C2_features"]
    assert len(c2_cols) == 49
    source = ROOT/"experiments/train_structured_48h.py"
    assert s5.sha(source) == verified["provenance"]["design_sha256"]
    assert s5.sha(Path(s5.__file__)) == verified["provenance"]["experiment_sha256"]
    for name, signature in verified["provenance"]["inputs"].items():
        info = (s5.DATA/name).stat()
        assert signature == {"bytes":info.st_size,"mtime_ns":info.st_mtime_ns}
    panel = s5.restrict_imaging(multi.load_inputs(cfg["feature_order"]))
    v = panel.loc[panel.split.eq("validation")]
    assert v[s5.KEYS+[s5.TARGET]].reset_index(drop=True).equals(val[s5.KEYS+[s5.TARGET]].reset_index(drop=True))
    design = s5.design_function(source)
    predictions = {}
    for name in ["S5","C2",REFERENCE]:
        for seed,(a,b) in existing.items():
            predictions[name,seed] = {"S5":a,"C2":b,REFERENCE:.4*a+.6*b}[name]
    s5.OUT = OUT
    records, checks = [], []
    provenance = {**verified["provenance"],"minimal_history_code_sha256":s5.sha(Path(__file__))}
    s5.save_json(OUT/"run_config.json",dict(seeds=multi.SEEDS, model_config=cfg["model_config"],
        physical_gpu=1, base_features=c2_cols, feature_specs=SPECS, train_n=4540,validation_n=926,
        validation_positives=248, split_filter=["train","validation"],provenance=provenance))
    for name in SPECS:
        prepared,columns,distribution = make_variant(panel,c2_cols,name,design)
        records.extend(distribution)
        intended = resolve_categorical_features_indices(design(prepared.loc[prepared.split.eq("train")],columns),None)
        for seed in multi.SEEDS:
            label = f"{name}_seed{seed}"
            params = {**cfg["model_config"],"random_state":seed}
            predictions[name,seed] = s5.fit_or_resume(label,prepared,columns,design,params,provenance)
            col,modality = SPECS[name]
            verify_model(OUT/label,col,modality,seed,intended)
            checks.append(dict(model=name,seed=seed,features=50,feature=col,modality=modality,
                               declared_categorical_indices=intended,status="PASS"))
            s5.save_json(OUT/"model_verification.json",checks)
    scores,groups,changes = compare(val,predictions)
    summary = ensemble.aggregate(scores,["model"],multi.METRICS)
    group_summary = ensemble.aggregate(groups,["model","history","group"],
        ["observed_rate","mean_probability","selected","captured","selection_rate","capture_rate"])
    change_summary = ensemble.aggregate(changes,["model","baseline"],["added_capture","missed_capture","net_capture"])
    frontier = candidates(scores,groups)
    for name,frame in [("seed_metrics",scores),("model_summary",summary),("seed_subgroups",groups),
                       ("subgroup_summary",group_summary),("seed_capture_changes",changes),
                       ("capture_change_summary",change_summary),("pareto",frontier),
                       ("transformed_value_counts",pd.DataFrame(records))]:
        s5.save_csv(OUT/(name+".csv"),frame)
    write_report(summary,group_summary,frontier,change_summary)
    print("F1~F5 15개 조합 및 최종 집계 검증 PASS",flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("동일 실험 실행 중")
        main()
