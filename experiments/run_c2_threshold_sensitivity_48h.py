"""Sensitivity of the single binary 365-day admission-history threshold."""
import fcntl
import json
import os
from pathlib import Path

import pandas as pd

import analyze_s5_c2_weighted_ensemble_48h as ensemble
import run_c2_minimal_history_48h as minimal
import run_s5_c2_multiseed_48h as multi
import run_s5_history_48h as s5

ROOT = s5.ROOT
OUT = ROOT / "results/c2_threshold_sensitivity_48h_01"
OLD = minimal.OUT


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert s5.torch.cuda.device_count() == 1 and s5.torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 5090"
    val, references, verified = ensemble.inputs()
    cfg = json.loads((OLD/"run_config.json").read_text())
    assert cfg["seeds"] == multi.SEEDS and cfg["model_config"] == verified["model_config"]
    base = cfg["base_features"]
    assert base == verified["C2_features"] and len(base) == 49
    provenance = cfg["provenance"]
    assert provenance["minimal_history_code_sha256"] == s5.sha(Path(minimal.__file__))
    assert provenance["experiment_sha256"] == s5.sha(Path(s5.__file__))
    for name, signature in provenance["inputs"].items():
        info = (s5.DATA/name).stat()
        assert signature == {"bytes":info.st_size,"mtime_ns":info.st_mtime_ns}
    source = ROOT/"experiments/train_structured_48h.py"
    assert s5.sha(source) == provenance["design_sha256"]
    panel = s5.restrict_imaging(multi.load_inputs(verified["S5_features"]))
    v = panel.loc[panel.split.eq("validation")]
    key = s5.KEYS+[s5.TARGET]
    assert v[key].reset_index(drop=True).equals(val[key].reset_index(drop=True))
    design = s5.design_function(source)
    n = panel[minimal.N]
    assert n.notna().all() and n.ge(0).all() and n.mod(1).eq(0).all()
    predictions = {(model,seed):pair[i] for model,i in [("S5",0),("C2",1)]
                   for seed,pair in references.items()}
    s5.OUT = OUT
    previous = {3:"F3",6:"F4"}
    new_provenance = {**provenance,"sensitivity_code_sha256":s5.sha(Path(__file__))}
    s5.save_json(OUT/"run_config.json",dict(base_features=base, thresholds=list(range(3,8)),
        seeds=multi.SEEDS, reused_thresholds=previous, new_thresholds=[4,5,7],
        physical_gpu=1, train_n=4540, validation_n=926, validation_positives=248,
        model_config=cfg["model_config"], provenance=new_provenance))
    statuses = []
    for k in range(3,8):
        name = f"k={k}"
        col = f"prior_admission_count_365d_ge{k}"
        features = base+[col]
        assert len(set(features))==50 and minimal.N not in features
        prepared = panel.assign(**{col:n.ge(k).astype("int8")})
        assert prepared.loc[n.lt(k),col].eq(0).all() and prepared.loc[n.ge(k),col].eq(1).all()
        for split,(expected,_) in s5.SPLITS.items():
            frame = prepared.loc[prepared.split.eq(split)]
            matrix = design(frame,features)
            assert matrix.shape==(expected,50) and set(matrix[col].unique())=={0,1}
        for seed in multi.SEEDS:
            params = {**cfg["model_config"],"random_state":seed}
            if k in previous:
                folder = OLD/f"{previous[k]}_seed{seed}"
                setup = json.loads((folder/"config.json").read_text())
                assert setup["features"] == features and setup["model_config"] == params
                assert setup["provenance"] == provenance and setup["categorical_indices"] is None
                assert pd.read_csv(folder/"feature_order.csv").feature.tolist() == features
                path = folder/"validation_predictions.csv"
                assert json.loads((folder/"complete.json").read_text()) == {
                    "model_sha256":s5.sha(folder/"model.tabpfn_fit"),"predictions_sha256":s5.sha(path)}
                predictions[name,seed] = s5.probability(path,val)[0]
            else:
                label = f"k{k}_seed{seed}"
                predictions[name,seed] = s5.fit_or_resume(label,prepared,features,design,params,new_provenance)
                minimal.verify_model(OUT/label,col,"categorical",seed,None)
            statuses.append(dict(k=k, seed=seed, status="PASS", existing_source=previous.get(k)))
    scores,groups,_ = minimal.compare(val,predictions)
    metrics = ensemble.METRICS
    scores = scores.drop(columns="LogLoss")
    summary = ensemble.aggregate(scores,["model"],metrics)
    sub = ensemble.aggregate(groups,["model","history","group"],
        ["selected","captured","selection_rate","capture_rate"])
    for filename, data in [("seed_metrics",scores),("model_summary",summary),
                           ("seed_subgroups",groups),("subgroup_summary",sub)]:
        s5.save_csv(OUT/(filename+".csv"),data)
    s5.save_json(OUT/"verification.json",statuses)
    report(summary,sub)
    print("k=3~7 비교 검증 PASS",flush=True)


def report(summary,sub):
    order = summary.model.tolist()
    table = pd.DataFrame({"모델":order})
    for col in ensemble.METRICS:
        fmt = ".2%" if col in ["Precision@25","Recall@25"] else (".2f" if col=="Captured@25" else ".4f")
        table[col] = [f"{m:{fmt}} ± {d:{fmt}}" for m,d in zip(summary[col+"_mean"],summary[col+"_std"])]
    recent = sub.loc[sub.history.eq("최근 365일")]
    recent = recent.assign(rates=[f"{a:.1%} / {b:.1%}" for a,b in zip(recent.selection_rate_mean,recent.capture_rate_mean)])
    groups = recent.pivot(index="model",columns="group",values="rates").reindex(order).reset_index()
    best = summary.loc[summary.model.str.startswith("k=")].sort_values("Captured@25_mean",ascending=False)
    leaders = best.loc[best["Captured@25_mean"].eq(best["Captured@25_mean"].max()),"model"].tolist()
    best_zero = recent.loc[recent.model.str.startswith("k=") & recent.group.eq("0")].sort_values("captured_mean",ascending=False).iloc[0]
    best_repeat = recent.loc[recent.model.str.startswith("k=") & recent.group.eq("3+")].sort_values("captured_mean",ascending=False).iloc[0]
    parts = [
        "# F4 반복 입원 기준 k=3~7 민감도",
        "Train 4,540건·Validation 926건(재입원 248건), 환자 분리와 키·라벨 검증 PASS. S5·C2·k=3(F3)·k=6(F4)를 재사용했습니다. k=4·5·7은 물리 GPU 1, FP32, seed 42·43·97로 학습했습니다.",
        "## 전체 상위 25% · 평균 ± 표본 표준편차",
        s5.markdown_table(table),
        "## 최근 365일 입원 횟수별 평균 선정률 / 포착률",
        s5.markdown_table(groups[["model","0","1~2","3~5","6+","3+"]]),
        "## 결론",
        f"- 전체 포착 평균 최고 조건은 {', '.join(leaders)} ({best.iloc[0]['Captured@25_mean']:.2f}건)입니다.",
        f"- 0회군 포착은 {best_zero.model} ({best_zero.captured_mean:.2f}건), 3회 이상군 포착은 {best_repeat.model} ({best_repeat.captured_mean:.2f}건)에서 가장 높았습니다.",
        "- [실험 코드](experiments/run_c2_threshold_sensitivity_48h.py)\n- [신규 모델·설정·예측 및 전체 과거·최근 365일 하위군 집계](results/c2_threshold_sensitivity_48h_01)",
    ]
    s5.atomic(ROOT/"codex_result.md",lambda path:path.write_text("\n\n".join(parts)+"\n"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("동일 실험 실행 중")
        main()
