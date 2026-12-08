"""Verify the final S5/C2 comparison and add lifetime-history seed breakdowns."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_s5_c2_multiseed_48h as prior
import run_s5_history_48h as s5

ROOT = s5.ROOT
OUT = ROOT / "results/s5_c2_final_validation_48h_01"


def main():
    existing = json.loads((prior.OUT / "run_config.json").read_text())
    cfg = json.loads((s5.FINAL / "final_config.json").read_text())
    old = json.loads((prior.OLD / "run_config.json").read_text())
    assert existing["seeds"] == old["seeds"] == prior.SEEDS
    assert existing["S5_features"] == old["feature_sets"]["S5_TabPFN"] == cfg["feature_order"]
    assert existing["model_config"] == cfg["model_config"]
    assert {**old["model_config"], "inference_precision": "float32"} == cfg["model_config"]
    assert old["model_config"]["inference_precision"] in {"torch.float32", "float32"}
    c2 = existing["C2_features"]
    assert len(set(cfg["feature_order"])) == 72 and len(set(c2)) == 49
    assert existing["bootstrap_seed"] == prior.BOOTSTRAP_SEED
    assert existing["bootstrap_repeats"] == prior.N_BOOTSTRAP
    provenance = existing["provenance"]
    assert provenance["multiseed_code_sha256"] == s5.sha(Path(prior.__file__))
    assert provenance["experiment_sha256"] == s5.sha(Path(s5.__file__))
    assert provenance["design_sha256"] == s5.sha(ROOT / "experiments/train_structured_48h.py")
    for name, signature in provenance["inputs"].items():
        info = (s5.DATA / name).stat()
        assert signature == {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    for name, digest in existing["reused"].items():
        assert s5.sha(ROOT / name) == digest

    panel = prior.load_inputs(cfg["feature_order"])
    restricted = s5.restrict_imaging(panel)
    design = s5.design_function(ROOT / "experiments/train_structured_48h.py")
    assert design(panel.loc[panel.split.eq("train")], cfg["feature_order"]).shape == (4540, 72)
    assert design(restricted.loc[restricted.split.eq("train")], c2).shape == (4540, 49)
    val = panel.loc[panel.split.eq("validation")].reset_index(drop=True)
    assert design(val, cfg["feature_order"]).shape == (926, 72)
    assert design(restricted.loc[restricted.split.eq("validation")], c2).shape == (926, 49)
    from tabpfn.classifier import resolve_categorical_features_indices
    indices = resolve_categorical_features_indices(design(restricted.loc[restricted.split.eq("train")], c2), None)

    recorded = pd.read_csv(prior.OLD / "tabpfn_seed_metrics.csv").query("model == 'S5_TabPFN'").set_index("seed")
    predictions = {}
    fingerprints = {}
    for seed in prior.SEEDS:
        path = prior.OLD / f"predictions/S5_TabPFN_seed{seed}.csv"
        predictions["S5", seed] = prior.old_s5_prediction(val, path, seed, recorded)
        folder = prior.HISTORY / "C2" if seed == 42 else prior.OUT / f"C2_seed{seed}"
        assert pd.read_csv(folder / "feature_order.csv").feature.tolist() == c2
        config_path = folder / "config.json"
        setup = json.loads(config_path.read_text())
        assert setup["features"] == c2 and setup["categorical_indices"] == indices
        assert setup["model_config"] == {**cfg["model_config"], "random_state": seed}
        path = folder / "validation_predictions.csv"
        sha = {"model_sha256": s5.sha(folder / "model.tabpfn_fit"), "predictions_sha256": s5.sha(path)}
        assert sha == json.loads((folder / "complete.json").read_text())
        assert setup["provenance"]["inputs"] == provenance["inputs"]
        if seed == 42:
            assert provenance["C2_seed42_config_sha256"] == s5.sha(config_path)
        else:
            assert setup["provenance"] == provenance
        fingerprints[str(seed)] = sha
        predictions["C2", seed] = s5.probability(path, val)[0]
    frozen, ref = s5.probability(s5.FINAL / "validation_reference_predictions.csv", val)
    np.testing.assert_allclose(frozen, predictions["S5", 42], rtol=0, atol=1e-7)
    predictions["S5", 42] = frozen
    y, ids = val[s5.TARGET].to_numpy(dtype=int), val.hadm_id.to_numpy()
    assert np.array_equal(s5.rank_mask(frozen, ids, .25), ref.selected_top25.to_numpy(dtype=bool))
    codes = [prior.buckets(val[col].to_numpy()) for col in s5.HISTORY_COUNTS]
    scores, groups = [], []
    for (model, seed), p in predictions.items():
        scores.append(dict(model=model, seed=seed, **dict(zip(prior.METRICS, prior.seed_metrics(y, ids, p)))))
        mask = s5.rank_mask(p, ids, .25)
        for label, group_codes in zip(prior.HISTORY_LABEL.values(), codes):
            for index, bucket in enumerate(prior.BUCKETS):
                group = group_codes == index
                n, cases = int(group.sum()), int(y[group].sum())
                selected, caught = int((mask & group).sum()), int(y[mask & group].sum())
                groups.append(dict(history=label, model=model, seed=seed, group=bucket, admissions=n,
                                   readmissions=cases, selected=selected, captured=caught,
                                   selection_rate=selected/n, capture_rate=caught/cases))
    scores = pd.DataFrame(scores).sort_values(["model", "seed"], ascending=[False, True]).reset_index(drop=True)
    groups = pd.DataFrame(groups)
    pd.testing.assert_frame_equal(scores, pd.read_csv(prior.OUT / "seed_metrics.csv"), check_exact=False)
    key = ["model", "seed", "group"]
    historic = groups.loc[groups.history.eq("최근 365일")].drop(columns="history")
    pd.testing.assert_frame_equal(historic.set_index(key).sort_index(),
        pd.read_csv(prior.OUT / "recent_history_subgroups.csv").set_index(key).sort_index(), check_exact=False)
    summary = scores.groupby("model", sort=False)[prior.METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    pd.testing.assert_frame_equal(summary, pd.read_csv(prior.OUT / "seed_summary.csv"), check_exact=False)
    intervals = prior.bootstrap(val, y, ids, codes, frozen, predictions["C2", 42])
    pd.testing.assert_frame_equal(intervals, pd.read_csv(prior.OUT / "paired_bootstrap_95ci.csv"), check_exact=False)
    for name, frame in [("seed_metrics", scores), ("seed_summary", summary),
                        ("history_subgroups", groups), ("paired_bootstrap_95ci", intervals)]:
        s5.save_csv(OUT / (name + ".csv"), frame)
    s5.save_json(OUT / "verification.json", dict(config=existing, C2_artifacts=fingerprints,
        train_n=4540, validation_n=926, validation_patients=631, validation_positives=248,
        split_verified=True, saved_metrics_and_bootstrap_match=True, new_models=0))
    write_report(scores, summary, groups, intervals)
    print("다중 seed·Bootstrap 대조 및 전체 과거 입원 하위군 저장 PASS", flush=True)


def write_report(scores, summary, groups, intervals):
    means = pd.DataFrame({"모델": summary.model})
    for col in prior.METRICS:
        fmt = ".2%" if col in ("Precision@25", "Recall@25") else ".4f"
        means[col] = [f"{m:{fmt}} ± {s:{fmt}}" for m, s in zip(summary[col+"_mean"], summary[col+"_std"])]
    formatted = scores.round(6)
    for col in ("Precision@25", "Recall@25"):
        formatted[col] = scores[col].map(lambda x: f"{x:.2%}")
    parts = [
        "# 최종 후보 C2와 S5 검증",
        "## Seed별 Validation 성능",
        "Train 4,540건, Validation 926건·631명·재입원 248건을 확인했습니다. 설정·입력·예측을 검증해 6개 seed 결과를 모두 재사용했습니다.",
        s5.markdown_table(formatted), "## 평균 ± 표본 표준편차", s5.markdown_table(means),
        "## 입원 횟수별 상위 25% 선정률 / 포착률",
    ]
    for label in prior.HISTORY_LABEL.values():
        frame = groups.loc[groups.history.eq(label)].copy()
        frame["rates"] = [f"{a:.1%} / {b:.1%}" for a, b in zip(frame.selection_rate, frame.capture_rate)]
        index = ["seed", "group", "admissions", "readmissions"]
        table = frame.pivot(index=index, columns="model", values="rates").reset_index()
        parts.extend([f"### {label}", s5.markdown_table(table[index + ["S5", "C2"]])])
    parts.extend([
        "## Seed 42 paired cluster bootstrap",
        "환자 631명을 복원추출하고 동일 환자의 모든 입원과 중복 추출을 유지했습니다. 매 반복 모델별 전체 상위 25%를 다시 선정했습니다. 차이는 C2−S5이며 구간은 percentile 95% CI입니다.",
        s5.markdown_table(intervals.round(6)), "## 저장 경로",
        "- [실험 코드](experiments/verify_s5_c2_final_48h.py)\n- [검증 설정·집계](results/s5_c2_final_validation_48h_01)\n- [재사용 모델·예측과 기존 집계](results/s5_c2_multiseed_48h_01)",
    ])
    s5.atomic(ROOT / "codex_result.md", lambda path: path.write_text("\n\n".join(parts) + "\n"))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
