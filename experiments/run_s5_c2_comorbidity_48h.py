"""Compare historical ICD comorbidity encodings on the existing C2 inputs."""
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_quality_audit.common import scan
import run_s5_history_48h as s5
from run_s5_c2_multiseed_48h import load_inputs

ROOT = s5.ROOT
HISTORY = s5.OUT
OUT = ROOT / "results/s5_c2_comorbidity_48h_01"
PRIOR = s5.DATA / "prior_admissions_comorbidities_v2.csv"
STATES = ["과거 입원 없음", "과거 입원 있음·ICD 없음", "과거 ICD 있음", "확인 불가"]


def icd_status(panel):
    """Use prior encounter diagnosis counts, checking coverage against both count features."""
    keys = s5.KEYS
    fields = keys + ["index_admittime", "prior_hadm_id", "prior_admittime",
                     "prior_dischtime", "prior_diagnosis_count"]
    batch = scan(PRIOR, fields, {"subject_id": panel.subject_id, "hadm_id": panel.hadm_id})
    prior = pd.concat(batch, ignore_index=True)
    prior = prior.merge(panel[keys + ["admittime"]], on=keys, how="inner", validate="many_to_one")
    for col in ["index_admittime", "prior_admittime", "prior_dischtime"]:
        prior[col] = pd.to_datetime(prior[col], errors="raise")
    assert prior.index_admittime.eq(prior.admittime).all()
    assert prior.prior_admittime.lt(prior.admittime).all()
    assert prior.prior_dischtime.lt(prior.admittime).all()
    prior_id = pd.to_numeric(prior.prior_hadm_id, errors="raise")
    assert prior_id.notna().all() and prior_id.ne(prior.hadm_id).all()
    assert not prior.assign(prior_hadm_id=prior_id).duplicated(keys + ["prior_hadm_id"]).any()
    recent = prior.prior_admittime.ge(prior.admittime - pd.Timedelta(days=365))
    for mask, count_col in zip((np.ones(len(prior), dtype=bool), recent), s5.HISTORY_COUNTS):
        reconstructed = prior.loc[mask].groupby("hadm_id").size().reindex(panel.hadm_id, fill_value=0)
        assert np.array_equal(reconstructed.to_numpy(), panel[count_col].to_numpy())
    count = pd.to_numeric(prior.prior_diagnosis_count, errors="raise")
    assert count.dropna().ge(0).all() and count.dropna().mod(1).eq(0).all()
    has_code = panel.hadm_id.isin(prior.loc[count.gt(0), "hadm_id"])
    has_unknown_row = panel.hadm_id.isin(prior.loc[count.isna(), "hadm_id"])
    no_prior = panel.prior_admission_count.eq(0)
    state = pd.Series(np.select([no_prior, has_code, has_unknown_row],
                               [STATES[0], STATES[2], STATES[3]], default=STATES[1]), index=panel.index)
    return state, int(count.isna().sum())


def verify_variants(design, d1, d2, columns, dx, state):
    records = []
    for split in s5.SPLITS:
        in_split = d1.split.eq(split)
        frames = {"D1": design(d1.loc[in_split], columns)}
        assert frames["D1"][dx].isin([0, 1]).all().all()
        if d2 is not None:
            frames["D2"] = design(d2.loc[in_split], columns)
            absent = state.loc[in_split].isin(STATES[:2])
            original, changed = frames.values()
            pd.testing.assert_frame_equal(original.drop(columns=dx), changed.drop(columns=dx), check_exact=True)
            pd.testing.assert_frame_equal(original.loc[~absent], changed.loc[~absent], check_exact=True)
            assert changed.loc[absent, dx].isna().all().all()
            assert changed[dx].isna().eq(absent, axis=0).all().all()
            assert len(columns) == 56
        for model, frame in frames.items():
            for col in dx:
                records.append(dict(split=split, model=model, feature=col,
                                    zero=int(frame[col].eq(0).sum()), one=int(frame[col].eq(1).sum()),
                                    missing=int(frame[col].isna().sum())))
    return pd.DataFrame(records)


def reused_predictions(val, frozen):
    paths = {"S5": frozen}
    for model in ("A", "C1", "C2"):
        folder = HISTORY / model
        path = folder / "validation_predictions.csv"
        assert json.loads((folder / "complete.json").read_text()) == {
            "model_sha256": s5.sha(folder / "model.tabpfn_fit"), "predictions_sha256": s5.sha(path)}
        paths[model] = path
    return {name: s5.probability(path, val)[0] for name, path in paths.items()}


def evaluate_icd(val, predictions, state):
    labels = val[s5.TARGET].to_numpy(dtype=int)
    ids = val.hadm_id.to_numpy()
    status_rows = []
    changes = []
    base = s5.rank_mask(predictions["C2"], ids, .25)
    for model, p in predictions.items():
        selected = s5.rank_mask(p, ids, .25)
        for level in STATES:
            group = state.eq(level).to_numpy()
            n, cases = int(group.sum()), int(labels[group].sum())
            chosen, caught = int((selected & group).sum()), int(labels[selected & group].sum())
            status_rows.append(dict(model=model, status=level, admissions=n, readmissions=cases,
                                    selected=chosen, captured=caught, selection_rate=chosen/n if n else np.nan,
                                    capture_rate=caught/cases if cases else np.nan))
        if model in {"D1", "D2"}:
            new, excluded = selected & ~base, base & ~selected
            changes.append(dict(model=model, overlap=int((selected & base).sum()), new=int(new.sum()),
                                excluded=int(excluded.sum()), added_capture=int(labels[new].sum()),
                                missed_capture=int(labels[excluded].sum())))
    return pd.DataFrame(status_rows), pd.DataFrame(changes)


def comparison(frame, keys, models):
    def rate(value):
        return f"{value:.1%}" if pd.notna(value) else "—"

    frame = frame.assign(rates=[rate(s) + " / " + rate(c)
                                 for s, c in zip(frame.selection_rate, frame.capture_rate)])
    pivot = frame.pivot(index=keys, columns="model", values="rates").reset_index()
    return pivot[keys + models]


def report(metrics, history, icd, changes, distributions, state_counts, status):
    model_order = metrics.model.tolist()
    hx = dict(zip(s5.HISTORY_COUNTS, ["전체 과거", "최근 365일"]))
    history = history.assign(history=history.history.map(hx))
    hx_table = comparison(history, ["history", "group", "admissions", "readmissions"], model_order)
    icd_table = comparison(icd, ["status", "admissions", "readmissions"], model_order)
    scores = metrics.round(6)
    for col in [col for col in scores if col.startswith(("Precision", "Recall"))]:
        scores[col] = metrics[col].map(lambda x: f"{x:.2%}")
    encoded = distributions.assign(counts=[f"{z} / {o} / {m}" for z, o, m in
                                          zip(distributions.zero, distributions.one, distributions.missing)])
    encoded = encoded.pivot(index="feature", columns=["split", "model"], values="counts")
    encoded.columns = [f"{split} {model}" for split, model in encoded.columns]
    parts = [
        "# C2 과거 ICD 동반질환 및 결측 처리 실험",
        "## 전체 Validation 성능",
        s5.markdown_table(scores),
        "## 전체 및 최근 365일 입원 횟수별 비교",
        "모델별 값은 전체 상위 25% 기준 하위군 선정률 / 실제 재입원 포착률입니다.",
        s5.markdown_table(hx_table),
        "## 과거 ICD 기록 상태별 비교",
        "분모가 0인 비율은 —로 표시했습니다.",
        s5.markdown_table(icd_table),
        "## 결측 처리 검증",
        *status,
        s5.markdown_table(state_counts),
        "변수별 건수는 0 / 1 / NaN 순서입니다.",
        s5.markdown_table(encoded.reset_index()),
        "## C2 대비 상위 25% 선정 변화",
        s5.markdown_table(changes),
        "## 저장 경로",
        "- [실험 코드](experiments/run_s5_c2_comorbidity_48h.py)\n- [모델·설정·예측·평가 결과](results/s5_c2_comorbidity_48h_01)",
    ]
    s5.atomic(ROOT / "codex_result.md", lambda path: path.write_text("\n\n".join(parts) + "\n"))


def main():
    cfg = json.loads((s5.FINAL / "final_config.json").read_text())
    features = cfg["feature_order"]
    assert len(set(features)) == 72
    panel = load_inputs(features)
    d1 = s5.restrict_imaging(panel)
    c2_cfg = json.loads((HISTORY / "C2/config.json").read_text())
    assert c2_cfg["model_config"] == cfg["model_config"]
    assert c2_cfg["provenance"]["experiment_sha256"] == s5.sha(Path(s5.__file__))
    source = ROOT / "experiments/train_structured_48h.py"
    assert c2_cfg["provenance"]["design_sha256"] == s5.sha(source)
    for name, signature in c2_cfg["provenance"]["inputs"].items():
        info = (s5.DATA / name).stat()
        assert signature == {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    dx = [col for col in features if col.startswith("has_") and col.endswith("_prior")]
    c2 = c2_cfg["features"]
    columns = [col for col in features if col in c2 or col in dx]
    assert len(dx) == 7 and len(c2) == 49 and len(columns) == 56
    assert [col for col in columns if col not in dx] == c2
    assert not any(col in columns for col in s5.HISTORY_COUNTS)
    d2 = None
    status = ["PASS · Train 4,540건, Validation 926건·631명(재입원 248건), 환자 분리 및 입원 키·라벨 검증.",
              "PASS · C2의 현재 입원 ECG·Echo 추출과 49열을 유지하고, 기존 과거 동반질환 7열을 S5 상대 순서대로 추가."]
    try:
        state, missing_rows = icd_status(panel)
    except (OSError, AssertionError, ValueError, KeyError) as error:
        state = pd.Series(np.where(panel.prior_admission_count.eq(0), STATES[0], STATES[3]), index=panel.index)
        status.append(f"D2 미실행 · 과거 진단 건수 및 입원 이력의 완전성 대조 실패({type(error).__name__}).")
    else:
        if state.eq(STATES[3]).any():
            status.append("D2 미실행 · ICD 기록 유무를 확정할 수 없는 개발 입원이 존재.")
        else:
            d2 = d1.copy()
            for col in dx:
                d2[col] = d2[col].astype(float).mask(state.isin(STATES[:2]))
                # Keep the exact original numerical dtype when it can represent NaN.
                if pd.api.types.is_float_dtype(d1[col]):
                    d2[col] = d2[col].astype(d1[col].dtype)
            # Align D1's numeric dtype with D2 if the source was integral.
            d1 = d1.astype({col: d2[col].dtype for col in dx})
            status.append(f"PASS · 과거 입원별 ICD 건수 결측 {missing_rows}행은 모두 다른 과거 입원에서 ICD가 확인된 기준 입원에 속함.")
            status.append("PASS · 과거 입원 전체·365일 건수를 원천 이력으로 대조. ICD가 있는 경우 기존 0/1 유지, 없는 경우 D2의 7열 NaN이 학습 입력까지 유지됨.")
    design = s5.design_function(source)
    distribution = verify_variants(design, d1, d2, columns, dx, state)
    counts = (panel.assign(icd_status=state).groupby(["split", "icd_status"]).size()
              .reindex(pd.MultiIndex.from_product([list(s5.SPLITS), STATES], names=["split", "icd_status"]), fill_value=0)
              .rename("admissions").reset_index())
    val = d1.loc[d1.split.eq("validation")]
    frozen = s5.FINAL / "validation_reference_predictions.csv"
    predictions = reused_predictions(val, frozen)
    provenance = {**c2_cfg["provenance"], "comorbidity_code_sha256": s5.sha(Path(__file__)),
                  "prior_icd_table_sha256": s5.sha(PRIOR) if PRIOR.is_file() else None}
    s5.save_json(OUT / "run_config.json", dict(
        columns=columns, comorbidity_columns=dx, train_n=4540, validation_n=926,
        model_config=cfg["model_config"], physical_gpu=1, ICD_statuses=STATES,
        ICD_source=str(PRIOR.relative_to(ROOT)), D2_enabled=d2 is not None, provenance=provenance))
    s5.OUT = OUT
    predictions["D1"] = s5.fit_or_resume("D1", d1, columns, design, cfg["model_config"], provenance)
    if d2 is not None:
        predictions["D2"] = s5.fit_or_resume("D2", d2, columns, design, cfg["model_config"], provenance)
    metrics, history, _ = s5.evaluate(val, predictions)
    icd, changes = evaluate_icd(val, predictions, state.loc[val.index])
    for name, frame in [("validation_metrics", metrics), ("history_subgroups", history),
                        ("icd_subgroups", icd), ("selection_changes_vs_C2", changes),
                        ("comorbidity_distribution", distribution), ("icd_status_counts", counts)]:
        s5.save_csv(OUT / (name + ".csv"), frame)
    s5.save_json(OUT / "verification.json", status)
    report(metrics, history, icd, changes, distribution, counts, status)
    print("동반질환 실험 및 최종 집계 저장 PASS", flush=True)


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    OUT.mkdir(exist_ok=True)
    with (OUT / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("동일 실험 실행 중")
        main()
