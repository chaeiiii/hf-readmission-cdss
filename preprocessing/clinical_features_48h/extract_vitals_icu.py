"""Build on the hf_cohort source host. Usage: python -B extract_vitals_icu.py HF_COHORT ICU_STAYS OUTPUT_DIR.
Replay the original 6h summaries in memory before publishing 48h components.
The destination must be private. Only the 35 clinical values and the two join keys are published.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

KEYS = ["subject_id", "hadm_id"]
LABEL = "readmission_30d_unplanned"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, reference, columns, tag):
    a = actual.set_index(KEYS, verify_integrity=True)
    b = reference.set_index(KEYS, verify_integrity=True)
    check(a.index.isin(b.index).all(), tag + " missing reference keys")
    b = b.reindex(a.index)
    for c in columns:
        x = a[c].to_numpy(dtype=float, na_value=np.nan)
        y = b[c].to_numpy(dtype=float, na_value=np.nan)
        mismatch = ~np.isclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=True)
        check(not mismatch.any(), f"{tag} {c}: {mismatch.sum()} unequal cells")


def prepare_vitals(events, cohort):
    # From build_vital_summary_v2_cutoff.py, including the date-only OMR ambiguity rule.
    LIMITS = {
        "sbp": (0, 400),
        "dbp": (0, 300),
        "hr": (0, 300),
        "rr": (0, 70),
        "spo2": (0, 100),
        "weight": (0, 500),
        "bmi": (0, 150)
    }

    valid = pd.Series(False, index=events.index)

    for name, (low, high) in LIMITS.items():

        mask = events.vital_name.eq(name)

        upper = (
            events.value.le(high)
            if name in ["spo2", "weight", "bmi"]
            else events.value.lt(high)
        )

        valid.loc[mask] = (
            events.value.gt(low) & upper
        ).loc[mask]

    # 체온은 원본 측정 단위별 기준 적용
    temp_f = events.itemid.eq(223761).fillna(False)
    temp_c = events.itemid.eq(223762).fillna(False)

    valid.loc[temp_f] = (
        events.loc[temp_f, "value"].gt((70 - 32) / 1.8)
        & events.loc[temp_f, "value"].lt((120 - 32) / 1.8)
    )

    valid.loc[temp_c] = (
        events.loc[temp_c, "value"].gt(10)
        & events.loc[temp_c, "value"].lt(50)
    )

    valid &= np.isfinite(events.value)

    events = events.loc[valid].copy()


    # 3. 날짜 기반 OMR 연결 모호성 처리
    # 동일 환자의 같은 날짜 기록이 여러 기준 입원에
    # 연결된 경우 요약 계산에서 제외
    omr = events.loc[events.source.eq("omr")].copy()

    omr_keys = [
        "subject_id", "chartdate",
        "source_label", "source_record",
        "vital_name", "raw_value"
    ]

    ambiguous = (
        omr.groupby(omr_keys, dropna=False)["hadm_id"]
        .transform("nunique")
        .gt(1)
    )

    events = events.drop(
        index=omr.index[ambiguous]
    )

    events = events.merge(
        cohort,
        on=KEYS,
        how="left",
        validate="many_to_one"
    )

    assert events.admittime.notna().all()


    # 4. 요약 변수 정의
    SPEC = {
        "sbp": ["first", "last", "delta", "min", "max"],
        "dbp": ["first", "last", "delta", "min", "max"],
        "weight": ["first", "last", "delta", "delta_ratio"],
        "bmi": ["last"],
        "hr": ["first", "last", "mean", "std"],
        "rr": ["first", "last", "mean", "max"],
        "spo2": ["first", "last", "min", "mean"],
        "temperature": ["first", "last", "max"]
    }

    FEATURES = [
        f"vital_{name}_{stat}"
        for name, stats in SPEC.items()
        for stat in stats
    ]

    assert len(FEATURES) == 30


    # 5. 시점별 요약
    return events, SPEC


def vitals(events, cohort, hour, SPEC):
    temp = events.copy()

    temp["prediction_time"] = (
        temp.dischtime
        - pd.to_timedelta(hour, unit="h")
    )

    eligible = temp.prediction_time.ge(
        temp.admittime
    )

    icu_ok = (
        temp.source.eq("icu")
        & temp.charttime.ge(temp.admittime)
        & temp.charttime.le(temp.prediction_time)
        & temp.storetime.le(temp.prediction_time)
    )

    # 날짜만 존재하는 OMR은 입원 당일 및
    # 예측 당일을 제외해 시간 경계의 불확실성 완화
    omr_ok = (
        temp.source.eq("omr")
        & temp.chartdate.gt(
            temp.admittime.dt.normalize()
        )
        & temp.chartdate.lt(
            temp.prediction_time.dt.normalize()
        )
    )

    temp = temp.loc[
        eligible & (icu_ok | omr_ok)
    ].copy()

    assert temp.loc[
        temp.source.eq("icu"), "charttime"
    ].le(
        temp.loc[
            temp.source.eq("icu"), "prediction_time"
        ]
    ).all()

    assert temp.loc[
        temp.source.eq("icu"), "storetime"
    ].le(
        temp.loc[
            temp.source.eq("icu"), "prediction_time"
        ]
    ).all()

    # 실제 동일 측정 시각의 값은 중앙값으로 통합.
    # OMR은 날짜 단위 중앙값으로 통합.
    icu_events = temp.loc[
        temp.source.eq("icu")
    ]

    icu_points = (
        icu_events.groupby(
            KEYS + ["vital_name", "charttime"],
            as_index=False
        )["value"].median()
        .rename(columns={"charttime": "point"})
    )

    icu_points["source"] = "icu"

    omr_events = temp.loc[
        temp.source.eq("omr")
    ]

    omr_points = (
        omr_events.groupby(
            KEYS + ["vital_name", "chartdate"],
            as_index=False
        )["value"].median()
        .rename(columns={"chartdate": "point"})
    )

    omr_points["source"] = "omr"

    # point는 OMR에서는 날짜 정렬 키일 뿐
    # 실제 측정 시각으로 해석하지 않는다.
    icu_available = (
        icu_points[KEYS + ["vital_name"]]
        .drop_duplicates()
        .assign(icu_available=True)
    )

    omr_points = omr_points.merge(
        icu_available,
        on=KEYS + ["vital_name"],
        how="left",
        validate="many_to_one"
    )

    # 해당 활력징후에 ICU 값이 없을 때만 OMR 사용
    omr_points = omr_points.loc[
        omr_points.icu_available.isna()
    ].drop(columns="icu_available")

    points = pd.concat(
        [icu_points, omr_points],
        ignore_index=True
    ).sort_values(
        KEYS + ["vital_name", "point"]
    )

    assert not points.duplicated(
        KEYS + ["vital_name", "point"]
    ).any()

    # 기준 입원 전체를 유지
    summary = cohort[KEYS].copy()

    for name, stats in SPEC.items():

        sub = points.loc[
            points.vital_name.eq(name)
        ]

        grouped = sub.groupby(KEYS)["value"]

        agg = grouped.agg([
            "first", "last",
            "min", "max",
            "mean", "std", "size"
        ])

        agg["delta"] = (
            agg["last"] - agg["first"]
        ).where(agg["size"].ge(2))

        agg["delta_ratio"] = (
            agg["delta"] / agg["first"]
        ).where(agg["first"].gt(0))

        values = agg[stats].rename(
            columns={
                stat: f"vital_{name}_{stat}"
                for stat in stats
            }
        ).reset_index()

        summary = summary.merge(
            values,
            on=KEYS,
            how="left",
            validate="one_to_one"
        )
    return summary


def union_days(intervals):

    if not intervals:
        return 0.0

    intervals = sorted(intervals)

    start, end = intervals[0]
    total = pd.Timedelta(0)

    for s, e in intervals[1:]:

        if s <= end:
            end = max(end, e)

        else:
            total += end - start
            start, end = s, e

    total += end - start

    return total.total_seconds() / 86400


# 4. 시점별 ICU 요약 변수


def prepare_icu(icu, cohort):
    icu = icu.merge(
        cohort,
        on=KEYS,
        how="inner",
        validate="many_to_one"
    )

    assert not icu.duplicated("stay_id").any()
    icu_groups = {
        key: group
        for key, group in icu.groupby(KEYS)
    }


    # 3. 중첩 구간 합집합 계산
    return icu_groups


def intensive_care(icu_groups, cohort, hour):
    # From build_icu_features_v2_cutoff.py, including unknown and clipped ICU intervals.
    FEATURES = ["has_icu", "icu_los_days", "icu_stay_count", "icu_los_ratio", "days_since_icu_discharge"]
    rows = []
    for r in cohort.itertuples(index=False):

        cutoff = (
            r.dischtime
            - pd.Timedelta(hours=hour)
        )

        row = {
            "subject_id": r.subject_id,
            "hadm_id": r.hadm_id,
            "cutoff_hours": hour
        }

        if cutoff < r.admittime:

            row.update({
                col: np.nan
                for col in FEATURES
            })

            rows.append(row)
            continue

        los = (
            cutoff - r.admittime
        ).total_seconds() / 86400

        group = icu_groups.get(
            (r.subject_id, r.hadm_id)
        )

        intervals = []
        completed = []
        count = 0
        unknown = False

        if group is not None:

            for stay in group.itertuples(index=False):

                if pd.isna(stay.intime):
                    unknown = True
                    continue

                if stay.intime > cutoff:
                    continue

                if stay.intime < r.admittime:
                    if (
                        pd.notna(stay.outtime)
                        and stay.outtime <= r.admittime
                    ):
                        continue

                count += 1

                if (
                    pd.isna(stay.outtime)
                    or stay.outtime <= stay.intime
                ):
                    unknown = True
                    continue

                start = max(
                    stay.intime,
                    r.admittime
                )

                end = min(
                    stay.outtime,
                    cutoff
                )

                if end > start:
                    intervals.append((start, end))

                if (
                    r.admittime < stay.outtime
                    <= cutoff
                ):
                    completed.append(stay.outtime)

        duration = union_days(intervals)

        row.update({
            "has_icu":
                1 if count > 0
                else np.nan if unknown
                else 0,

            "icu_los_days":
                np.nan if unknown
                else duration,

            "icu_stay_count":
                np.nan if unknown
                else count,

            "icu_los_ratio":
                duration / los
                if los > 0 and not unknown
                else np.nan,

            "days_since_icu_discharge":
                (
                    cutoff - max(completed)
                ).total_seconds() / 86400
                if completed and not unknown
                else np.nan
        })

        rows.append(row)
    return pd.DataFrame(rows).drop(columns="cutoff_hours")


def replay_rx(rx, cache, events, ctx, hour, rules, fields):
    legacy = rx.legacy_frame(cache, events, ctx, rules, hour, fields)
    observable = legacy.has_any_rx_record.eq(1) & ctx.prediction_time.gt(ctx.admittime)
    limit = events.hadm_id.map(ctx.prediction_time)
    mask = events.entertime.le(limit) & events.hadm_id.map(ctx.eligible)
    seen = events.loc[mask].copy()
    seen["limit"] = limit[mask]
    seen["invalid"] = seen.starttime.isna() | seen.stoptime.isna() | seen.stoptime.le(seen.starttime)
    seen["begin"] = seen.starttime.clip(lower=seen.admittime)
    seen["end"] = seen.stoptime.clip(upper=seen.limit)
    seen["active"] = ~seen.invalid & seen.end.gt(seen.begin)
    active = seen.loc[seen.active]
    check(seen.entertime.le(seen.limit).all() and active.begin.ge(active.admittime).all()
          and active.end.le(active.limit).all(), "As-of bounds")
    exc = cache.loc[cache.drug_clean.eq("inv-enalapril") & cache.entertime.le(cache.hadm_id.map(ctx.prediction_time))]
    long = seen.assign(cls=seen.drug_class.str.split("|",regex=False)).explode("cls")
    long = long.sort_values(["hadm_id","begin","end","source_rx_row"])
    blocks = [legacy]
    for cls in rx.CLASSES:
        group = long.loc[long.cls.eq(cls)]
        d = rx.class_features(group,ctx,observable,set(exc.hadm_id) if cls=="acei" else set())
        blocks.append(d.add_prefix(f"rx_{cls}_"))
    loop = rx.loop_features(seen.loc[seen.legacy_class.eq("loop_diuretic")],ctx,observable,rules)
    blocks.append(loop)
    return pd.concat(blocks, axis=1).rename_axis("hadm_id").reset_index().merge(
        ctx[KEYS].reset_index(drop=True), on="hadm_id", validate="one_to_one")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main(root, icu_path, out):
    sys.path.insert(0, str(root / "src"))
    import build_medication_summary_v2_cutoff as rx
    data = root / "data"
    cohort = pd.read_csv(data / "cohort_labels.csv", usecols=KEYS+["admittime","dischtime"],
                         parse_dates=["admittime","dischtime"])
    check(len(cohort)==8077 and not cohort.duplicated(KEYS).any(), "cohort")
    raw_vitals = pd.read_parquet(data / "vital_events_v2.parquet")
    events, spec = prepare_vitals(raw_vitals, cohort)
    del raw_vitals
    icu = pd.read_csv(icu_path, usecols=KEYS+["stay_id","intime","outtime"], parse_dates=["intime","outtime"])
    icu_groups = prepare_icu(icu, cohort)
    rules = rx.legacy_rules()
    fields = ["has_any_rx_record"]+[f"rx_{c}_pre24h_enteral" for c in rules["DRUG_CLASSES"]]
    med = pd.read_parquet(data/"medication_events_v2_final.parquet")
    cols = KEYS+["drug","has_rx_row","admittime","dischtime","starttime","stoptime","entertime"]
    cache = pd.read_csv(root/"medication_raw_with_entertime.csv", usecols=cols, dtype={k:str for k in KEYS},
                        parse_dates=cols[-5:], date_format="mixed")
    cache = cache.loc[cache.has_rx_row.eq(1)].copy()
    cache["drug_clean"] = cache.drug.str.strip(" ").str.lower()
    rx48 = pd.read_parquet(data/"hf_clinical_rx_extended_48h.parquet")
    rxvars = [c for c in rx48 if c not in KEYS]
    check(len(rxvars)==80,"Rx schema")
    legacy48 = pd.read_csv(data/"medication_features_v2_48h.csv", float_precision="round_trip")
    ref6 = pd.read_csv(data/"hf_clinical_v2_expanded_cutoff.csv", float_precision="round_trip")
    ref6 = ref6.loc[ref6.cutoff_hours.eq(6) & ref6.eligible]
    legacy6 = pd.read_csv(data/"medication_features_v2_cutoff.csv",float_precision="round_trip")
    legacy6 = legacy6.loc[legacy6.cutoff_hours.eq(6)]
    for hour in (6,48):
        ctx = cohort.assign(prediction_time=cohort.dischtime-pd.Timedelta(hours=hour))
        ctx["eligible"] = ctx.prediction_time.ge(ctx.admittime)
        eligible = ctx.loc[ctx.eligible, KEYS]
        check(len(eligible)==(8063 if hour==6 else 6456), "Eligibility")
        vv = eligible.merge(vitals(events,cohort,hour,spec),on=KEYS,validate="one_to_one")
        ii = eligible.merge(intensive_care(icu_groups,cohort,hour),on=KEYS,validate="one_to_one")
        check(vv.shape==(len(eligible),32) and ii.shape==(len(eligible),7),"component shapes")
        if hour==6:
            for df in (vv,ii):
                compare(df,ref6,df.columns.difference(KEYS),"6h vital/ICU")
        else:
            check(not vv.select_dtypes("number").isin([np.inf,-np.inf]).any().any(),"vital sign infinity")
            check(ii.icu_los_days.dropna().ge(0).all() and ii.icu_los_ratio.dropna().between(0,1+1e-12).all()
                  and ii.days_since_icu_discharge.dropna().ge(0).all(),"48h ICU time bounds")
        ctx[KEYS]=ctx[KEYS].astype(str)
        rr=replay_rx(rx,cache,med,ctx.set_index("hadm_id",drop=False),hour,rules,fields)
        rr[KEYS]=rr[KEYS].astype("int64")
        rr=eligible.merge(rr,on=KEYS,validate="one_to_one")
        check(len(rr)==len(eligible),"Rx eligible keys")
        compare(rr,ref6 if hour==6 else rx48,rxvars,f"{hour}h extended Rx")
        lr=legacy6 if hour==6 else legacy48
        compare(rr,lr,[c for c in fields if c in lr],f"{hour}h legacy Rx")
        print(f"{hour}h {len(eligible)} eligible rows validated",flush=True)
    out.mkdir(exist_ok=True,parents=True)
    inputs=[data/"hf_clinical_rx_extended_48h.parquet",data/"medication_features_v2_48h.csv",
            data/"hf_clinical_v2_expanded_cutoff.csv",data/"vital_events_v2.parquet",icu_path,
            data/"medication_events_v2_final.parquet",root/"medication_raw_with_entertime.csv"]
    evidence={"6h_rows":len(ref6),"48h_rows":len(vv),"source_sha256":{p.name:digest(p) for p in inputs}}
    with TemporaryDirectory(dir=out) as tempdir:
        tmp=Path(tempdir)
        for name,df in [("hf_clinical_vitals_48h.parquet",vv),("hf_clinical_icu_48h.parquet",ii)]:
            df.to_parquet(tmp/name,index=False)
            pd.testing.assert_frame_equal(df,pd.read_parquet(tmp/name),check_exact=True)
        evidence["component_sha256"]={p.name:digest(p) for p in tmp.glob("*.parquet")}
        (tmp/"component_validation.json").write_text(json.dumps(evidence,indent=2),encoding="utf8")
        for p in tmp.iterdir():
            dest=out/p.name
            if dest.exists():
                check(digest(p)==digest(dest),"Existing conflicting output "+p.name)
            elif os.name == "nt":
                # On Windows rename fails if the destination already exists.
                p.rename(dest)
            else:
                os.link(p,dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for n in ["hf_cohort","icustays","outdir"]:
        parser.add_argument(n,type=Path)
    args=parser.parse_args()
    main(args.hf_cohort,args.icustays,args.outdir)

