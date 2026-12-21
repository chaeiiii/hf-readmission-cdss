"""Assemble and independently validate the 48h master on the team GPU host (CPU only).
Usage: python -B preprocessing/clinical_features_48h/build_clinical_features.py . PRIVATE_COMPONENT_DIRECTORY
Stage the two validated component parquets and component_validation.json there first.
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
META = KEYS + ["split", "admittime", "dischtime", "prediction_time", "cutoff_hours", "eligible", LABEL]
DATES = ["admittime", "dischtime", "prediction_time"]
DAY = pd.Timedelta(days=1)
REPEAT = {50912:"creatinine",51006:"bun",50983:"sodium",50971:"potassium",51222:"hemoglobin",
          51301:"wbc",51265:"platelet",50882:"bicarbonate",50931:"glucose",51277:"rdw",
          50960:"magnesium",50893:"total_calcium"}
RARE = {50862:"albumin",50963:"ntprobnp",51003:"troponin_t",50885:"total_bilirubin",
        50878:"ast",50861:"alt"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def same(a,b,tag,exact=False):
    check(a.index.equals(b.index),tag+" index/order")
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x,y=[s.to_numpy(dtype=float,na_value=np.nan) for s in (a,b)]
        bad = ~np.isclose(x,y,rtol=0 if exact else 1e-12,atol=0 if exact else 1e-12,equal_nan=True)
    else:
        bad = ~(a.eq(b).fillna(False) | (a.isna() & b.isna()))
    check(not bad.any(),f"{tag}: {int(bad.sum())} unequal cells")


def keyed(frame):
    check(not frame[KEYS].isna().any().any(),"missing admission key")
    return frame.set_index(KEYS,verify_integrity=True)


def aligned(frame,index,tag):
    x=keyed(frame)
    check(len(x)==len(index) and index.isin(x.index).all(),tag+" key coverage")
    return x.reindex(index)


def lab_replay(events,ctx,stored,hour):
    # Independent implementation of build_lab_summary_18_v2_cutoff.py's event windows and tie-breaks.
    ctx=ctx.reset_index()
    times=ctx.set_index("hadm_id",verify_integrity=True)
    e=events.merge(ctx[KEYS+["admittime","prediction_time"]],on=KEYS,validate="many_to_one")
    e=e.loc[e.charttime.between(e.admittime,e.prediction_time) & e.storetime.le(e.prediction_time)]
    e=e.loc[~(e.itemid.eq(50893)&e.valuenum.eq(0))]
    e=e.sort_values(["hadm_id","itemid","charttime","storetime","labevent_id"],kind="stable")
    checked=set()
    for item,prefix in (REPEAT|RARE).items():
        sub=e.loc[e.itemid.eq(item)]
        groups=sub.groupby("hadm_id")
        last=sub if item in RARE else sub.loc[sub.charttime.ge(sub.prediction_time-2*DAY)]
        last=last.drop_duplicates("hadm_id",keep="last").set_index("hadm_id").reindex(times.index)
        stats={"last":last.valuenum,"count":groups.charttime.nunique().reindex(times.index,fill_value=0),
               "time_since_last_days":(times.prediction_time-groups.charttime.max().reindex(times.index))/DAY}
        if item in REPEAT:
            first=sub.loc[sub.charttime.le(sub.admittime+DAY)].drop_duplicates("hadm_id").set_index("hadm_id").reindex(times.index)
            stats.update(first=first.valuenum,min=groups.valuenum.min().reindex(times.index),
                         max=groups.valuenum.max().reindex(times.index),
                         delta=(last.valuenum-first.valuenum).where(first.charttime.ne(last.charttime)))
        for stat,val in stats.items():
            col=f"{prefix}_{stat}"
            for name,values in [(col,val),(col+"_missing",val.isna().astype("int8"))]:
                if name in stored:
                    values=values.copy()
                    values.index=stored.index
                    same(stored[name],values,f"{hour}h lab {name}")
                    checked.add(name)
    return checked


def build(root,stage):
    d=root/"data/processed"
    final=d/"hf_clinical_master_48h.parquet"
    manifest=json.loads((stage/"component_validation.json").read_text())
    check(manifest["6h_rows"]==8063 and manifest["48h_rows"]==6456,"local replay metadata")
    for name in ["hf_clinical_rx_extended_48h.parquet","medication_features_v2_48h.csv","hf_clinical_v2_expanded_cutoff.csv"]:
        check(digest(d/name)==manifest["source_sha256"][name],"different local/server source: "+name)
    for name,sha in manifest["component_sha256"].items():
        check(digest(stage/name)==sha,"transferred component digest: "+name)
    config=root/"results/clinical_v2"
    sets={}
    for name in ["ablation_combined","expanded","combination"]:
        sets.update(json.loads((config/name/"run_config.json").read_text())["feature_sets"])
    required=set().union(*sets.values())
    g0list=json.loads((root/"results/g0_48h_candidate_fp32/run_config.json").read_text())["features"]
    check(g0list==sets["C1"] and len(required)==277,"G0 and B/C/C8 specifications")
    g=pd.read_parquet(d/"hf_g0_features_48h.parquet")
    check(g.columns.tolist()==META+g0list and g.shape==(6456,72),"G0 schema")
    master=keyed(g)
    ref=pd.read_csv(d/"hf_clinical_v2_expanded_cutoff.csv",parse_dates=DATES,float_precision="round_trip")
    six=keyed(ref.loc[ref.cutoff_hours.eq(6)&ref.eligible].copy())
    check(len(six)==8063,"6h eligible population")
    census=keyed(ref.loc[ref.cutoff_hours.eq(0)].copy())
    eligible=census.dischtime.sub(2*DAY).ge(census.admittime)
    check(len(census)==8077 and set(census.index[eligible])==set(master.index),"48h eligibility coverage")
    original=keyed(pd.read_csv(d/"hf_baseline_merged.csv",usecols=KEYS+[LABEL]))
    split=keyed(pd.read_csv(d/"hf_split_index.csv"))
    check(split.reset_index().groupby("subject_id").split.nunique().eq(1).all(),"patient split overlap")
    for panel in [six,master]:
        same(panel.split,split.split.reindex(panel.index),"split",True)
        same(panel[LABEL],original[LABEL].reindex(panel.index),"label",True)
        check(panel[LABEL].isin([0,1]).all(),"label domain")
    c=census.reindex(master.index)
    check(master.eligible.eq(True).all() and master.cutoff_hours.eq(48).all(),"48h metadata")
    same(master.admittime,c.admittime,"admit")
    same(master.dischtime,c.dischtime,"discharge")
    same(master.prediction_time,c.dischtime-2*DAY,"48h cutoff")
    same(master.los_days,(master.prediction_time-master.admittime)/DAY,"48h LOS",True)
    same(six.prediction_time,six.dischtime-pd.Timedelta(hours=6),"6h cutoff")
    same(six.los_days,(six.prediction_time-six.admittime)/DAY,"6h LOS")
    columns={}
    for tag,n,path in [
        ("lab",83,d/"hf_clinical_lab_extended_48h.parquet"),
        ("rx",80,d/"hf_clinical_rx_extended_48h.parquet"),
        ("static",16,d/"hf_clinical_static_48h.parquet"),
        ("vitals",30,stage/"hf_clinical_vitals_48h.parquet"),
        ("icu",5,stage/"hf_clinical_icu_48h.parquet")]:
        block=aligned(pd.read_parquet(path),master.index,tag)
        check(len(block.columns)==n and not set(block)&set(master),tag+" schema or overlap")
        columns[tag]=list(block)
        master=pd.concat([master,block],axis=1)
    check(set(master)-set(META)==required and len(required)==277,"277 feature union")
    for col in columns["static"]:
        same(master[col],six[col].reindex(master.index),"static "+col,True)
    # Use the exact 6h G0 design transformation (no estimator imported or loaded).
    sys.path.insert(0,str(root/"experiments"))
    from run_tabpfn import make_features
    base,_=make_features(six,"M4")
    g6=pd.concat([base[sets["C0"]],six[g0list[len(sets["C0"]):]].apply(pd.to_numeric)],axis=1)
    check(g6.columns.tolist()==g0list,"6h G0 order")
    for col in g0list:
        if col.endswith("_missing"):
            same(g6[col],six[col.removesuffix("_missing")].isna().astype("int8"),"6h "+col,True)
        elif col.startswith("rx_"):
            same(g6[col],six[col].map({0:"0",1:"1"}).fillna("Unknown"),"6h "+col,True)
        elif col.startswith("has_") and col.endswith("_prior"):
            same(g6[col],six[col].fillna(0),"6h "+col,True)
        elif col=="gender":
            same(g6[col],six[col].fillna("Unknown").astype(str),"6h gender",True)
        else:
            same(g6[col],six[col],"6h "+col,True)
    lab_events=pd.read_parquet(d/"lab_timeseries_18_v2.parquet",
        columns=KEYS+["itemid","charttime","storetime","labevent_id","valuenum"])
    lab_cols=set(columns["lab"])|{c for c in g0list if c.endswith(("_first","_last","_missing"))}
    lab6=six[[c for c in lab_cols if c in six]].copy()
    for col in lab_cols-set(lab6):
        check(col.endswith("_missing") and col[:-8] in six,"6h lab column "+col)
        lab6[col]=six[col[:-8]].isna().astype("int8")
    check(lab_replay(lab_events,six,lab6,6)==lab_cols,"6h lab coverage")
    check(lab_replay(lab_events,master,master[sorted(lab_cols)],48)==lab_cols,"48h lab coverage")
    legacy=aligned(pd.read_csv(d/"medication_features_v2_48h.csv"),master.index,"legacy Rx")
    for col in g0list:
        if col.startswith("rx_"):
            same(master[col],legacy[col].map({0:"0",1:"1"}).fillna("Unknown"),"48h "+col,True)
        elif col!="los_days" and col not in lab_cols:
            same(master[col],g6[col].reindex(master.index),"G0 invariant "+col)
    numeric=master.select_dtypes("number")
    check(not np.isinf(numeric.to_numpy(dtype=float,na_value=np.nan)).any(),"infinite value")
    final_frame=master.reset_index()
    check(final_frame.shape==(6456,286) and final_frame.columns.is_unique,"final shape")
    check(final_frame[g.columns].equals(g),"exact G0 values, dtype, order or nulls")
    with TemporaryDirectory(dir=d,prefix=".master48-") as txn:
        temp=Path(txn)/final.name
        final_frame.to_parquet(temp,index=False)
        restored=pd.read_parquet(temp)
        check(restored.equals(final_frame) and restored[g.columns].equals(g),"reloaded values, dtype, order or nulls")
        if final.exists():
            check(pd.read_parquet(final).equals(final_frame),"conflicting existing master")
        else:
            os.link(temp,final)
    print(json.dumps({"path":str(final),"shape":list(final_frame.shape),"features":len(required),
        "6h_replayed":len(six),"48h_rows":len(master),"split":master.split.value_counts().to_dict(),
        "missing_feature_cells":int(master[sorted(required)].isna().sum().sum()),
        "sha256":digest(final)},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("stage",type=Path)
    args=parser.parse_args()
    build(args.root,args.stage)

