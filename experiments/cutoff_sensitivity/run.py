"""Run from the project root. The output directory must be new; no row data are saved."""
import argparse
import json
import platform
import pyarrow
from design import *
from labs import run_labs

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    hashes=json.loads((args.audit/'execution_config.json').read_text(encoding='utf8'))['source_hash']
    for name,path in [('hf_split_index.csv',C/'hf_split_index.csv'),('hf_baseline_merged.csv',C/'hf_baseline_merged.csv'),('hf_multimodal_features.csv',C/'data/processed/hf_multimodal_features.csv')]:
        assert sha(path)==hashes[name]
    sources=pd.read_csv(args.audit/'local_source_manifest.csv')
    required=[RAW/'hosp/labevents.csv',C/'ecg/record_list.csv',C/'ecg/machine_measurements.csv',C/'ecg/features/ecg_features_180d_v3.csv',C/'cxr/cxr_ed_image_matches.csv',C/'cxr/features/cxr_features_14labels.csv',C/'echo/structured-measurement.csv.gz']
    provenance={}
    for f in required:
        # Permit mirrored source roots on a secure analysis host.
        rows=sources[sources.source.str.replace('\\','/',regex=False).str.endswith('/'+f.name)]
        assert len(rows)==1
        row=rows.iloc[0];assert f.stat().st_size==row.bytes
        if pd.notna(row.sha256):assert sha(f)==row.sha256
        else:assert f.stat().st_mtime_ns==row.mtime_ns
        provenance[str(f)]=dict(bytes=int(row.bytes),mtime_ns=int(f.stat().st_mtime_ns),sha256=None if pd.isna(row.sha256) else row.sha256)
    df=read_cohort()
    args.out.mkdir(parents=True,exist_ok=False)
    config=dict(cutoffs_hours_before_discharge=list(HOURS),split=['train','validation'],source_hash=hashes,
        sources=provenance,audit=str(args.audit),audit_hashes={f:sha(args.audit/f) for f in ['execution_config.json','lab_event_audit.csv','lab_units.csv','modality_linkage_audit.csv','local_source_manifest.csv','group_modalities.csv']},
        invalid='cutoff < admission, accounted separately; equality eligible',boundaries='inclusive',first='admit through min(admit+24h, cutoff)',
        last='max(admit, cutoff-48h) through cutoff',lab_primary='finite numeric and charttime <= cutoff and storetime <= cutoff',
        imaging='acquisition proxy; report release times not verified',echo='latest per measurement; measurement ID or acquisition time as identified in table',
        python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,pyarrow=pyarrow.__version__)
    (args.out/'run_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf8')
    pd.DataFrame([r for h in HOURS for r in los_rows(df,h)]).to_csv(args.out/'cutoff_los.csv',index=False,encoding='utf-8-sig')
    run_labs(df,args.audit,args.out)
    from imaging import run_imaging
    run_imaging(df,args.audit,args.out)
    from report import finish
    finish(args.out)
if __name__=='__main__':main()

