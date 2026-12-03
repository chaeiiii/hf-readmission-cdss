"""Independently partition all nine Last measurements, then keep validation inputs only."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cutoff_sensitivity'))
from design import C, LAB, read_cohort, sha
from labs import load_events, endpoint

HOURS = (0, 6, 12, 24, 48)
def main(out, previous):
    df = read_cohort()
    config = json.loads((previous / 'run_config.json').read_text(encoding='utf8'))
    for file in [C/'hf_split_index.csv', C/'hf_baseline_merged.csv', C/'data/processed/hf_multimodal_features.csv']:
        assert sha(file) == config['source_hash'][file.name]
    historic = pd.read_csv(previous / 'lab_vs_discharge.csv').query("history=='all'").set_index(['split','hours_before','variable'])
    events = load_events(df)
    val = df.index[df.split.eq('validation')]
    saved = {}
    rows = []
    for h in HOURS:
        cutoff = df.dischtime - pd.Timedelta(hours=h)
        eligible = cutoff.ge(df.admittime)
        keep = events.hadm_id.map(eligible) & events.charttime.le(events.hadm_id.map(cutoff))
        seen = events.loc[keep]
        frames = {mode: pd.DataFrame(index=val[eligible[val]]) for mode in ['stored','measured']}
        for item, lab in LAB.items():
            group = seen.loc[seen.itemid.eq(item)]
            end = group.hadm_id.map(cutoff)
            for side, mask in [('first', group.charttime.le(group.admit+pd.Timedelta(days=1))),
                               ('last', group.charttime.ge(end-pd.Timedelta(days=2)))]:
                name = lab+'_'+side
                window = group.loc[mask]
                for mode, subset in [('measured',window),('stored',window.loc[window.storetime.le(end[mask])])]:
                    selected = endpoint(subset,side).reindex(df.index)
                    frames[mode][name] = selected.value
                    if mode != 'stored':
                        continue
                    if h == 0:
                        np.testing.assert_allclose(selected.value,df[name],rtol=0,atol=0,equal_nan=True)
                        saved[name] = selected
                    if side != 'last':
                        continue
                    ref = saved[name]
                    for split, pop in [('development',df),*df.groupby('split')]:
                        idx = pop.index[eligible[pop.index]]
                        x,y = ref.loc[idx],selected.loc[idx]
                        left,right = x.value.notna(),y.value.notna()
                        both = left & right
                        changed = (x.value[both] != y.value[both]).sum()
                        replaced = (x.event[both] != y.event[both]).sum()
                        counts = dict(lost=int((left & ~right).sum()),gained=int((~left & right).sum()),
                                      both_missing=int((~left & ~right).sum()),paired_both=int(both.sum()),
                                      value_changed=int(changed),event_replaced=int(replaced),
                                      replaced_same_value=int(replaced-changed))
                        assert sum(counts[k] for k in ['lost','gained','both_missing','paired_both']) == len(idx)
                        assert ((x.value[both]!=y.value[both]) & (x.event[both]==y.event[both])).sum()==0
                        if h < 48:
                            prior = historic.loc[(split,h,name)]
                            for k in counts.keys()-{'both_missing'}:
                                assert counts[k] == prior[k], (split,h,name,k)
                        rows.append(dict(hours=h,split=split,variable=name,eligible=len(idx),invalid=len(pop)-len(idx),**counts))
        for mode,frame in frames.items():
            frame.to_parquet(out/f'labs_{mode}_{h}.parquet')
    pd.DataFrame(rows).to_csv(out/'last_comparison_check.csv',index=False,mode='x')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('previous', type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    main(args.out,args.previous)
