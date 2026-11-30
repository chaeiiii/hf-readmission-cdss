"""Audit raw hospital and ICU event tables, one pass per file, aggregate output only."""
import sys
from common import *

def labs(df):
    cols=['subject_id','hadm_id','itemid','labevent_id','charttime','storetime','valuenum','valueuom','ref_range_lower','ref_range_upper']
    parts=[]
    for b in scan(RAW/'hosp/labevents.csv',cols,{'itemid':LAB,'hadm_id':df.index}):
        for c in ['charttime','storetime']: b[c]=pd.to_datetime(b[c])
        b['valuenum']=pd.to_numeric(b.valuenum,errors='coerce')
        assert b.subject_id.eq(b.hadm_id.map(df.subject_id)).all()
        ad=b.hadm_id.map(df.admittime); dis=b.hadm_id.map(df.dischtime)
        valid=b.charttime.between(ad,dis)&b.storetime.le(dis)&np.isfinite(b.valuenum)
        parts.append(b[valid].copy())
    e=pd.concat(parts,ignore_index=True)
    e['labevent_id']=e.labevent_id.astype('int64')
    e=e.sort_values(['hadm_id','itemid','charttime','storetime','labevent_id'])
    e['split']=e.hadm_id.map(df.split)
    fields={}; rows=[]; units=[]
    for item,name in LAB.items():
        t=e[e.itemid.eq(item)].copy()
        g=t.groupby('hadm_id')
        first=t.drop_duplicates('hadm_id',keep='first').set_index('hadm_id')
        last=t.drop_duplicates('hadm_id',keep='last').set_index('hadm_id')
        earliest=(first.charttime-df.admittime).dt.total_seconds()/3600
        latest=(df.dischtime-last.charttime).dt.total_seconds()/3600
        n=g.size().reindex(df.index,fill_value=0)
        times=g.charttime.nunique().reindex(df.index,fill_value=0)
        flags=t.ref_range_lower.notna()&t.ref_range_upper.notna()
        eligible_last=last.ref_range_lower.notna()&last.ref_range_upper.notna()
        fields[name+'_count']=n
        fields[name+'_last_hours']=latest
        fields[name+'_same_event']=(first.labevent_id==last.labevent_id).reindex(df.index)
        for part,sub in df.groupby('split'):
            idx=sub.index
            s=t[t.hadm_id.isin(idx)]
            for unit,unit_rows in s.groupby('valueuom',dropna=False):
                units.append(dict(split=part,variable=name,unit=unit,events=len(unit_rows),admissions=unit_rows.hadm_id.nunique(),min=unit_rows.valuenum.min(),max=unit_rows.valuenum.max()))
            row=dict(split=part,variable=name,n=len(idx),measured=int(n[idx].gt(0).sum()),single_event=int(n[idx].eq(1).sum()),multiple_events=int(n[idx].ge(2).sum()),
                distinct_times_ge2=int(times[idx].ge(2).sum()),intermediate_event=int(n[idx].ge(3).sum()),
                last_with_reference=int(eligible_last.reindex(idx,fill_value=False).sum()),
                all_events_with_reference=int(flags.groupby(t.hadm_id).all().reindex(idx,fill_value=False).sum()),
                reversed=int((first.charttime>last.charttime).reindex(idx,fill_value=False).sum()))
            for side,raw,window in [('first',first,earliest.le(24)),('last',last,latest.le(48))]:
                src=raw.valuenum.reindex(idx)
                target=sub[name+'_'+side]
                def mismatches(candidate): return int((~np.isclose(candidate,target,equal_nan=True)).sum())
                row[side+'_unwindowed_mismatch']=mismatches(src)
                row[side+'_windowed_mismatch']=mismatches(src.where(window.reindex(idx,fill_value=False)))
                row[side+'_observed_outside_window']=int((target.notna() & ~window.reindex(idx,fill_value=False)).sum())
                endpoints=target.eq(target.min())|target.eq(target.max())
                row[side+'_extreme_rows']=int(endpoints.sum())
                row[side+'_extreme_source_mismatches']=int((endpoints & ~np.isclose(src,target,equal_nan=True)).sum())
            row['distinct_time_delta_with_both_inputs']=int((times[idx].ge(2)&sub[name+'_first'].notna()&sub[name+'_last'].notna()).sum())
            if '--endpoint-identity' in sys.argv:
                both=sub[name+'_first'].notna()&sub[name+'_last'].notna()
                row['both_model_endpoints']=int(both.sum())
                row['same_original_event_both_inputs']=int((both & n[idx].eq(1)).sum())
                row['different_original_events_equal_values']=int((both & n[idx].gt(1) & sub[name+'_first'].eq(sub[name+'_last'])).sum())
            row['last_chart_within_24h']=int(latest[idx].between(0,24).sum())
            row['last_stored_after_chart']=int((last.storetime>last.charttime).reindex(idx,fill_value=False).sum())
            rows.append(row)
    if '--endpoint-identity' in sys.argv:
        result=pd.DataFrame(rows)
        prior=pd.read_csv(OUT/'lab_event_audit.csv')
        pd.testing.assert_frame_equal(prior,result[prior.columns],check_dtype=False)
        write('lab_endpoint_identity',result[['split','variable','n','both_model_endpoints','same_original_event_both_inputs','different_original_events_equal_values']])
        return
    write('lab_event_audit',rows);write('lab_units',units)
    detail=pd.DataFrame(fields,index=df.index)
    describe(df.join(detail),list(detail),'group_labs')
    print('laboratory complete',len(e),flush=True)

def icu(df):
    mapping={220045:'heart_rate',220050:'sbp',220179:'sbp',220210:'resp_rate',220277:'spo2',224639:'weight_kg',226512:'weight_kg',224057:'mobility',224086:'activity',229319:'mobility',229321:'mobility',229323:'dyspnea',224862:'edema'}
    cols=['subject_id','hadm_id','itemid','charttime','storetime','value','valuenum']
    hits={}; recent={}; days=[]
    for b in scan(RAW/'icu/chartevents.csv',cols,{'itemid':mapping,'hadm_id':df.index}):
        assert b.subject_id.eq(b.hadm_id.map(df.subject_id)).all()
        stamp=pd.to_datetime(b.charttime); stored=pd.to_datetime(b.storetime)
        dis=b.hadm_id.map(df.dischtime)
        ok=stamp.between(b.hadm_id.map(df.admittime),dis)&stored.le(dis)&b.value.notna()
        temp=b.loc[ok,['hadm_id','itemid']].copy()
        temp['kind']=temp.itemid.map(mapping)
        temp['recent']=(dis[ok]-stamp[ok]).dt.total_seconds().le(86400)
        for kind,sub in temp.groupby('kind'):
            hits.setdefault(kind,set()).update(sub.hadm_id)
            recent.setdefault(kind,set()).update(sub.loc[sub.recent,'hadm_id'])
        w=ok&b.itemid.isin([224639,226512])&pd.to_numeric(b.valuenum,errors='coerce').gt(0)
        if w.any(): days.append(pd.DataFrame({'hadm_id':b.hadm_id[w],'day':stamp[w].dt.normalize()}))
    fields={}
    for kind in sorted(set(mapping.values())):
        fields['icu_'+kind+'_any']=df.index.isin(hits.get(kind,set()))
        fields['icu_'+kind+'_last24']=df.index.isin(recent.get(kind,set()))
    weights=pd.concat(days).groupby('hadm_id').day.nunique()
    fields['icu_weight_2days']=df.index.isin(weights[weights.ge(2)].index)
    stays=pd.read_csv(RAW/'icu/icustays.csv',usecols=K)
    fields['icu_stay']=df.index.isin(stays.hadm_id)
    describe(df.assign(**fields),list(fields),'group_icu')
    print('ICU complete',flush=True)

if __name__=='__main__':
    frame=availability_frame() if os.environ.get('HF_AVAILABILITY_ONLY')=='1' else load()[0]
    {'labs':labs,'icu':icu}[sys.argv[1]](frame)

