"""Use raw event IDs and distinguish specimen and storage time at each cutoff."""
from design import *

def load_events(df):
    cols=K+['itemid','labevent_id','charttime','storetime','valuenum']
    chunks=[]
    for b in scan(RAW/'hosp/labevents.csv',cols,{'itemid':LAB,'hadm_id':df.index}):
        assert b.subject_id.eq(b.hadm_id.map(df.subject_id)).all()
        for key in ['charttime','storetime']:b[key]=pd.to_datetime(b[key],format='mixed',errors='raise')
        b['valuenum']=pd.to_numeric(b.valuenum,errors='coerce')
        b['admit']=b.hadm_id.map(df.admittime); b['discharge']=b.hadm_id.map(df.dischtime)
        b=b[b.charttime.between(b.admit,b.discharge)&np.isfinite(b.valuenum)].copy()
        b['labevent_id']=b.labevent_id.astype('int64')
        chunks.append(b)
    events=pd.concat(chunks,ignore_index=True)
    assert events.labevent_id.is_unique
    return events.sort_values(['hadm_id','itemid','charttime','storetime','labevent_id'],kind='stable')

def endpoint(events,side):
    selected=events.drop_duplicates('hadm_id',keep=side).set_index('hadm_id')
    return selection(selected.labevent_id,selected.valuenum)

def run_labs(df,audit,out):
    events=load_events(df)
    ref_units=pd.read_csv(audit/'lab_units.csv').groupby(['split','variable']).events.sum()
    result=[]; lag=[]; flow=[]; any_loss=[]
    baseline={}
    for h in HOURS:
        eligible=df.dischtime.sub(pd.Timedelta(hours=h)).ge(df.admittime)
        flags={k:pd.Series(False,index=df.index) for k in ['any_lab_lost','any_event_replaced','any_value_changed','any_delay_lost','any_delay_replaced']}
        for item,name in LAB.items():
            t=events.loc[events.itemid.eq(item)].copy()
            t['cutoff']=t.discharge-pd.Timedelta(hours=h)
            t=t[t.cutoff.ge(t.admit)&t.charttime.le(t.cutoff)]
            if h==0:
                cnt=t[t.storetime.le(t.cutoff)].groupby(t.hadm_id.map(df.split)).size()
                for split in ['train','validation']:assert cnt[split]==ref_units.loc[(split,name)]
            for side in ['first','last']:
                key=name+'_'+side
                s=t[t.charttime.le(t.admit+pd.Timedelta(hours=24))] if side=='first' else t[t.charttime.ge(t.cutoff-pd.Timedelta(hours=48))]
                stored=s.storetime.le(s.cutoff)
                measured=endpoint(s,side)
                current=endpoint(s[stored],side)
                if h==0:
                    np.testing.assert_allclose(current.value.reindex(df.index),df[key],rtol=1e-10,atol=1e-10,equal_nan=True)
                    baseline[key]=current
                result.extend(transitions(df,baseline[key],current,h,key))
                lag.extend(transitions(df,measured,current,h,key))
                a=baseline[key].reindex(df.index); b=current.reindex(df.index); c=measured.reindex(df.index)
                flags['any_lab_lost'] |= eligible&a.event.notna()&b.event.isna()
                flags['any_event_replaced'] |= a.event.notna()&b.event.notna()&a.event.ne(b.event)
                flags['any_value_changed'] |= a.value.notna()&b.value.notna()&a.value.ne(b.value)
                flags['any_delay_lost'] |= c.event.notna()&b.event.isna()
                flags['any_delay_replaced'] |= c.event.notna()&b.event.notna()&c.event.ne(b.event)
                cats=pd.DataFrame({'hadm_id':s.hadm_id,'measured_events':1,'stored_by_cutoff':stored.astype(int),
                    'stored_after_cutoff':s.storetime.gt(s.cutoff).astype(int),'storetime_missing':s.storetime.isna().astype(int)})
                counts=cats.groupby('hadm_id').sum().reindex(df.index,fill_value=0)
                for split,hist,idx in subsets(df):
                    totals=counts.loc[idx].sum().to_dict()
                    assert totals['measured_events']==totals['stored_by_cutoff']+totals['stored_after_cutoff']+totals['storetime_missing']
                    flow.append(dict(hours_before=h,split=split,history=hist,variable=key,**totals))
        mask=pd.DataFrame(flags)
        for split,hist,idx in subsets(df):
            any_loss.append(dict(hours_before=h,split=split,history=hist,n=len(idx),eligible=int(eligible[idx].sum()),**mask.loc[idx].sum().to_dict()))
    for name,rows in [('lab_vs_discharge',result),('lab_storage_vs_measurement',lag),('lab_window_events',flow),('lab_affected_admissions',any_loss)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',mode='x')

