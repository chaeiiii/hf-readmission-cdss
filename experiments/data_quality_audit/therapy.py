"""Medication availability and provenance; all derived per-admission indicators are transient."""
from common import *
loop=r'\b(?:furosemide|lasix|bumetanide|bumex|torsemide|demadex|ethacrynic acid)\b'
df=availability_frame() if os.environ.get('HF_AVAILABILITY_ONLY')=='1' else load()[0]
fields={}
def mark(name,ids):
    fields[name]=df.index.isin(ids)
def read(table,cols):
    return pd.concat(scan(RAW/('hosp/'+table+'.csv'),cols,{'hadm_id':df.index}),ignore_index=True)
rx=read('prescriptions',K+['pharmacy_id','starttime','stoptime','drug','route','dose_val_rx','dose_unit_rx'])
assert rx.subject_id.eq(rx.hadm_id.map(df.subject_id)).all()
start=pd.to_datetime(rx.starttime); stop=pd.to_datetime(rx.stoptime)
dis=rx.hadm_id.map(df.dischtime); adm=rx.hadm_id.map(df.admittime)
ok=start.le(dis)&stop.ge(dis-pd.Timedelta(hours=24))&stop.ge(adm)&rx.drug.notna()
isloop=rx.drug.str.contains(loop,case=False,na=False)
enteral=rx.route.str.upper().isin(['PO','PO/NG','NG','NGT','ORAL','G TUBE','OG','GT','J TUBE','PO/GT','PO/NGT'])
for key,mask in {'rx_row':rx.drug.notna(),'rx_active_last24_proxy':ok,'rx_loop_any_route_proxy':ok&isloop,'rx_loop_enteral_proxy':ok&isloop&enteral,'rx_loop_IV_proxy':ok&isloop&rx.route.str.contains('IV|INTRAVENOUS',case=False,na=False),'rx_loop_dose_route_documented':ok&isloop&rx.route.notna()&rx.dose_val_rx.notna()&rx.dose_unit_rx.notna()}.items(): mark(key,rx.loc[mask,'hadm_id'])
g=rx.loc[isloop&rx.dose_val_rx.notna()&rx.dose_unit_rx.notna()&start.between(adm,dis)].copy()
g['regimen']=g.drug.str.lower()+'|'+g.dose_val_rx+'|'+g.dose_unit_rx.fillna('')+'|'+g.route.fillna('')
n=g.groupby('hadm_id').regimen.nunique();mark('loop_multiple_order_regimens_proxy',n[n.ge(2)].index)
# Pharmacy process-type distribution provides an explicit check for discharge orders.
ph=read('pharmacy',K+['proc_type','entertime','verifiedtime','medication'])
time=pd.to_datetime(ph.entertime); dis=ph.hadm_id.map(df.dischtime)
ph=ph[time.le(dis)&time.ge(ph.hadm_id.map(df.admittime))].copy()
ph['split']=ph.hadm_id.map(df.split)
write('pharmacy_process_types',ph.groupby(['split','proc_type'],dropna=False).agg(records=('hadm_id','size'),admissions=('hadm_id','nunique')).reset_index())
mark('pharmacy_discharge_text_proxy',ph.loc[ph.proc_type.str.contains('discharg',case=False,na=False),'hadm_id'])
med=read('emar',K+['emar_id','charttime','storetime','medication','event_txt'])
assert med.subject_id.eq(med.hadm_id.map(df.subject_id)).all()
when=pd.to_datetime(med.charttime);stored=pd.to_datetime(med.storetime);dis=med.hadm_id.map(df.dischtime)
valid=when.between(med.hadm_id.map(df.admittime),dis)&stored.le(dis)
admin=med.event_txt.str.lower().eq('administered')
mark('emar_any_event',med.loc[valid,'hadm_id']);mark('emar_administered',med.loc[valid&admin,'hadm_id'])
d=med[valid&admin&med.medication.str.contains(loop,case=False,na=False)].copy()
mark('emar_loop_administered',d.hadm_id)
d=d.drop_duplicates(['subject_id','emar_id'])
detail=[]
for b in scan(RAW/'hosp/emar_detail.csv',['subject_id','emar_id','dose_given','dose_given_unit','route'],{'emar_id':d.emar_id}):
    detail.append(b)
full=pd.concat(detail).merge(d[K+['emar_id']],on=['subject_id','emar_id'],validate='many_to_one')
# Component and parent rows can hold complementary fields for the same administration.
full['dose_complete']=pd.to_numeric(full.dose_given,errors='coerce').gt(0)&full.dose_given_unit.notna()
full['route_complete']=full.route.notna()
ev=full.groupby(['hadm_id','emar_id'])[['dose_complete','route_complete']].any().reset_index()
mark('emar_loop_given_dose_unit_route',ev.loc[ev.dose_complete&ev.route_complete,'hadm_id'])
describe(df.assign(**fields),list(fields),'group_therapy')

