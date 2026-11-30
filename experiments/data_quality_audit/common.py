"""Aggregate-only local audits. The server returns sorted flags/scores without identifiers.

HF_COHORT and MIMIC_ROOT select the local input directories (defaults: hf_cohort
and mimic in the working directory). HF_AUDIT_OUT overrides the output directory.
Remote comparisons require HF_AUDIT_SSH_HOST and HF_AUDIT_REMOTE_ROOT.
HF_AUDIT_REMOTE_PYTHON selects the remote interpreter (default: python3).
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as acsv
import pyarrow.compute as pc

C = Path(os.environ.get('HF_COHORT', 'hf_cohort')).expanduser()
RAW = Path(os.environ.get('MIMIC_ROOT', 'mimic')).expanduser()
OUT=Path(os.environ.get('HF_AUDIT_OUT','data_quality_audit_20261126_01'))
Y='readmission_30d_unplanned'
K=['subject_id','hadm_id']
LAB=dict(zip([50912,51006,50983,50971,51222,51301,51265,50882,50931],['creatinine','bun','sodium','potassium','hemoglobin','wbc','platelet','bicarbonate','glucose']))
MODELS=['TabPFN','MLP','TabM','FTTransformer']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def write(name,frame):
    OUT.mkdir(parents=True,exist_ok=True)
    if os.environ.get('HF_AVAILABILITY_ONLY')=='1': name='full_'+name
    pd.DataFrame(frame).to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig',mode='x')
def availability_frame():
    # No outcome or prediction columns read in full-cohort coverage mode.
    x=pd.read_csv(C/'data/cohort.csv',usecols=K+['admittime','dischtime'],parse_dates=['admittime','dischtime'])
    assert len(x)==8077 and x.hadm_id.is_unique
    x['split']='all_admissions'
    return x.set_index('hadm_id',drop=False)
def load():
    host = os.environ['HF_AUDIT_SSH_HOST']
    remote_root = os.environ['HF_AUDIT_REMOTE_ROOT']
    python = os.environ.get('HF_AUDIT_REMOTE_PYTHON', 'python3')
    command = (
        f'cd -- {shlex.quote(remote_root)} && PYTHONDONTWRITEBYTECODE=1 '
        f'{shlex.quote(python)} experiments/data_quality_audit/server_reference.py'
    )
    result = subprocess.run(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '--', host, command],
        check=True, capture_output=True,
    )
    meta=json.loads(result.stdout)
    split=pd.read_csv(C/'hf_split_index.csv')
    assert split.hadm_id.is_unique and not split[K].isna().any().any() and split.groupby('subject_id').split.nunique().eq(1).all()
    for key,p in [('hf_baseline_merged.csv',C/'hf_baseline_merged.csv'),('hf_split_index.csv',C/'hf_split_index.csv'),('hf_multimodal_features.csv',C/'data/processed/hf_multimodal_features.csv')]:
        assert sha(p)==meta['source_hash'][key]
    df=pd.read_csv(C/'hf_baseline_merged.csv').merge(split[split.split.ne('test')],on=K,validate='one_to_one').merge(pd.read_csv(C/'data/processed/hf_multimodal_features.csv'),on=K,validate='one_to_one').sort_values(K)
    val=df[df.split.eq('validation')]
    assert hashlib.sha256(val[K+[Y]].to_csv(index=False,lineterminator='\n').encode()).hexdigest()==meta['key_label_hash']
    ref=pd.DataFrame(meta.pop('rows'),index=val.index)
    df=df.join(ref)
    df['history']=pd.cut(df.prior_admission_count_365d,[-1,0,2,5,np.inf],labels=['0','1-2','3-5','6+']).astype(str)
    low=df.split.eq('validation') & df.prior_admission_count_365d.le(2)
    selected=ref[MODELS].any(axis=1).reindex(df.index,fill_value=False)
    df['group']=np.select([low&df[Y].eq(1)&~selected,low&df[Y].eq(1)&selected,low&df[Y].eq(0)],['A','B','C'],default='-')
    assert df.group.value_counts()[['A','B','C']].tolist()==[148,29,678]
    for col in ['admittime','dischtime']: df[col]=pd.to_datetime(df[col])
    return df.set_index('hadm_id',drop=False),meta,split

def scan(path,cols,filters):
    # Strings preserve original codes/units. Filter each batch before pandas conversion.
    reader=acsv.open_csv(str(path),read_options=acsv.ReadOptions(block_size=16*1024*1024),
        parse_options=acsv.ParseOptions(newlines_in_values=True),
        convert_options=acsv.ConvertOptions(include_columns=cols,column_types={c:pa.string() for c in cols},strings_can_be_null=True))
    values={c:pa.array([str(v) for v in vals]) for c,vals in filters.items()}
    for batch in reader:
        mask=None
        for c,vs in values.items():
            hit=pc.is_in(batch.column(c),value_set=vs)
            mask=hit if mask is None else pc.and_(hit,mask)
        part=batch.filter(mask).to_pandas()
        if len(part):
            for col in set(['subject_id','hadm_id','itemid']).intersection(part): part[col]=pd.to_numeric(part[col])
            yield part

def strata(df):
    if 'group' not in df:
        yield 'all_admissions','all','all',df
        return
    for name,g in df.groupby('split'):
        yield name,'all','all',g
        for key,sub in g.groupby('history'): yield name,key,'all',sub
    for grp,g in df[df.group.ne('-')].groupby('group'):
        yield 'validation','0-2',grp,g
        for key,sub in g.groupby('history'): yield 'validation',key,grp,sub

def describe(df, fields, filename):
    rows=[]
    for split,hist,grp,g in strata(df):
        for c in fields:
            x=pd.to_numeric(g[c],errors='raise').dropna().astype(float)
            rows.append(dict(split=split,history=hist,group=grp,variable=c,n=len(g),patients=g.subject_id.nunique(),observed=len(x),
                mean=x.mean(),sd=x.std(),p25=x.quantile(.25),median=x.median(),p75=x.quantile(.75),
                patient_equal_mean=x.groupby(g.loc[x.index,'subject_id']).mean().mean()))
    write(filename,rows)

