"""Produce aggregate evidence tables and a Korean report from completed outputs."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from prepare_labs import HOURS

def main(out):
    cutoff=pd.read_csv(out/'metrics_cutoff.csv')
    replay=pd.read_csv(out/'metrics_replay.csv')
    check=json.loads((out/'replay_check.json').read_text())
    numeric=['AUROC','AUPRC','Brier','Precision_at_20','Recall_at_20']
    joined=pd.concat([replay,cutoff],ignore_index=True)
    for group in ['eligible','common']:
        assert len(cutoff.query('population==@group'))==len(HOURS)*3
    assert cutoff.query("population=='common'").n.nunique()==1
    assert cutoff.query("population=='common'").events.nunique()==1
    assert (cutoff.selected==np.ceil(cutoff.n*.2)).all()
    assert np.allclose(cutoff.captured/cutoff.selected,cutoff.Precision_at_20)
    assert np.allclose(cutoff.captured/cutoff.events,cutoff.Recall_at_20)
    joined.to_csv(out/'metrics_all.csv',index=False,mode='x')
    qa=pd.read_csv(out/'lab_inputs/last_comparison_check.csv')
    q=qa.groupby(['split','hours'],as_index=False).agg(eligible=('eligible','first'),invalid=('invalid','first'),
        lost=('lost','sum'),gained=('gained','sum'),both_missing=('both_missing','sum'),both=('paired_both','sum'),
        source_changed=('event_replaced','sum'),value_changed=('value_changed','sum'),same_value=('replaced_same_value','sum'))
    assert ((q.lost+q.gained+q.both_missing+q.both)==9*q.eligible).all()
    q.to_csv(out/'last_summary.csv',index=False,mode='x')
    delays=[]
    for h in HOURS:
        a,b=[pd.read_parquet(out/'lab_inputs'/f'labs_{mode}_{h}.parquet') for mode in ['measured','stored']]
        assert a.index.equals(b.index)
        different=a.notna()&b.notna()&a.ne(b)
        lost=a.notna()&b.isna()
        delays.append(dict(hours=h,eligible=len(b),lost=int(lost.sum().sum()),different=int(different.sum().sum()),
                           affected_admissions=int((different|lost).any(axis=1).sum())))
    pd.DataFrame(delays).to_csv(out/'storage_effect.csv',index=False,mode='x')
    def table(lines,rows):
        return '\n'.join(['| '+' | '.join(lines)+' |','|'+'---|'*len(lines)]+['| '+' | '.join(map(str,r))+' |' for r in rows])
    def metric_table(frame):
        return table(['퇴원 전 시간','입원','재입원','선정','AUROC','AUPRC','Brier','Precision@20','Recall@20','포착'],
            [[r.hours,r.n,r.events,r.selected,*[f'{getattr(r,k):.4f}' for k in numeric],r.captured] for r in frame.itertuples()])
    report=['# M4_All TabPFN 예측 시점별 Validation 평가',
        '기존 분할의 1,153건(재입원 288건)을 사용했다. 입원 시각과 cutoff가 같으면 포함했고, 입원 전이면 별도 집계했다. 공통군은 48시간 전에도 적용 가능한 926건(재입원 248건)이다.',
        '## 퇴원 시점 원본 모델 재현',
        f"저장된 fitted 모델과 원래 순서의 66열, 32건 배치로 추론했다. 저장 확률과의 최대 절대차는 {check['max_abs']:.3g}, 상위 20% 일치는 {check['top20_overlap']}/231건이다.",
        metric_table(replay.query("mode=='historical_replay' and population=='eligible'")),
        '## 검사값 변경 및 결측 검산',
        '기존 0·6·12·24시간 결과는 검사별·분할별 원천 이벤트에서 다시 집계해 일치를 확인했다. 퇴원과 cutoff 양쪽에 수치가 있을 때만 수치 변경을 세었다. 동일 수치의 이벤트 교체는 별도로 집계했다. 두 시점 모두 결측이면 변경 0건이다. 아래 분모는 Validation 적용 가능 입원 × 검사 9종이다.',
        table(['퇴원 전 시간','적용 불가 입원','퇴원에만 있음','cutoff에만 있음','양쪽 결측','양쪽 관측','원천 교체','수치 변경','같은 값 교체'],
              [[r.hours,r.invalid,r.lost,r.gained,r.both_missing,r.both,r.source_changed,r.value_changed,r.same_value] for r in q.query("split=='validation'").itertuples()]),
        '## 시점별 예측 및 처방 입력의 차이',
        '주 분석은 측정·저장 시각이 모두 cutoff 이내인 혈액검사와 해당 시점의 처방 대리 정의를 사용했다. First는 입원 후 24시간과 cutoff 중 이른 시각까지, Last는 입원 시각 이후이면서 cutoff 직전 48시간으로 제한했다. 정상 범위 교정 및 추가 QRS 처리는 적용하지 않고 원본 입력 정의를 사용했다.',
        'ECG는 기존 180일 창의 수치와 v3 판독 분류, CXR은 기존 응급실/입원 연결 후보의 AP·PA 영상과 CheXpert 상태, Echo는 기존 365일 창의 TTE 항목별 수치를 사용했다. 시행·측정시각까지만 확인 가능하며 실제 결과 공개 시각은 검증할 수 없다.',
        '기존 처방 추출 SQL을 확인할 수 없어 원본 예측은 퇴원 시점의 저장 처방 5개를 사용해 별도로 재현했다. 주 분석에서는 원천 처방과 약국 입력시각을 연결했다. cutoff까지 입력된 처방 가운데 시작·종료가 cutoff 직전 24시간(입원 이후)과 겹치는 경구·경장 처방을 조회했다. 확인된 경구·경장 처방 중 약물명이 계열에 맞으면 1, 다른 약만 있으면 0, 해당 경로에서 확인할 기록이 없으면 Unknown으로 인코딩했다. 약물명·경로 사전은 prepare_updates.py에 있다. 처방 상태 변경의 과거 이력과 실제 투여 여부는 확인할 수 없다.',
        '퇴원 시점 기존 처방과의 불일치는 루프이뇨제 85건, 베타차단제 26건, ACEi 32건, ARB 24건, MRA 11건이다. 같은 입원이 중복될 수 있다. 원본 처방과 다른 0시간 주 분석을 기준으로 시점 효과를 해석한다.',
        '상위 20%는 각 평가군 안에서 별도로 순위를 정해 올림한 수만큼 선택했다. 동률은 기존 Validation 행 순서를 따랐다. AUPRC는 average precision이다.']
    for mode,title in [('stored','측정·저장시각과 시점별 처방'),('measured','측정시각만 적용한 혈액검사와 시점별 처방'),('stored_historical_rx','민감도 대조 · 측정·저장시각을 적용하고 실제 퇴원 처방을 고정')]:
        report.append('### '+title)
        if mode=='stored_historical_rx':report.append('조기 시점에서는 실제 퇴원 처방이 미래 정보일 수 있다. 이 조건은 처방 처리에 따른 차이를 보기 위한 후향 대조다.')
        for group,label in [('eligible','각 시점 적용 가능군'),('common','모든 시점 공통 적용 가능군')]:
            report.extend([label,metric_table(cutoff.query('mode==@mode and population==@group').sort_values('hours'))])
    report.extend(['## 저장시각 적용 영향',
        table(['퇴원 전 시간','혈액검사 슬롯 소실','양쪽 관측 수치 변경','영향받은 입원'],[[r['hours'],r['lost'],r['different'],r['affected_admissions']] for r in delays]),
        '## 해석과 검증 범위',
        '공통군은 같은 입원을 비교한다. 시점별 적용 가능군은 입원 기간과 재입원 비율이 달라질 수 있다. 이 결과는 실제 퇴원에서 역산한 가상 시점의 후향적 기술 비교다. 실제 운영 요청시각·결과 전달시각·모집단 일반화·차이의 통계적 유의성은 확인하지 않았다.',
        '원본 실험 및 모델 파일은 그대로 유지했다. 학습, 신규 예측변수, Bootstrap, Test 평가 및 API 수정은 수행하지 않았다.',
        '## 파일',
        'metrics_all.csv는 전체 평가표, last_summary.csv는 결측 검산, storage_effect.csv는 저장 지연 영향, zero_input_differences.csv는 0시간의 66열 대조, replay_check.json은 원본 모델과 열 목록 해시 및 확률 재현 오차다. 서버 cutoff_predictions/에 시점·조건별 66열 입력과 예측을 보관했다. historical_inputs.parquet 및 replay_predictions.parquet는 원본 퇴원 시점 재현 자료다.'])
    with (out/'validation_report.md').open('x',encoding='utf8') as f:f.write('\n\n'.join(report)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    main(parser.parse_args().out)
