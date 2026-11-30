"""Build compact summaries and the Korean report from aggregate CSVs only."""
from pathlib import Path
import pandas as pd
import numpy as np

def mtable(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def summarize_labs(frame):
    frame=frame.copy()
    frame['endpoint']=frame.variable.str.rsplit('_',n=1).str[-1]
    keys=['hours_before','split','history','endpoint']
    n=['n','eligible','invalid']
    counts=['baseline_available_all','baseline_available_eligible','baseline_available_invalid','available','lost','gained','event_replaced','value_changed','replaced_same_value']
    summary=frame.groupby(keys,as_index=False).agg({**dict.fromkeys(n,'first'),**dict.fromkeys(counts,'sum')})
    summary['slots_all']=summary.n*9
    summary['slots_eligible']=summary.eligible*9
    summary['available_pct_all']=100*summary.available/summary.slots_all
    summary['available_pct_eligible']=100*summary.available/summary.slots_eligible
    summary['net_change_pp_eligible']=100*(summary.available-summary.baseline_available_eligible)/summary.slots_eligible
    return summary

def finish(out):
    def read(name):return pd.read_csv(out/(name+'.csv'))
    los=read('cutoff_los')
    lab=summarize_labs(read('lab_vs_discharge'))
    lag=summarize_labs(read('lab_storage_vs_measurement'))
    lab.to_csv(out/'lab_cutoff_summary.csv',index=False,encoding='utf-8-sig',mode='x')
    lag.to_csv(out/'lab_storage_summary.csv',index=False,encoding='utf-8-sig',mode='x')
    image=read('imaging_vs_discharge')
    anyloss=read('lab_affected_admissions')
    for t in (lab,lag,image):
        assert (t.available==t.baseline_available_eligible-t.lost+t.gained).all()
        assert (t.baseline_available_all==t.baseline_available_eligible+t.baseline_available_invalid).all()
        assert (t.n==t.eligible+t.invalid).all()
    for t in [lab,image]:
        z=t[t.hours_before.eq(0)]
        assert z[['lost','gained','event_replaced']].eq(0).all().all()
    assert set(los.hours_before)=={0,6,12,24} and len(los)==60
    def panel(t,split='development',history='all'):
        return t[t.split.eq(split)&t.history.eq(history)]
    def one(t,h):return t[t.hours_before.eq(h)].iloc[0]
    cuts=[0,6,12,24]
    def pct(x):return f'{x:.2f}%'
    ls=panel(los); f=panel(lab[lab.endpoint.eq('first')]); l=panel(lab[lab.endpoint.eq('last')])
    rows=[]; imgrows=[]; storerows=[]
    for h in cuts:
        a,b,c=one(ls,h),one(f,h),one(l,h)
        rows.append([h,f'{int(a.invalid):,} ({pct(a.invalid_pct)})',f'{a.cutoff_median_hours_eligible:.1f}',pct(b.available_pct_all),pct(c.available_pct_all),f'{int(c.lost):,} / {int(c.gained):,}',f'{int(c.event_replaced):,} / {int(c.value_changed):,}'])
        imgrow=[h]
        for name in ['ECG_study','CXR_study','Echo_model3_latest_time']:
            d=one(panel(image[image.variable.eq(name)]),h)
            imgrow.append(f'{int(d.available):,} ({pct(d.available_pct_all)}) / {int(d.lost)} / {int(d.event_replaced)}')
        imgrows.append(imgrow)
        st=[h]
        for name in ['first','last']:
            d=one(panel(lag[lag.endpoint.eq(name)]),h)
            st.extend([f'{int(d.lost):,}',f'{int(d.event_replaced):,}',f'{int(d.value_changed):,}'])
        d=one(panel(anyloss),h)
        st.append(f'{int(d.any_delay_lost):,}')
        storerows.append(st)
    strata=[]
    for history in ['0','1-2','3-5','6+']:
        for h in [6,12,24]:
            a=one(panel(los,history=history),h)
            d=one(panel(lab[lab.endpoint.eq('last')],history=history),h)
            loss=one(panel(anyloss,history=history),h)
            strata.append([history,h,int(a.n),int(a.invalid),pct(d.available_pct_eligible),f'{d.net_change_pp_eligible:+.2f}',pct(100*loss.any_value_changed/loss.eligible)])
    subgroup6=[s for s in strata if s[1]==6]
    row6,row12,row24=(one(l,h) for h in (6,12,24))
    text=[
        '# 심부전 CDSS 예측 시점별 데이터 확보율 및 정보 손실',
        'Train 5,705건과 Validation 1,153건, 총 6,858건을 같은 입원끼리 비교했다. 결과변수와 예측확률을 사용하지 않았다. 시각을 실제 퇴원에서 각각 6·12·24시간 뺀 가상 분석이다. 실제 퇴원 예정 요청 시각이나 그 시점의 예측 성능을 재현하지 않는다.',
        '## 입원 시각 · LOS · 혈액검사',
        mtable(['퇴원 전(h)','입원 전이어서 적용 불가','적용 가능군 LOS 중앙값(h)','First 확보율','Last 확보율','Last 소실 / 새 확보','Last 이벤트 교체 / 수치 변경'],rows),
        '확보율 분모는 전체 입원 × 검사 9종(61,722개 슬롯)이다. 적용 불가 입원은 별도 상태로 계수하고 전체 분모를 유지했다. 소실·새 확보·교체는 해당 cutoff를 적용할 수 있는 같은 입원과 실제 퇴원을 비교한 건수다. 교체는 양쪽 모두 값이 있으나 labevent_id가 바뀐 경우, 수치 변경은 그중 값도 달라진 경우다. Last는 이동하는 48시간 창이므로 퇴원 기준에서 결측이던 검사가 새로 들어올 수도 있다. 순확보율만 보면 이 교체가 드러나지 않는다.',
        '선정 규칙은 양 끝 시각을 포함한다. First는 입원부터 입원 후 24시간과 cutoff 중 이른 시각까지, Last는 입원시각과 cutoff−48시간 중 늦은 시각부터 cutoff까지다. 유한 수치이며 charttime과 storetime 모두 cutoff 이하인 행을 사용했다. 정렬과 동률 처리는 기존 코드와 동일하게 charttime, storetime, labevent_id를 따른다. cutoff와 입원 시각이 같은 경우 LOS 0으로 적용 가능하다. 적용 가능 입원마다 LOS가 각각 정확히 6·12·24시간 감소했다. 음수 LOS를 0으로 대체하지 않았다.',
        '## 채혈과 결과 저장 사이의 손실',
        mtable(['퇴원 전(h)','First 저장 조건 추가로 소실','First 이벤트 교체','First 값 변경','Last 저장 조건 추가로 소실','Last 이벤트 교체','Last 값 변경','한 항목 이상 소실한 입원'],storerows),
        '위 표의 대조는 같은 cutoff에서 채혈시각만 적용한 선택이다. 저장 조건을 추가하면 당시 아직 저장되지 않은 검사 대신 앞선 기록이 선택되거나 값 자체가 없어진다. 저장시각이 없는 행도 가용으로 인정하지 않았다. lab_window_events.csv에서 늦은 저장과 시각 결측을 구분한다. storetime은 원천 시스템 저장 시각이며 실제 서비스 화면에서 최초 조회 가능했던 시각은 확인할 수 없다.',
        '## ECG · CXR · Echo',
        mtable(['퇴원 전(h)','ECG 확보(%) / 소실 / 검사 교체','CXR 확보(%) / 소실 / 검사 교체','Echo 3종 중 하나 확보(%) / 소실 / 최신 시각 변경'],imgrows),
        '분모는 전체 입원 6,858건이다. ECG는 입원 180일 전부터 허용된 기기-기록 시각 일치 검사, CXR은 기존 ED/입원 연결 후보 중 AP·PA 검사, Echo는 입원 365일 전부터 TTE를 허용했다. 각 cutoff 이후 시행분은 제외했다. ECG·CXR 교체는 study_id로 확인했다. Echo의 세 수치(LVEF, LVEDD, LA)는 항목별 마지막 측정행을 선택한 뒤 기존 LVEF 0 결측 처리 규칙을 적용했다. 표에는 확보한 세 항목 중 가장 최근 측정시각의 변경을 표시했다. 동일 시각의 여러 검사를 분리할 검사 단위 ID는 검증할 수 없었다. 항목별 measurement_id 교체 및 기존 감사와 같은 5종 기준 최신 시각도 CSV에 있다.',
        '세 영상 모달리티 모두 시행시각과 선택 원천은 확인했다. ECG 판독 확정·공개, CXR 최종 판독·CheXpert 결과 생성, Echo 측정 결과 승인·조회 시각은 연결된 자료로 검증 불가다. 따라서 영상 표의 비율은 시행·측정 기준 확보율이며, 실시간 판독 결과 확보율은 산출하지 않았다.',
        '## 최근 365일 입원 이력',
        mtable(['이전 입원','퇴원 전(h)','입원 수','불가','적용 가능군 Last 확보율','같은 입원 퇴원 대비 변화(%p)','18항목 중 한 수치 이상 교체된 입원 비율¹'],strata),
        '¹ 양 시점 모두 관측된 수치의 변경으로, 값 소실만 있는 입원은 이 지표에 포함하지 않는다. 분모는 해당 그룹·cutoff의 적용 가능 입원이다. 각 그룹의 LOS·검사 빈도·관찰 기회가 다르다. 비교는 기술 통계이며 이력에 의한 인과효과로 해석할 수 없다. 모든 CSV에는 Train·Validation 분리, 합산, 0/1~2/3~5/6회 이상 구분이 들어 있다.',
        '## cutoff 후보',
        f'정보 보존을 우선하는 첫 운영 검증 후보는 **퇴원 6시간 전**이다. 해당 시점에 Last가 퇴원 대조군과 다른 원천 검사로 교체되는 슬롯은 {int(row6.event_replaced):,}개로, 12시간({int(row12.event_replaced):,}) 및 24시간({int(row24.event_replaced):,})보다 적었다. 실제 퇴원 시점은 재현 대조에는 적합하지만 사전 개입 여유가 없다. 6시간은 개입 시간이 짧고, 12시간은 준비 시간이 6시간 더 길면서 당일 검사 결과의 손실·교체를 더 감수해야 한다. 24시간은 계획 수립 여유가 가장 크지만 단기 입원의 적용 불가와 최신 검사 교체가 가장 많다. 실제 요청시각 로그와 필요한 진료 준비 시간이 없는 상태에서 정한 예비 후보이며 운영 임계값이나 모델 선택을 의미하지 않는다.',
        '## 검산 및 파일',
        '0시간에서 기존 18개 검사 입력의 값·결측을 모두 대조하고 이전 감사의 원천 이벤트 수를 검사·분할별로 재현했다. ECG·CXR 선택 ID, ECG 3개 수치, Echo 3개 수치 및 모달리티별 기존 감사의 대조군 확보 건수를 확인했다. 각 cutoff에서 현재 확보 = 적용 가능군 대조 확보 − 소실 + 새 확보가 성립했다. 행별 파일을 저장하지 않았다.',
        '- [cutoff 적용 가능 여부 및 LOS](cutoff_los.csv)\n- [검사별 확보·소실·값 및 이벤트 변경](lab_vs_discharge.csv) · [검사 슬롯 요약](lab_cutoff_summary.csv)\n- [저장 조건에 따른 선택 차이](lab_storage_vs_measurement.csv) · [저장 조건 요약](lab_storage_summary.csv) · [창 내 원천 이벤트 수](lab_window_events.csv)\n- [영향받는 고유 입원 수](lab_affected_admissions.csv) · [영상 검사 및 Echo 항목별 결과](imaging_vs_discharge.csv)\n- [실행 설정과 입력 식별 정보](run_config.json)',
        '재현할 때 기존 감사와 같은 원천 환경에서 프로젝트 루트 기준으로 python experiments/cutoff_sensitivity/run.py --audit <기존 감사 폴더> --out <새 폴더>를 실행한다. HF_COHORT와 MIMIC_ROOT로 원천 경로를 지정할 수 있다. 분석 코드와 보고서는 새 폴더에만 기록한다.'
    ]
    (out/'cutoff_report.md').write_text('\n\n'.join(text)+'\n',encoding='utf8')

