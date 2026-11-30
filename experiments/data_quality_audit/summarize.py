"""Summarize aggregate audit artifacts. No individual records used in this step."""
from common import *
def read(name): return pd.read_csv(OUT/(name+'.csv'))
tables=['inputs','labs','modalities','clinical_sources','therapy','icu','other_sources']
summary=pd.concat([read('group_'+t).assign(source=t) for t in tables],ignore_index=True)
groups=summary[summary.group.isin(['A','B','C'])].copy()
write('missed_group_comparison',groups)
effects=[]
for (history,var),g in groups.groupby(['history','variable']):
    t=g.set_index('group')
    for a,b in [('A','B'),('A','C'),('B','C')]:
        if min(t.at[a,'observed'],t.at[b,'observed'])<2:continue
        diff=t.at[a,'mean']-t.at[b,'mean']
        scale=np.sqrt((t.at[a,'sd']**2+t.at[b,'sd']**2)/2)
        effects.append(dict(history=history,variable=var,contrast=a+'-'+b,n1=t.at[a,'observed'],n2=t.at[b,'observed'],
            difference=diff,smd=diff/scale if scale>0 else None,
            patient_equal_difference=t.at[a,'patient_equal_mean']-t.at[b,'patient_equal_mean']))
write('group_effect_sizes',effects)
lab=read('lab_event_audit')
full=pd.concat([read('full_group_'+t) for t in ['icu','therapy','other_sources']])
candidates=[]
def add(domain,var,scope,n,k,source,rule,service):
    candidates.append(dict(domain=domain,candidate=var,scope=scope,denominator=n,available=k,unavailable=n-k if pd.notna(k) else None,
                           available_pct=100*k/n if pd.notna(k) else None,source=source,eligibility=rule,service=service))
for _,r in lab.iterrows():
    for name,rule,note in [('Delta','distinct_time_delta_with_both_inputs','기존 창의 양 끝 값이 있고 시각이 다름'),('Min/Max','measured','적격 수치 1회 이상'),('Mean/Median','measured','적격 수치 1회 이상'),('Slope','distinct_times_ge2','서로 다른 측정시각 2개 이상'),('Measurement Count','measured','양의 횟수 관찰; 나머지는 관찰된 적격 이벤트 0건'),('Abnormal Last','last_with_reference','입원 중 마지막 적격 이벤트에 상·하한 모두 존재; 기존 Last 48h 조건 적용 전'),('Abnormal Frequency','all_events_with_reference','한 번 이상 측정 및 모든 적격 검사에 상·하한 존재'),('Time Since Last','measured','입원 중 적격 검사 시각 존재'),('Intermediate values','intermediate_event','적격 이벤트 3건 이상')]:
        add('lab',r.variable+' / '+name,r.split,r.n,r[rule],'hosp/labevents',note,'예정 시점까지 보고된 이벤트만 사용; 실제 값 생성 안 함')
for scope,frame in [('all_admissions',full),('development',summary[(summary.history=='all')&summary.source.isin(tables[2:])])]:
    for _,r in frame.iterrows():
        if not (r.variable.startswith(('icu_','emar','rx_','omr_','loop_','pharmacy','pmh_','discharge_','destination','marital','ecg_','cxr_','echo_','septal_','mv_','ntprobnp','albumin'))):continue
        if 'hours' in r.variable:continue
        add('coverage',r.variable,r.split,int(r.n),int(round(r['mean']*r.observed)),r.get('source','whole-cohort source tables'),'기록 조건은 해당 원천 감사 코드 참조; 비율 분모는 전체 해당 분할','검사 확정·처방·서명 시점 별도 확인; ICU 항목은 ICU에서만')
for name,src in [('퇴원 예정시각','예정/주문 이력'),('가정 내 돌봄 제공자·지원 수준','퇴원 계획 경과기록'),('전체 병동 퇴원 직전 활력·증상·기능 상태','일반병동 flowsheet'),('확정 퇴원약 조정 목록','처방조정 문서'),('원문 노트 최초 조회 가능 시각','서명·수정 이력')]:
    add('unverified',name,'all_admissions',8077,None,src,'대상 원천 또는 시점이 불명; 결측률 계산 불가','운영 연계 확인 전 사용 보류')
write('additional_variable_feasibility',candidates)
leak=[
('퇴원 예정시각','직전 서비스 기준점','예정·주문 시각 필드 미확보','6,858 개발 입원 전부','누출 발생 건수 판정 불가','예측 요청 생성 시각과 최초 이용 시각을 서버에서 함께 기록'),
('LOS','실제 dischtime − admittime','개발 6,858건 원천 재계산 일치','6,858','실제 퇴원 이전에는 최종 LOS 미정','예정 시점 현재 경과시간으로 정의 재검토'),
('First/Last 검사','채혈 및 storetime ≤ 실제 퇴원, First 24h / Last 48h','9종 양 끝 원천 수치·결측 일치, 마지막 결과 저장이 채혈보다 늦음','59,045 입원×검사 조합에 관측 존재','예정 시점 이후 결과 혼입 가능; 실제 건수 불명','charttime와 storetime 둘 다 요청 이전 조건'),
('이뇨제·처방','실제 퇴원 전 24h 창·경구/경장','공유 처방표와 입력 일치; 처방/투여 구분','개발 6,858','미래 종료시각·퇴원시각 참조 위험','처방 생성/확인/실제 투약 스냅샷 분리'),
('ECG/CXR/Echo','검사 시행 시각 ≤ 실제 퇴원','선택 검사·수치 재연결; 판독 공개시각 없음','검사별 건수 group_modalities.csv','시행 전후 판정 가능, 보고서 가용시각 불명','원천 보고 완료시각 감사'),
('현재 입원 ICD','최종 코딩 시각 없음','원천 diagnoses_icd 행에 생성 시각 없음','개발 6,858','회고 대조에만 사용','예측 이전 problem list 별도 증빙'),
('PMH·퇴원 노트','구조화 추출물에 작성·서명시각 없음','PATIENT/PAST·CURRENT 범위 집계','4,472 Train / 882 Validation PMH 개념 존재','예정 시점의 조회 가능 여부 불명','서명된 선행 과거력과 퇴원 요약 분리'),
('퇴원 장소·돌봄','admissions.discharge_location은 사후 최종값','전체 7,356건 장소 기록','8,077건 대상','예정 장소와 보호자 지원은 검증 불가','예정/변경/확정 기록의 시각 구분'),
('퇴원 후 사망·후속 입원','사후 결과','레이블 진단 전용','전체 개발 분할','예측 입력 사용 금지','레이블 문서와 검열·전원 정책 검토'),
('서비스 처리','시연 함수와 원조건 66열 비교','개발 전체 원조건 일치; QC 처리 차이 2건','Train 1 / Validation 1','실제 운영 EHR→API 시간/값 미검증','전처리 버전과 시점별 계약 검증')]
write('temporal_leakage_audit',pd.DataFrame(leak,columns=['대상','시간기준','검증근거','범위','판정','개선방법']))
items=[
('실제 데이터 오류','P1','ECG QRS 종료점 오류','Train 1, Validation 1','기기 qrs_end − qrs_onset = 50,072 / 54,160 ms; T 종료보다 늦음','기존 QC의 적용 범위와 버전 통일','높음','소','임계 처리 가능. 기기 내부 원인은 불명'),
('전처리 정보 손실','P1','동반질환 미관찰과 과거 코드 미확인이 단일 필드에서 0으로 합쳐짐','Train 1,259, Validation 298; A 47, B 0','7종 동일 결측; has_prior_admission 유지. PMH 7종 탐색어 증거 860 / 204','관찰 불가 상태를 서비스에 노출하고 선행 과거력 출처·시각 확인','높음','중','입력 정의 변경은 별도 후속 검증'),
('운영 시점·누출','P1','실제 퇴원 기준 LOS·검사·처방과 예정 시점 불일치 가능','개발 6,858; 실제 시점 위반 건수 미확정','LOS 재현, 검사 저장시각 존재, 예정시각 없음','예측 요청 시각을 고정하고 그 시각에 이용 가능한 스냅샷 정의','중','중~대','운영 시간 로그 확보가 선행'),
('기존 변수 표현 한계','P1','레이블 설명 문서의 계획입원 제외 조건 불일치','Train 29, Validation 7','두 제외 유형을 적용한 원천 재현은 0건 불일치; ELECTIVE만 제외하면 36건 변경','정본 SQL 버전과 두 제외 유형 문서화; 현 레이블 유지','높음','소','평가·감사 정의에 직접 사용'),
('추가 변수 추출 가능','P2','First/Last만으로 검사 경과·측정 밀도 미표현','Validation 크레아티닌 1,029건 서로 다른 시각 2회 이상, 923건 3회 이상','labevents 원천, 9종 시간·단위·기준범위 실측','시점 조건을 유지해 횟수·경과·추세 후보를 후속 평가','높음','중','자동화 가능. 측정 빈도는 진료 강도에도 좌우'),
('기존 변수 표현 한계','P2','검사 시행과 현재 상태 사이의 경과시간 미표현','Validation 입원 이전 ECG 344, Echo 354, CXR 234','각각 최신 허용 검사 확인. CXR 입원 전 건은 ED 구간','검사별 신선도와 판독 가용 시각을 함께 표시','중~높음','중','기관별 보고 시스템 필요'),
('추가 변수 추출 가능','P2','현재 ICD·PMH와 과거 입원 ICD의 관찰범위 차이','과거이력 없는 Validation 298건 중 현재 ICD 287, PMH 204','탐색용 사전; PMH 가족력 제외, 임상 확진 미판정','시각이 검증된 병력만 확보하고 사전 임상 검토','중','중~대','최종 ICD·사후 퇴원요약 그대로 사용 불가'),
('전처리 정보 손실','P2','처방 범주만으로 투약량·경로·변경 구별 불가','전체 8,077건 중 실제 loop 용량·단위·경로 동시 확인 1,609','처방 원천, eMAR 및 상세 행의 투약 이벤트 연결','투여행위/경로/단위 구분, 퇴원약 조정 기록 확인','중','중','포착 가능한 병동·연도에 제한 가능'),
('원천 정보 부족','P2','일반병동 퇴원 직전 상태·돌봄 정보 확보 부족','전체 8,077; ICU 마지막 24h 호흡곤란 항목 31, 부종 90','선정 ICU itemid 및 시간 조건에 해당; 미기록은 증상 음성이 아님','병동 활력·간호 평가·퇴원 계획 출처 확인','낮음~중','대','기관 시스템 연동 필요'),
('구조적 한계','P2','퇴원 후 사망·전원·병원 밖 재입원 및 추적 종료','30일 내 사망일 있고 레이블 0 Train 198 / Validation 31; 타원 수 불명','사망 날짜, 동일시각/24h 재입원만 확인. 전원 확진·개별 30일 추적 미보장','기존 레이블 설명에 경쟁위험·전원·관찰 한계 명시','부분','중~대','외부 추적에는 별도 자료 필요'),
('기존 변수 표현 한계','P3','365일 입원 0회와 모든 과거 입원 없음 혼동','0회 하위군 A 75 중 모든 과거 입원 없음 47; B 8 중 0','원천 admissions에서 두 횟수 재현','두 기준을 구분해 서비스 표시·보고','높음','소','설명 단계 가능'),
('원천 정보 부족','P3','희소 후보 및 상이한 미기록 상태','Validation CXR 부종 no_cxr 699, unmentioned 151, negative 65','상태가 서로 다르게 보존됨; NT-proBNP 수치 확보 약 14%','미시행과 미언급·명시적 음성을 구분해 표시','높음','소~중','부재로 일괄 처리 금지')]
priority=pd.DataFrame(items,columns=['유형','우선순위','문제','영향범위','원천근거','개선방법','개선가능성','예상작업량','서비스적용'])
priority['성능효과']='미검증 가설. 후속 평가 필요'
write('improvement_priorities',priority)

