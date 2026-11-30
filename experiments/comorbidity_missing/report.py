"""Render the subgroup results using the actual global intensive-management budget."""
import json
from pathlib import Path
import sys
import pandas as pd

def render(out):
    metrics=pd.read_csv(out/'metrics.csv')
    primary=metrics[metrics.policy.eq('global_top20')].set_index(['group','model'])
    t=pd.read_csv(out/'capture_changes.csv').set_index('group')
    inp=pd.read_csv(out/'input_comparison.csv')
    cfg=json.loads((out/'run_config.json').read_text())
    assert inp.groupby('split').feature.nunique().to_dict()=={'train':66,'validation':66}
    assert inp.groupby('split').changed.sum().to_dict()=={'train':8813,'validation':2086}
    labels={'all':'전체','recent_0':'최근 0회','recent_1-2':'최근 1~2회','recent_3-5':'최근 3~5회','recent_6+':'최근 6회 이상','lifetime_none':'전체 과거 입원 없음'}
    total=t.loc['all']
    text=['# 과거 입원 기록이 없는 경우의 동반질환 결측 처리 실험',
          f"Validation에서 실제 재입원 추가 포착 {total.gained}건, 포착 손실 {total.lost}건, 순변화 {total.net:+d}건이었다. 최근 365일 입원 0~2회에서 기존 네 모델이 공통으로 놓친 148건 중 {total.recovered_from_148}건을 포착했다.",
          '## 입력 변경 검증',
          '실제 퇴원 시점의 기존 M4_All 66열 입력을 재사용했다. 과거 입원 횟수 0과 has_prior_admission=0이 같은 입원을 가리키는지 확인했다. 해당 입원의 심방세동·허혈성 심장질환·고혈압·판막질환·만성콩팥병·당뇨병·COPD 7개 원천 값은 모두 결측이었고, 기존 run_tabpfn.make_features는 이 값을 0으로 대체했다.',
          'Train 5,705건 중 1,259건(8,813셀), Validation 1,153건 중 298건(2,086셀)에서만 0을 NaN으로 되돌렸다. 나머지 59열, 과거 기록 보유 입원의 7열, 모든 열의 순서 및 자료형을 대조했다. 최근 365일 입원 0회인 Validation 464건 중 166건에는 더 오래된 기록이 있어 7종 값을 그대로 사용했다.',
          '과거 진단의 추출 정의, 기존 감사 재구성 코드 experiments/data_quality_audit/clinical.py, 추출 완료 테이블 data/comorbidity_features.csv 및 실제 전처리 코드를 확인했다. 원래의 동반질환 생성 SQL은 확인할 수 없었다. 감사의 ICD 대리 규칙과 기존 추출값에 일부 차이가 있어 분석에는 저장된 7종 추출값을 그대로 사용했다.',
          '## Validation 지표 및 선정',
          '각 모델의 전체 예측 상위 20%를 선정했다(1,153건 중 231건, 동률은 기존 순서). 표의 하위 그룹 선정·포착은 이 전체 명단을 그룹별로 나눈 수다. AUROC, AUPRC(average precision), Brier는 각 그룹 안에서 계산했다. 정밀도 분모는 선정 건수, 재현율 분모는 해당 그룹 전체 재입원 건수다. 선정 0건의 정밀도는 산출 불가로 표시한다.',
          '|그룹|모델|입원|재입원|AUROC|AUPRC|Brier|선정|포착|정밀도|재현율|\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group,label in labels.items():
        for model,title in [('original','기존'),('candidate','NaN 유지')]:
            r=primary.loc[(group,model)]
            precision='—' if pd.isna(r.Precision_at_20) else f'{100*r.Precision_at_20:.2f}%'
            text[-1]+=f'\n|{label}|{title}|{int(r.n)}|{int(r.positives)}|{r.AUROC:.4f}|{r.AUPRC:.4f}|{r.Brier:.4f}|{int(r.selected)}|{int(r.captured)}|{precision}|{100*r.Recall_at_20:.2f}%|'
    text.extend(['전체 과거 입원 없음은 최근 0회 그룹에 포함된다. 그룹 안에서만 상위 20%를 다시 선정한 참고 지표는 metrics.csv의 within_group_top20에 별도로 담았다.',
                 '## 기존 TabPFN 대비 재입원 포착 변화',
                 '|그룹|양쪽 포착|추가 포착|포착 손실|순변화|기존 네 모델 공통 미포착 148건 중 추가 포착|\n|---|---:|---:|---:|---:|---:|'])
    for group,label in labels.items():
        r=t.loc[group]
        text[-1]+=f'\n|{label}|{r.captured_both}|{r.gained}|{r.lost}|{r.net:+d}|{r.recovered_from_148}|'
    text.extend(['## 학습 조건 및 검증 한계',
        f"기존 모델과 생성자 설정을 모두 대조했다. GPU, seed 42, 추정기 4개, low_memory, 메모리 자동 설정, 배치 32를 사용했다. 저장된 원본 Validation 예측과 재실행 간 최대 절대차는 {cfg['historical_replay_max_abs_error']:.3g}였다. 새 모델 저장·복원 전후 10건의 최대 절대차는 {cfg['save_reload_check_max_abs']:.3g}였다.",
        '단일 분할·단일 seed의 기술 비교다. 표본이 작은 하위 그룹과 상위 20% 경계에서는 소수 입원의 순위가 포착 지표를 바꿀 수 있다. 결측은 이 데이터에서 이전 입원 기록을 관찰할 수 없다는 뜻이다. 환자의 병력 자체나 실제 질환 유무는 이 실험으로 확인할 수 없다.',
        '## 파일',
        'M4_All_prior_NaN_TabPFN.tabpfn_fit은 새 모델, validation_predictions.csv는 기존·변경 확률 및 입원별 선정·포착 변화, metrics.csv는 전체·하위 그룹 비교, capture_changes.csv는 명단 교체 및 148건 추적, input_comparison.csv는 66열 셀 검산, run_config.json은 설정·열 순서·파일 해시다. 입원별 파일과 모델은 팀 서버에 보관했다.'])
    with (out/'report.md').open('x',encoding='utf8') as f:
        f.write('\n\n'.join(text)+'\n')
if __name__=='__main__':
    render(Path(sys.argv[1]))
