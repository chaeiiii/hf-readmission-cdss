import type { ReactNode } from 'react'
import { formatEvaluationTime, getManagementGroup, type C2Prediction, type PredictionIssue } from './c2Prediction'
import type { Admission } from './App'

import { describeFactor, riskIncreasingFactors, withUnit, type Factor } from './predictionFactors'

function clinicalDate(value?: string | null) {
  return value?.replace('T', ' ').slice(0, 16) ?? '미제공'
}

function FactorDetails({ factor, admission, value }: { factor: Factor; admission: Admission; value: string }) {
  const labFeature = /^(\w+)_(first|last)(?:_missing)?$/.exec(factor.feature)
  const lab = labFeature && admission.labs?.items.find(item => item.lab_code === labFeature[1])
  if (lab) {
    const measured = labFeature[2] === 'first' ? lab.first_value : lab.last_value
    return <dl className="workbench-factor-data">
      <div><dt>검사 결과</dt><dd>{measured == null ? '미기록' : [measured, lab.unit].filter(part => part != null).join(' ')}</dd></div>
      <div><dt>측정 일시</dt><dd>미제공</dd></div>
      <div><dt>참고범위</dt><dd>미제공</dd></div>
      <div><dt>검사 데이터 기준</dt><dd>{clinicalDate(admission.labs?.as_of_time)}</dd></div>
      <div><dt>저장된 모델 입력</dt><dd>{value}</dd></div>
    </dl>
  }

  const feature = factor.feature
  const echo = admission.echo
  const echoMeasurement = feature === 'echo_lvef' ? [echo?.lvef_last, '%', echo?.lvef_date] as const
    : feature === 'echo_lvedd' ? [echo?.lvedd_last, 'cm', echo?.lvedd_date] as const
    : feature === 'echo_la_dimen' ? [echo?.la_dimen_last, 'cm', echo?.la_dimen_date] as const : null
  if (echoMeasurement) {
    const [measurement, unit, date] = echoMeasurement
    return <dl className="workbench-factor-data">
      <div><dt>검사 결과</dt><dd>{measurement == null ? '미기록' : withUnit(String(measurement), unit)}</dd></div>
      <div><dt>검사 일자</dt><dd>{clinicalDate(date)}</dd></div>
      <div><dt>참고범위</dt><dd>미제공</dd></div>
      <div><dt>저장된 모델 입력</dt><dd>{value}</dd></div>
    </dl>
  }

  const ecg = admission.ecg
  const ecgMeasurement = feature === 'heart_rate' ? [ecg?.heart_rate, 'bpm'] as const
    : feature === 'qrs_duration' ? [ecg?.qrs_duration, 'ms'] as const
    : feature === 'qtc_bazett' ? [ecg?.qtc_bazett, 'ms'] as const : null
  if (ecgMeasurement) {
    const [measurement, unit] = ecgMeasurement
    return <dl className="workbench-factor-data">
      <div><dt>검사 결과</dt><dd>{measurement == null ? '미기록' : withUnit(String(measurement), unit)}</dd></div>
      <div><dt>검사 일자</dt><dd>{clinicalDate(ecg?.exam_date)}</dd></div>
      <div><dt>참고범위</dt><dd>미제공</dd></div>
      <div><dt>저장된 모델 입력</dt><dd>{value}</dd></div>
    </dl>
  }

  const recordedAdmissions = feature === 'prior_admission_count' ? admission.prior_admission_count
    : feature === 'prior_admission_count_365d' ? admission.prior_admission_count_365d : undefined
  const comorbidity = admission.comorbidities && Object.entries(admission.comorbidities).find(([code]) => code === feature)
  const recorded = recordedAdmissions != null ? String(recordedAdmissions) + '회'
    : comorbidity?.[1] === 1 ? '과거 입원 기록에서 확인됨'
    : comorbidity?.[1] === 0 ? '과거 입원 기록에서 확인되지 않음' : null
  const findingDate = feature.startsWith('ecg_') ? ecg?.exam_date : feature.startsWith('cxr_') ? admission.cxr?.exam_date : null
  return <dl className="workbench-factor-data">
    {recorded && <div><dt>환자 기록</dt><dd>{recorded}</dd></div>}
    {findingDate && <div><dt>검사 일자</dt><dd>{clinicalDate(findingDate)}</dd></div>}
    <div><dt>저장된 모델 입력</dt><dd>{value}</dd></div>
  </dl>
}

export default function ShapPrediction({ admission, dischargeSchedule, result, predictionIssue, predictionError, needsReevaluation, evaluation }: {
  admission: Admission
  dischargeSchedule: ReactNode
  result?: C2Prediction
  predictionIssue?: PredictionIssue
  predictionError?: string
  needsReevaluation: boolean
  evaluation?: { busy: boolean; disabled: boolean; hint?: string; onRun: () => void }
}) {
  const group = getManagementGroup(result?.management_group)
  const intensive = group === '집중관리군'
  const factors = riskIncreasingFactors(result?.top_features ?? [])
  const previous = needsReevaluation || !!predictionIssue
  return <>
    <section className="workbench-risk" aria-labelledby="workbench-risk-title">
      {dischargeSchedule}
      <div className="workbench-risk-result" data-group={group ?? undefined}>
        <h2 id="workbench-risk-title">30일 재입원 위험도</h2>
        {needsReevaluation && <p role="status"><strong className="reevaluation-status">재평가 필요</strong><br />
          퇴원 예정일 변경 후 아직 재평가되지 않았습니다.</p>}
        {predictionIssue && <p role="status">{predictionIssue}</p>}
        {predictionError && <p className="error-message" role="alert">{predictionError}</p>}
        {result ? <>
          {previous && <p className="previous-risk-label">이전 예측 결과</p>}
          <div className="workbench-risk-score">
            <strong>{(result.readmission_probability * 100).toFixed(1)}%</strong>
            {group ? <span className="workbench-risk-badge">{group}</span> : <span>관리군 미확인</span>}
          </div>
          <p>{result.model_version} · <time dateTime={result.prediction_time}>{formatEvaluationTime(result.prediction_time)}</time></p>
        </> : !predictionIssue && <div className="workbench-risk-score"><span>미평가</span></div>}
      </div>
      {evaluation && <div className="workbench-risk-action">
        <button type="button" className="primary-button" disabled={evaluation.disabled} aria-busy={evaluation.busy}
          onClick={evaluation.onRun}>
          {evaluation.busy ? '평가 중…' : result ? '재평가' : '위험도 평가'}
        </button>
        {evaluation.hint && <p className="field-hint">{evaluation.hint}</p>}
      </div>}
    </section>
    {intensive &&
      <section className="workbench-clinical-section" aria-labelledby="workbench-factors-title">
        <h2 id="workbench-factors-title">{previous ? '이전 예측의 위험 기여 요인' : '주요 위험 기여 요인'}</h2>
        {factors.length ? <>
          <div className="workbench-factor-list">
            {factors.map(factor => {
              const [label, value] = describeFactor(factor)
              return result?.expected_discharge
                ? <div className="workbench-factor-row" key={factor.feature}>
                    <span>{label}</span>
                    <strong>{value}</strong>
                  </div>
                : <details className="workbench-disclosure" key={factor.feature}>
                    <summary><span>{label}</span></summary>
                    <FactorDetails factor={factor} admission={admission} value={value} />
                  </details>
              })}
            </div>
            <p className="workbench-factor-note">
              ※ 검사 수치는 예측 시점까지 확인된 결과를 기준으로 합니다.
            </p>
          </> : <p className="field-hint">저장된 증가 기여 요인이 없습니다.</p>}
      </section>}
  </>
}
