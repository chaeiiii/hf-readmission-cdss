import { useEffect, useState } from 'react'

type Availability = 'recorded' | 'no_records' | 'unknown'
type Diagnosis = {
  diagnosis_name: string
  diagnosis_code: string | null
  code_system: string | null
  source: string
  is_synthetic: boolean
}
type Condition = {
  history_id: number
  condition_name: string
  diagnosed_on: string | null
  diagnosis_code: string | null
  code_system: string | null
  source: string
  is_synthetic: boolean
}
type AdmissionRecord = {
  hadm_id: string
  admitted_at: string
  discharged_at: string
  source: string | null
  is_synthetic: boolean
  icu_stays: { intime: string; outtime: string }[] | null
  primary_diagnosis: Diagnosis | null
  secondary_diagnoses: Diagnosis[]
}
type ClinicalHistory = {
  subject_id: string
  hadm_id: string
  medical_history: { status: Availability; conditions: Condition[] }
  admission_history: {
    status: Availability
    counts: { total: number; last_30_days: number; last_90_days: number; last_365_days: number } | null
    groups: {
      diagnosis_name: string | null
      diagnosis_code: string | null
      code_system: string | null
      count: number
      latest_admitted_at: string
      records: AdmissionRecord[]
    }[]
  }
}
type HistoryLookup = { result: ClinicalHistory } | { error: string }

function dateLabel(value: string | null) {
  return value?.slice(0, 10).replaceAll('-', '.') ?? '미기록'
}

function diagnosisLabel(diagnosis: Diagnosis) {
  return diagnosis.diagnosis_code ? diagnosis.diagnosis_name + ' · ' + diagnosis.diagnosis_code : diagnosis.diagnosis_name
}

function AdmissionEntry({ record }: { record: AdmissionRecord }) {
  
  return <li>
    <strong>{record.hadm_id}</strong>
    <p>입원 {dateLabel(record.admitted_at)} · 퇴원 {dateLabel(record.discharged_at)}</p>
    <p>주진단 {record.primary_diagnosis ? diagnosisLabel(record.primary_diagnosis) : '미기록'}</p>
    <p>부진단 {record.secondary_diagnoses.length ? record.secondary_diagnoses.map(diagnosisLabel).join(', ') : '미기록'}</p>
    {record.icu_stays?.map(stay => <p key={stay.intime}>
      중환자실 {stay.intime.replace('T', ' ').slice(0, 16)} ~ {stay.outtime.replace('T', ' ').slice(0, 16)}
    </p>)}
    
  </li>
}

export default function ClinicalHistoryCards({ apiBase, subjectId, admissionId, predictionTime }: {
  apiBase: string
  subjectId: string
  admissionId: string
  predictionTime?: string
}) {
  const [lookup, setLookup] = useState<HistoryLookup | null>(null)
  useEffect(() => {
    const controller = new AbortController()
    const path = '/patients/' + encodeURIComponent(subjectId) + '/admissions/' + encodeURIComponent(admissionId) + '/clinical-history'
    const query = predictionTime ? '?' + new URLSearchParams({ prediction_time: predictionTime }) : ''
    async function load() {
      try {
        const response = await fetch(apiBase + path + query, {
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]),
        })
        if (!response.ok) throw new Error('과거력과 과거 입원력을 확인할 수 없습니다.')
        const result = await response.json() as ClinicalHistory
        if (result.subject_id !== subjectId || result.hadm_id !== admissionId) {
          throw new Error('선택한 환자의 이력을 확인할 수 없습니다.')
        }
        if (!controller.signal.aborted) setLookup({ result })
      } catch (error) {
        if (!controller.signal.aborted) {
          setLookup({ error: error instanceof Error && !(error instanceof TypeError)
            ? error.message : '과거력과 과거 입원력을 확인할 수 없습니다.' })
        }
      }
    }
    void load()
    return () => controller.abort()
  }, [apiBase, subjectId, admissionId, predictionTime])

  if (!lookup) return <p className="field-hint" role="status">이력 조회 중…</p>
  if ('error' in lookup) return <p className="field-hint" role="status">{lookup.error}</p>

  const { medical_history: medical, admission_history: admissions } = lookup.result
  const displayedConditions = medical.status === 'recorded'
    ? medical.conditions.filter(condition =>
      !/^심부전(?:\s*\(외래\s*진단\))?$/.test(condition.condition_name.trim())
    )
    : []


  return <>
  <p className="clinical-history-notice">
    ※ 심부전 퇴원 관리를 위해 선별한 임상 참고정보로, 재입원 위험도 산출에는 사용되지 않습니다.
  </p>
  <div className="clinical-history-grid">
    <section className="clinical-history-card" aria-label="주요 동반질환">
      <h3>주요 동반질환</h3>
      {medical.status === 'recorded' ? <>
        {displayedConditions.length === 0 &&
          <p className="field-hint">표시할 동반질환 없음</p>
        }
        {displayedConditions.map(condition =>
          <div key={condition.history_id} className="clinical-history-condition">
            {condition.condition_name}
          </div>
        )}
      </> : <p className="field-hint">{medical.status === 'no_records' ? '기록 없음' : '정보 확인 불가'}</p>}
    </section>

    <section className="clinical-history-card" aria-label="과거 입원력">
      <h3>과거 입원력</h3>
      {admissions.counts && <p className="clinical-history-total">전체 <strong>{admissions.counts.total}회</strong></p>}
      
      {admissions.status === 'recorded' ? <>
        {admissions.groups.map(group => <details className="workbench-disclosure clinical-history-group"
          key={JSON.stringify([group.code_system, group.diagnosis_code ?? group.diagnosis_name])}>
          <summary><span>{group.diagnosis_name ?? '주진단 미기록'} · {group.count}회
            <small>최근 입원 {dateLabel(group.latest_admitted_at)}</small></span></summary>
          <ul className="clinical-history-records">{group.records.map(record => <AdmissionEntry key={record.hadm_id} record={record} />)}</ul>
        </details>)}
        {admissions.counts && <details className="workbench-disclosure clinical-history-periods">
          <summary>기간별 입원</summary>
          <dl className="clinical-history-detail">
            <div><dt>30일</dt><dd>{admissions.counts.last_30_days}회</dd></div>
            <div><dt>90일</dt><dd>{admissions.counts.last_90_days}회</dd></div>
            <div><dt>365일</dt><dd>{admissions.counts.last_365_days}회</dd></div>
          </dl>
        </details>}
      </> : <p className="field-hint">{admissions.status === 'no_records' ? '기록 없음' : '정보 확인 불가'}</p>}
    </section>
  </div>
  </>
}
