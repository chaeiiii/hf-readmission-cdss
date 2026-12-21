import { useId } from 'react'
import { describeFactor, riskIncreasingFactors } from './predictionFactors'
import { getManagementGroup, type C2Prediction, type ManagementGroup, type PredictionIssue } from './c2Prediction'
import { getDischargeSchedule } from './dischargeSchedule'

export type PatientEvaluation = {
  admissionId?: string
  admissionDate?: string | null
  expectedDischargeDate?: string | null
  attendingPhysician?: string | null
  department?: string | null
  clinicalHistory?: { conditions: string[] | null; admissions: number | null }
  prediction?: C2Prediction
  predictionIssue?: PredictionIssue
  guideStatus: '조회 중' | '미생성' | '검토 중' | '시연용 확정' | '재생성 필요' | '확인 불가' | '입원 선택 필요' | '입원 정보 없음'
}
export type EvaluationFilter = '전체' | ManagementGroup | '미평가'
type PatientRow = {
  subject_id: string
  patient_name: string
  gender?: 'M' | 'F' | 'U'
  age?: number
}
type SearchProps = { query: string; onChange: (value: string) => void; onSearch: () => void }

export function PatientSearch({ query, onChange, onSearch }: SearchProps) {
  const id = useId()
  return <form className="workbench-search" role="search" onSubmit={event => { event.preventDefault(); onSearch() }}>
    <label className="sr-only" htmlFor={id}>환자명 또는 ID</label>
    <input id={id} type="search" value={query} maxLength={100} placeholder="환자명 또는 ID 검색"
      onChange={event => onChange(event.target.value)} />
    <button className="secondary-button" type="submit">검색</button>
  </form>
}

const groups: EvaluationFilter[] = ['전체', '집중관리군', '일반관리군', '미평가']
const groupOrder = ['집중관리군', '일반관리군', '미평가', '평가 실패', '평가 확인 불가', '조회 중']

export default function PatientEvaluationList({
  patients, evaluations, dischargeDrafts, total, searchLoading, searchError, search, filter, onFilter, onSelect,
}: {
  patients: PatientRow[]
  evaluations: Record<string, PatientEvaluation>
  dischargeDrafts: Record<string, string>
  total: number
  searchLoading: boolean
  searchError: string
  search: SearchProps
  filter: EvaluationFilter
  onFilter: (filter: EvaluationFilter) => void
  onSelect: (id: string, admissionId?: string) => void
}) {
  const assessmentLoading = patients.some(patient => !evaluations[patient.subject_id])
  const rows = patients.map(patient => {
    const assessment = evaluations[patient.subject_id]
    const prediction = assessment?.prediction
    const group = getManagementGroup(prediction?.management_group)
      ?? (!assessment ? '조회 중' : assessment.predictionIssue ??
        (assessment.guideStatus === '확인 불가' && !assessment.admissionId ? '평가 확인 불가' : '미평가'))
    const needsReevaluation = assessment?.admissionId
      ? getDischargeSchedule(assessment.expectedDischargeDate, dischargeDrafts[patient.subject_id + '/' + assessment.admissionId],
        prediction).needsReevaluation
      : false
    return { patient, assessment, prediction, group, needsReevaluation }
  }).filter(row => filter === '전체' || row.group === filter)
    .sort((first, second) =>
      groupOrder.indexOf(first.group) - groupOrder.indexOf(second.group) ||
      (second.prediction?.readmission_probability ?? -1) - (first.prediction?.readmission_probability ?? -1) ||
      first.patient.subject_id.localeCompare(second.patient.subject_id))

  return <section className="evaluation-panel" aria-label="환자 위험 평가 목록">
    <div className="evaluation-toolbar">
      <PatientSearch {...search} />
      <label className="evaluation-filter">
        <span>관리군</span>
        <select value={filter} onChange={event => onFilter(event.target.value as EvaluationFilter)}>
          {groups.map(group => <option key={group}>{group}</option>)}
        </select>
      </label>
      <p className="evaluation-count" role="status">{searchLoading ? '환자 조회 중…' : assessmentLoading ? '평가 목록 조회 중…' : rows.length + '명'}</p>
    </div>
    {searchError && <p className="evaluation-message error-message" role="alert">{searchError}</p>}
    {rows.length > 0 ? <div className="evaluation-table-scroll" tabIndex={0} aria-label="환자 평가 테이블">
      <table className="evaluation-table">
        <caption className="sr-only">퇴원 전 재입원 위험 평가 결과, 집중관리군 우선 및 위험도 내림차순</caption>
        <colgroup>
          <col className="evaluation-col-result" />
          <col className="evaluation-col-patient" />
          <col className="evaluation-col-registration" />
          <col className="evaluation-col-physician" />
          <col className="evaluation-col-department" />
          <col className="evaluation-col-date" span={2} />
          <col />
          <col className="evaluation-col-guide" />
        </colgroup>
        <thead>
          <tr>
            <th scope="col">평가 결과 <span>30일 재입원 확률</span></th>
            <th scope="col">이름 (성별/나이)</th>
            <th scope="col">등록번호</th>
            <th scope="col">주치의</th>
            <th scope="col">입원과</th>
            <th scope="col">입원일</th>
            <th scope="col">퇴원 예정일</th>
            <th scope="col">주요 위험 기여 요인</th>
            <th scope="col">안내문 상태</th>
          </tr>
        </thead>
        <tbody>{rows.map(({ patient, assessment, prediction, group, needsReevaluation }) => {
          const factors = group === '집중관리군' ? riskIncreasingFactors(prediction?.top_features ?? []).slice(0, 3) : []

          return <tr
            key={patient.subject_id}
            data-group={group}
            className="evaluation-clickable-row"
            onClick={() => onSelect(patient.subject_id, assessment?.admissionId)}
          >
            <td className="evaluation-result">
              {needsReevaluation && <span className="reevaluation-status">재평가 필요</span>}
              {assessment?.predictionIssue && prediction && <span>{assessment.predictionIssue}</span>}
              <span>{(needsReevaluation || assessment?.predictionIssue) && prediction ? '이전 예측 · ' : ''}{group}</span>
              {prediction && (group === '집중관리군' || group === '일반관리군')
                ? <strong>{(prediction.readmission_probability * 100).toFixed(1)}%</strong> : <span aria-hidden="true">—</span>}
            </td>
            <th scope="row" className="evaluation-patient">
              <button
                type="button"
                className="evaluation-patient-link"
                aria-label={patient.patient_name + ' ' + patient.subject_id + ' 상세 보기'}
                onClick={event => {
                  event.stopPropagation()
                  onSelect(patient.subject_id, assessment?.admissionId)
                }}
              >
                <strong>{patient.patient_name}</strong>
                <small>
                  ({patient.gender === 'M' ? '남성' : patient.gender === 'F' ? '여성' : '미확인'}
                  {' / '}
                  {patient.age != null ? `${patient.age}세` : '미등록'})
                </small>
              </button>
            </th>
            <td>{patient.subject_id}</td>
            <td>{assessment?.attendingPhysician ?? '미등록'}</td>
            <td>{assessment?.department ?? '미등록'}</td>
            <td className="evaluation-date">
              {assessment?.admissionDate?.slice(0, 10) ?? ''}
            </td>
            <td className="evaluation-date">
              {assessment?.expectedDischargeDate?.slice(0, 10) ?? (assessment?.admissionId ? '미정' : '')}
            </td>

            <td>{factors.length ? <ul className="evaluation-factors">{factors.map(factor =>
              <li key={factor.feature}>{describeFactor(factor)[0]}</li>)}</ul> : <span className="evaluation-muted">—</span>}</td>

            <td><span className={'evaluation-guide-status' + (assessment?.guideStatus === '시연용 확정' ? ' is-confirmed' : '')}>
              {assessment?.guideStatus === '시연용 확정' ? '확정' : (assessment?.guideStatus ?? '조회 중')}
            </span></td>
          </tr>
        })}</tbody>
      </table>
    </div> : !searchLoading && !assessmentLoading && !searchError && <p className="evaluation-message">
      {filter === '전체' ? '표시할 환자가 없습니다. 이름이나 ID로 검색해 주세요.' : '이 관리군에 해당하는 환자가 없습니다.'}
    </p>}
    {total > patients.length && <p className="evaluation-message">{total}명 중 {patients.length}명이 표시됩니다. 이름이나 ID로 검색 범위를 좁힐 수 있습니다.</p>}
  </section>
}


