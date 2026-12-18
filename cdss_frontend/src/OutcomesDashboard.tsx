import { useEffect, useState } from 'react'
import './OutcomesDashboard.css'

const groupLabels = { standard: '일반관리군', intensive: '집중관리군' }
const outcomeLabels = {
  readmitted: '재입원', not_readmitted: '미재입원', pending: '추적 진행 중', unknown: '확인 불가',
}

type Counts = {
  discharged: number; completed: number; readmitted: number; pending: number; unknown: number
  generated: number; confirmed: number
  readmission_rate: number | null; generation_rate: number | null; confirmation_rate: number | null
}
type Report = {
  as_of: string
  summary: Counts
  groups: (Counts & { management_group: keyof typeof groupLabels })[]
  monthly: (Counts & { month: string })[]
  detail_total: number
  detail_page_size: number
  details: {
    subject_id: string; hadm_id: string; admission_day: string; discharge_day: string
    management_group: keyof typeof groupLabels
    outcome: keyof typeof outcomeLabels; readmission_day: string | null
    guide_generated: boolean; guide_confirmed: boolean
  }[]
}
type DetailQuery = { id: string; group: string; outcome: string; page: number }

const percent = (value: number | null) => value === null ? '—' : value.toFixed(1) + '%'
const range = { from: '', to: '' }

function MonthlyTrend({ monthly }: { monthly: Report['monthly'] }) {
  if (!monthly.length) return <p className="outcomes-note">선택 기간에 퇴원 기록이 없습니다.</p>

  const width = monthly.length * 80
  const top = 6
  const bottom = 94
  const ceiling = Math.max(20, Math.ceil(Math.max(...monthly.map(item => item.readmission_rate ?? 0)) / 20) * 20)
  const points = monthly.map((item, index) => item.readmission_rate === null ? null : {
    x: index * 80 + 40,
    y: bottom - (bottom - top) * item.readmission_rate / ceiling,
    monthIndex: Number(item.month.slice(0, 4)) * 12 + Number(item.month.slice(5)),
  })

  return <div className="outcomes-trend-scroll">
    <div style={{ minWidth: width }}>
      <svg className="outcomes-trend-plot" viewBox={`0 0 ${width} 100`} preserveAspectRatio="none" aria-hidden="true">
        {[top, (top + bottom) / 2, bottom].map(y =>
          <line className="outcomes-trend-grid" key={y} x1={0} x2={width} y1={y} y2={y} />)}
        {points.map((point, index) => {
          const previous = points[index - 1]
          if (!previous || !point || point.monthIndex !== previous.monthIndex + 1) return null
          return <line className="outcomes-trend-line" key={monthly[index].month}
            x1={previous.x} y1={previous.y} x2={point.x} y2={point.y} />
        })}
        {points.map((point, index) => point && <circle className="outcomes-trend-point"
          key={monthly[index].month} cx={point.x} cy={point.y} r={3} />)}
      </svg>
      <ul className="outcomes-trend" aria-label="월별 재입원율과 집계 대상"
        style={{ gridTemplateColumns: `repeat(${monthly.length}, minmax(0, 1fr))` }}>
        {monthly.map(item => <li key={item.month}>
          <span>{item.month}</span><strong>{percent(item.readmission_rate)}</strong><span>추적 완료 {item.completed}건</span>
        </li>)}
      </ul>
    </div>
  </div>
}

export default function OutcomesDashboard({ apiBase }: { apiBase: string }) {
  const [period, setPeriod] = useState(range)
  const [detailQuery, setDetailQuery] = useState<DetailQuery | null>(null)
  const [loadedDetailQuery, setLoadedDetailQuery] = useState<DetailQuery | null>(null)
  const [report, setReport] = useState<Report>()
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const request = new AbortController()
    const params = new URLSearchParams()
    if (period.from) params.set('date_from', period.from)
    if (period.to) params.set('date_to', period.to)
    if (detailQuery) {
      params.set('include_details', 'true')
      params.set('page', String(detailQuery.page))
      if (detailQuery.id) params.set('q', detailQuery.id)
      if (detailQuery.group) params.set('group', detailQuery.group)
      if (detailQuery.outcome) params.set('outcome', detailQuery.outcome)
    }
    async function readReport() {
      setLoading(true)
      setError('')
      try {
        const response = await fetch(apiBase + '/outcomes?' + params, {
          signal: AbortSignal.any([request.signal, AbortSignal.timeout(10000)]),
        })
        if (!response.ok) {
          const body = await response.json().catch(() => null)
          throw new Error(typeof body?.detail === 'string' ? body.detail : '퇴원 후 관리 데이터를 조회하지 못했습니다.')
        }
        const data: Report = await response.json()
        if (!request.signal.aborted) {
          setReport(data)
          setLoadedDetailQuery(detailQuery)
        }
      } catch (failure) {
        if (request.signal.aborted) return
        if (!detailQuery) setReport(undefined)
        setError(failure instanceof TypeError || failure instanceof DOMException
          ? '퇴원 후 관리 데이터 서버에 연결하지 못했습니다.' : failure instanceof Error ? failure.message : '퇴원 후 관리 현황 조회에 실패했습니다.')
      } finally {
        if (!request.signal.aborted) setLoading(false)
      }
    }
    void readReport()
    return () => request.abort()
  }, [apiBase, period, detailQuery])

  const summary = report?.summary
  const rows = report?.details ?? []
  const comparison = report?.groups ?? []
  const monthly = report?.monthly ?? []
  const pageCount = Math.max(1, Math.ceil((report?.detail_total ?? 0) / (report?.detail_page_size ?? 1)))
  return <main className="evaluation-workspace outcomes-workspace" aria-busy={loading && !detailQuery}>
    <div className="evaluation-heading">
      <h1>퇴원 후 관리 현황</h1>
      <p>가상 운영 데이터 기반 시연 화면{report ? ' · 통계 기준 ' + report.as_of.slice(0, 16).replace('T', ' ') + ' KST' : ''}</p>
    </div>
    <form className="evaluation-panel outcomes-filters" onSubmit={event => {
      event.preventDefault()
      const values = new FormData(event.currentTarget)
      setDetailQuery(null)
      setPeriod({ from: String(values.get('date_from') ?? ''), to: String(values.get('date_to') ?? '') })
    }}>
      <label>퇴원 시작일<input name="date_from" type="date" /></label>
      <label>퇴원 종료일<input name="date_to" type="date" /></label>
      <button type="submit" className="primary-button">기간 조회</button>
      <button type="reset" className="text-button" onClick={() => { setDetailQuery(null); setPeriod(range) }}>전체 기간</button>
    </form>
    {!detailQuery && error && <p role="alert" className="error-message">{error}</p>}
    {!detailQuery && loading && <p className="notice" role="status">퇴원 후 관리 조회 중…</p>}
    {summary && <>
      <dl className="outcomes-metrics" aria-label="퇴원 환자 지표">
        <div><dt>전체 퇴원</dt><dd>{summary.discharged}건</dd></div>
        <div><dt>30일 추적 완료</dt><dd>{summary.completed}건</dd></div>
        <div><dt>30일 재입원</dt><dd>{summary.readmitted}건</dd></div>
        <div><dt>30일 재입원율</dt><dd>{percent(summary.readmission_rate)}</dd></div>
      </dl>
      <p className="outcomes-note">추적 진행 중 {summary.pending}건 · 확인 불가 {summary.unknown}건. 재입원율은 30일 추적 완료 건 기준입니다.</p>
      <div className="outcomes-charts">
        <section className="evaluation-panel outcomes-card" aria-labelledby="outcomes-comparison">
          <h2 id="outcomes-comparison">관리군별 30일 재입원율</h2>
          {comparison.length ? <ul className="outcomes-bars">{comparison.map(item =>
            <li key={item.management_group}>
              <span>{groupLabels[item.management_group]}</span>
              <strong>{percent(item.readmission_rate)}</strong>
              <div aria-hidden="true" className={'outcomes-track ' + item.management_group}>
                <i style={{ width: (item.readmission_rate ?? 0) + '%' }} />
              </div>
              <small>재입원 {item.readmitted} / 추적 완료 {item.completed}건</small>
            </li>)}</ul> : <p className="outcomes-note">선택 기간에 퇴원 기록이 없습니다.</p>}
        </section>
        <section className="evaluation-panel outcomes-card" aria-labelledby="outcomes-trend">
          <h2 id="outcomes-trend">월별 30일 재입원율 추이</h2>
          <MonthlyTrend monthly={monthly} />
        </section>
      </div>
      <dl className="outcomes-metrics outcomes-guides" aria-label="퇴원 안내문 지표">
        <div><dt>안내문 생성률</dt><dd>{percent(summary.generation_rate)}</dd><small>{summary.generated} / 전체 퇴원 {summary.discharged}건</small></div>
        <div><dt>안내문 확정률</dt><dd>{percent(summary.confirmation_rate)}</dd><small>{summary.confirmed} / 전체 퇴원 {summary.discharged}건</small></div>
      </dl>
    </>}
    {report && <details className="evaluation-panel outcomes-card outcomes-details" onToggle={event => {
      if (!event.currentTarget.open) setDetailQuery(null)
    }}>
      <summary><h2>환자별 추적 결과</h2></summary>
      <form className="outcomes-filters" onSubmit={event => {
        event.preventDefault()
        const fields = new FormData(event.currentTarget)
        setDetailQuery({ id: String(fields.get('id') ?? '').trim(), group: String(fields.get('group') ?? ''),
          outcome: String(fields.get('outcome') ?? ''), page: 1 })
      }}>
        <label>환자 ID 또는 입원 ID<input name="id" type="search" maxLength={64} /></label>
        <label>관리군<select name="group">
          <option value="">전체</option>
          {Object.entries(groupLabels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select></label>
        <label>재입원 여부·추적 상태<select name="outcome">
          <option value="">전체</option>
          {Object.entries(outcomeLabels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select></label>
        <button type="submit" className="primary-button" disabled={loading}>상세 목록 조회</button>
      </form>
      {detailQuery && loading && <p className="notice" role="status">상세 목록 조회 중…</p>}
      {detailQuery && error && <p role="alert" className="error-message">{error}</p>}
      {detailQuery && loadedDetailQuery === detailQuery && !loading && !error && (rows.length ? <>
        <div className="evaluation-table-scroll" tabIndex={0} aria-label="환자별 추적 결과 표">
        <table className="evaluation-table outcomes-table">
          <thead><tr><th scope="col">환자 ID</th><th scope="col">입원 ID</th><th scope="col">입·퇴원일</th>
            <th scope="col">관리군</th><th scope="col">30일 추적 결과</th><th scope="col">기록된 재입원일</th><th scope="col">안내문</th></tr></thead>
          <tbody>{rows.map(row => <tr key={row.hadm_id}>
            <th scope="row">{row.subject_id}</th><td>{row.hadm_id}</td>
            <td className="outcomes-stay">
              <time dateTime={row.admission_day}>입원 {row.admission_day}</time>
              <time dateTime={row.discharge_day}>퇴원 {row.discharge_day}</time>
            </td>
            <td>{groupLabels[row.management_group]}</td>
            <td>
              {outcomeLabels[row.outcome] === '추적 진행 중' && row.readmission_day
                ? '추적 진행 중 (재입원 기록 있음)'
                : outcomeLabels[row.outcome]}
            </td>
            <td>{row.readmission_day ?? '—'}</td><td>{row.guide_confirmed ? '확정' : row.guide_generated ? '생성' : '미생성'}</td>
          </tr>)}</tbody>
        </table>
        </div>
        <div className="outcomes-pagination" aria-label="상세 목록 페이지">
          <button type="button" className="text-button" disabled={detailQuery.page === 1}
            onClick={() => setDetailQuery({ ...detailQuery, page: detailQuery.page - 1 })}>이전</button>
          <span className="outcomes-note" role="status">{detailQuery.page} / {pageCount} 페이지 · 총 {report.detail_total}건</span>
          <button type="button" className="text-button" disabled={detailQuery.page >= pageCount}
            onClick={() => setDetailQuery({ ...detailQuery, page: detailQuery.page + 1 })}>다음</button>
        </div>
      </> : <p className="outcomes-note">조건에 맞는 기록이 없습니다.</p>)}
    </details>}
  </main>
}
