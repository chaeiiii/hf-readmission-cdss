import ShapPrediction from './ShapPrediction'
import { formatEvaluationTime, getAdmissionPrediction, getManagementGroup, type C2AdmissionResult, type C2Results } from './c2Prediction'
import ExamResults, { type ExamData } from './ExamResults'
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'
import './App.css'
import PatientEducationDraft, { getEducationHeaderStatus, type EducationHeaderStatus, type GuideEvaluationBasis } from './PatientEducationDraft'
import PatientEvaluationList, { PatientSearch, type EvaluationFilter, type PatientEvaluation } from './PatientEvaluationList'
import { getDischargeSchedule } from './dischargeSchedule'
import OutcomesDashboard from './OutcomesDashboard'
import ClinicalHistoryCards from './ClinicalHistoryCards'

// 기존 FastAPI 서버 주소입니다. DB 비밀번호는 React 코드에 넣지 않습니다.
const API_BASE = import.meta.env.VITE_HEARTLINK_API_URL || 'http://127.0.0.1:8000'

type Patient = {
  subject_id: string
  patient_name: string
  gender: 'M' | 'F' | 'U'
  age?: number
  birth_date?: string | null
}
type Comorbidities = {
  has_af_prior: 0 | 1 | null
  has_ihd_prior: 0 | 1 | null
  has_htn_prior: 0 | 1 | null
  has_vhd_prior: 0 | 1 | null
  has_ckd_prior: 0 | 1 | null
  has_dm_prior: 0 | 1 | null
  has_copd_prior: 0 | 1 | null
}
type LabItem = {
  lab_code: string
  display_name: string
  unit: string | null
  first_value: number | null
  last_value: number | null
}
type LabSnapshot = { as_of_time: string; items: LabItem[] }
type MedicationFlags = {
  rx_loop_diuretic_pre24h_enteral: 0 | 1 | null
  rx_beta_blocker_pre24h_enteral: 0 | 1 | null
  rx_acei_pre24h_enteral: 0 | 1 | null
  rx_arb_pre24h_enteral: 0 | 1 | null
  rx_arni_pre24h_enteral: 0 | 1 | null
  rx_mra_pre24h_enteral: 0 | 1 | null
  rx_sglt2i_pre24h_enteral: 0 | 1 | null
}
type MedicationSnapshot = { as_of_time: string; flags: MedicationFlags }
export type Admission = ExamData & {
  hadm_id: string
  admittime: string
  expected_discharge: string | null
  attending_physician?: string | null
  department?: string | null
  prior_admission_count: number | null
  prior_admission_count_365d: number | null
  has_prior_admission: number | null
  medical_history_summary?: string[] | null
  comorbidities?: Comorbidities | null
  labs?: LabSnapshot | null
  medications?: MedicationSnapshot | null
}
type PatientDetail = Patient & { current_admissions: Admission[] }
type SearchResponse = { items: Patient[]; total: number }

const genderLabels = { M: '남성', F: '여성', U: '미상' }
const medicationLabels: { key: keyof MedicationFlags; label: string }[] = [
  { key: 'rx_loop_diuretic_pre24h_enteral', label: '루프 이뇨제' },
  { key: 'rx_beta_blocker_pre24h_enteral', label: '베타차단제' },
  { key: 'rx_acei_pre24h_enteral', label: 'ACE 억제제' },
  { key: 'rx_arb_pre24h_enteral', label: 'ARB' },
  { key: 'rx_arni_pre24h_enteral', label: 'ARNI' },
  { key: 'rx_mra_pre24h_enteral', label: 'MRA' },
  { key: 'rx_sglt2i_pre24h_enteral', label: 'SGLT2 억제제' },
]

function medicationStatus(value: 0 | 1 | null) {
  if (value === 1) return { label: '처방기록 확인', className: 'confirmed' }
  if (value === 0) return { label: '해당 처방기록 미확인', className: 'unconfirmed' }
  if (value === null) return { label: '확인 불가', className: 'unknown' }
  return { label: '데이터 확인 필요', className: 'unknown' }
}

function MedicationsPanel({ data }: { data: MedicationSnapshot | null | undefined }) {
  return <section className="medications-section" aria-labelledby="medications-title">
    <div className="admission-heading"><h3 id="medications-title">약물처방</h3><span>경구·경관</span></div>
    {data === undefined ? <p className="notice">약물처방 정보를 조회할 수 없습니다. 다시 조회해 주세요.</p> : data === null ? <p className="notice">이 입원의 약물처방 데이터가 아직 등록되지 않았습니다.</p> : <>
      <p className="labs-as-of">약물 조회 기준: 예측 시점 직전 24시간 경관<br />가상 데이터 기준시점: {formatAdmissionDate(data.as_of_time)}</p>
      <dl className="medications-list">{medicationLabels.map(({ key, label }) => {
        const status = medicationStatus(data.flags[key])
        return <div key={key} data-medication={key}><dt>{label}</dt><dd><span className={`medication-status ${status.className}`}>{status.label}</span></dd></div>
      })}</dl>
      <p className="comorbidity-legend">‘미확인’은 평가 가능한 정보에서 해당 처방기록이 확인되지 않은 경우이고, ‘확인 불가’는 평가에 필요한 정보가 부족한 경우입니다. 현재 표시는 시연용이며 실제 투약·복용 완료를 뜻하지 않습니다.</p>
    </>}
  </section>
}

function LabValue({ value }: { value: number | null }) {
  if (value === null) return <span className="lab-missing">검사값 없음</span>
  if (typeof value !== 'number' || !Number.isFinite(value)) return <span className="lab-missing">값 확인 필요</span>
  return <span className="lab-number">{String(value)}</span>
}

function LabsPanel({ data }: { data: LabSnapshot | null | undefined }) {
  const splitAt = Math.ceil((data?.items.length ?? 0) / 2)
  const groups = data ? [data.items.slice(0, splitAt), data.items.slice(splitAt)].filter(items => items.length > 0) : []
  return <section className="labs-section" aria-labelledby="labs-title">
    <h3 id="labs-title" className="sr-only">혈액검사</h3>
    <p className="labs-window">입원초: 입원 후 24시간 이내 · 퇴원 전: 퇴원 전 48시간 이내</p>
    {data === undefined ? <p className="notice">혈액검사 정보를 조회할 수 없습니다. API 업데이트와 연결 상태를 확인해 주세요.</p> : data === null ? <p className="notice">이 입원의 혈액검사 데이터가 아직 등록되지 않았습니다.</p> : <>
      {data.items.length === 0 ? <p className="notice">등록된 검사 항목이 없습니다.</p> : <div className="lab-mini-tables">{groups.map((items, index) => <table className="labs-table" key={index}><caption className="sr-only">혈액검사 {index + 1}번째 묶음: 입원 후 24시간 이내 값, 퇴원 전 48시간 이내 값. 검사명 옆 괄호는 단위입니다.</caption><thead><tr><th scope="col">검사 항목</th><th scope="col">입원초</th><th scope="col">퇴원 전</th></tr></thead><tbody>{items.map(item => <tr key={item.lab_code} data-lab={item.lab_code}><th scope="row">{item.display_name} <span className="lab-unit">({item.unit ?? '단위 미등록'})</span></th><td className="lab-first"><LabValue value={item.first_value} /></td><td className="lab-last"><LabValue value={item.last_value} /></td></tr>)}</tbody></table>)}</div>}
      <p className="labs-as-of">화면 검토용 가상 데이터 · 기준시점 {formatAdmissionDate(data.as_of_time)}</p>
      <details className="display-legend"><summary>표시 기준 안내</summary><p>표시 기준은 입원 후 24시간 이내(first)·퇴원 전 48시간 이내(last)입니다. 현재 수치는 시간 조건을 검증하지 않은 시연용 가상값입니다. 검사값 없음은 0이 아닌 결측입니다.</p></details>
    </>}
  </section>
}

async function getJson<T>(path: string, signal: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(10000)
  try {
    const response = await fetch(`${API_BASE}${path}`, { signal: AbortSignal.any([signal, timeout]) })
    if (!response.ok) {
      if (response.status === 404) throw new Error('해당 환자를 찾을 수 없습니다. 다시 검색해 주세요.')
      if (response.status === 503) throw new Error('환자 정보를 불러오지 못했습니다. API의 DB 연결 상태를 확인해 주세요.')
      throw new Error(`조회에 실패했습니다. 잠시 후 다시 시도해 주세요. (${response.status})`)
    }
    return await response.json() as T
  } catch (error) {
    if (signal.aborted) throw error
    if (timeout.aborted) throw new Error('응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요.')
    if (error instanceof TypeError) throw new Error('서버에 연결할 수 없습니다. API 서버가 실행 중인지 확인해 주세요.')
    throw error
  }
}

// DB의 시간대 없는 입원 시각을 다른 시간대로 변환하지 않고 표시합니다.
function formatAdmissionDate(value: string) {
  return value.replace('T', ' ').slice(0, 16)
}

function DischargeScheduleFields({ schedule, saving, evaluationBusy, feedback, onChange, onReset, onSave }: {
  schedule: ReturnType<typeof getDischargeSchedule>
  saving: boolean
  evaluationBusy: boolean
  feedback?: { message: string; failed: boolean }
  onChange: (date: string) => void
  onReset: () => void
  onSave: () => void
}) {
  const { date, edited } = schedule

  return <form className="discharge-schedule" aria-busy={saving} onSubmit={event => {
    event.preventDefault()
    onSave()
  }}>
    <div className="discharge-schedule-fields">
      <label>퇴원 예정 날짜<input type="date" value={date} max="9999-12-31" disabled={saving || evaluationBusy}
        onChange={event => onChange(event.target.value)} /></label>
      <button type="submit" className="secondary-button" disabled={!edited || saving || evaluationBusy}>
        {saving ? '저장 중…' : '예정일 저장'}
      </button>
      {edited && <button type="button" className="text-button" onClick={onReset} disabled={saving || evaluationBusy}>입력 초기화</button>}
    </div>
    <p className="discharge-schedule-hint">※ 평가 가능 시점: 퇴원 예정 48시간 이내</p>
    {feedback && <p className={feedback.failed ? 'error-message' : 'field-hint'}
      role={feedback.failed ? 'alert' : 'status'}>{feedback.message}</p>}
  </form>
}

type DetailTab = 'labs' | 'treatment'
const detailTabs: { id: DetailTab; label: string }[] = [
  { id: 'labs', label: '검사 결과' },
  { id: 'treatment', label: '약물 정보' },
]

function PatientDetailTabs({ admission }: { admission: Admission }) {
  const [activeTab, setActiveTab] = useState<DetailTab>('labs')

  function navigateTabs(event: KeyboardEvent<HTMLButtonElement>, current: DetailTab) {
    const index = detailTabs.findIndex(tab => tab.id === current)
    const nextIndex = event.key === 'ArrowRight' ? (index + 1) % detailTabs.length
      : event.key === 'ArrowLeft' ? (index + detailTabs.length - 1) % detailTabs.length
      : event.key === 'Home' ? 0 : event.key === 'End' ? detailTabs.length - 1 : null
    if (nextIndex === null) return
    event.preventDefault()
    const next = detailTabs[nextIndex].id
    setActiveTab(next)
    document.getElementById(`detail-tab-${next}`)?.focus()
  }

  return <div className="patient-detail-tabs">
    <div className="detail-tabs" role="tablist" aria-label="환자 상세정보 항목">{detailTabs.map(tab => <button
      key={tab.id} id={`detail-tab-${tab.id}`} type="button" role="tab" aria-selected={activeTab === tab.id}
      aria-controls={`detail-panel-${tab.id}`} tabIndex={activeTab === tab.id ? 0 : -1}
      className={activeTab === tab.id ? 'detail-tab active' : 'detail-tab'}
      onClick={() => setActiveTab(tab.id)} onKeyDown={event => navigateTabs(event, tab.id)}>{tab.label}</button>)}</div>
    <div id="detail-panel-labs" role="tabpanel" aria-labelledby="detail-tab-labs" hidden={activeTab !== 'labs'} tabIndex={0} className="detail-tab-panel"><ExamResults admission={admission}><LabsPanel data={admission.labs} /></ExamResults></div>
    <div id="detail-panel-treatment" role="tabpanel" aria-labelledby="detail-tab-treatment" hidden={activeTab !== 'treatment'} tabIndex={0} className="detail-tab-panel"><MedicationsPanel data={admission.medications} /></div>
  </div>
}

async function readPatient(subjectId: string, signal: AbortSignal, includeHistorySummary = false) {
  const path = '/patients/' + encodeURIComponent(subjectId) + (includeHistorySummary ? '?include_history_summary=true' : '')
  const patient = await getJson<PatientDetail>(path, signal)
  if (patient.subject_id !== subjectId) throw new Error('선택한 환자와 조회 결과가 일치하지 않습니다.')
  return patient
}

function getDefaultAdmission(patient: PatientDetail, c2: C2Results | undefined) {
  const admissions = patient.current_admissions
  if (admissions.length === 1) return admissions[0]
  const matched = admissions.filter(admission => c2?.admissions.some(result =>
    result.subject_id === patient.subject_id && result.hadm_id === admission.hadm_id &&
    (result.can_evaluate || result.result || result.latest_attempt_failed)))
  return matched.length === 1 ? matched[0] : undefined
}

type GuideStatusResponse = {
  latest: {
    change_type: string
    review_status: string
    model_version?: string
    evaluation_basis?: GuideEvaluationBasis | null
    confirmation_blockers?: string[]
    guide_content: { subject_id: string; hadm_id: string }
  } | null
}

type EvaluationWindow = { server_time: string; expected_discharge: string; opens_at: string; closes_at: string }

function useEvaluationWindow(path: string | null, expectedDate?: string | null) {
  const [reading, setReading] = useState<{ key: string; value: EvaluationWindow | null; receivedAt: number; now: number }>()
  const key = path && expectedDate ? `${path}/${expectedDate}` : null
  useEffect(() => {
    if (!key || !path) return
    const controller = new AbortController()
    void getJson<EvaluationWindow>(path, controller.signal).then(value => {
      if (!controller.signal.aborted) setReading({ key, value, receivedAt: performance.now(), now: Date.parse(value.server_time) })
    }).catch(() => {
      if (!controller.signal.aborted) setReading({ key, value: null, receivedAt: performance.now(), now: NaN })
    })
    return () => controller.abort()
  }, [key, path])

  const current = reading?.key === key ? reading?.value : null
  const serverAtRead = current ? Date.parse(current.server_time) : NaN
  const opens = current ? Date.parse(current.opens_at) : NaN
  const closes = current ? Date.parse(current.closes_at) : NaN
  const now = reading?.now ?? NaN
  const validWindow = !!current && current.expected_discharge === expectedDate && [serverAtRead, opens, closes].every(Number.isFinite)
  const next = validWindow && opens <= closes ? now < opens ? opens : now <= closes ? closes + 1 : null : null
  useEffect(() => {
    if (next === null || !reading) return
    const remaining = next - (serverAtRead + performance.now() - reading.receivedAt)
    const timer = window.setTimeout(() => {
      const estimate = serverAtRead + performance.now() - reading.receivedAt
      setReading(value => value === reading ? { ...reading, now: estimate } : value)
    }, Math.min(Math.max(1, Math.ceil(remaining)), 2_147_000_000))
    return () => window.clearTimeout(timer)
  }, [next, reading, serverAtRead])

  if (!key) return undefined
  if (reading?.key !== key) return '서버의 평가 가능 시간을 확인 중입니다.'
  if (!validWindow) return '서버의 평가 가능 시간을 확인할 수 없습니다. 환자 정보를 다시 조회해 주세요.'
  if (opens > closes || now > closes) return '퇴원 예정일 기준 평가 가능 시간이 지났습니다.'
  return now < opens ? `${formatEvaluationTime(current.opens_at)}부터 평가할 수 있습니다.` : undefined
}

async function readEvaluation(subjectId: string, c2: C2Results | undefined, signal: AbortSignal): Promise<PatientEvaluation> {
  const patient = await readPatient(subjectId, signal, true)
  const selected = getDefaultAdmission(patient, c2)
  if (!selected) return { guideStatus: patient.current_admissions.length ? '입원 선택 필요' : '입원 정보 없음' }

  const admissionId = selected.hadm_id
  const result: PatientEvaluation = {
    admissionId, admissionDate: selected.admittime, expectedDischargeDate: selected.expected_discharge, 
    attendingPhysician: selected.attending_physician ?? null,
    department: selected.department ?? null,
    clinicalHistory: { conditions: selected.medical_history_summary ?? null, admissions: selected.prior_admission_count },
    ...getAdmissionPrediction(c2, subjectId, admissionId), guideStatus: '확인 불가',
  }
  try {
    const path = '/patients/' + encodeURIComponent(subjectId) + '/admissions/' + encodeURIComponent(admissionId) + '/patient-education'
    const response = await getJson<GuideStatusResponse>(path, signal)
    const latest = response.latest
    if (latest === null) result.guideStatus = '미생성'
    else if (latest?.guide_content?.subject_id === subjectId && latest.guide_content.hadm_id === admissionId) {
      const status = getEducationHeaderStatus(latest)
      result.guideStatus = status === '검토 필요' ? '검토 중' : status
    }
  } catch {
    // A failed lookup leaves the status unknown while the saved evaluation remains available.
  }
  return result
}

function PatientSupport({ patient, admission, predictionTime, predictionIssue, requiresC2Evaluation, intensive, onInteractionChange }: {
  patient: Patient
  admission: Admission
  predictionTime?: string
  predictionIssue?: string
  requiresC2Evaluation: boolean
  intensive: boolean
  onInteractionChange: (dirty: boolean, busy: boolean) => void
}) {
  const [educationActivated, setEducationActivated] = useState(false)
  const [educationStatus, setEducationStatus] = useState<EducationHeaderStatus>('조회 중')
  const expectedDischarge = admission.expected_discharge

  useEffect(() => {
    if (educationActivated) return
    const controller = new AbortController()
    const subjectId = patient.subject_id
    const admissionId = admission.hadm_id
    const path = '/patients/' + encodeURIComponent(subjectId) +
      '/admissions/' + encodeURIComponent(admissionId) + '/patient-education'

    async function readEducationStatus() {
      try {
        const response = await getJson<GuideStatusResponse>(path, controller.signal)
        if (controller.signal.aborted) return
        const latest = response.latest
        if (latest === null) setEducationStatus('미생성')
        else if (latest?.guide_content?.subject_id === subjectId && latest.guide_content.hadm_id === admissionId) {
          setEducationStatus(getEducationHeaderStatus(latest, { predictionTime, predictionIssue, expectedDischarge }))
        } else setEducationStatus('확인 불가')
      } catch {
        if (!controller.signal.aborted) setEducationStatus('확인 불가')
      }
    }
    void readEducationStatus()
    return () => controller.abort()
  }, [educationActivated, patient.subject_id, admission.hadm_id, predictionTime, predictionIssue, expectedDischarge])

  const statusColors: Record<EducationHeaderStatus, { color: string; backgroundColor: string }> = {
    '조회 중': { color: '#475569', backgroundColor: '#e2e8f0' },
    '미생성': { color: '#475569', backgroundColor: '#e2e8f0' },
    '생성 중': { color: '#1d4ed8', backgroundColor: '#dbeafe' },
    '검토 중': { color: '#92400e', backgroundColor: '#fef3c7' },
    '검토 필요': { color: '#991b1b', backgroundColor: '#fee2e2' },
    '최종 검토 완료': { color: '#166534', backgroundColor: '#dcfce7' },
    '재생성 필요': { color: '#991b1b', backgroundColor: '#fee2e2' },
    '시연용 확정': { color: '#166534', backgroundColor: '#dcfce7' },
    '확인 불가': { color: '#475569', backgroundColor: '#e2e8f0' },
  }

  return <aside className="workbench-support" aria-label="퇴원 관리 지원">
    <details className="workbench-checks workbench-disclosure clinical-history-reference" open={intensive}>
      <summary>주요 동반질환 | 과거 입원력</summary>
      <ClinicalHistoryCards apiBase={API_BASE} subjectId={patient.subject_id} admissionId={admission.hadm_id} predictionTime={predictionTime} />
    </details>
    <details className="workbench-disclosure workbench-education-fold" onToggle={event => {
      if (event.currentTarget.open) setEducationActivated(true)
    }}>
      <summary>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
          퇴원 교육
          <span role="status" style={{ ...statusColors[educationStatus], display: 'inline-block',
            fontSize: '0.78em', fontWeight: 600, padding: '2px 8px', borderRadius: 999, whiteSpace: 'nowrap' }}>
            {educationStatus === '검토 중' ? '검토 대기'
              : educationStatus === '검토 필요' ? '필수 확인 필요'
              : educationStatus === '시연용 확정' ? '확정'
              : educationStatus}
          </span>
        </span>
      </summary>
      {educationActivated && <PatientEducationDraft apiBase={API_BASE} subjectId={patient.subject_id} admissionId={admission.hadm_id}
        printPatient={{ name: patient.patient_name, subjectId: patient.subject_id, admissionId: admission.hadm_id, age: patient.age, sex: genderLabels[patient.gender] }}
        currentEvaluation={{ predictionTime, predictionIssue, expectedDischarge, requiresC2Evaluation }}
        onInteractionChange={onInteractionChange} onStatusChange={setEducationStatus} />}
    </details>
  </aside>
}

export default function App() {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<EvaluationFilter>('전체')
  const [showOutcomes, setShowOutcomes] = useState(false)
  const [items, setItems] = useState<Patient[]>([])
  const [total, setTotal] = useState(0)
  const [evaluations, setEvaluations] = useState<Record<string, PatientEvaluation>>({})
  const [c2Results, setC2Results] = useState<C2Results>()
  const [searchLoading, setSearchLoading] = useState(true)
  const [searchError, setSearchError] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<PatientDetail | null>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const [admissionId, setAdmissionId] = useState('')
  const [dischargeDrafts, setDischargeDrafts] = useState<Record<string, string>>({})
  const [dischargeSaving, setDischargeSaving] = useState(false)
  const [dischargeFeedback, setDischargeFeedback] = useState<{ context: string; message: string; failed: boolean }>()
  const [evaluationBusy, setEvaluationBusy] = useState(false)
  const [evaluationFeedback, setEvaluationFeedback] = useState<{ context: string; message: string; failed: boolean }>()
  const [guideBusy, setGuideBusy] = useState(false)
  const searchRequest = useRef<AbortController | null>(null)
  const detailRequest = useRef<AbortController | null>(null)
  const guideDirty = useRef(false)
  const evaluationInFlight = useRef(false)
  const overviewTitle = useRef<HTMLHeadingElement>(null)
  const focusOverview = useRef(false)
  const overview = selectedId === null
  const contextBusy = guideBusy || dischargeSaving || evaluationBusy

  const loadPatients = useCallback(async (term: string) => {
    searchRequest.current?.abort()
    const controller = new AbortController()
    searchRequest.current = controller
    setSearchLoading(true)
    setSearchError('')
    try {
      const predictionResults = getJson<C2Results>('/patients/c2-results', controller.signal)
      const [data, results] = await Promise.all([
        term ? getJson<SearchResponse>('/patients?q=' + encodeURIComponent(term), controller.signal)
            : getJson<SearchResponse>('/patients/current', controller.signal),
        predictionResults.catch(() => undefined),
      ])
      if (searchRequest.current !== controller) return
      setC2Results(results)
      setEvaluations({})
      setItems(data.items)
      setTotal(data.total)
    } catch (error) {
      if (searchRequest.current !== controller) return
      setItems([])
      setTotal(0)
      setSearchError(error instanceof Error ? error.message : '조회에 실패했습니다.')
    } finally {
      if (searchRequest.current === controller) setSearchLoading(false)
    }
  }, [])

  async function loadPatient(id: string, preferredAdmission?: string) {
    detailRequest.current?.abort()
    const controller = new AbortController()
    detailRequest.current = controller
    setSelectedId(id)
    setDetail(null)
    setDetailError('')
    setAdmissionId('')
    setDetailLoading(true)
    window.scrollTo({ top: 0 })
    try {
      const data = await readPatient(id, controller.signal)
      if (detailRequest.current !== controller) return
      setDetail(data)
      const preferred = data.current_admissions.find(item => item.hadm_id === preferredAdmission)
      setAdmissionId((preferred ?? getDefaultAdmission(data, c2Results))?.hadm_id ?? '')
    } catch (error) {
      if (detailRequest.current !== controller) return
      setDetailError(error instanceof Error ? error.message : '상세 정보를 불러오지 못했습니다.')
    } finally {
      if (detailRequest.current === controller) setDetailLoading(false)
    }
  }

  useEffect(() => {
    document.title = 'HEARTLINK | 퇴원 전 재입원 위험 평가'
    const start = window.setTimeout(() => { void loadPatients('') }, 0)
    return () => {
      window.clearTimeout(start)
      searchRequest.current?.abort()
      detailRequest.current?.abort()
      searchRequest.current = null
      detailRequest.current = null
    }
  }, [loadPatients])

  useEffect(() => {
    if (!overview || !items.length) return
    const controller = new AbortController()
    async function refreshEvaluations() {
      for (let index = 0; index < items.length && !controller.signal.aborted; index += 4) {
        const batch = await Promise.allSettled(items.slice(index, index + 4)
          .map(patient => readEvaluation(patient.subject_id, c2Results, controller.signal)))
        if (controller.signal.aborted) return
        setEvaluations(previous => {
          const next = { ...previous }
          batch.forEach((result, offset) => {
            next[items[index + offset].subject_id] = result.status === 'fulfilled' ? result.value : { guideStatus: '확인 불가' }
          })
          return next
        })
      }
    }
    void refreshEvaluations()
    return () => controller.abort()
  }, [items, overview, c2Results])

  useLayoutEffect(() => {
    if (!overview || !focusOverview.current) return
    focusOverview.current = false
    overviewTitle.current?.focus({ preventScroll: true })
    window.scrollTo({ top: 0 })
  }, [overview])

  const updateGuideInteraction = useCallback((dirty: boolean, busy: boolean) => {
    guideDirty.current = dirty
    setGuideBusy(busy)
  }, [])

  function canChangeContext() {
    return !contextBusy && !evaluationInFlight.current && (!guideDirty.current || window.confirm('입력 중인 수정 내용을 버리고 이동하시겠습니까?'))
  }

  function selectPatient(id: string, preferredAdmission?: string) {
    if (id !== selectedId && canChangeContext()) void loadPatient(id, preferredAdmission)
  }

  function returnToOverview() {
    if (overview || !canChangeContext()) return
    detailRequest.current?.abort()
    detailRequest.current = null
    focusOverview.current = true
    setSelectedId(null)
    setDetail(null)
    setDetailLoading(false)
    setDetailError('')
    setAdmissionId('')
    setQuery('')
    setFilter('전체')
    setItems([])
    setEvaluations({})
    setTotal(0)
    void loadPatients('')
  }

  const search = {
    query,
    onChange: (value: string) => {
      if (evaluationInFlight.current) return
      setQuery(value)
      if (!value) void loadPatients('')
    },
    onSearch: () => { if (!evaluationInFlight.current) void loadPatients(query.trim()) },
  }
  const admission = detail?.current_admissions.find(item => item.hadm_id === admissionId)
  const context = detail && admission ? detail.subject_id + '/' + admission.hadm_id : null
  const selectedEvaluation = detail && admission
    ? getAdmissionPrediction(c2Results, detail.subject_id, admission.hadm_id) : undefined
  const schedule = context && admission
    ? getDischargeSchedule(admission.expected_discharge, dischargeDrafts[context], selectedEvaluation?.prediction)
    : null
  const windowPath = selectedEvaluation?.canEvaluate && detail && admission
    ? `/patients/${encodeURIComponent(detail.subject_id)}/admissions/${encodeURIComponent(admission.hadm_id)}/c2-evaluation-window` : null
  const windowHint = useEvaluationWindow(windowPath, admission?.expected_discharge)
  const evaluationHint = schedule?.edited ? '변경한 퇴원 예정일을 먼저 저장해 주세요.'
    : !schedule?.date ? '퇴원 예정일을 먼저 입력하고 저장해 주세요.' : windowHint

  async function runEvaluation() {
    if (!detail || !admission?.expected_discharge || !context || !selectedEvaluation?.canEvaluate ||
        evaluationHint || contextBusy || searchLoading || evaluationInFlight.current) return
    const subjectId = detail.subject_id
    const hadmId = admission.hadm_id
    const expectedDate = admission.expected_discharge
    evaluationInFlight.current = true
    setEvaluationBusy(true)
    setEvaluationFeedback(undefined)
    try {
      const path = '/patients/' + encodeURIComponent(subjectId) + '/admissions/' + encodeURIComponent(hadmId) + '/c2-evaluations'
      const response = await fetch(API_BASE + path, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_discharge: expectedDate }), signal: AbortSignal.timeout(310000),
      })
      const outcome = await response.json().catch(() => null) as (C2AdmissionResult & { detail?: string }) | null
      const prediction = outcome?.result
      const savedSuccess = response.ok && outcome?.latest_attempt_failed === false &&
        prediction?.subject_id === subjectId && prediction.hadm_id === hadmId && prediction.expected_discharge === expectedDate
      const savedFailure = response.status === 502 && outcome?.latest_attempt_failed === true
      if (!outcome || outcome.subject_id !== subjectId || outcome.hadm_id !== hadmId || (!savedSuccess && !savedFailure)) {
        throw new Error(typeof outcome?.detail === 'string' ? outcome.detail : 'C2 평가 결과를 확인할 수 없습니다. 환자 정보를 다시 조회해 주세요.')
      }
      setC2Results(current => ({
        enabled: true,
        admissions: [...(current?.admissions.filter(row => row.subject_id !== subjectId || row.hadm_id !== hadmId) ?? []), outcome],
      }))
      setEvaluations(current => current[subjectId]?.admissionId === hadmId ? {
        ...current,
        [subjectId]: { ...current[subjectId], ...getAdmissionPrediction({ enabled: true, admissions: [outcome] }, subjectId, hadmId) },
      } : current)
      if (savedSuccess) setEvaluationFeedback({ context, message: '위험도 평가를 완료했습니다.', failed: false })
    } catch (error) {
      const message = error instanceof TypeError || (error instanceof DOMException && error.name === 'TimeoutError')
        ? '평가 응답을 받지 못했습니다. 환자 정보를 다시 조회해 주세요.'
        : error instanceof Error ? error.message : '위험도 평가에 실패했습니다.'
      setEvaluationFeedback({ context, message, failed: true })
    } finally {
      evaluationInFlight.current = false
      setEvaluationBusy(false)
    }
  }

  function clearDischargeDraft(key: string) {
    setDischargeDrafts(current => {
      const next = { ...current }
      delete next[key]
      return next
    })
  }

  async function saveDischargeDate() {
    if (!detail || !admission || !context || !schedule?.edited || dischargeSaving || evaluationInFlight.current) return
    const subjectId = detail.subject_id
    const hadmId = admission.hadm_id
    const expectedDate = schedule.date || null
    setDischargeSaving(true)
    setDischargeFeedback(undefined)
    try {
      const path = '/patients/' + encodeURIComponent(subjectId) + '/admissions/' + encodeURIComponent(hadmId) + '/expected-discharge'
      const response = await fetch(API_BASE + path, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_discharge: expectedDate }),
        signal: AbortSignal.timeout(10000),
      })
      const result = await response.json().catch(() => null)
      if (!response.ok) {
        throw new Error(typeof result?.detail === 'string' ? result.detail : '퇴원 예정일 저장에 실패했습니다.')
      }
      if (result?.subject_id !== subjectId || result.hadm_id !== hadmId || result.expected_discharge !== expectedDate) {
        throw new Error('예정일 저장 결과를 확인할 수 없습니다. 환자 정보를 다시 조회해 주세요.')
      }
      setDetail(current => current?.subject_id === subjectId ? {
        ...current,
        current_admissions: current.current_admissions.map(item => item.hadm_id === hadmId
          ? { ...item, expected_discharge: expectedDate } : item),
      } : current)
      setEvaluations(current => current[subjectId]?.admissionId === hadmId ? {
        ...current,
        [subjectId]: { ...current[subjectId], expectedDischargeDate: expectedDate },
      } : current)
      setDischargeFeedback({ context, message: '퇴원 예정일을 저장했습니다.', failed: false })
      setEvaluationFeedback(undefined)
    } catch (error) {
      const message = error instanceof TypeError || (error instanceof DOMException && error.name === 'TimeoutError')
        ? '예정일 저장 응답을 받지 못했습니다. 환자 정보를 다시 조회해 주세요.'
        : error instanceof Error ? error.message : '퇴원 예정일 저장에 실패했습니다.'
      setDischargeFeedback({ context, message, failed: true })
    } finally {
      clearDischargeDraft(context)
      setDischargeSaving(false)
    }
  }

  return <div className="app-shell workbench-shell">
    <header className="app-header workbench-topbar">
      <button type="button" className="brand workbench-home" aria-label="HEARTLINK 전체 환자 목록" disabled={contextBusy}
        onClick={() => { setShowOutcomes(false); returnToOverview() }}>
        <span className="brand-symbol" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none"><path d="M20.5 4.8a5.4 5.4 0 0 0-7.6 0L12 5.7l-.9-.9a5.4 5.4 0 0 0-7.6 7.6L12 21l8.5-8.6a5.4 5.4 0 0 0 0-7.6Z" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round"/><path d="M4 12h4l2-4 3 8 2-4h5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"/></svg></span>
        <strong>HEARTLINK</strong>
      </button>
      <nav className="outcomes-nav" aria-label="HEARTLINK 메뉴">
        <button type="button" className="text-button" aria-pressed={!showOutcomes} onClick={() => setShowOutcomes(false)}>환자 관리</button>
        <button type="button" className="text-button" aria-pressed={showOutcomes} disabled={contextBusy}
          onClick={() => setShowOutcomes(true)}>퇴원 후 모니터링</button>
        <a href="http://127.0.0.1:18766" target="_blank" rel="noopener noreferrer" title="새 탭에서 열기">
          의료 지식 관리
          <svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="none"
            stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M13 5h6v6M19 5l-8 8M19 13v6H5V5h6" />
          </svg>
        </a>
      </nav>
      <span className="workbench-demo">심부전 퇴원 관리 지원 · 가상 환자 시연용</span>
    </header>

    {showOutcomes && <OutcomesDashboard apiBase={API_BASE} />}
    <div hidden={showOutcomes}>
    {overview ? <main className="evaluation-workspace">
      <div className="evaluation-heading">
        <h1 ref={overviewTitle} tabIndex={-1}>퇴원 전 재입원 위험 평가</h1>
        <p>퇴원 예정 48시간 이내 예측</p>
      </div>
      <PatientEvaluationList patients={items} evaluations={evaluations} dischargeDrafts={dischargeDrafts} total={total} searchLoading={searchLoading}
        searchError={searchError} search={search} filter={filter} onFilter={setFilter} onSelect={selectPatient} />
    </main> : <main className="workbench">
      <h1 className="sr-only">환자별 재입원 위험 평가</h1>
      <aside className="workbench-patients" aria-labelledby="workbench-patients-title">
        <div className="workbench-patients-heading">
          <h2 id="workbench-patients-title">환자 목록</h2>
          <button type="button" className="text-button" onClick={returnToOverview} disabled={contextBusy}>전체 환자 목록</button>
        </div>
        <PatientSearch {...search} />
        <div className="workbench-patient-list" aria-busy={searchLoading}>
          {searchError && <p role="alert" className="error-message">{searchError}</p>}
          {searchLoading && <p className="field-hint" role="status">환자 조회 중…</p>}
          {!searchLoading && !searchError && !items.length && <p className="field-hint">표시할 환자가 없습니다. 이름이나 ID로 검색해 주세요.</p>}
          {items.map(patient => {
            const selected = selectedId === patient.subject_id
            const assessment = evaluations[patient.subject_id]
            const current = selected && detail ? selectedEvaluation
              : assessment ?? getAdmissionPrediction(c2Results, patient.subject_id)
            const snapshot = current?.prediction
            const group = getManagementGroup(snapshot?.management_group)
            const evaluatedAdmissionId = assessment?.admissionId ?? snapshot?.hadm_id
            const needsReevaluation = selected ? schedule?.needsReevaluation : evaluatedAdmissionId &&
              getDischargeSchedule(assessment?.expectedDischargeDate, dischargeDrafts[patient.subject_id + '/' + evaluatedAdmissionId],
                snapshot).needsReevaluation
            return <button className="workbench-patient" key={patient.subject_id} type="button" aria-pressed={selected}
              disabled={contextBusy} onClick={() => selectPatient(patient.subject_id, assessment?.admissionId)}>
              <span><strong>{patient.patient_name}</strong><small>{patient.subject_id}</small></span>
              <span className={group === '집중관리군' && !needsReevaluation ? 'workbench-group intensive' : 'workbench-group'}>
                {needsReevaluation ? '재평가 필요' : current?.predictionIssue ?? group ?? '미평가'}
              </span>
            </button>
          })}
          {total > items.length && <p className="field-hint">{total}명 중 {items.length}명이 표시됩니다.</p>}
        </div>
      </aside>

      <div className="workbench-main">
        <section className="workbench-patient-heading" aria-busy={detailLoading} aria-label="선택한 환자">
          {detail ? <>
            <div className="workbench-patient-identity">
              <h2>{detail.patient_name}</h2>
              <span>등록번호 {detail.subject_id}</span>
              <span>{genderLabels[detail.gender]}</span>
              <span>{detail.age}세</span>
              {admission && <>
                <span>주치의 {admission.attending_physician ?? '미등록'}</span>
                <span>입원과 {admission.department ?? '미등록'}</span>
                <span>입원일시 <time dateTime={admission.admittime}>{formatAdmissionDate(admission.admittime)}</time></span>
              </>}
            </div>
            {detail.current_admissions.length > 1 ? <label className="workbench-admission">
              입원 <select value={admissionId} disabled={contextBusy} onChange={event => {
                if (canChangeContext()) setAdmissionId(event.target.value)
              }}>
                <option value="">입원 선택</option>
                {detail.current_admissions.map((item, index) => <option key={item.hadm_id} value={item.hadm_id}>
                  입원 {index + 1} · {formatAdmissionDate(item.admittime)}
                </option>)}
              </select>
            </label> : null}
          </> : detailLoading ? <p role="status">환자 정보를 불러오는 중입니다.</p> : detailError &&
            <div><p className="error-message" role="alert">{detailError}</p><button className="secondary-button" type="button"
              onClick={() => { if (selectedId) void loadPatient(selectedId) }}>다시 조회</button></div>}
        </section>

        {detail && admission && context ? <div className="workbench-columns" key={context}>
          <section className="workbench-clinical" aria-label="재입원 위험도 및 임상정보">
            <ShapPrediction admission={admission}
              dischargeSchedule={schedule && <DischargeScheduleFields schedule={schedule} saving={dischargeSaving}
                evaluationBusy={evaluationBusy}
                feedback={dischargeFeedback?.context === context ? dischargeFeedback : undefined}
                onChange={draft => {
                  setDischargeFeedback(undefined)
                  setEvaluationFeedback(undefined)
                  setDischargeDrafts(current => ({ ...current, [context]: draft }))
                }}
                onReset={() => clearDischargeDraft(context)}
                onSave={() => void saveDischargeDate()} />}
              result={selectedEvaluation?.prediction} predictionIssue={selectedEvaluation?.predictionIssue}
              predictionError={selectedEvaluation?.predictionError}
              needsReevaluation={schedule?.needsReevaluation ?? false}
              evaluation={selectedEvaluation?.canEvaluate ? { busy: evaluationBusy,
                disabled: contextBusy || searchLoading || !!evaluationHint, hint: evaluationHint,
                onRun: () => void runEvaluation() } : undefined} />
            {evaluationFeedback?.context === context && <p className={evaluationFeedback.failed ? 'error-message' : 'field-hint'}
              role={evaluationFeedback.failed ? 'alert' : 'status'}>{evaluationFeedback.message}</p>}
            <details className="workbench-disclosure workbench-full-clinical">
              <summary>검사 결과 | 약물 처방 정보</summary>
              <PatientDetailTabs admission={admission} />
            </details>
          </section>
          <PatientSupport patient={detail} admission={admission} predictionTime={selectedEvaluation?.prediction?.prediction_time}
            predictionIssue={selectedEvaluation?.predictionIssue}
            requiresC2Evaluation={c2Results?.enabled === true}
            intensive={getManagementGroup(selectedEvaluation?.prediction?.management_group) === '집중관리군'}
            onInteractionChange={updateGuideInteraction} />
        </div> : detail && <p className="workbench-placeholder">{detail.current_admissions.length ? '확인할 입원을 선택해 주세요.' : '현재 입원 기록이 없습니다.'}</p>}
      </div>
    </main>}
    </div>
  </div>
}
