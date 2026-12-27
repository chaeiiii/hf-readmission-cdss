import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import PatientEducationPrint, { type PrintPatient } from './PatientEducationPrint'
import { formatEvaluationTime } from './c2Prediction'

type GuideLine = { edit_fields?: { label: string | null; editable_body: string }; delete_target?: RevisionTarget; text: string; evidence_ids: string[]; module_ids?: string[]; manually_edited?: boolean; clinical_refs?: unknown[] }
type GuideBlock = { block_id: string; heading: string | null; lines: GuideLine[]; kind?: string; clinical_refs?: unknown[] }
type GuideCategory = { category_id: string; title: string; blocks: GuideBlock[] }
type Evidence = {
  knowledge_id: string
  source_id: string
  document: string
  official_url: string | null
  locator: { pdf_pages: number[] | null; section: string | null } | null
}
type ConfirmedPlan = {
  discharge_medications: unknown[] | null
  followup_appointments: unknown[] | null
  followup_tests: unknown[] | null
}
type EducationDraft = {
  subject_id: string
  hadm_id: string
  status: 'internal_draft' | 'partial_internal_draft' | 'clinician_confirmation_required'
  risk_policy: { assigned_group: '표준관리군' | '일반관리군' | '집중관리군'; additional_followup_required: boolean }
  composed_guide: { categories: GuideCategory[]; priority_block_ids: string[] }
  evidence_sources: Evidence[]
  confirmed_clinical_plan: ConfirmedPlan
  requires_clinician_review: true
  patient_release_enabled: false
  c_final_review?: { reviewed_version_no: number; reviewed_at: string; reviewer_label: string; review_note: string | null}
}

const RESPONSE_TIMEOUT_MS = 615_000
const REQUEST_TIMEOUT_MS = 20_000
const GENERATION_ENABLED = import.meta.env.VITE_HEARTLINK_EDUCATION_GENERATION_ENABLED === '1'
const quickInstructions = [
  ['쉬운 표현', '전문 용어를 풀어 환자가 이해하기 쉬운 표현으로 바꿔 주세요.'],
  ['간결하게', '핵심 정보와 주의사항을 유지하면서 짧고 간결하게 바꿔 주세요.'],
  ['자세하게', '기존 안내의 의미를 유지하면서 환자가 이해할 수 있도록 구체적으로 설명해 주세요.'],
  ['친절하게', '안내의 의미를 유지하면서 환자에게 친절하고 존중하는 말투로 바꿔 주세요.'],
] as const

type ObjectiveSummary = { total: number; by_outcome: Record<string, number> }
type Verification = {
  legacy: boolean
  rule_status: string | null
  required_status: string | null
  optional_status: string | null
  summary: { required?: ObjectiveSummary; optional?: ObjectiveSummary }
}

const reviewLabels = new Map(Object.entries({
  // 검증 상태
  checks_passed: '통과',
  assisted_support: '검토 보조 완료',
  needs_review: '검토 필요',
  not_applicable: '해당 없음',
  not_run: '미검증',

  // 정상 검증 결과
  supported_inclusion: '근거에 맞게 반영됨',
  optional_content_omitted: '선택 교육 생략',
  optional_content_omitted_context_budget: '분량 제한으로 선택 교육 생략',

  // 추가 검토 필요
  inclusion_not_verified: '교육 내용 반영 미확인',
  objective_evidence_missing: '교육 목적 충족 근거 확인 필요',
  insufficient_evidence: '근거 부족',
  not_generated: '교육 내용 미생성',
  required_content_missing: '필수 교육 내용 누락',
  unverified: '검증되지 않음',

  // 안전성 관련 검증 결과
  contradicted: '근거와 불일치',
  evidence_conflict: '근거 간 충돌',
  unsafe: '안전하지 않은 내용',
  unsupported: '근거 없는 내용',
  safety_issue: '안전성 문제',

  // 교육 항목과 보류 사유
  EDU_01a: '심부전 이해',
  EDU_01b: '퇴원 후 치료 계획',
  EDU_02a: '약물 공통 교육',
  EDU_02b: '퇴원 처방',
  EDU_02c: '약물별 복용 교육',
  EDU_03a: '체중 측정과 기록',
  EDU_03b: '체중 변화 관찰과 연락',
  EDU_04a: '증상 관찰',
  EDU_04b: '증상 변화 시 연락',
  EDU_05a: '염분 섭취 관리',
  EDU_06a: '염분·수분 섭취 지침',
  EDU_06b: '수분 섭취량 관리',
  EDU_08a: '외래·추적검사 안내',
  EDU_08b: '퇴원 후 자가관리와 외래 상담',
  EDU_08c: '추적 검사 교육',
  EDU_11b: '복약을 이어가는 방법',
  confirmed_plan_missing: '확정된 계획 확인 필요',
  education_evidence_withheld: '교육 근거 확인 필요',
  semantic_insufficient_evidence: '교육 내용을 뒷받침할 근거 부족',
  model_omitted_supplement: '보충 교육 생략',
  required_objectives_need_review: '필수 교육 목적 충족 여부 확인 필요',
  optional_objectives_need_review: '선택 교육 내용 검토 권장',
  optional_inclusion_not_verified: '선택 교육 반영 여부 검토 권장',
  optional_evidence_unverified: '선택 교육 근거 검토 권장',

  // 의료진 검토 사유
  manual_review_pending: '의료진 검토 대기',
  supported: '근거에 부합',
  confirmed_test_purpose_evidence_missing: '검사 목적을 설명할 근거 부족',
  uncoded_confirmed_test: '코드 미확인 검사',
}))

function formatReviewMessage(message: string, moduleLabels?: ReadonlyMap<string, string>) {
  return message.replace(/\b[A-Za-z][A-Za-z0-9_]*\b/g,
    token => reviewLabels.get(token) ?? moduleLabels?.get(token) ?? token)
}

function VerificationResults({ version, clinicianReviewed }: { version: Version; clinicianReviewed: boolean }) {
  const verification = version.verification
  const label = (status: string | null, reviewLabel: string) => {
    if (status == null) return '정보 없음'
    if (status === 'needs_review') return reviewLabel
    return reviewLabels.get(status) ?? `상태 확인 필요 (${status})`
  }

  const checks = [
    { name: '규칙 검증', status: verification.rule_status, reviewLabel: '검토 필요' },
    { name: '필수 교육', status: verification.required_status, reviewLabel:
      clinicianReviewed && version.confirmation_blockers.length === 0 ? '의료진 검토 완료' : '충족 여부 확인 필요' },
    { name: '선택 교육', status: verification.optional_status, reviewLabel: '검토 권장' },
  ]

  const manualEdit = version.change_type === 'manual_edit'

  const allPassed =
    checks.every(check => check.status === 'checks_passed' || check.status === 'not_applicable') &&
    !verification.legacy &&
    !manualEdit

  return <>
    <div className="workbench-verification-summary">
      <strong>자동 검증 결과</strong>
      <strong className={allPassed ? 'verification-pass' : 'verification-review'}>
        {manualEdit ? '직접 수정 후 검증' : allPassed ? '통과' : '확인 필요'}
      </strong>
    </div>

    {verification.legacy &&
      <p className="field-hint">이전 검증 기준으로 생성된 저장본입니다.</p>}

    <ul className="education-confirmation">
      {checks.map(check => <li key={check.name}>{check.name}: {label(check.status, check.reviewLabel)}</li>)}
    </ul>
  </>
}

function ReviewActions({ draft, version, clinicianReviewed }: {
  draft: EducationDraft; version: Version; clinicianReviewed: boolean
}) {
  const moduleLabels = new Map(draft.composed_guide.categories.flatMap(category =>
    category.blocks.flatMap(block => block.lines.flatMap(line =>
      (line.module_ids ?? []).map(id => [id, category.title] as const)))))
  const format = (reason: string) => formatReviewMessage(reason, moduleLabels)
  const blockers = new Set(version.confirmation_blockers.map(format))
  const pending = new Set((version.clinician_review_pending ?? []).map(format))
  const recommendations = new Set(version.review_recommendations.map(format))
  for (const reason of blockers) recommendations.delete(reason)
  if (!blockers.size && !pending.size && !recommendations.size) return null

  return <section className="workbench-review-actions" aria-label="검토할 사항">
    {blockers.size > 0 && <>
      <h3 className="verification-review">확정 전 필수 확인 사항</h3>
      <ul className="education-confirmation">
        {[...blockers].map(reason => <li key={reason}>{reason}</li>)}
      </ul>
    </>}

    {pending.size > 0 && (clinicianReviewed
      ? <p role="status">의료진 최종 검토 완료</p>
      : <>
        <h3>의료진 최종 검토 대기</h3>
        <ul className="education-confirmation">
          {[...pending].map(reason => <li key={reason}>{reason}</li>)}
        </ul>
      </>)}

    {recommendations.size > 0 && <>
      <h3>추가 검토 권장 사항</h3>
      <ul className="education-confirmation">
        {[...recommendations].map(reason => <li key={reason}>{reason}</li>)}
      </ul>
    </>}
  </section>
}

const basicEducationIds = new Set(['EDU_01', 'EDU_03', 'EDU_04', 'EDU_05', 'EDU_06', 'EDU_07'])
const educationGroups = [
  ['additional', '환자별 추가 교육'],
  ['basic', '기본 심부전 교육'],
  ['medication', '약물 복용 교육'],
  ['followup', '외래 예약·추적 검사'],
] as const

function isEditableLine(block: GuideBlock, line: GuideLine) {
  if (line.clinical_refs?.length) return false
  if (block.kind === 'education') return !block.clinical_refs?.length
  return (block.kind === 'medication' || block.kind === 'test') && !!line.evidence_ids?.length && !!line.module_ids?.length
}

function Guide({ draft, activeKey, deletedKey, renderActions }: {
  draft: EducationDraft
  activeKey?: string
  deletedKey?: string
  renderActions: (key: string) => ReactNode
}) {
  const area = useRef<HTMLDivElement>(null)
  const priority = new Set(draft.composed_guide.priority_block_ids)
  function groupFor(category: GuideCategory, block: GuideBlock) {
    if (category.category_id === 'EDU_08' || block.kind === 'appointment' || block.kind === 'test') return 'followup'
    if (category.category_id === 'EDU_02' || block.kind === 'medication') return 'medication'
    return priority.has(block.block_id) || !basicEducationIds.has(category.category_id) ? 'additional' : 'basic'
  }

  useLayoutEffect(() => {
    const item = area.current?.querySelector('[data-revision-active]')
    const disclosure = item?.closest('details')
    if (disclosure) disclosure.open = true
  }, [activeKey, draft])

  return <div className="education-guide workbench-guide" ref={area}>
    {educationGroups.map(([group, title]) => {
      const categories = draft.composed_guide.categories.map(category => ({
        ...category, blocks: category.blocks.filter(block => block.lines.length > 0 && groupFor(category, block) === group),
      })).filter(category => category.blocks.length > 0)
      if (!categories.length) return null
      const singleDisclosure = categories.length === 1 && (group === 'medication' || group === 'followup')
      return <section className={'workbench-education-group workbench-education-' + group} key={group}>
        {!singleDisclosure && <h3>{title}</h3>}
        {categories.map(category => <details className="workbench-disclosure workbench-education-item" key={category.category_id}>
          <summary>{(singleDisclosure ? title : category.title).replace(/\s*\(합성 데이터\s*·\s*시연용\)/g, '')}</summary>
          <div className="workbench-education-body">
            {category.blocks.map(block => <div className={priority.has(block.block_id) ? 'education-block education-priority' : 'education-block'} key={block.block_id}>
              {block.heading && <h4>{block.heading}</h4>}
              {block.lines.map((line, index) => {
                const key = lineKey(category, block, index)
                return <div className="workbench-education-line" data-revision-active={key === activeKey || undefined} key={key}>
                  <p>{key === deletedKey ? <del>{line.text}</del> : line.text}</p>
                  {line.manually_edited && <p className="education-reference">의료진 직접 수정</p>}
                  {renderActions(key)}
                </div>
              })}
            </div>)}
          </div>
        </details>)}
      </section>
    })}
  </div>
}

function ClinicianReview({ draft, version, clinicianReviewed }: { draft: EducationDraft; version: Version; clinicianReviewed: boolean }) {
  const cited = new Set(draft.composed_guide.categories.flatMap(category =>
    category.blocks.flatMap(block => block.lines.flatMap(line => line.manually_edited ? [] : line.evidence_ids))))
  const evidence = draft.evidence_sources.filter(source => cited.has(source.knowledge_id))
  return <details className="workbench-disclosure">
    <summary>참고 근거·상세 검증 결과</summary>
    <div className="workbench-evidence education-evidence">
      <VerificationResults version={version} clinicianReviewed={clinicianReviewed} />
      <h3>참고 근거 ({evidence.length}건)</h3>
      {evidence.length ? <ul className="education-sources">
        {evidence.map((source, index) => <li key={`${source.knowledge_id}/${source.source_id}/${index}`}>
          {source.official_url && /^https?:\/\//i.test(source.official_url)
            ? <a href={source.official_url} target="_blank" rel="noreferrer">{source.document}</a>
            : source.document}
          {source.locator?.pdf_pages?.length ? <span>PDF {source.locator.pdf_pages.join(', ')}쪽</span> : null}
          {source.locator?.section && <span>{source.locator.section}</span>}
        </li>)}
      </ul> : <p className="field-hint">본문에 연결된 참고 근거가 없습니다.</p>}
    </div>
  </details>
}

export type GuideEvaluationBasis = {
  prediction_time: string | null
  expected_discharge: string | null
  current: boolean
}

type CurrentEvaluation = { predictionTime?: string; expectedDischarge: string | null; predictionIssue?: string; requiresC2Evaluation?: boolean }

type Version = {
  guide_id: number
  version_id: number
  version_no: number
  generation_no: number
  model_version?: string
  evaluation_basis?: GuideEvaluationBasis | null
  change_type: 'generated' | 'manual_edit' | 'ai_edit' | 'confirmed'
  revision_mode?: RevisionEdit['mode'] | null
  review_status: 'pending_review' | 'confirmed'
  reviewer_label: string | null
  review_note: string | null
  created_at: string
  guide_content: EducationDraft
  confirmation_blockers: string[]
  clinician_review_pending?: string[]
  review_recommendations: string[]
  verification: Verification
}
type SavedGuides = { latest: Version | null; confirmed: Version | null }

export type EducationHeaderStatus =
  | '조회 중' | '미생성' | '생성 중' | '검토 중' | '검토 필요' | '최종 검토 완료' | '시연용 확정' | '재생성 필요' | '확인 불가'

function previousEvaluation(version: { model_version?: string; evaluation_basis?: GuideEvaluationBasis | null } | null | undefined,
  current?: CurrentEvaluation) {
  const basis = version?.evaluation_basis
  if (!basis) return version?.model_version === 'C2_48H_FP32_V1'
  return !basis.current || !!(current && (current.predictionIssue || current.predictionTime !== basis.prediction_time ||
    current.expectedDischarge !== basis.expected_discharge))
}

export function getEducationHeaderStatus(latest: {
  review_status: string
  change_type: string
  confirmation_blockers?: string[]
  model_version?: string
  evaluation_basis?: GuideEvaluationBasis | null
} | null | undefined, current?: CurrentEvaluation): Exclude<EducationHeaderStatus, '조회 중' | '생성 중' | '최종 검토 완료'> {
  if (latest === null) return '미생성'
  if (previousEvaluation(latest, current)) return '재생성 필요'
  if (latest?.review_status === 'confirmed' && latest.change_type === 'confirmed') return '시연용 확정'
  if (latest?.review_status === 'pending_review') {
    return latest.confirmation_blockers?.length ? '검토 필요' : '검토 중'
  }
  return '확인 불가'
}
type RevisionTarget = { category_id: string; block_id: string; line_index: number }
type RevisionEdit =
  | { mode: 'ai'; instruction: string }
  | { mode: 'direct'; replacement_body: string }
  | { mode: 'delete' }
type RevisionCandidate = {
  candidate_id: string
  guide_id: number
  base_c_version_no: number
  mode: RevisionEdit['mode']
  target?: RevisionTarget
  status: 'pending'
  stale?: boolean
  guide_content: EducationDraft
}
type PendingRevision = { candidate: RevisionCandidate; base: Version | null }
type EditableTargetsResponse = {
  guide_id: number
  version_no: number
  editable_targets: RevisionTarget[]
}

type RevisionSnapshot = {
  versionId: number
  pending: PendingRevision | null
  editableTargets?: RevisionTarget[]
  editableTargetsError?: string
}
type RevisionEditor = {
  versionId: number
  targetKey: string
  mode: 'ai' | 'direct' | null
  instruction: string
  replacementBody: string
}
type TemporaryReview = { note: string; editor: RevisionEditor | null }

function temporaryReviewKey(endpoint: string, versionId: number) {
  return JSON.stringify(['heartlink:temporary-review', endpoint, versionId])
}

function readTemporaryReview(endpoint: string, versionId: number): TemporaryReview | null {
  try {
    const stored: Partial<TemporaryReview> | null =
      JSON.parse(sessionStorage.getItem(temporaryReviewKey(endpoint, versionId)) ?? 'null')
    if (typeof stored?.note !== 'string') return null
    const editor = stored.editor
    return { note: stored.note.slice(0, 2000), editor:
      editor?.versionId === versionId && typeof editor.targetKey === 'string' && typeof editor.replacementBody === 'string'
        ? { ...editor, mode: null, replacementBody: editor.replacementBody.slice(0, 4000),
            instruction: quickInstructions.some(([, instruction]) => instruction === editor.instruction) ? editor.instruction : '' }
        : null }
  } catch {
    return null
  }
}

function targetKey(target: RevisionTarget) {
  return JSON.stringify([target.category_id, target.block_id, target.line_index])
}

const changeLabels = { generated: '생성', manual_edit: '직접 수정', ai_edit: 'AI 수정', confirmed: '확정' }
const jsonHeaders = { 'Content-Type': 'application/json' }

function guideLines(draft: EducationDraft) {
  return draft.composed_guide.categories.flatMap(category => category.blocks.flatMap(block =>
    block.lines.map((line, index) => ({
      key: lineKey(category, block, index),
      target: { category_id: category.category_id, block_id: block.block_id, line_index: index },
      label: `${category.title} · ${block.heading ?? block.block_id} · 문구 ${index + 1}`,
      text: line.text,
      editFields: line.edit_fields,
      editable: isEditableLine(block, line),
      deleteTarget: line.delete_target && targetKey(line.delete_target) === lineKey(category, block, index)
        ? line.delete_target : undefined,
    }))))
}

function lineKey(category: GuideCategory, block: GuideBlock, index: number) {
  return JSON.stringify([category.category_id, block.block_id, index])
}

function revisionChanges({ candidate, base }: PendingRevision) {
  if (!base) return []
  const before = new Map(guideLines(base.guide_content).map(line => [line.key, line]))
  if (candidate.mode === 'delete') {
    const line = candidate.target && before.get(targetKey(candidate.target))
    return line ? [{ key: line.key, label: line.label, before: line.text, after: undefined, deleted: true }] : []
  }
  const after = new Map(guideLines(candidate.guide_content).map(line => [line.key, line]))
  return [...new Set([...before.keys(), ...after.keys()])].flatMap(key => {
    const original = before.get(key)
    const revised = after.get(key)
    if (original?.text === revised?.text) return []
    return [{ key, label: (original ?? revised)?.label, before: original?.text, after: revised?.text, deleted: false }]
  })
}

function RevisionComparison({ changes }: { changes: ReturnType<typeof revisionChanges> }) {
  return <ul className="revision-changes">
    {changes.map(change => <li key={change.key}>
      <h4>{change.label}</h4>
      <dl className="revision-comparison">
        <div><dt>{change.deleted ? '삭제 대상' : '수정 전'}</dt>
          <dd>{change.deleted ? <del>{change.before}</del> : change.before ?? '문구 없음'}</dd></div>
        <div><dt>{change.deleted ? '반영 후' : '수정 후'}</dt><dd>{change.deleted ? '문장 삭제' : change.after ?? '문구 없음'}</dd></div>
      </dl>
    </li>)}
  </ul>
}

class ApiError extends Error {
  readonly status: number
  readonly reason?: string

  constructor(status: number, detail: unknown) {
    const message = typeof detail === 'string' ? detail
      : detail && typeof detail === 'object' && 'message' in detail && typeof detail.message === 'string' ? detail.message
      : undefined
    super(message || (status === 422 ? '필수 입력값과 수정 대상 문구를 확인해 주세요.' : '안내문 요청을 처리하지 못했습니다. 저장본을 다시 조회해 주세요.'))
    this.status = status
    if (detail && typeof detail === 'object' && 'reason' in detail && typeof detail.reason === 'string'
      && /^[a-z0-9_]{1,80}$/.test(detail.reason)) this.reason = detail.reason
  }
}

async function requestJson<T>(url: string, init: RequestInit): Promise<T> {
  const response = await fetch(url, { ...init, cache: 'no-store' })
  const data = await response.json().catch(() => null)
  if (!response.ok) throw new ApiError(response.status, data?.detail)
  if (!data) throw new ApiError(502, '안내문 응답을 읽을 수 없습니다. 다시 조회해 주세요.')
  return data
}

function checkDraft(content: EducationDraft, subjectId: string, admissionId: string) {
  if (content.subject_id !== subjectId || content.hadm_id !== admissionId ||
      content.requires_clinician_review !== true || content.patient_release_enabled !== false) {
    throw new Error('선택한 환자·입원의 검토용 안내문인지 확인할 수 없습니다.')
  }
}

function checkVersion(version: Version, subjectId: string, admissionId: string) {
  checkDraft(version.guide_content, subjectId, admissionId)
  return version
}

function checkCandidate(candidate: RevisionCandidate, version: Version) {
  if (candidate.guide_id !== version.guide_id || candidate.status !== 'pending' ||
      (candidate.mode === 'delete' && !candidate.target)) {
    throw new ApiError(502, '선택한 안내문의 대기 후보인지 확인할 수 없습니다.')
  }
  checkDraft(candidate.guide_content, version.guide_content.subject_id, version.guide_content.hadm_id)
  return candidate
}

async function readPendingRevision(endpoint: string, latest: Version, signal: AbortSignal): Promise<RevisionSnapshot> {
  const { candidate } = await requestJson<{ candidate: RevisionCandidate | null }>(
    `${endpoint}/${latest.guide_id}/revisions/pending`, { signal })
  const snapshot = { versionId: latest.version_id, pending: null }
  if (!candidate) return snapshot
  checkCandidate(candidate, latest)
  if (candidate.base_c_version_no === latest.version_no) return { ...snapshot, pending: { candidate, base: latest } }

  let base: Version | null = null
  try {
    const { versions } = await requestJson<{ versions: Version[] }>(`${endpoint}/history`, { signal })
    const original = versions.find(version => version.guide_id === candidate.guide_id && version.version_no === candidate.base_c_version_no)
    if (original) base = checkVersion(original, latest.guide_content.subject_id, latest.guide_content.hadm_id)
  } catch {
    // A stale candidate can still be cancelled if its baseline is unavailable.
  }
  return { ...snapshot, pending: { candidate, base } }
}

export default function PatientEducationDraft({ apiBase, subjectId, admissionId, printPatient, currentEvaluation,
  onInteractionChange, onStatusChange }: {
  apiBase: string
  subjectId: string
  admissionId: string
  printPatient: PrintPatient
  currentEvaluation: CurrentEvaluation
  onInteractionChange: (dirty: boolean, busy: boolean) => void
  onStatusChange?: (status: EducationHeaderStatus) => void
}) {
  const endpoint = `${apiBase}/patients/${encodeURIComponent(subjectId)}/admissions/${encodeURIComponent(admissionId)}/patient-education`
  const [saved, setSaved] = useState<SavedGuides | null>(null)
  const [viewed, setViewed] = useState<Version | null>(null)
  const [preview, setPreview] = useState<Version | null>(null)
  const [history, setHistory] = useState<Version[] | null>(null)
  const [revisionSnapshot, setRevisionSnapshot] = useState<RevisionSnapshot | null>(null)
  const [editingVersionId, setEditingVersionId] = useState<number | null>(null)
  const [revisionEditor, setRevisionEditor] = useState<RevisionEditor | null>(null)
  const [reviewer, setReviewer] = useState(
  () => sessionStorage.getItem('heartlink_reviewer') ?? ''
  )
  const [reviewerDraft, setReviewerDraft] = useState(reviewer)
  const [reviewerEditing, setReviewerEditing] = useState(!reviewer.trim())
  const [note, setNote] = useState('')
  const [noteOpen, setNoteOpen] = useState(false)
  const [temporaryReview, setTemporaryReview] = useState<TemporaryReview | null>(null)
  const [reviewedVersion, setReviewedVersion] = useState<number | null>(null)
  const [action, setAction] = useState('')
  const [error, setError] = useState('')
  const [errorDetails, setErrorDetails] = useState<{ status: number; reason?: string }>()
  const [message, setMessage] = useState('')
  const [generationApiRestriction, setGenerationApiRestriction] = useState('')
  const generationReasonId = useId()
  const reviewHelpId = useId()
  const editPanelId = useId()
  const activeRequest = useRef<AbortController | null>(null)
  const versionStatusRef = useRef<HTMLParagraphElement>(null)
  const focusVersionAfterSelection = useRef(false)
  const latest = saved?.latest
  const reviewed = latest != null && reviewedVersion === latest.version_id
  const displayed = viewed ?? latest
  const draft = displayed?.guide_content
  const outdated = previousEvaluation(displayed, currentEvaluation)
  const evaluationKey = JSON.stringify([currentEvaluation.expectedDischarge, currentEvaluation.predictionTime, currentEvaluation.predictionIssue])
  const observedEvaluation = useRef(evaluationKey)
  const revision = revisionSnapshot?.versionId === latest?.version_id ? revisionSnapshot : null
  const revisionPending = viewed ? null : revision?.pending
  const candidate = revisionPending?.candidate
  const stale = !!candidate && (candidate.stale === true || candidate.base_c_version_no !== latest?.version_no)
  const editing = !!latest && !viewed && editingVersionId === latest.version_id && !candidate
  const editor = editing && revisionEditor?.versionId === latest.version_id ? revisionEditor : null
  const revisionOpen = editing || !!candidate
  const showFinalReview = !!latest && !viewed && !revisionOpen && !outdated && latest.review_status !== 'confirmed'
  const clinicianReviewed = displayed?.review_status === 'confirmed' || (showFinalReview && reviewed)
  const canConfirm = showFinalReview && !action && reviewed && !reviewerEditing && !!reviewer.trim()
    && latest.confirmation_blockers.length === 0
  const allowedTargetKeys = new Set(revision?.editableTargets?.map(targetKey))
  const lines = draft ? guideLines(draft) : []
  const editableLines = lines.filter(line => line.editable && allowedTargetKeys.has(line.key))
  const canEditGuide = editableLines.length > 0 || lines.some(line => line.deleteTarget)
  const selectedTarget = editableLines.find(line => line.key === editor?.targetKey)
  const savedEditor = temporaryReview?.editor
  const temporaryEditor = savedEditor && savedEditor.targetKey === editor?.targetKey ? savedEditor : null
  const originalBody = selectedTarget?.editFields?.editable_body ?? ''
  const editorDirty = !!editor && (editor.instruction !== (temporaryEditor?.instruction ?? '') ||
    editor.replacementBody !== (temporaryEditor?.replacementBody ?? originalBody))
  const dirty = editorDirty || (!!latest && note !== (temporaryReview?.note ?? latest.review_note ?? ''))
  const canCreateRevision = !!selectedTarget && (editor?.mode === 'ai' ? !!editor.instruction
    : editor?.mode === 'direct' && !!editor.replacementBody.trim() && editor.replacementBody.trim() !== originalBody.trim())
  const writing = action === '초안 생성' || action === '확정' || action === 'AI 후보 생성' || action === '직접 수정 후보 생성' ||
    action === '삭제 후보 생성' || action === '후보 반영' || action === '후보 취소'
  const generationReason = !GENERATION_ENABLED ? 'B 교육 API 연결 설정이 필요합니다. 저장된 안내문은 조회할 수 있습니다.'
    : currentEvaluation.requiresC2Evaluation && !currentEvaluation.predictionTime ? '최초 위험도 평가가 완료되면 초안을 생성할 수 있습니다.'
    : generationApiRestriction || (!saved ? '저장본 조회 후 초안을 생성할 수 있습니다.'
      : viewed ? '최신 버전으로 돌아가면 초안을 다시 생성할 수 있습니다.'
      : revisionOpen ? '수정을 닫거나 대기 중인 후보를 처리한 뒤 초안을 다시 생성할 수 있습니다.' : '')
  const changes = revisionPending ? revisionChanges(revisionPending) : []
  const lineKeys = new Set(lines.map(line => line.key))
  const candidateKey = changes.find(change => lineKeys.has(change.key))?.key
  const detachedChanges = changes.filter(change => !lineKeys.has(change.key))

  const run = useCallback(async (label: string, work: (signal: AbortSignal) => Promise<void>, {
    timeoutMs = REQUEST_TIMEOUT_MS,
    recover,
  }: { timeoutMs?: number; recover?: (signal: AbortSignal) => Promise<void> } = {}) => {
    if (activeRequest.current) return
    const controller = new AbortController()
    activeRequest.current = controller
    setAction(label)
    setError('')
    setErrorDetails(undefined)
    setMessage('')
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(timeoutMs)])
    try {
      await work(signal)
    } catch (failure) {
      if (controller.signal.aborted) return
      const failureMessage = signal.aborted ? '요청 시간이 초과됐습니다.'
        : failure instanceof TypeError ? '안내문 API에 연결하지 못했습니다.'
        : failure instanceof Error ? failure.message : '요청을 완료하지 못했습니다.'
      setError(failureMessage)
      if (failure instanceof ApiError) setErrorDetails({ status: failure.status, reason: failure.reason })
      if (recover && (signal.aborted || failure instanceof TypeError ||
          (failure instanceof ApiError && (failure.status === 404 || failure.status >= 500 ||
            (failure.status === 409 && failure.reason !== 'revision_manual_source_content_changed'))))) {
        try {
          await recover(AbortSignal.any([controller.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)]))
        } catch {
          if (!controller.signal.aborted) setError(`${failureMessage} 저장본 다시 조회를 눌러 상태를 확인해 주세요.`)
        }
      }
    } finally {
      if (activeRequest.current === controller) {
        activeRequest.current = null
        setAction('')
      }
    }
  }, [])

  const refreshPending = useCallback(async (version: Version, signal: AbortSignal) => {
    const snapshot = await readPendingRevision(endpoint, version, signal)

    try {
      const result = await requestJson<EditableTargetsResponse>(
        `${endpoint}/${version.guide_id}/revisions/editable-targets?expected_version_no=${version.version_no}`,
        { signal }
      )

      if (
        result.guide_id !== version.guide_id ||
        result.version_no !== version.version_no ||
        !Array.isArray(result.editable_targets)
      ) {
        throw new Error('수정 허용 목록의 버전을 확인할 수 없습니다.')
      }

      const updated = {
        ...snapshot,
        editableTargets: result.editable_targets,
      }
      setRevisionSnapshot(updated)
      return updated
    } catch (failure) {
      if (signal.aborted) throw failure

      setRevisionSnapshot({
        ...snapshot,
        editableTargets: [],
        editableTargetsError:
          failure instanceof Error
            ? failure.message
            : '수정 가능 문장을 확인할 수 없습니다.',
      })
      return snapshot
    }
  }, [endpoint])

  const reload = useCallback(async (signal: AbortSignal) => {
    setRevisionSnapshot(null)
    const response = await requestJson<SavedGuides>(endpoint, { signal })
    if (response.latest) checkVersion(response.latest, subjectId, admissionId)
    if (response.confirmed) checkVersion(response.confirmed, subjectId, admissionId)
    setSaved(response)
    setViewed(null)
    setHistory(null)
    setEditingVersionId(null)
    setRevisionEditor(null)
    setReviewedVersion(null)
    const version = response.latest
    const temporary = version ? readTemporaryReview(endpoint, version.version_id) : null
    const savedNote = temporary?.note ?? version?.review_note ?? ''
    setTemporaryReview(temporary)
    setNote(savedNote)
    setNoteOpen(!!savedNote)
    if (version) {
      const snapshot: RevisionSnapshot = await refreshPending(version, signal)
      const savedEditor = temporary?.editor
      if (savedEditor && !snapshot.pending &&
          snapshot.editableTargets?.some(target => targetKey(target) === savedEditor.targetKey)) {
        setEditingVersionId(version.version_id)
        setRevisionEditor(savedEditor)
      }
    }
  }, [endpoint, subjectId, admissionId, refreshPending])

  useEffect(() => {
    const initialLoad = window.setTimeout(() => { void run('조회', reload) }, 0)
    return () => {
      window.clearTimeout(initialLoad)
      activeRequest.current?.abort()
      activeRequest.current = null
    }
  }, [reload, run])

  useEffect(() => {
    if (observedEvaluation.current === evaluationKey) return
    observedEvaluation.current = evaluationKey
    const controller = new AbortController()
    void requestJson<SavedGuides>(endpoint, { signal: controller.signal }).then(result => {
      if (controller.signal.aborted) return
      const refreshBasis = (version: Version | null) => {
        if (!version) return null
        const match = [result.latest, result.confirmed].find(item => item?.guide_id === version.guide_id)
        return match ? { ...version, evaluation_basis: match.evaluation_basis } : version
      }
      setSaved(current => current && { latest: refreshBasis(current.latest), confirmed: refreshBasis(current.confirmed) })
      setViewed(refreshBasis)
      setPreview(refreshBasis)
      setHistory(current => current?.map(item => refreshBasis(item) ?? item) ?? null)
    }).catch(() => { /* The current evaluation and the server print check still guard saved versions. */ })
    return () => controller.abort()
  }, [endpoint, evaluationKey])

  const headerStatus: EducationHeaderStatus =
    action === '초안 생성' ? '생성 중'
      : action === '조회' ? '조회 중'
      : previousEvaluation(saved?.latest, currentEvaluation) ? '재생성 필요'
      : error ? '확인 불가'
      : saved === null ? '조회 중'
      : showFinalReview && reviewed && latest.confirmation_blockers.length === 0 ? '최종 검토 완료'
      : getEducationHeaderStatus(saved.latest, currentEvaluation)

  useEffect(() => {
    onStatusChange?.(headerStatus)
  }, [headerStatus, onStatusChange])

  useEffect(() => {
    onInteractionChange(dirty, writing)
  }, [dirty, writing, onInteractionChange])

  useEffect(() => () => onInteractionChange(false, false), [onInteractionChange])

  useEffect(() => {
    if (!dirty) return
    function warn(event: BeforeUnloadEvent) {
      event.preventDefault()
      event.returnValue = ''
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  useLayoutEffect(() => {
    if (!focusVersionAfterSelection.current) return
    focusVersionAfterSelection.current = false
    const status = versionStatusRef.current
    status?.focus({ preventScroll: true })
    status?.scrollIntoView({ block: 'start' })
  }, [history, viewed])

  function selectVersion(version: Version | null) {
    focusVersionAfterSelection.current = true
    setEditingVersionId(null)
    setRevisionEditor(null)
    setViewed(version)
    setHistory(null)
  }

  function verifyVersion(version: Version) {
    return checkVersion(version, subjectId, admissionId)
  }

  function displaySavedVersion(version: Version, confirm = false) {
    setSaved(previous => ({ latest: version, confirmed: confirm ? version : previous?.confirmed ?? null }))
    setViewed(null)
    setPreview(null)
    setHistory(null)
    setReviewedVersion(null)
    setNote(version.review_note ?? '')
    setNoteOpen(!!version.review_note)
    setTemporaryReview(null)
    setEditingVersionId(null)
    setRevisionEditor(null)
    setRevisionSnapshot(null)
  }

  function saveTemporaryReview() {
    if (!latest || viewed || action) return
    const temporary = { note, editor: editor ?? savedEditor ?? null }
    try {
      sessionStorage.setItem(temporaryReviewKey(endpoint, latest.version_id), JSON.stringify(temporary))
      setTemporaryReview(temporary)
      setError('')
      setErrorDetails(undefined)
      setMessage('임시저장했습니다. 이 탭에서 같은 안내문을 다시 열면 이어서 검토할 수 있습니다.')
    } catch {
      setMessage('')
      setError('브라우저 저장소를 사용할 수 없어 임시저장하지 못했습니다.')
    }
  }

  function generateDraft() {
    if (generationReason || action) return
    void run('초안 생성', async signal => {
      let result: { saved: Version }
      try {
        result = await requestJson<{ saved: Version }>(endpoint, { method: 'POST', signal })
      } catch (failure) {
        if (failure instanceof ApiError && (failure.status === 403 || failure.status === 404)) {
          setGenerationApiRestriction(failure.message)
          return
        }
        throw failure
      }
      if (result.saved?.change_type !== 'generated' || result.saved.review_status !== 'pending_review') {
        throw new ApiError(502, '생성된 초안 정보를 확인할 수 없습니다.')
      }
      const version = verifyVersion(result.saved)
      displaySavedVersion(version)
      setMessage('새 초안을 저장했습니다.')
      await refreshPending(version, signal)
    }, { timeoutMs: RESPONSE_TIMEOUT_MS, recover: reload })
  }

  function confirmGuide() {
    if (!latest || !canConfirm) return
    void run('확정', async signal => {
      const result = verifyVersion(await requestJson<Version>(endpoint + '/' + latest.guide_id + '/confirm', {
        method: 'POST', signal, headers: jsonHeaders,
        body: JSON.stringify({ expected_version_no: latest.version_no, reviewed, reviewer_label: reviewer.trim(), review_note: note.trim() || null }),
      }))
      displaySavedVersion(result, true)
      setMessage('시연용 확정본을 저장했습니다.')
      await refreshPending(result, signal)
    })
  }

  function createRevision() {
    if (!selectedTarget || !editor || !canCreateRevision) return
    submitRevision(selectedTarget.target, editor.mode === 'ai'
      ? { mode: 'ai', instruction: editor.instruction.trim() }
      : { mode: 'direct', replacement_body: editor.replacementBody.trim() })
  }

  function submitRevision(target: RevisionTarget, edit: RevisionEdit) {
    if (!latest || viewed || !revision || candidate || action) return

    void run(
      edit.mode === 'delete' ? '삭제 후보 생성' : edit.mode === 'ai' ? 'AI 후보 생성' : '직접 수정 후보 생성',
      async signal => {
        const result = checkCandidate(
          await requestJson<RevisionCandidate>(
            `${endpoint}/${latest.guide_id}/revisions`,
            {
              method: 'POST',
              signal,
              headers: jsonHeaders,
              body: JSON.stringify({
                expected_version_no: latest.version_no,
                target,
                edit,
              }),
            }
          ),
          latest
        )
        if (result.mode !== edit.mode) throw new ApiError(502, '안내문 변경 후보의 처리 방식을 확인할 수 없습니다.')

        setRevisionSnapshot({
          versionId: latest.version_id,
          pending: { candidate: result, base: latest },
        })

        setEditingVersionId(null)
        setRevisionEditor(null)
      },
      { timeoutMs: RESPONSE_TIMEOUT_MS, recover: reload }
    )
  }

  function resolveRevision(operation: 'apply' | 'cancel') {
    if (!latest || viewed || !candidate) return
    const apply = operation === 'apply'
    if (apply && (stale || !reviewer.trim())) return
    const url = `${endpoint}/${latest.guide_id}/revisions/${encodeURIComponent(candidate.candidate_id)}/${operation}`
    void run(apply ? '후보 반영' : '후보 취소', async signal => {
      if (apply) {
        const version = verifyVersion(await requestJson<Version>(url, {
          method: 'POST', signal, headers: jsonHeaders,
          body: JSON.stringify({ expected_version_no: candidate.base_c_version_no,
            reviewer_label: reviewer.trim(), review_note: note.trim() || null }),
        }))
        if (version.guide_id !== candidate.guide_id || version.version_no !== candidate.base_c_version_no + 1 ||
            version.review_status !== 'pending_review') {
          throw new ApiError(502, '반영된 안내문의 버전을 확인할 수 없습니다.')
        }
        displaySavedVersion(version)
        setMessage(candidate.mode === 'delete'
          ? `문장 삭제를 v${version.version_no}에 반영했습니다. 남은 교육 문구와 필수 항목을 검토해 주세요.`
          : `수정본을 v${version.version_no}로 반영했습니다. 이 버전의 문구와 필수 항목을 다시 검토해 주세요.`)
        await refreshPending(version, signal)
      } else {
        const cancelled = await requestJson<{ candidate_id: string; status: 'cancelled' }>(url, { method: 'POST', signal })
        if (cancelled.candidate_id !== candidate.candidate_id || cancelled.status !== 'cancelled') {
          throw new ApiError(502, '후보의 취소 상태를 확인할 수 없습니다.')
        }
        setRevisionEditor(null)
        setRevisionSnapshot(null)
        setMessage(candidate.mode === 'delete' ? '삭제 후보를 취소했습니다.' : '수정 후보를 취소했습니다.')
        await refreshPending(latest, signal)
      }
    }, { recover: reload })
  }

  function reviewFields() {
    return <>
      {reviewerEditing ? <div className="workbench-reviewer-entry">
        <input id="reviewer" aria-label="검토 담당자" placeholder="검토 담당자"
          value={reviewerDraft} maxLength={80} disabled={!!action}
          onChange={event => setReviewerDraft(event.target.value)} />
        <button type="button" className="secondary-button" disabled={!!action || !reviewerDraft.trim()} onClick={() => {
          const value = reviewerDraft.trim()
          sessionStorage.setItem('heartlink_reviewer', value)
          setReviewer(value)
          setReviewerEditing(false)
        }}>검토자 등록</button>
      </div> : <div className="workbench-reviewer-entry">
        <span>검토자: {reviewer}</span>
        <button type="button" className="text-button" disabled={!!action} onClick={() => {
          setReviewerDraft(reviewer)
          setReviewerEditing(true)
        }}>변경</button>
      </div>}
      <details className="review-note-section" open={noteOpen} onToggle={event => setNoteOpen(event.currentTarget.open)}>
        <summary>검토 메모 추가 (선택)</summary>
        <textarea id="review-note" aria-label="검토 메모" value={note} maxLength={2000} rows={2} disabled={!!action}
          onChange={event => setNote(event.target.value)} />
      </details>
    </>
  }

  function candidateControls() {
    return <div className="workbench-inline-editor">
      <p className="workbench-candidate-label">{candidate?.mode === 'delete' ? '문장 삭제 후보' : candidate?.mode === 'ai' ? 'AI 수정 후보' : '직접 수정 후보'} · 반영 대기</p>
      {candidate?.mode === 'delete' && !stale && <p className="field-hint">반영하면 이 문장을 복원할 수 없습니다.</p>}
      {stale && <p className="field-hint">기준 버전이 바뀌었습니다. 후보를 취소한 뒤 최신 버전에서 다시 수정해 주세요.</p>}
      {!stale && reviewFields()}
      <div className="draft-actions revision-actions">
        <button type="button" className="secondary-button" disabled={!!action} onClick={() => resolveRevision('cancel')}>취소</button>
        <button type="button" className="primary-button" disabled={!!action || stale || reviewerEditing || !reviewer.trim()} onClick={() => resolveRevision('apply')}>반영</button>
      </div>
    </div>
  }

  function renderLineActions(key: string) {
    const lineChanges = changes.filter(change => change.key === key)
    if (lineChanges.length > 0) return <>
      <RevisionComparison changes={lineChanges} />
      {key === candidateKey && candidateControls()}
    </>
    if (editor && selectedTarget?.key === key) return <div className="workbench-inline-editor">
      {selectedTarget.editFields?.label && <p className="field-hint">{selectedTarget.editFields.label} · 라벨 수정 불가</p>}
      <div className="revision-methods" role="group" aria-label="수정 방법">
        {([['ai', 'AI 수정'], ['direct', '직접 수정']] as const).map(([mode, label]) => {
          const panelId = `${editPanelId}-${mode}`
          const open = editor.mode === mode
          return <div className="revision-method" key={mode}>
            <button type="button" className="secondary-button" id={panelId + '-heading'} disabled={!!action}
              aria-expanded={open} aria-controls={panelId}
              onClick={() => setRevisionEditor({ ...editor, mode: open ? null : mode })}>{label}</button>
            <div id={panelId} role="region" aria-labelledby={panelId + '-heading'} hidden={!open}>
              {mode === 'ai' ? <div className="revision-presets" role="group" aria-label="AI 수정 방식">
                {quickInstructions.map(([preset, instruction]) =>
                  <button key={preset} type="button" className="secondary-button" disabled={!!action}
                    aria-pressed={editor.instruction === instruction}
                    onClick={() => setRevisionEditor({ ...editor, instruction })}>{preset}</button>)}
              </div> : <>
                {!selectedTarget.editFields && <p className="field-hint">원문을 참고하여 라벨을 제외한 교육 본문만 입력해 주세요.</p>}
                <label htmlFor="revision-replacement">수정할 교육 본문</label>
                <textarea id="revision-replacement" rows={3} maxLength={4000} value={editor.replacementBody}
                  disabled={!!action} onChange={event => setRevisionEditor({ ...editor, replacementBody: event.target.value })} />
              </>}
            </div>
          </div>
        })}
      </div>
      <div className="draft-actions revision-actions">
        <button type="button" className="secondary-button" disabled={!!action} onClick={() => {
          if (!editorDirty || window.confirm('임시저장하지 않은 수정 내용을 버리시겠습니까?')) setRevisionEditor(null)
        }}>문구 수정 닫기</button>
        <button type="button" className="secondary-button" disabled={!!action} onClick={saveTemporaryReview}>임시저장</button>
        {editor.mode && <button type="button" className="primary-button" disabled={!!action || !canCreateRevision} onClick={createRevision}>
          {writing ? '검증 중…' : editor.mode === 'ai' ? 'AI 후보 생성' : '수정 내용 검증'}
        </button>}
      </div>
    </div>
    if (!editing || editor || !latest) return null
    const target = editableLines.find(line => line.key === key)
    const line = lines.find(item => item.key === key)
    const deleteTarget = line?.deleteTarget
    if (!target && !deleteTarget) return null
    return <div className="workbench-line-actions">
      {target && <button type="button" className="text-button workbench-edit-line"
        aria-label={target.label + ' 수정'} disabled={!!action} onClick={() => {
          setError('')
          setErrorDetails(undefined)
          setMessage('')
          setRevisionEditor(savedEditor?.targetKey === key ? { ...savedEditor, mode: null }
            : { versionId: latest.version_id, targetKey: key, mode: null, instruction: '',
                replacementBody: target.editFields?.editable_body ?? '' })
        }}>수정</button>}
      {line && deleteTarget && <button type="button" className="text-button workbench-delete-line"
        aria-label={line.label + ' 삭제'} title="문장 삭제" disabled={!!action} onClick={() => {
          const prompt = ['이 문장의 삭제 후보를 만드시겠습니까?', '“' + line.text + '”',
            '삭제를 반영하면 문장을 복원할 수 없습니다.'].join('\n\n')
          if (window.confirm(prompt)) submitRevision(deleteTarget, { mode: 'delete' })
        }}>
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none"
          stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M4 7h16M9 7V4h6v3m3 0-1 13H7L6 7m4 4v5m4-5v5" />
        </svg>
      </button>}
    </div>
  }

  return <section className="workbench-education draft-editor" aria-labelledby="education-draft-title" aria-busy={!!action || (!saved && !error)}>
    <div className="workbench-education-header">
      <h2 id="education-draft-title">퇴원 교육</h2>
      <div className="workbench-education-header-actions">
        {latest && !viewed && !candidate && <button type="button" className="secondary-button"
          aria-pressed={editing} disabled={!!action || (!editing && !canEditGuide)} onClick={() => {
            if (editing) {
              if (editorDirty && !window.confirm('임시저장하지 않은 수정 내용을 버리시겠습니까?')) return
              setEditingVersionId(null)
              setRevisionEditor(null)
            } else {
              setEditingVersionId(latest.version_id)
            }
          }}>{editing ? '편집 종료' : '수정/삭제'}</button>}
        <button type="button" className="text-button" disabled={!!action} onClick={() => {
          if (dirty && !window.confirm('임시저장하지 않은 수정 내용이나 메모를 버리시겠습니까?')) return
          setRevisionEditor(null)
          void run('조회', reload)
        }}>저장본 다시 조회</button>
        <button type="button" className="primary-button" disabled={!!generationReason || !!action}
          aria-describedby={generationReason ? generationReasonId : undefined} onClick={generateDraft}>
          {action === '초안 생성' ? 'AI 초안 생성 중…' : latest ? 'AI 초안 재생성' : 'AI 초안 생성'}
        </button>
      </div>
    </div>
    {generationReason && <p id={generationReasonId} className="field-hint workbench-generation-notice" role="status">{generationReason}</p>}
    {action === '초안 생성' && <p className="field-hint" role="status">선택한 입원의 초안을 생성하고 있습니다.</p>}
    {!saved && !error && <p className="field-hint" role="status">저장 안내문을 조회하고 있습니다.</p>}
    {message && <p className="notice" role="status">{message}</p>}
    {error && <p className="error-message" role="alert">{error}</p>}
    {error && errorDetails && <details className="workbench-disclosure revision-error-details">
      <summary>오류 상세 정보</summary>
      <p>HTTP {errorDetails.status}{errorDetails.reason && <> · <code>{errorDetails.reason}</code></>}</p>
    </details>}
    {displayed && draft ? <>
      <div className="workbench-version-row">
        <p className="workbench-version" role="status" ref={versionStatusRef} tabIndex={-1}>
          {viewed ? '이력 보기' : outdated ? '이전 평가 기준' : '최신 버전'} · 생성 {displayed.generation_no}회 · v{displayed.version_no} · {displayed.review_status === 'confirmed' ? '확정본' : '검토 중'}
          {displayed.model_version && <span> · 생성 모델 {displayed.model_version}</span>}
          {displayed.evaluation_basis?.prediction_time && <span> · 기준 평가 {formatEvaluationTime(displayed.evaluation_basis.prediction_time)}</span>}
        </p>
        {viewed && <button type="button" className="text-button" onClick={() => selectVersion(null)}>최신 버전 보기</button>}
      </div>
      {outdated && <p className="notice" role="status">현재 C2 평가와 일치하지 않는 안내문입니다. 확정하거나 인쇄하려면 최신 평가로 초안을 다시 생성해 주세요.</p>}
      {!viewed && !revisionOpen && revision?.editableTargetsError && <p className="field-hint" role="status">
        이 저장본의 수정 가능 문장을 확인하지 못했습니다. {revision.editableTargetsError}
      </p>}
      <Guide key={displayed.version_id} draft={draft} activeKey={candidateKey ?? editor?.targetKey}
        deletedKey={candidate?.mode === 'delete' && !stale ? candidateKey : undefined} renderActions={renderLineActions} />
      {candidate && !candidateKey && <div className="workbench-inline-editor">
        {!changes.length && <p className="field-hint">{revisionPending?.base ? '비교할 변경 문구가 없습니다.' : '기준 버전을 불러오지 못해 전후 문구를 비교할 수 없습니다.'}</p>}
        {candidateControls()}
      </div>}
      {detachedChanges.length > 0 && <RevisionComparison changes={detachedChanges} />}
      <ReviewActions draft={draft} version={displayed} clinicianReviewed={clinicianReviewed} />
      <div className="workbench-education-tools">
        <ClinicianReview draft={draft} version={displayed} clinicianReviewed={clinicianReviewed} />
        <button type="button" className="text-button" disabled={!!action} onClick={() => {
          if (history) setHistory(null)
          else void run('이력 조회', async signal => {
            const data = await requestJson<{ versions: Version[] }>(endpoint + '/history', { signal })
            setHistory(data.versions.map(verifyVersion))
          })
        }}>{history ? '이력 닫기' : '생성·수정 이력'}</button>
        {saved?.confirmed && displayed.version_id !== saved.confirmed.version_id && <button type="button" className="text-button"
          disabled={!!action || dirty} onClick={() => selectVersion(saved.confirmed)}>기존 확정본 보기</button>}
      </div>
      {history && <ul className="workbench-history education-list">
        {history.map(item => <li key={item.version_id}>
          <button type="button" className="text-button" disabled={!!action || dirty} onClick={() => selectVersion(item)}>
            생성 {item.generation_no}회 · v{item.version_no} · {item.revision_mode === 'delete' ? '문장 삭제' : changeLabels[item.change_type]}
          </button> · {new Date(item.created_at).toLocaleString('ko-KR')}
          {item.reviewer_label && <span> · {item.reviewer_label}</span>}
          {item.review_note && <p>{item.review_note}</p>}
        </li>)}
      </ul>}
      <div className="workbench-final-review">
        {showFinalReview && <>
          {reviewFields()}
          <label className="final-review-check">
            <input type="checkbox" checked={reviewed} disabled={!!action} aria-describedby={reviewHelpId} onChange={event =>
              setReviewedVersion(event.target.checked ? displayed.version_id : null)} />
            <span>현재 버전의 문구와 필수 확인 항목을 최종 검토했습니다.</span>
          </label>
          <p className="field-hint final-review-help" id={reviewHelpId}>
            {displayed.revision_mode === 'delete' ? '문장 삭제 후 남은 교육 내용과 필수 확인 항목을 검토해 주세요.'
              : displayed.change_type === 'manual_edit' ? '직접 수정한 문장은 표현과 근거를 의료진이 확인해 주세요.'
              : displayed.change_type === 'ai_edit' ? 'AI 수정 문장이 기존 의미와 근거를 유지하는지 확인해 주세요.'
              : '환자 정보와 교육 문구가 확정된 퇴원 계획과 일치하는지 확인해 주세요.'}
          </p>
        </>}
        {displayed.guide_content.c_final_review && <p className="field-hint">v{displayed.guide_content.c_final_review.reviewed_version_no} 최종 검토 · {displayed.guide_content.c_final_review.reviewer_label}</p>}
        <div className="draft-actions workbench-final-actions">
          <span className="field-hint">실제 환자 제공 차단</span>
          {!editor && (showFinalReview || candidate) && <button type="button" className="secondary-button"
            disabled={!!action} onClick={saveTemporaryReview}>임시저장</button>}
          <button type="button" className="secondary-button" disabled={!!action} onClick={() => setPreview(displayed)}>출력 미리보기</button>
          {showFinalReview && <button type="button" className="primary-button"
            disabled={!canConfirm}
            onClick={confirmGuide}>확정</button>}
        </div>
      </div>
    </> : saved && action !== '초안 생성' && !error && <p className="field-hint">이 입원에 저장된 안내문이 없습니다.</p>}
    {preview && <PatientEducationPrint patient={printPatient} guide={preview.guide_content.composed_guide}
      confirmed={preview.review_status === 'confirmed' && preview.change_type === 'confirmed'}
      outdated={previousEvaluation(preview, currentEvaluation)}
      onAuthorize={async signal => {
        const result = await requestJson<{ allowed: boolean }>(`${endpoint}/${preview.guide_id}/versions/${preview.version_no}/print-access`, { signal })
        if (result.allowed !== true) throw new Error('인쇄 가능 상태를 확인할 수 없습니다.')
      }}
      onClose={() => setPreview(null)} />}
  </section>
}
