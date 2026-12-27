import type { Factor } from './predictionFactors'

export type ManagementGroup = '집중관리군' | '일반관리군'

export type C2Prediction = {
  subject_id: string
  hadm_id: string
  model_version: string
  prediction_time: string
  expected_discharge?: string
  readmission_probability: number
  management_group: string
  top_features: Factor[]
}

export type C2AdmissionResult = {
  subject_id: string
  hadm_id: string
  can_evaluate?: boolean
  latest_attempt_failed: boolean
  latest_attempt_error?: string | null
  result: C2Prediction | null
}

export type C2Results = { enabled: boolean; admissions: C2AdmissionResult[] }
export type PredictionIssue = '평가 실패' | '평가 확인 불가'

const groupLabels = new Map<string, ManagementGroup>([
  ['표준관리군', '일반관리군'], ['일반관리군', '일반관리군'], ['standard', '일반관리군'],
  ['집중관리군', '집중관리군'], ['intensive', '집중관리군'],
])
const evaluationClock = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Seoul', dateStyle: 'short', timeStyle: 'short',
})

export function formatEvaluationTime(value: string) {
  const time = Date.parse(value)
  return Number.isFinite(time) ? evaluationClock.format(time) + ' KST' : '미제공'
}

export function getAdmissionPrediction(
  c2: C2Results | undefined, subjectId: string, admissionId?: string,
): { prediction?: C2Prediction; predictionIssue?: PredictionIssue; predictionError?: string; canEvaluate?: boolean } {
  if (!c2?.enabled) return { predictionIssue: '평가 확인 불가' }
  const matches = c2.admissions.filter(item =>
    item.subject_id === subjectId && (admissionId === undefined || item.hadm_id === admissionId))
  const row = matches.length === 1 ? matches[0] : undefined
  return {
    prediction: row?.result ?? undefined,
    predictionIssue: row?.latest_attempt_failed ? '평가 실패' : undefined,
    predictionError: row?.latest_attempt_error ?? undefined,
    canEvaluate: row?.can_evaluate === true,
  }
}

export function getManagementGroup(group?: string | null) {
  return groupLabels.get(group ?? '')
}
