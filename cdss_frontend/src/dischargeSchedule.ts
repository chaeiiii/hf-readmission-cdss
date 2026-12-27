import type { C2Prediction } from './c2Prediction'

const hour = 60 * 60 * 1000
const leadTime = 48 * hour
const koreaOffset = 9 * hour

export function getDischargeSchedule(savedDate: string | null | undefined, draft?: string, prediction?: C2Prediction) {
  const date = draft ?? savedDate ?? ''
  const savedCutoff = Date.parse(prediction?.prediction_time ?? '')
  const evaluatedDate = prediction?.expected_discharge ?? (Number.isFinite(savedCutoff)
    ? new Date(savedCutoff + leadTime + koreaOffset).toISOString().slice(0, 10) : undefined)
  const edited = date !== (savedDate ?? '')
  const dateChangedSincePrediction = savedDate !== undefined && evaluatedDate !== undefined && date !== evaluatedDate

  return { date, edited, needsReevaluation: !!prediction && (edited || dateChangedSincePrediction) }
}

