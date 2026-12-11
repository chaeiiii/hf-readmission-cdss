export type Factor = {
  feature: string
  feature_value: string | number | boolean | null
  direction: string
  shap_value_pp?: number | null
}

const labs: Record<string, [string, string]> = {
  bun: ['혈액요소질소 (BUN)', 'mg/dL'], creatinine: ['크레아티닌', 'mg/dL'], sodium: ['나트륨', 'mEq/L'],
  potassium: ['칼륨', 'mEq/L'], hemoglobin: ['헤모글로빈', 'g/dL'], glucose: ['혈당', 'mg/dL'],
  bicarbonate: ['중탄산염', 'mEq/L'], wbc: ['백혈구', 'K/µL'], platelet: ['혈소판', 'K/µL'],
}
export const diagnoses: Record<string, string> = {
  af: '심방세동', ihd: '허혈성 심장질환', htn: '고혈압', vhd: '판막질환',
  ckd: '만성콩팥병', dm: '당뇨병', copd: '만성폐쇄성폐질환',
}

const measurements = new Map([
  ['age', ['나이', '세']],
  ['los_days', ['예측 시점까지 재원기간', '일']],
  ['prior_admission_count', ['과거 입원 횟수', '회']],
  ['prior_admission_count_365d', ['최근 365일 입원 횟수', '회']],
  ['prior_admission_count_90d', ['최근 90일 입원 횟수', '회']],
  ['prior_admission_count_30d', ['최근 30일 입원 횟수', '회']],
  ['prior_icu_count', ['과거 중환자실 입원 횟수', '회']],
  ['last_prior_los_days', ['직전 입원 재원기간', '일']],
  ['prior_mean_los_days', ['과거 평균 재원기간', '일']],
  ['prior_max_los_days', ['과거 최장 재원기간', '일']],
  ['heart_rate', ['심박수', 'bpm']],
  ['qrs_duration', ['QRS 지속시간', 'ms']],
  ['qtc_bazett', ['보정 QT 간격 (Bazett)', 'ms']],
  ['echo_lvef', ['좌심실 박출률 (LVEF)', '%']],
  ['echo_lvedd', ['좌심실 이완기말 직경', 'cm']],
  ['echo_la_dimen', ['좌심방 직경', 'cm']],
])
const findings = new Map([
  ['ecg_af_status', '심전도 · 심방세동'],
  ['ecg_lbbb_status', '심전도 · 좌각차단'],
  ['ecg_lvh_status', '심전도 · 좌심실비대'],
  ['cxr_cardiomegaly', '흉부 X선 · 심비대'],
  ['cxr_pleural_effusion', '흉부 X선 · 흉수'],
  ['cxr_edema', '흉부 X선 · 폐부종'],
])
const findingValues = new Map([
  ['explicit', '소견 명시'], ['positive', '소견 있음'], ['negative', '소견 없음'],
  ['uncertain', '의심·가능성'], ['unmentioned', '미언급'],
  ['no_ecg', '기간 내 사용 가능한 심전도 없음'], ['no_cxr', '기간 내 사용 가능한 흉부 X선 없음'],
])
const medications = new Map([
  ['loop_diuretic', '루프 이뇨제'], ['beta_blocker', '베타차단제'],
  ['acei', 'ACE 억제제'], ['arb', 'ARB'], ['arni', 'ARNI'], ['mra', 'MRA'], ['sglt2i', 'SGLT2 억제제'],
])

export function withUnit(value: string, unit: string) {
  if (!value || !Number.isFinite(Number(value))) return value || '미기록'
  return value + (unit === '%' ? '' : ' ') + unit
}

function flag(value: string, present: string, absent: string) {
  if (!value) return '미기록'
  if (value === 'true' || Number(value) === 1) return present
  if (value === 'false' || Number(value) === 0) return absent
  return value
}

export function contribution(item: Factor) {
  const value = item.shap_value_pp
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0
}

export function describeFactor(item: Factor) {
  const lab = /^(\w+)_(first|last)(_missing)?$/.exec(item.feature)
  const prior = /^has_(\w+)_prior$/.exec(item.feature)
  const raw = item.feature_value == null ? '' : String(item.feature_value).trim()
  const value = /^(nan|na|n\/a|null|none)$/i.test(raw) ? '' : raw
  const code = value.toLowerCase()
  if (lab && labs[lab[1]]) {
    const [name, unit] = labs[lab[1]]
    const label = name + (lab[2] === 'first' ? ' · 입원 후 첫 검사' : ' · 최근 검사')
    return lab[3] ? [label, flag(code, '검사값 결측', '검사값 기록됨')] : [label, withUnit(value, unit)]
  }
  if (prior && diagnoses[prior[1]]) {
    return [diagnoses[prior[1]] + ' 과거력', flag(code, '있음', '없음')]
  }
  if (item.feature === 'has_prior_admission') return ['과거 입원 이력', flag(code, '있음', '없음')]
  if (item.feature === 'gender') return ['성별', (code === 'm' ? '남성' : code === 'f' ? '여성' : value) || '미기록']
  const measurement = measurements.get(item.feature)
  if (measurement) return [measurement[0], withUnit(value, measurement[1])]
  const finding = findings.get(item.feature)
  if (finding) return [finding, findingValues.get(code) ?? (value || '미기록')]
  const medication = medications.get(item.feature.replace(/^rx_(.+)_pre24h_enteral$/, '$1'))
  if (medication) return [medication + ' · 기준 시점 전 24시간',
    code === 'unknown' ? '처방 여부 확인 불가' : flag(code, '경장 처방 기록 있음', '조건에 맞는 처방 기록 없음')]
  return [item.feature, value || '미기록']
}

export function riskIncreasingFactors(factors: Factor[]) {
  return factors.filter(factor => factor.direction === 'increase' && contribution(factor) > 0)
    .sort((first, second) => contribution(second) - contribution(first))
}
