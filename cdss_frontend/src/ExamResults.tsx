import { useState, type ReactNode } from 'react'

const examNames = ['혈액검사', '심전도', '심초음파'] as const
const ecgLabels = { explicit: '소견 명시', uncertain: '의심·가능성', unmentioned: '미언급', no_ecg: '기간 내 사용 가능한 ECG 없음' }
type EcgStatus = keyof typeof ecgLabels
type Ecg = {
  exam_date: string | null
  heart_rate: number | null
  qrs_duration: number | null
  qtc_bazett: number | null
  ecg_af_status: EcgStatus
  ecg_lbbb_status: EcgStatus
  ecg_lvh_status: EcgStatus
}
type Echo = {
  lvef_last: number | null
  lvef_date: string | null
  lvedd_last: number | null
  lvedd_date: string | null
  la_dimen_last: number | null
  la_dimen_date: string | null
}
type CxrCode = -1 | 0 | 1 | null
type Cxr = {
  exam_date: string | null
  cxr_cardiomegaly: CxrCode
  cxr_pleural_effusion: CxrCode
  cxr_edema: CxrCode
}
export type ExamData = { ecg?: Ecg | null; echo?: Echo | null; cxr?: Cxr | null }

function measurement(value: number | null, unit: string) {
  return value == null ? '검사값 없음' : `${value} ${unit}`
}

function examDate(value: string | null) {
  return value?.replaceAll('-', '.') ?? '—'
}

function ResultTable({ columns, rows }: { columns: string[]; rows: string[][] }) {
  return <table className="labs-table" aria-label={columns[0]}>
    <thead><tr>{columns.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
    <tbody>{rows.map(([label, ...cells]) => <tr key={label}>
      <th scope="row">{label}</th>
      {cells.map((cell, i) => <td key={columns[i + 1]}>{cell}</td>)}
    </tr>)}</tbody>
  </table>
}

function EcgResults({ result }: { result: Ecg }) {
  if (result.ecg_af_status === 'no_ecg') return <p className="notice">기간 내 사용 가능한 ECG 없음</p>
  return <>
    <p className="labs-window">검사일 {examDate(result.exam_date)}</p>
    <div className="lab-mini-tables">
      <ResultTable columns={['측정 항목', '결과']} rows={[
        ['심박수', measurement(result.heart_rate, 'bpm')],
        ['QRS 지속시간', measurement(result.qrs_duration, 'ms')],
        ['Bazett 보정 QT 간격', measurement(result.qtc_bazett, 'ms')],
      ]} />
      <ResultTable columns={['자동 판독 소견', '결과']} rows={[
        ['심방세동', ecgLabels[result.ecg_af_status]],
        ['좌각차단', ecgLabels[result.ecg_lbbb_status]],
        ['좌심실비대', ecgLabels[result.ecg_lvh_status]],
      ]} />
    </div>
  </>
}

export default function ExamResults({ admission, children }: { admission: ExamData; children: ReactNode }) {
  const [exam, setExam] = useState<typeof examNames[number]>('혈액검사')
  const { ecg, echo } = admission
  const missing = <p className="notice">이 입원에 등록된 {exam} 정보가 없습니다.</p>
  return <>
    <div className="exam-options" role="group" aria-label="검사 종류">
      {examNames.map(name => <button type="button" key={name} aria-pressed={exam === name} onClick={() => setExam(name)}>{name}</button>)}
    </div>
    {exam === '혈액검사' && children}
    {exam === '심전도' && (ecg ? <EcgResults result={ecg} /> : missing)}
    {exam === '심초음파' && (echo ? <ResultTable columns={['검사 항목', '결과', '검사일']} rows={[
      ['좌심실 박출률', measurement(echo.lvef_last, '%'), examDate(echo.lvef_date)],
      ['좌심실 이완기말 직경', measurement(echo.lvedd_last, 'cm'), examDate(echo.lvedd_date)],
      ['좌심방 직경', measurement(echo.la_dimen_last, 'cm'), examDate(echo.la_dimen_date)],
    ]} /> : missing)}
    {exam !== '혈액검사' && <p className="labs-as-of">화면 검토용 가상 데이터</p>}
  </>
}
