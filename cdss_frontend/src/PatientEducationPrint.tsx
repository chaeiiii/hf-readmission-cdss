import { useEffect, useId, useRef } from 'react'
import { createPortal } from 'react-dom'
import './PatientEducationPrint.css'

type PrintableGuide = {
  categories: {
    category_id: string
    title: string
    blocks: {
      block_id: string
      heading: string | null
      kind?: string
      lines: { text: string; module_ids?: string[] }[]
    }[]
  }[]
  priority_block_ids: string[]
}

export type PrintPatient = {
  name: string
  subjectId: string
  admissionId: string
  age?: number
  sex: string
}

function PrintSheet({ patient, guide, confirmed, compact }: {
  patient: PrintPatient; guide: PrintableGuide; confirmed: boolean; compact: boolean
}) {
  const priority = new Set(guide.priority_block_ids)
  const categories = guide.categories.filter(category => category.blocks.some(block => block.lines.length))

  return <article className={`education-print-sheet${compact ? ' education-print-compact' : ''}`}>
    <header className="education-print-header">
      <div className="education-print-masthead">
        <span className="education-print-label">HEARTLINK</span>
        <span className="education-print-status" data-confirmed={confirmed}>{confirmed ? '시연용 확정본' : '미확정 초안'}</span>
      </div>
      <h1>심부전 퇴원 안내문</h1>
      <dl>
        <div><dt>환자</dt><dd>{patient.name}</dd></div>
        <div><dt>환자 ID</dt><dd>{patient.subjectId}</dd></div>
        <div><dt>입원 ID</dt><dd>{patient.admissionId}</dd></div>
        <div><dt>성별 / 나이</dt><dd>{patient.sex} / {patient.age == null ? '미등록' : patient.age + '세'}</dd></div>
      </dl>
    </header>
    <div className="education-print-content">
      {categories.map(category => <section className="education-print-category" key={category.category_id}>
        <h2>{category.title}</h2>
        {category.blocks.filter(block => block.lines.length).map(block => {
          const isPriority = priority.has(block.block_id)
          const isMedication = block.kind === 'medication'
          const isSchedule = block.kind === 'appointment' || block.kind === 'test'
          const hasDetail = (isMedication || isSchedule) && !block.lines[0].module_ids?.length
          const educationLines = hasDetail ? block.lines.slice(1) : block.lines
          const className = ['education-print-block',
            isPriority && 'education-print-priority',
            isMedication && 'education-print-medication',
            isSchedule && 'education-print-schedule',
            !block.heading && !isPriority && !isMedication && !isSchedule && 'education-print-prose',
            block.heading && !isPriority && !isMedication && !isSchedule && 'education-print-note',
          ].filter(Boolean).join(' ')

          return <div key={block.block_id} className={className}>
            {(block.heading || isPriority) && <h3>
              {isPriority && <strong>중점 교육</strong>}{block.heading}
            </h3>}
            {hasDetail && <p className="education-print-detail">{block.lines[0].text}</p>}
            {educationLines.length > 0 &&
              <div className="education-print-lines">
                {educationLines.map((line, index) => <p key={index}>{line.text}</p>)}
              </div>}
          </div>
        })}
      </section>)}
    </div>
    <footer className="education-print-footer">가상 환자 시연용 자료 (실제 환자 제공 금지)</footer>
  </article>
}

export default function PatientEducationPrint({ patient, guide, confirmed, compact, onClose }: {
  patient: PrintPatient
  guide: PrintableGuide
  confirmed: boolean
  compact: boolean
  onClose: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const title = useId()

  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])

  return createPortal(<div className="education-print-guard">
    <dialog ref={dialog} className="education-print-dialog" aria-labelledby={title} onCancel={event => {
      event.preventDefault()
      onClose()
    }}>
      <div className="education-print-toolbar">
        <div>
          <h2 id={title}>출력 미리보기</h2>
          {!confirmed && <p>시연용 확정 후 인쇄할 수 있습니다.</p>}
        </div>
        <div className="education-print-actions">
          {confirmed && <button className="primary-button" type="button" onClick={() => window.print()}>인쇄 / PDF 저장</button>}
          <button className="secondary-button" type="button" onClick={onClose} autoFocus>미리보기 닫기</button>
        </div>
      </div>
      <div className="education-print-preview">
        <PrintSheet patient={patient} guide={guide} confirmed={confirmed} compact={compact} />
      </div>
    </dialog>
    {confirmed && <div className="education-print-output" aria-hidden="true">
      <PrintSheet patient={patient} guide={guide} confirmed={true} compact={compact} />
    </div>}
  </div>, document.body)
}
