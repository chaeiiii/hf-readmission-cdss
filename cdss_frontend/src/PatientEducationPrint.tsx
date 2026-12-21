import { useEffect, useId, useRef, useState } from 'react'
import { createPortal, flushSync } from 'react-dom'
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

function PrintSheet({ patient, guide, status }: {
  patient: PrintPatient; guide: PrintableGuide; status?: string
}) {
  const priority = new Set(guide.priority_block_ids)
  const categories = guide.categories.filter(category => category.blocks.some(block => block.lines.length))

  return <article className="education-print-sheet">
    <header className="education-print-header">
      <div className="education-print-masthead">
        <span className="education-print-label">HEARTLINK</span>
        {status && <span className="education-print-status">{status}</span>}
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
        <h2>{category.title.replace(/\s*\(합성 데이터\s*·\s*시연용\)/g, '')}</h2>
        {category.blocks.filter(block => block.lines.length).map(block => {
          const isPriority = priority.has(block.block_id)
          const isMedication = block.kind === 'medication'
          const isSchedule = block.kind === 'appointment' || block.kind === 'test'
          const hasDetail = (isMedication || isSchedule) && !block.lines[0].module_ids?.length
          const educationLines = hasDetail ? block.lines.slice(1) : block.lines
          const className = ['education-print-block',
            isPriority && 'education-print-priority',
            isMedication && 'education-print-medication',
            (isSchedule || block.kind === 'confirmed_instruction') && 'education-print-key-information',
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

export default function PatientEducationPrint({ patient, guide, confirmed, outdated, onAuthorize, onClose }: {
  patient: PrintPatient
  guide: PrintableGuide
  confirmed: boolean
  outdated: boolean
  onAuthorize: (signal: AbortSignal) => Promise<void>
  onClose: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const title = useId()
  const printRequest = useRef<AbortController | null>(null)
  const [checking, setChecking] = useState(false)
  const [printing, setPrinting] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => {
      printRequest.current?.abort()
      element?.close()
    }
  }, [])

  async function printConfirmedGuide() {
    if (!confirmed || outdated || printRequest.current) return
    const request = new AbortController()
    printRequest.current = request
    setChecking(true)
    setError('')
    try {
      await onAuthorize(AbortSignal.any([request.signal, AbortSignal.timeout(10000)]))
      if (request.signal.aborted) return
      flushSync(() => setPrinting(true))
      window.print()
    } catch (failure) {
      if (!request.signal.aborted) setError(failure instanceof Error ? failure.message : '인쇄 가능 상태를 확인할 수 없습니다.')
    } finally {
      if (!request.signal.aborted) {
        setPrinting(false)
        setChecking(false)
      }
      printRequest.current = null
    }
  }

  return createPortal(<div className="education-print-guard">
    <dialog ref={dialog} className="education-print-dialog" aria-labelledby={title} onCancel={event => {
      event.preventDefault()
      onClose()
    }}>
      <div className="education-print-toolbar">
        <div>
          <h2 id={title}>출력 미리보기</h2>
          {outdated ? <p>이전 평가 기준 안내문입니다. 최신 평가로 재생성한 뒤 확정해 주세요.</p>
            : !confirmed && <p>시연용 확정 후 인쇄할 수 있습니다.</p>}
          {error && <p role="alert">{error}</p>}
        </div>
        <div className="education-print-actions">
          {confirmed && !outdated && <button className="primary-button" type="button" disabled={checking}
            onClick={() => void printConfirmedGuide()}>{checking ? '확인 중…' : '인쇄 / PDF 저장'}</button>}
          <button className="secondary-button" type="button" onClick={onClose} autoFocus>미리보기 닫기</button>
        </div>
      </div>
      <div className="education-print-preview">
        <PrintSheet patient={patient} guide={guide} status={outdated ? '이전 평가 기준' : !confirmed ? '미확정 초안' : undefined} />
      </div>
    </dialog>
    {printing && confirmed && !outdated && <div className="education-print-output" aria-hidden="true">
      <PrintSheet patient={patient} guide={guide} />
    </div>}
  </div>, document.body)
}
