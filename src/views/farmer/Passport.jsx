import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import QRCode from 'qrcode'
import { ShieldCheck, Printer, Download } from 'lucide-react'
import { Button, useLang, useSession, rupees } from '../../ui.jsx'
import { serverInfo, toast } from '../../store.js'
import { saveFile, isSandboxed } from '../../platform.js'
import { simDate } from '../../../shared/engine.js'

const EVIDENCE = ['help', 'photo', 'verdict', 'correct', 'grade', 'water', 'claim']

export default function Passport({ lot }) {
  const { t } = useLang()
  const { village, checkLot, serverMode } = useSession()
  const [qr, setQr] = useState('')
  const [url, setUrl] = useState('')
  const [check, setCheck] = useState(null)
  const plot = village.byId[lot.plot]
  const end = village.log.findIndex((e) => e.id === lot.id)
  const records = village.log.slice(0, end < 0 ? undefined : end).filter((e) => e.plot === lot.plot && EVIDENCE.includes(e.type))
  const summary = [
    'AgriVision AI crop passport',
    `Lot ${lot.id}`,
    `${lot.plot} ${plot.farmer}, ${plot.crop}, ${plot.area} ha`,
    `${lot.qtl} quintals at ${rupees(lot.price)} per quintal, ${lot.grade === 'FAQ' ? 'meets quality limit' : 'below quality limit'}`,
    `Listed ${simDate(lot.at)}`,
    `${records.length} sealed field records, fingerprint ${lot.print}`,
  ].join('\n')

  useEffect(() => {
    let off = false
    ;(async () => {
      let link = ''
      if (serverMode) {
        const info = await serverInfo().catch(() => null)
        link = `${info?.urls?.[0] || location.origin}/verify/${lot.id}`
      }
      if (off) return
      setUrl(link)
      setQr(await QRCode.toDataURL(link || summary, { margin: 1, width: 260 }))
    })()
    return () => {
      off = true
    }
  }, [lot.id])

  const sheet = (
    <div className="text-center">
      {qr && <img src={qr} alt="QR code of this crop passport" className="mx-auto w-52 rounded-xl border-2 border-ink" />}
      <p className="m-0 mt-2 text-sm font-semibold text-muted">{t('pass.scan')}</p>
      {url && <a href={url} target="_blank" rel="noreferrer" className="block text-sm font-bold break-all text-brand">{url}</a>}
      <table className="mt-3 text-left">
        <tbody>
          <tr><th>{t('plot')}</th><td className="font-bold">{lot.plot} {plot.farmer}</td></tr>
          <tr><th>{t('sell.qtl')}</th><td className="font-bold">{lot.qtl} {t(`crop.${plot.crop}`)}</td></tr>
          <tr><th>{t('sell.price')}</th><td className="font-bold">{rupees(lot.price)}</td></tr>
          <tr><th>{t('pass.fingerprint')}</th><td className="font-mono text-sm font-bold break-all">{lot.print}</td></tr>
        </tbody>
      </table>
      <p className="mb-0 font-semibold">{t('pass.records', { n: records.length })}</p>
    </div>
  )

  return (
    <div data-testid="passport">
      {sheet}
      <div className="mt-3 flex flex-wrap justify-center gap-2">
        <Button kind="primary" icon={ShieldCheck} data-testid="passport-check" onClick={async () => setCheck(await checkLot(lot).catch(() => false))}>{t('pass.check')}</Button>
        <Button icon={Download} onClick={() => saveFile(`passport-${lot.id}.txt`, summary + (url ? `\n${url}` : ''), 'text/plain').catch((e) => toast(e.message, 'bad'))}>{t('pass.saveFile')}</Button>
        {!isSandboxed && <Button icon={Printer} onClick={() => print()}>{t('pass.print')}</Button>}
      </div>
      {check != null && <p role="status" data-testid="passport-result" className={`mt-3 mb-0 text-center text-xl font-extrabold ${check ? 'text-sky2' : 'text-chilli'}`}>{check ? t('pass.ok') : t('pass.bad')}</p>}
      {createPortal(<div style={{ padding: 24 }}><h1>AgriVision AI</h1>{sheet}</div>, document.getElementById('print-root'))}
    </div>
  )
}
