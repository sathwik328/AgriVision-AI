import { useEffect, useRef, useState } from 'react'
import { PhoneCall, PhoneOff } from 'lucide-react'
import { Button, Tabs, useLang, useSession } from '../../ui.jsx'
import { useIvrPlayer } from '../../speech.js'
import { LANGS, translator } from '../../../shared/i18n.js'
import { phoneOf, simDate } from '../../../shared/engine.js'

// For a phone with no internet: the same answers by SMS, or by pressing numbers on a call.
export default function BasicPhone({ plot }) {
  const { t } = useLang()
  const [mode, setMode] = useState('sms')
  return (
    <div className="space-y-3">
      <p className="m-0 text-sm font-semibold text-muted">{phoneOf(plot.id)}</p>
      <Tabs value={mode} onChange={setMode} options={[{ value: 'sms', label: t('phone.sms') }, { value: 'call', label: t('phone.call') }]} />
      {mode === 'sms' ? <Sms plot={plot} /> : <Call plot={plot} />}
    </div>
  )
}

function Sms({ plot }) {
  const { t } = useLang()
  const { village, phoneLine } = useSession()
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef(null)
  const thread = village.sms.filter((m) => m.plot === plot.id && m.channel === 'sms').slice(-8)
  useEffect(() => {
    end.current?.scrollIntoView({ block: 'nearest' }) // braces: newer browsers return a promise here
  }, [thread.length])

  const send = async (value) => {
    if (!value.trim() || busy) return
    setBusy(true)
    setText('')
    await phoneLine(plot.id, value, 'sms')
    setBusy(false)
  }

  return (
    <div className="rounded-2xl border-4 border-ink bg-[#e7ead9] p-3 font-semibold" data-testid="sms">
      <div className="max-h-72 min-h-40 space-y-2 overflow-y-auto">
        {thread.length === 0 && <p className="m-0 text-muted">{t('phone.typeHere')}</p>}
        {thread.map((m) => (
          <p key={m.id} className={`m-0 max-w-[85%] rounded-lg px-3 py-2 ${m.dir === 'in' ? 'ml-auto bg-ink text-white' : 'bg-white'}`} data-testid={`sms-${m.dir}`}>
            {m.text}
            <small className="block opacity-60">{simDate(m.at)}</small>
          </p>
        ))}
        <span ref={end} />
      </div>
      <form className="mt-2 flex gap-2" onSubmit={(e) => (e.preventDefault(), send(text))}>
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder={t('phone.typeHere')} aria-label={t('phone.typeHere')} maxLength={160} data-testid="sms-input" />
        <Button kind="primary" type="submit" disabled={busy}>{t('send')}</Button>
      </form>
      <div className="mt-2 flex flex-wrap gap-1">
        {['1', '2', '3', '4', '5', '6', '63', 'TE', 'HI', 'EN'].map((k) => (
          <button key={k} type="button" onClick={() => send(k)} className="rounded-lg border-2 border-ink bg-white px-3 py-1 font-extrabold">{k}</button>
        ))}
      </div>
    </div>
  )
}

function Call({ plot }) {
  const { t, lang } = useLang()
  const { phoneLine } = useSession()
  const [on, setOn] = useState(false)
  const [say, setSay] = useState([])
  const [menu, setMenu] = useState(lang)
  const player = useIvrPlayer(say, LANGS.find((l) => l.key === menu).voice)

  useEffect(() => {
    if (on && say.length) player.toggle()
  }, [say])

  const dial = () => {
    const tt = translator(menu)
    setOn(true)
    setSay([tt('ivr.welcome'), tt('ivr.menu')])
  }
  const press = async (key) => {
    const code = key === '*' ? 'TE' : key === '#' ? 'EN' : key === '0' ? 'HI' : key
    if (key === '*') setMenu('te')
    if (key === '#') setMenu('en')
    if (key === '0') setMenu('hi')
    player.stop()
    const out = await phoneLine(plot.id, code, 'call')
    if (out?.reply) setSay([out.reply])
  }

  return (
    <div className="rounded-2xl border-4 border-ink bg-ink p-4 text-center text-white" data-testid="ivr">
      {!on ? (
        <Button kind="sun" icon={PhoneCall} onClick={dial}>{t('phone.dial')}</Button>
      ) : (
        <>
          <p className="m-0 min-h-20 text-lg font-bold" aria-live="polite" data-testid="ivr-says">{say[Math.min(player.index, say.length - 1)]}</p>
          <div className="mx-auto mt-3 grid max-w-56 grid-cols-3 gap-2">
            {['1', '2', '3', '4', '5', '6', '*', '0', '#'].map((k) => (
              <button key={k} type="button" onClick={() => press(k)} className="h-12 rounded-full bg-white text-xl font-extrabold text-ink">{k}</button>
            ))}
          </div>
          <p className="my-2 text-xs opacity-70">* తెలుగు, 0 हिन्दी, # English</p>
          <Button kind="danger" icon={PhoneOff} onClick={() => (player.stop(), setOn(false), setSay([]))}>{t('phone.hang')}</Button>
        </>
      )}
    </div>
  )
}
