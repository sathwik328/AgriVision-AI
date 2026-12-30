import { useRef, useState } from 'react'
import { Camera, Phone, Mic, Bell, Droplets, CloudRain, IndianRupee, Leaf, CalendarCheck, ChevronRight, Check, PawPrint, Megaphone, ClipboardCheck } from 'lucide-react'
import { Button, Panel, Listen, VillageMap, useLang, useSession, rupees } from '../../ui.jsx'
import { answer, statusKind, topicOf } from '../../../shared/bot.js'
import { calendar, waterPlan } from '../../../shared/farm.js'
import { SOWN_AT, simDate } from '../../../shared/engine.js'
import { toast } from '../../store.js'

const SIGN = {
  alert: ['#c4214b', '#fff'],
  single: ['#c4214b', '#fff'],
  watch: ['#f5a800', '#17134a'],
  held: ['#cfd6e4', '#17134a'],
  healthy: ['#1d5fd6', '#fff'],
  recovering: ['#0e7490', '#fff'],
  verified: ['#3730a3', '#fff'],
}

export default function Today({ plot, go, weather }) {
  const { t, lang } = useLang()
  const { village, append } = useSession()
  const kind = statusKind(village, plot)
  const [bg, fg] = SIGN[kind]
  const script = [t(`msg.${kind}.body`), t(`msg.${kind}.step`)]
  const stepNow = { photo: 1, review: 2, confirmed: 3, rejected: 3 }[plot.stage] + (plot.status === 'recovering' ? 1 : 0)

  return (
    <div className="space-y-4">
      <section className="painted p-5" style={{ background: bg, color: fg }} data-testid="signboard" aria-live="polite">
        <p className="m-0 flex items-baseline justify-between gap-3 text-base font-bold opacity-90">
          <span>{t('hello')}, {plot.names[lang]}</span>
          <span>{plot.id} {t(`crop.${plot.crop}`)}</span>
        </p>
        <h1 className="sign mt-2 mb-1 text-6xl sm:text-7xl" data-testid="status">{t(`st.${kind}`)}</h1>
        <p className="m-0 text-lg font-semibold">{script[0]}</p>
        <p className="mt-1 mb-4 text-lg font-bold">{script[1]}</p>
        <div className="flex flex-wrap gap-2">
          <Button kind="sun" icon={Camera} onClick={() => go('check')}>{t('job.leaf')}</Button>
          <Button icon={Phone} disabled={!!plot.help} data-testid="ask-help" onClick={async () => (await append('help', { plot: plot.id, data: { via: 'app' } })).ok && toast(t('help.asked'))}>
            {plot.help ? t('help.asked') : t('help.ask')}
          </Button>
          <Listen sentences={script} />
        </div>
        {plot.help && plot.hoursLeft != null && <p className="mt-3 mb-0 font-bold">{plot.overdue ? t('help.late') : t('help.hours', { h: Math.ceil(plot.hoursLeft) })}</p>}
      </section>

      {plot.stage && (
        <ol className="m-0 grid list-none grid-cols-4 gap-1 p-0" aria-label={t('track.title')}>
          {['noticed', 'photo', 'officer', 'recovery'].map((step, i) => (
            <li key={step} className={`rounded-xl px-2 py-2 text-center text-sm font-bold ${i < stepNow ? 'bg-ink text-white' : 'bg-white text-muted'}`}>
              {i < stepNow && <Check className="mx-auto size-4" />}
              {t(`step.${step}`)}
            </li>
          ))}
        </ol>
      )}

      <Jobs plot={plot} go={go} weather={weather} />
      <Alerts plot={plot} />
      <Ask plot={plot} weather={weather} />
      <Panel title={t('village.title')}>
        <VillageMap village={village} mine={plot.id} lang={lang} />
      </Panel>
    </div>
  )
}

function Jobs({ plot, go, weather }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const plan = waterPlan(plot, weather, village.given[plot.id])
  const jobs = []
  if (['stress', 'watch', 'hidden'].includes(plot.status) && !plot.photo) jobs.push({ icon: Leaf, text: t('job.leaf'), to: 'check' })
  if (plan.action === 'water') jobs.push({ icon: Droplets, text: t('job.water'), to: 'water' })
  if (plan.action === 'wait') jobs.push({ icon: CloudRain, text: t('job.rain'), to: 'water' })
  if (village.lots.some((l) => l.plot === plot.id && !l.deal && l.offers.length)) jobs.push({ icon: IndianRupee, text: t('job.offer'), to: 'sell' })
  // Old misses stay in the calendar; today's list only nags about recent ones.
  const tasks = calendar(plot.crop, SOWN_AT, village.tasks[plot.id], village.now).filter((x) => x.soon || (x.late && village.now - x.at < 12 * 86400000)).slice(0, 3)

  return (
    <Panel title={t('job.title')}>
      <ul className="m-0 list-none space-y-2 p-0">
        {jobs.map((j) => (
          <li key={j.text}>
            <button type="button" onClick={() => go(j.to)} className="flex w-full items-center gap-3 rounded-xl border-2 border-line px-3 py-3 text-left font-bold hover:border-ink">
              <j.icon className="size-5 text-brand" />
              <span className="flex-1">{j.text}</span>
              <ChevronRight className="size-5 text-muted" />
            </button>
          </li>
        ))}
        {tasks.map((task) => (
          <li key={task.id} className="flex items-center gap-3 rounded-xl border-2 border-line px-3 py-2">
            <CalendarCheck className="size-5 text-brand" />
            <span className="flex-1">
              <b>{t(task.key)}</b>
              <small className={`block ${task.late ? 'font-bold text-chilli' : 'text-muted'}`}>{task.late ? t('cal.late') : t('cal.soon')}, {simDate(task.at, false)}</small>
            </span>
            <Button small icon={Check} onClick={() => append('task', { plot: plot.id, data: { task: task.id, done: true } })}>{t('done')}</Button>
          </li>
        ))}
        {!jobs.length && !tasks.length && <li className="text-muted">{t('job.none')}</li>}
      </ul>
    </Panel>
  )
}

const ALERT_ICON = { advice: ClipboardCheck, offer: IndianRupee, animal: PawPrint, warn: Megaphone }

export function alertText(a, t) {
  if (a.kind === 'advice') return `${t('alert.advice')}: ${a.note}`
  if (a.kind === 'offer') return t('alert.offer', { price: rupees(a.price) })
  if (a.kind === 'animal') return t('alert.animal', { animal: t(`an.${a.animal}`), plot: a.from })
  return t('alert.neighbour', { plot: a.from })
}

function Alerts({ plot }) {
  const { t } = useLang()
  const [perm, setPerm] = useState(() => (typeof Notification === 'undefined' ? 'denied' : Notification.permission))
  if (!plot.inbox.length && perm === 'denied') return null
  return (
    <Panel
      title={t('alert.title')}
      action={
        perm === 'granted' ? (
          <span className="flex items-center gap-1 text-sm font-bold text-brand"><Bell className="size-4" /> {t('alert.enabled')}</span>
        ) : (
          <Button small icon={Bell} onClick={async () => {
            const result = typeof Notification === 'undefined' ? 'denied' : await Notification.requestPermission().catch(() => 'denied')
            setPerm(result)
            toast(result === 'granted' ? t('alert.enabled') : t('alert.blocked'), result === 'granted' ? 'ok' : 'bad')
          }}>{t('alert.enable')}</Button>
        )
      }
    >
      <ul className="m-0 list-none space-y-2 p-0" data-testid="alerts">
        {plot.inbox.slice(0, 4).map((a, i) => {
          const Icon = ALERT_ICON[a.kind]
          return (
            <li key={a.id + i} className="flex items-start gap-3 rounded-xl bg-paper px-3 py-2">
              <Icon className="mt-1 size-5 shrink-0 text-brand" />
              <span className="flex-1 font-semibold">{alertText(a, t)}<small className="block font-medium text-muted">{simDate(a.at)}</small></span>
            </li>
          )
        })}
        {!plot.inbox.length && <li className="text-muted">{t('none')}</li>}
      </ul>
    </Panel>
  )
}

function Ask({ plot, weather }) {
  const { t, lang, voice } = useLang()
  const { village } = useSession()
  const [q, setQ] = useState('')
  const [reply, setReply] = useState('')
  const [listening, setListening] = useState(false)
  const rec = useRef(null)

  const respond = (topic, text) => setReply(answer(topic || topicOf(text), village, plot, weather, lang))
  const speak = () => {
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!Recognition) return toast(t('mic.none'), 'bad')
    if (listening) return rec.current?.stop()
    const r = new Recognition()
    rec.current = r
    r.lang = voice
    r.onresult = (e) => {
      const heard = e.results[0][0].transcript
      setQ(heard)
      respond(null, heard)
    }
    r.onerror = () => toast(t('mic.none'), 'bad')
    r.onend = () => setListening(false)
    setListening(true)
    r.start()
  }

  return (
    <Panel title={t('ask.title')}>
      <div className="flex flex-wrap gap-2">
        {['water', 'spray', 'field', 'price'].map((k) => (
          <Button key={k} small onClick={() => (setQ(t(`ask.q.${k}`)), respond(k))}>{t(`ask.q.${k}`)}</Button>
        ))}
      </div>
      <form className="mt-3 flex gap-2" onSubmit={(e) => (e.preventDefault(), q.trim() && respond(null, q))}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder={t('ask.hint')} aria-label={t('ask.hint')} maxLength={200} />
        <Button icon={Mic} kind={listening ? 'danger' : 'ghost'} aria-label={t('ask.speak')} onClick={speak} />
        <Button kind="primary" type="submit">{t('send')}</Button>
      </form>
      {reply && (
        <div className="rise mt-3 rounded-xl bg-paper p-3" data-testid="answer">
          <p className="m-0 mb-2 text-lg font-bold">{reply}</p>
          <Listen sentences={[reply]} />
        </div>
      )}
    </Panel>
  )
}
