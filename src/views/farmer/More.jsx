import { useState } from 'react'
import { CalendarDays, FlaskConical, CloudHail, Landmark, Tractor, PhoneCall, Smartphone, QrCode, MessageCircle, Check } from 'lucide-react'
import { Button, Panel, Field, Sheet, Listen, useLang, useSession, rupees } from '../../ui.jsx'
import BasicPhone from './BasicPhone.jsx'
import Passport from './Passport.jsx'
import { ACRES_PER_HA, HELPLINES, PRICE, SCHEMES, SCHEMES_CHECKED, calendar, fertiliser, ics } from '../../../shared/farm.js'
import { CLAIM_HOURS, SOWN_AT, simDate } from '../../../shared/engine.js'
import { uid } from '../../../shared/events.js'
import { statusKind } from '../../../shared/bot.js'
import { saveFile } from '../../platform.js'
import { toast } from '../../store.js'

const ITEMS = [
  ['claim', CloudHail],
  ['calendar', CalendarDays],
  ['fert', FlaskConical],
  ['schemes', Landmark],
  ['machines', Tractor],
  ['phone', Smartphone],
  ['call', PhoneCall],
  ['passport', QrCode],
]

export default function More({ plot, open, setOpen }) {
  const { t } = useLang()
  const { village } = useSession()
  const kind = statusKind(village, plot)
  const message = `AgriVision AI: ${plot.id} ${t(`st.${kind}`)}. ${t(`msg.${kind}.body`)} ${t(`msg.${kind}.step`)}`
  const Body = { claim: Claim, calendar: Calendar, fert: Fertiliser, schemes: Schemes, machines: Machines, phone: BasicPhone, call: Helplines, passport: Lots }[open]

  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
      {ITEMS.map(([key, Icon]) => (
        <button key={key} type="button" data-testid={`more-${key}`} onClick={() => setOpen(key)} className="flex min-h-28 flex-col items-start justify-between rounded-2xl border-2 border-line bg-white p-4 text-left text-lg font-bold hover:border-ink">
          <Icon className="size-7 text-brand" />
          {t(`more.${key}`)}
        </button>
      ))}
      <a href={`https://wa.me/?text=${encodeURIComponent(message)}`} target="_blank" rel="noreferrer" className="flex min-h-28 flex-col items-start justify-between rounded-2xl border-2 border-line bg-white p-4 text-lg font-bold text-ink no-underline hover:border-ink">
        <MessageCircle className="size-7 text-brand" />
        {t('more.whatsapp')}
      </a>
      {Body && (
        <Sheet title={t(`more.${open}`)} onClose={() => setOpen(null)}>
          <Body plot={plot} />
        </Sheet>
      )}
    </div>
  )
}

function Claim({ plot }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const today = new Date(village.now).toISOString().slice(0, 10)
  const [cause, setCause] = useState('hail')
  const [date, setDate] = useState(today)
  const [percent, setPercent] = useState(40)
  const [note, setNote] = useState('')
  const [photo, setPhoto] = useState(null)
  const [sent, setSent] = useState('')
  const mine = village.claims.filter((c) => c.plot === plot.id).reverse()
  const elapsed = (village.now - Date.parse(`${date}T12:00:00+05:30`)) / 3600000
  const left = Math.floor(CLAIM_HOURS - Math.max(0, elapsed))

  const pick = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    const url = URL.createObjectURL(file)
    try {
      const ai = await import('../../ai.js')
      setPhoto(ai.thumbnail(await ai.loadImage(url)))
    } catch {
      toast(t('check.failed'), 'bad')
    }
    URL.revokeObjectURL(url)
  }
  const send = async (e) => {
    e.preventDefault()
    const ref = `AG-${uid().slice(0, 6).toUpperCase()}`
    const res = await append('claim', { plot: plot.id, data: { cause, date, percent, note: note.trim(), ref, via: 'app', ...(photo && { src: photo }) } })
    if (res.ok) {
      setSent(ref)
      setNote('')
      setPhoto(null)
    }
  }

  return (
    <>
      <p className="m-0 rounded-xl bg-marigold/25 p-3 text-sm font-semibold">{t('claim.pmfby')}</p>
      <form onSubmit={send} className="space-y-3">
        <fieldset className="m-0 border-0 p-0">
          <legend className="mb-1 font-bold">{t('claim.cause')}</legend>
          <div className="flex flex-wrap gap-2">
            {['hail', 'flood', 'wind', 'pest', 'animal', 'fire'].map((c) => (
              <Button key={c} small kind={cause === c ? 'primary' : 'ghost'} aria-pressed={cause === c} onClick={() => setCause(c)}>{t(`cause.${c}`)}</Button>
            ))}
          </div>
        </fieldset>
        <Field label={t('claim.date')}><input type="date" max={today} value={date} onChange={(e) => setDate(e.target.value)} required /></Field>
        <p className={`m-0 font-bold ${left > 0 ? 'text-brand' : 'text-chilli'}`}>{left > 0 ? t('claim.left', { h: left }) : t('claim.over')}</p>
        <Field label={`${t('claim.percent')} ${percent}%`}><input type="range" min="5" max="100" step="5" value={percent} onChange={(e) => setPercent(+e.target.value)} /></Field>
        <Field label={t('claim.photo')}><input type="file" accept="image/*" capture="environment" onChange={pick} /></Field>
        {photo && <img src={photo} alt="" className="w-32 rounded-xl" />}
        <Field label={t('claim.note')}><textarea rows="2" maxLength={500} value={note} onChange={(e) => setNote(e.target.value)} /></Field>
        <Button kind="primary" type="submit" className="w-full" data-testid="claim-send">{t('claim.send')}</Button>
      </form>
      {sent && <p role="status" className="m-0 text-lg font-extrabold text-sky2" data-testid="claim-sent">{t('claim.sent', { ref: sent })}</p>}
      {mine.length > 0 && (
        <Panel title={t('claim.history')}>
          {mine.map((c) => (
            <p key={c.id} className="m-0 border-b border-line py-2 font-semibold">
              {c.ref}: {t(`cause.${c.cause}`)}, {c.percent}%
              <small className="block text-muted">{c.seen ? `${t('claim.seen')} ${simDate(c.seen.at)}` : t('claim.waiting')}</small>
            </p>
          ))}
        </Panel>
      )}
    </>
  )
}

function Calendar({ plot }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const tasks = calendar(plot.crop, SOWN_AT, village.tasks[plot.id], village.now)
  return (
    <>
      <p className="m-0 font-semibold">{t(`cal.from.${plot.crop}`)} {simDate(SOWN_AT, false)}</p>
      <ul className="m-0 list-none space-y-2 p-0">
        {tasks.map((task) => (
          <li key={task.id} className="rounded-xl border-2 border-line bg-white p-3">
            <label className="flex items-start gap-3">
              <input type="checkbox" className="mt-1" checked={task.done} onChange={(e) => append('task', { plot: plot.id, data: { task: task.id, done: e.target.checked } })} />
              <span className="flex-1">
                <b className={task.done ? 'line-through' : ''}>{t(task.key)}</b>
                <small className={`block ${task.late ? 'font-bold text-chilli' : 'text-muted'}`}>{simDate(task.at, false)}{task.late ? `, ${t('cal.late')}` : task.soon ? `, ${t('cal.soon')}` : ''}</small>
              </span>
            </label>
          </li>
        ))}
      </ul>
      <Button kind="primary" icon={CalendarDays} data-testid="ics" onClick={() => saveFile(`crop-calendar-${plot.id}.ics`, ics(tasks.filter((x) => !x.done), (x) => t(x.key)), 'text/calendar').catch((e) => toast(e.message, 'bad'))}>{t('cal.add')}</Button>
    </>
  )
}

function Fertiliser({ plot }) {
  const { t } = useLang()
  const [acres, setAcres] = useState(+(plot.area * ACRES_PER_HA).toFixed(1))
  const [price, setPrice] = useState(PRICE)
  const plan = fertiliser(plot.crop, +acres || 0, price)
  return (
    <>
      <Field label={t('fert.acres')}><input type="number" min="0.1" step="0.1" value={acres} onChange={(e) => setAcres(e.target.value)} data-testid="fert-acres" /></Field>
      <Panel>
        <table data-testid="fert-table">
          <tbody>
            {plan.rows.map((r) => (
              <tr key={r.key}>
                <th scope="row">{t(`fert.${r.key}`)}</th>
                <td className="font-extrabold">{t('fert.bags', { n: r.bags })}<small className="block font-medium text-muted">{r.kg} kg</small></td>
                <td><input type="number" min="0" aria-label={`${t('fert.price')} ${t(`fert.${r.key}`)}`} value={price[r.key]} onChange={(e) => setPrice({ ...price, [r.key]: +e.target.value })} className="max-w-24" /></td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mb-0 text-xl font-extrabold">{t('fert.total')}: {rupees(plan.total)}</p>
      </Panel>
      <Panel title={t('fert.when')}>
        <table>
          <thead><tr><th /><th>{t('fert.urea')}</th><th>{t('fert.dap')}</th><th>{t('fert.mop')}</th></tr></thead>
          <tbody>
            {plan.splits.map((s) => (
              <tr key={s.when}><th scope="row">{t(`fert.${s.when}`)}</th><td>{s.urea}</td><td>{s.dap}</td><td>{s.mop}</td></tr>
            ))}
          </tbody>
        </table>
      </Panel>
      <p className="m-0 text-sm text-muted">{t('fert.note')}</p>
    </>
  )
}

function Schemes({ plot }) {
  const { t } = useLang()
  const [age, setAge] = useState(42)
  const [owns, setOwns] = useState(true)
  const [taxpayer, setTaxpayer] = useState(false)
  const farmer = { acres: plot.area * ACRES_PER_HA, age: +age, owns, taxpayer }
  const tone = { yes: 'bg-brand text-white', ask: 'bg-marigold text-ink', soon: 'bg-paper text-ink border border-line', no: 'bg-line text-muted' }
  return (
    <>
      <div className="grid gap-2 sm:grid-cols-[6rem_1fr]">
        <Field label={t('sch.age')}><input type="number" min="14" max="100" value={age} onChange={(e) => setAge(e.target.value)} data-testid="age" /></Field>
        <div className="space-y-1 self-end font-semibold">
          <label className="flex items-center gap-2"><input type="checkbox" checked={owns} onChange={(e) => setOwns(e.target.checked)} /> {t('sch.owns')}</label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={taxpayer} onChange={(e) => setTaxpayer(e.target.checked)} /> {t('sch.taxpayer')}</label>
        </div>
      </div>
      {SCHEMES.map((s) => {
        const state = s.check(farmer)
        return (
          <article key={s.id} className="rounded-2xl border-2 border-line bg-white p-3" data-testid={`scheme-${s.id}`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="sign m-0 text-2xl">{t(`sch.${s.id}`)}</h3>
              <span className={`rounded-full px-3 py-0.5 text-sm font-bold ${tone[state]}`} data-testid="eligibility">{t(`sch.${state}`)}</span>
            </div>
            <p className="my-2 font-semibold">{t(`sch.${s.id}.what`)}</p>
            {state === 'yes' && s.amount && <p className="m-0 mb-2 text-xl font-extrabold text-brand">{t(s.id === 'bima' ? 'sch.cover' : 'sch.year', { v: rupees(s.amount(farmer)) })}</p>}
            <div className="flex flex-wrap items-center gap-2">
              <Listen sentences={[t(`sch.${s.id}`), t(`sch.${s.id}.what`)]} />
              {s.url && <a href={s.url} target="_blank" rel="noreferrer" className="text-sm font-bold text-brand">{t('sch.open')}</a>}
            </div>
          </article>
        )
      })}
      <p className="m-0 text-sm text-muted">{t('sch.checked', { date: SCHEMES_CHECKED })}</p>
    </>
  )
}

function Machines({ plot }) {
  const { t, voice } = useLang()
  const { village, append } = useSession()
  const [day, setDay] = useState(0)
  const days = Array.from({ length: 6 }, (_, i) => new Date(village.now + i * 86400000))
  const key = days[day].toISOString().slice(0, 10)
  return (
    <>
      <div className="flex gap-1 overflow-x-auto">
        {days.map((d, i) => (
          <Button key={i} small kind={day === i ? 'primary' : 'ghost'} aria-pressed={day === i} onClick={() => setDay(i)}>{d.toLocaleDateString(voice, { weekday: 'short', day: 'numeric' })}</Button>
        ))}
      </div>
      {['drone', 'harvester', 'dryer', 'winnower'].map((m) => {
        const booking = village.bookings.find((b) => b.machine === m && b.day === key)
        const mine = booking?.plot === plot.id
        return (
          <div key={m} className="flex items-center justify-between gap-2 rounded-xl border-2 border-line bg-white p-3">
            <p className="m-0 font-bold">{t(`m.${m}`)}<small className="block font-medium text-muted">{t(mine ? 'share.yours' : booking ? 'share.taken' : 'share.free')}</small></p>
            <Button
              small
              kind={mine ? 'danger' : 'primary'}
              disabled={booking && !mine}
              data-testid={`book-${m}`}
              onClick={async () => {
                const res = mine ? await append('unbook', { plot: plot.id, data: { id: booking.id } }) : await append('book', { plot: plot.id, data: { machine: m, day: key } })
                if (res.ok) toast(mine ? t('share.cancelled') : t('share.booked', { machine: t(`m.${m}`), day: days[day].toLocaleDateString(voice, { day: 'numeric', month: 'short' }) }))
              }}
            >
              {mine ? <Check className="size-4" /> : null}{mine ? t('close') : booking ? t('share.taken') : t('add')}
            </Button>
          </div>
        )
      })}
    </>
  )
}

function Helplines() {
  const { t } = useLang()
  return HELPLINES.map((h) => (
    <a key={h.id} href={`tel:${h.phone}`} className="flex items-center gap-4 rounded-2xl border-2 border-ink bg-white p-4 text-ink no-underline">
      <PhoneCall className="size-8 text-brand" />
      <span className="font-bold">{t(`call.${h.id}`)}<b className="sign block text-3xl">{h.phone}</b></span>
    </a>
  ))
}

function Lots({ plot }) {
  const { t } = useLang()
  const { village } = useSession()
  const lots = village.lots.filter((l) => l.plot === plot.id)
  return lots.length ? <Passport lot={lots.at(-1)} /> : <p className="m-0 font-semibold">{t('sell.gradeFirst')}</p>
}
