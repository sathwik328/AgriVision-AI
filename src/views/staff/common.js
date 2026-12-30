import { translator } from '../../../shared/i18n.js'
import { simDate } from '../../../shared/engine.js'
import '../../strings.js'

// Officers, buyers and administrators read English.
export const t = translator('en')

export const label = (l) => t(`d.${l}`)

export function describe(e) {
  const d = e.data || {}
  const map = {
    login: () => 'Logged in',
    logout: () => 'Logged out',
    download: () => `Downloaded ${d.what || 'a file'}`,
    help: () => `Asked for a field visit (${d.via || 'app'})`,
    photo: () => `Sent a leaf photo${d.ai ? `: AI says ${label(d.ai.label)} ${Math.min(99, Math.round(d.ai.conf * 100))}%` : ''}`,
    grade: () => `Graded grain: ${d.pass ? 'meets' : 'below'} quality limit`,
    water: () => `Recorded ${d.mm} mm of irrigation`,
    lot: () => `Listed ${d.qtl} quintals at ₹${d.price}`,
    offer: () => `Offered ₹${d.price} per quintal`,
    deal: () => 'Accepted an offer',
    book: () => `Booked ${d.machine} for ${d.day}`,
    unbook: () => 'Cancelled a machine booking',
    expense: () => `Spent ₹${d.amount} on ${d.label}`,
    task: () => `${d.done ? 'Finished' : 'Reopened'} a calendar task`,
    claim: () => `Reported ${d.cause} damage, ${d.percent}% (${d.ref})`,
    claimSeen: () => 'Saw a damage report',
    guard: () => `Animal seen: ${d.animal}`,
    verdict: () => `${d.confirmed ? 'Confirmed damage' : 'Found no damage'}${d.note ? `, advised: ${d.note}` : ''}`,
    correct: () => `Corrected the AI to ${label(d.label)}`,
    warn: () => `Warned ${d.to.join(', ')}`,
    sms: () => `${d.channel === 'call' ? 'Call' : 'SMS'} ${d.dir === 'in' ? 'from' : 'to'} farmer: ${d.text}`,
    sky: () => `Sky set to ${d.sky}`,
    wind: () => 'Wind reading updated',
    clock: () => `Demo clock advanced ${d.hours} hours`,
    reset: () => 'Demo data reset',
    user: () => `Added user ${d.id} (${d.role})`,
  }
  return map[e.type]?.() || e.type
}

export const who = (e) => `${e.actor} (${e.role})`
export const when = (e) => simDate(e.at)

export const csv = (rows) => rows.map((r) => r.map((c) => `"${String(c ?? '').replaceAll('"', '""')}"`).join(',')).join('\r\n')
