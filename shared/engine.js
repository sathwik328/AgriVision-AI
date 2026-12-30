// All numbers on screen come from here: events in, village picture out. Pure, so the server,
// the browser and the tests compute exactly the same thing.
import { PLOTS, PLOT_BY_ID, neighbours } from './plots.js'
import { sha256 } from './sha256.js'

export const GATE = 60
export const SLA_HOURS = 48
export const CLAIM_HOURS = 72
const HOUR = 3600000
export const SIM_START = Date.parse('2026-08-18T06:00:00+05:30')
const DETECTED = SIM_START - 6 * HOUR
export const SOWN_AT = SIM_START - 54 * 24 * HOUR

// The satellite readings for this replay are made up. Everything built on them says so.
const SAT = { 'P-102': 'watch', 'P-106': 'stress', 'P-107': 'stress', 'P-110': 'stress', 'P-111': 'watch' }
const SERIES = {
  healthy: [0.69, 0.71, 0.72, 0.74, 0.75, 0.76, 0.76],
  watch: [0.73, 0.74, 0.74, 0.72, 0.69, 0.66, 0.64],
  stress: [0.74, 0.75, 0.73, 0.69, 0.64, 0.57, 0.51],
}
SERIES.recovering = [0.69, 0.64, 0.57, 0.51, 0.55, 0.62, 0.68]
const PRIOR = { healthy: 0.1, watch: 0.45, stress: 0.75 }

export const STATUS = {
  healthy: { label: 'Healthy', color: '#2563eb', fill: '#dbeafe', ink: '#1d4ed8' },
  watch: { label: 'Watch', color: '#d97706', fill: '#fdefc8', ink: '#8a4b06' },
  stress: { label: 'Stress', color: '#d92d5a', fill: '#fde1e8', ink: '#a81743' },
  hidden: { label: 'Cloud-hidden', color: '#64748b', fill: '#e2e8f0', ink: '#334155' },
  recovering: { label: 'Recovering', color: '#0284c7', fill: '#dff1fc', ink: '#0369a1' },
}

export const isDisease = (label) => !!label && !label.endsWith('_healthy') && label !== 'other_leaf' && label !== 'not_a_leaf'
export const verdictOfAi = (ai) => (!ai || ai.unsure || ai.label === 'other_leaf' ? 'unclear' : isDisease(ai.label) ? 'damage' : 'healthy')

export function derive(events, realNow = Date.now()) {
  const start = events.findLastIndex((e) => e.type === 'reset')
  const log = events.slice(start + 1)
  const epoch = start >= 0 ? events[start].at : events[0]?.at || realNow
  let advanced = 0
  let sky = 'clear'
  let wind = null
  const photos = {} // latest per plot
  const allPhotos = []
  const verdicts = {}
  const calls = {}
  const inbox = {}
  const opened = {}
  const lots = []
  const grades = {}
  const given = {}
  const bookings = []
  const expenses = {}
  const claims = []
  const sightings = []
  const sms = []
  const tasks = {}
  const corrections = {}
  const users = events.filter((e) => e.type === 'user').map((e) => e.data) // staff survive a reset
  const simAt = () => SIM_START + advanced * HOUR
  const alert = (id, item) => (inbox[id] ??= []).unshift(item)

  for (const e of log) {
    const d = e.data || {}
    const at = simAt()
    if (e.type === 'clock') advanced += d.hours
    else if (e.type === 'sky') sky = d.sky
    else if (e.type === 'wind') wind = d
    else if (e.type === 'photo') {
      const photo = { ...d, id: e.id, plot: e.plot, by: e.actor, role: e.role, at, verdict: verdictOfAi(d.ai) }
      photos[e.plot] = photo
      allPhotos.push(photo)
      delete verdicts[e.plot]
      if (photo.verdict !== 'healthy') opened[e.plot] ??= at
    } else if (e.type === 'help') {
      calls[e.plot] = at
      opened[e.plot] ??= at
      delete verdicts[e.plot]
    } else if (e.type === 'verdict') {
      verdicts[e.plot] = { ...d, by: e.actor, at }
      if (d.note) alert(e.plot, { kind: 'advice', note: d.note, by: e.actor, at, id: e.id })
    } else if (e.type === 'correct') corrections[d.photo] = { label: d.label, by: e.actor }
    else if (e.type === 'grade') grades[e.plot] = { ...d, at }
    else if (e.type === 'water') given[e.plot] = (given[e.plot] || 0) + d.mm
    else if (e.type === 'lot') lots.push({ id: e.id, plot: e.plot, ...d, at, offers: [], deal: null })
    else if (e.type === 'offer') {
      const lot = lots.find((l) => l.id === d.lot)
      if (lot && !lot.deal) {
        lot.offers.push({ id: e.id, by: e.actor, price: d.price, at })
        alert(lot.plot, { kind: 'offer', price: d.price, by: e.actor, at, id: e.id })
      }
    } else if (e.type === 'deal') {
      const lot = lots.find((l) => l.id === d.lot)
      if (lot && !lot.deal) lot.deal = lot.offers.find((o) => o.id === d.offer) || null
    } else if (e.type === 'book') {
      if (!bookings.some((b) => b.machine === d.machine && b.day === d.day)) bookings.push({ plot: e.plot, ...d, id: e.id })
    } else if (e.type === 'unbook') {
      const i = bookings.findIndex((b) => b.id === d.id && b.plot === e.plot)
      if (i >= 0) bookings.splice(i, 1)
    } else if (e.type === 'expense') (expenses[e.plot] ??= []).push({ ...d, at })
    else if (e.type === 'claim') claims.push({ ...d, id: e.id, plot: e.plot, by: e.actor, at, seen: null })
    else if (e.type === 'claimSeen') {
      const c = claims.find((x) => x.id === d.claim)
      if (c) c.seen = { by: e.actor, at }
    } else if (e.type === 'guard') {
      sightings.push({ ...d, id: e.id, plot: e.plot, by: e.actor, at })
      for (const id of neighbours(e.plot)) alert(id, { kind: 'animal', animal: d.animal, from: e.plot, at, id: e.id })
    } else if (e.type === 'sms') sms.push({ ...d, id: e.id, plot: e.plot, at })
    else if (e.type === 'task') (tasks[e.plot] ??= {})[d.task] = d.done
    else if (e.type === 'warn') for (const id of d.to) alert(id, { kind: 'warn', from: e.plot, by: e.actor, at, id: e.id })
  }
  const now = simAt() + Math.max(0, realNow - epoch)

  const plots = PLOTS.map((p, i) => {
    const sat = SAT[p.id] || 'healthy'
    const photo = photos[p.id]
    const verdict = verdicts[p.id]
    const cloudy = sky === 'cloudy'
    let status = cloudy ? 'hidden' : sat
    let conf = cloudy ? 32 + ((i * 5) % 10) : 80 + ((i * 3) % 7)
    if (photo && photo.verdict !== 'unclear') {
      if (photo.verdict === 'damage') status = 'stress'
      else status = sat === 'healthy' ? 'healthy' : 'watch'
      conf = Math.round(60 + 35 * (photo.ai?.conf ?? 0.6))
    }
    if (verdict) {
      conf = 95
      status = !verdict.confirmed ? 'healthy' : now - verdict.at >= 120 * HOUR ? 'recovering' : 'stress'
    }
    const series = SERIES[status === 'recovering' ? 'recovering' : sat].map((v, k) => ({
      day: k * 5 - 30,
      value: cloudy && k > 4 ? null : +(v + (((i * 7) % 5) - 2) * 0.006).toFixed(2),
    }))
    const seen = series.filter((s) => s.value != null)
    const peak = Math.max(...seen.map((s) => s.value))
    const drop = Math.round(((peak - seen.at(-1).value) / peak) * 100)

    const openedAt = opened[p.id] ?? (sat === 'stress' ? DETECTED : null)
    let stage = null
    if (verdict) stage = verdict.confirmed ? 'confirmed' : 'rejected'
    else if (openedAt != null) stage = photo ? 'review' : 'photo'
    const age = openedAt == null ? 0 : ((verdict?.at ?? now) - openedAt) / HOUR
    const hoursLeft = stage && !verdict ? SLA_HOURS - age : null

    return { ...p, sat, status, conf, cloud: cloudy ? 74 + ((i * 3) % 15) : 8 + (i % 7), photo, verdict, series, drop, stage, openedAt, age, hoursLeft, overdue: hoursLeft != null && hoursLeft < 0, help: calls[p.id], inbox: inbox[p.id] || [] }
  })
  const byId = Object.fromEntries(plots.map((p) => [p.id, p]))

  const clusters = groups(byId, (p) => p.status === 'stress' && p.conf >= GATE)
  const inCluster = new Set(clusters.flat())
  const atRisk = new Set(clusters.flat().flatMap(neighbours).filter((id) => !inCluster.has(id)))

  const decided = plots.filter((p) => p.verdict)
  const confirmed = decided.filter((p) => p.verdict.confirmed).length

  // How often the officer agreed with the AI, photo by photo.
  let judged = 0
  let agreed = 0
  for (const photo of allPhotos) {
    if (!photo.ai || photo.verdict === 'unclear') continue
    const fix = corrections[photo.id]
    const v = photos[photo.plot]?.id === photo.id ? verdicts[photo.plot] : null
    if (fix) {
      judged++
      agreed += fix.label === photo.ai.label ? 1 : 0
    } else if (v) {
      judged++
      agreed += v.confirmed === (photo.verdict === 'damage') ? 1 : 0
    }
  }

  return {
    log, sky, wind, lots, grades, given, bookings, expenses, claims, sightings, sms, tasks, corrections, allPhotos,
    now, epoch, plots, byId, clusters, inCluster, atRisk, users,
    scout: smartScout(byId),
    trust: { decided: decided.length, confirmed, rejected: decided.length - confirmed, precision: decided.length ? Math.round((confirmed / decided.length) * 100) : null },
    agreement: { judged, agreed, rate: judged ? Math.round((agreed / judged) * 100) : null },
  }
}

function groups(byId, test) {
  const seen = new Set()
  const out = []
  for (const p of PLOTS) {
    if (seen.has(p.id) || !test(byId[p.id])) continue
    const stack = [p.id]
    const group = []
    seen.add(p.id)
    while (stack.length) {
      const id = stack.pop()
      group.push(id)
      for (const n of neighbours(id))
        if (!seen.has(n) && test(byId[n])) {
          seen.add(n)
          stack.push(n)
        }
    }
    if (group.length > 1) out.push(group.sort())
  }
  return out
}

// Which single photo would tell us the most about the village?
// uncertainty = 4p(1-p); reach = 1 + sum of neighbours' stress likelihood.
function smartScout(byId) {
  const likely = (p) => (p.verdict ? (p.verdict.confirmed ? 1 : 0) : p.photo && p.photo.verdict !== 'unclear' ? (p.photo.verdict === 'damage' ? 0.95 : 0.1) : PRIOR[p.sat])
  return Object.values(byId)
    .filter((p) => !p.verdict && (!p.photo || p.photo.verdict === 'unclear') && (p.status === 'hidden' || p.status === 'stress' || p.status === 'watch'))
    .map((p) => {
      const q = likely(p)
      const uncertainty = 4 * q * (1 - q)
      const reach = 1 + neighbours(p.id).reduce((s, n) => s + likely(byId[n]), 0)
      return { id: p.id, q, uncertainty, reach, score: +(uncertainty * reach).toFixed(2) }
    })
    .sort((a, b) => b.score - a.score || b.q - a.q)
    .slice(0, 3)
}

// Spread outlook: a transparent rule of thumb, not a validated epidemiology model.
// wind.from is the compass direction the wind blows from, in degrees.
export function spread(village, wind) {
  const sources = village.plots.filter((p) => p.status === 'stress')
  const to = ((wind.from + 180) * Math.PI) / 180
  const wx = Math.sin(to)
  const wy = -Math.cos(to) // map rows grow southwards
  return Object.fromEntries(
    village.plots
      .filter((p) => p.status !== 'stress' && !p.verdict?.confirmed)
      .map((p) => {
        let safe = 1
        for (const s of sources) {
          const dx = p.col - s.col
          const dy = p.row - s.row
          const dist = Math.hypot(dx, dy)
          const along = (dx * wx + dy * wy) / dist
          const chance = 0.3 * Math.exp(-(dist - 1)) * (p.crop === s.crop ? 1 : 0.25) * (1 + 0.6 * along * Math.min(wind.speed / 15, 1)) * (wind.humidity >= 80 ? 1.3 : 1)
          safe *= 1 - Math.min(0.9, Math.max(0, chance))
        }
        return [p.id, Math.round((1 - safe) * 100)]
      }),
  )
}

export const DEFAULT_MONEY = { maizeYield: 5, paddyYield: 5.5, maizePrice: 2410, paddyPrice: 2441, loss: 25, saved: 40, fee: 60 }

// value at risk = area x yield(t/ha) x 10 quintal/t x price per quintal x loss share
export function money(village, a) {
  const exposed = village.plots.filter((p) => p.status === 'stress' || village.atRisk.has(p.id))
  const atRisk = exposed.reduce((s, p) => s + p.area * (p.crop === 'Maize' ? a.maizeYield * a.maizePrice : a.paddyYield * a.paddyPrice) * 10 * (a.loss / 100), 0)
  const saved = atRisk * (a.saved / 100)
  const cost = PLOTS.length * a.fee
  return { plots: exposed.length, atRisk, saved, cost, ratio: cost ? saved / cost : 0 }
}

export const simDate = (ms, time = true, locale = 'en-IN') =>
  new Date(ms).toLocaleString(locale, { timeZone: 'Asia/Kolkata', day: 'numeric', month: 'short', ...(time && { hour: '2-digit', minute: '2-digit' }) })

export const phoneOf = (plotId) => `90000000${String(PLOTS.findIndex((p) => p.id === plotId) + 1).padStart(2, '0')}`
export const plotOfPhone = (phone) => {
  const digits = String(phone || '').replace(/\D/g, '').slice(-10)
  return Object.keys(PLOT_BY_ID).find((id) => phoneOf(id) === digits) || null
}

// Fingerprint of a plot's field records. A buyer recomputes it to see nothing changed.
const EVIDENCE = ['help', 'photo', 'verdict', 'correct', 'grade', 'water', 'claim']
export function fingerprint(log, plot, beforeId) {
  const end = beforeId ? log.findIndex((e) => e.id === beforeId) : log.length
  return sha256(log.slice(0, end < 0 ? log.length : end).filter((e) => e.plot === plot && EVIDENCE.includes(e.type)).map((e) => e.hash).join('|')).slice(0, 16)
}
