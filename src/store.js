// One data layer, two homes. With the village server: shared records, real logins, live updates.
// Without it (the single HTML file): the same records kept in this browser, synced across tabs.
import { useSyncExternalStore, useMemo, useEffect, useState } from 'react'
import { derive, fingerprint, phoneOf, simDate } from '../shared/engine.js'
import { forbidden, invalid, hashOf, uid, verifyChain } from '../shared/events.js'
import { converse } from '../shared/bot.js'
import { PLOTS } from '../shared/plots.js'
import { sha256 } from '../shared/sha256.js'
import { sampleWeather } from '../shared/farm.js'

const KEY = { events: 'agv4.events', device: 'agv4.device', session: 'agv4.session', outbox: 'agv4.outbox' }
const read = (area, key, fallback) => {
  try {
    return JSON.parse(window[area].getItem(key)) ?? fallback
  } catch {
    return fallback
  }
}
const write = (area, key, value) => {
  try {
    value == null ? window[area].removeItem(key) : window[area].setItem(key, JSON.stringify(value))
    return true
  } catch {
    return false // private mode or storage full: keep working in memory
  }
}

export const DEMO_STAFF = [
  { role: 'volunteer', id: 'volunteer', pin: '2222', name: 'Kavitha (Volunteer)' },
  { role: 'officer', id: 'officer', pin: '3333', name: 'Dr. Rao (Demo Officer)' },
  { role: 'buyer', id: 'buyer', pin: '5555', name: 'Suresh Traders (Demo)' },
  { role: 'admin', id: 'admin', pin: '4444', name: 'Team Nakshatra' },
]

const device = read('localStorage', KEY.device) || uid().slice(0, 6)
write('localStorage', KEY.device, device)

let state = { mode: 'checking', events: [], pending: [], user: null, token: null, online: true }
const listeners = new Set()
const set = (patch) => {
  state = { ...state, ...patch }
  listeners.forEach((f) => f())
}
const subscribe = (f) => (listeners.add(f), () => listeners.delete(f))

// ---------- server ----------
let stream = null
const api = async (path, body, token = state.token) => {
  const r = await fetch(`./api/${path}`, {
    method: body ? 'POST' : 'GET',
    headers: { ...(token && { Authorization: `Bearer ${token}` }), ...(body && { 'Content-Type': 'application/json' }) },
    body: body && JSON.stringify(body),
    signal: AbortSignal.timeout(12000),
  })
  const json = await r.json().catch(() => ({}))
  if (!r.ok) throw Object.assign(new Error(json.error || `error ${r.status}`), { status: r.status })
  return json
}

function merge(incoming) {
  if (!incoming.length) return
  const have = new Set(state.events.map((e) => e.id))
  const fresh = incoming.filter((e) => !have.has(e.id))
  if (!fresh.length) return
  const events = [...state.events, ...fresh].sort((a, b) => (a.seq || 0) - (b.seq || 0))
  const done = new Set(events.map((e) => e.id))
  set({ events, pending: state.pending.filter((p) => !done.has(p.id)) })
}

async function openStream() {
  stream?.close()
  try {
    const { events } = await api('events')
    set({ events, online: true })
  } catch (e) {
    if (e.status === 401) return logout()
    set({ online: false })
  }
  const since = state.events.at(-1)?.seq || 0
  stream = new EventSource(`./api/stream?token=${encodeURIComponent(state.token)}&since=${since}`)
  stream.onopen = () => set({ online: true })
  stream.onerror = () => set({ online: false })
  stream.onmessage = (m) => {
    const e = JSON.parse(m.data)
    if (e.type === 'reset') set({ events: [] })
    merge([e])
  }
}

// Writes made while the network is away wait on the device and go out later.
let flushing = false
async function flush() {
  if (flushing || state.mode !== 'server' || !state.token || !state.pending.length) return
  flushing = true
  try {
    const batch = state.pending.slice(0, 50)
    const { accepted, rejected } = await api('events', { events: batch.map(({ id, type, plot, data }) => ({ id, type, plot, data })) })
    const gone = new Set([...rejected.map((r) => r.id), ...accepted.map((e) => e.id)])
    set({ pending: state.pending.filter((p) => !gone.has(p.id)), online: true })
    write('localStorage', KEY.outbox, { user: state.user.id, items: state.pending })
    merge(accepted.filter((e) => e.seq))
    rejected.forEach((r) => toast(r.reason, 'bad'))
  } catch (e) {
    if (e.status === 401) logout()
    else set({ online: false })
  } finally {
    flushing = false
  }
}
setInterval(flush, 4000)

// ---------- start ----------
async function start() {
  const local = window.__SINGLE__ || location.protocol === 'file:' || typeof window.claude?.use === 'function'
  let server = false
  if (!local) {
    try {
      const r = await fetch('./api/health', { signal: AbortSignal.timeout(2000) })
      server = r.ok && (await r.json()).app === 'agrivision'
    } catch {
      server = false
    }
  }
  const session = read('sessionStorage', KEY.session)
  if (server) {
    const mine = session?.token ? session : null
    const out = read('localStorage', KEY.outbox)
    set({ mode: 'server', user: mine?.user || null, token: mine?.token || null, pending: mine && out?.user === mine.user.id ? out.items : [] })
    if (mine) openStream()
  } else {
    set({ mode: 'local', user: session && !session.token ? session.user : null, events: read('localStorage', KEY.events, []) })
    window.addEventListener('storage', (e) => e.key === KEY.events && set({ events: read('localStorage', KEY.events, []) }))
  }
}
start()

// ---------- actions ----------
function appendLocal(type, plot, data, who) {
  const events = read('localStorage', KEY.events, state.events)
  const list = events.length >= state.events.length ? events : state.events
  const mine = list.findLast((e) => e.dev === device)
  const e = { id: uid(), dev: device, at: Date.now(), type, actor: who.name, role: who.role, prev: mine?.hash || 'start', ...(plot && { plot }), ...(data && { data }) }
  e.hash = hashOf(e)
  const next = [...list, e]
  if (!write('localStorage', KEY.events, next)) {
    // Storage is full: drop old pictures, keep every record.
    write('localStorage', KEY.events, next.slice(-400))
  }
  set({ events: next })
  return e
}

export async function append(type, { plot, data } = {}) {
  const user = state.user
  if (!user) return { ok: false, error: 'not logged in' }
  const reason = forbidden(user, type, plot) || invalid(type, data)
  if (reason) {
    toast(reason, 'bad')
    return { ok: false, error: reason }
  }
  if (state.mode === 'server') {
    const item = { id: uid(), type, plot, data, actor: user.name, role: user.role, at: Date.now(), dev: 'pending', hash: uid(), pending: true }
    set({ pending: [...state.pending, item] })
    write('localStorage', KEY.outbox, { user: user.id, items: state.pending })
    await flush()
    const rejected = !state.pending.some((p) => p.id === item.id) && !state.events.some((e) => e.id === item.id)
    return rejected ? { ok: false } : { ok: true, id: item.id }
  }
  if (type === 'lot') data = { ...data, print: fingerprint(state.events, plot) }
  const e = appendLocal(type, plot, data, user)
  return { ok: true, id: e.id }
}

export async function login(role, rawId, pin) {
  let id = String(rawId || '').trim().toLowerCase()
  if (role === 'farmer') id = id.replace(/\D/g, '').slice(-10)
  if (state.mode === 'server') {
    try {
      const { token, user } = await api('login', { role, id, pin }, null)
      set({ user, token, events: [], pending: [] })
      write('sessionStorage', KEY.session, { user, token })
      openStream()
      return { ok: true }
    } catch (e) {
      return { ok: false, error: e.status ? e.message : 'The village server is not reachable.' }
    }
  }
  let user = null
  if (role === 'farmer') {
    const plot = PLOTS.find((p) => phoneOf(p.id) === id)
    if (plot && pin === '1111') user = { id, role, name: plot.farmer, plot: plot.id }
  } else {
    user = DEMO_STAFF.find((s) => s.role === role && s.id === id && s.pin === pin)
    const added = state.events.findLast((e) => e.type === 'user' && e.data.id === id && e.data.role === role)
    if (!user && added && added.data.pin === sha256(`${id}:${pin}`)) user = { id, role, name: added.data.name }
  }
  if (!user) return { ok: false, error: 'That ID and PIN do not match this role.' }
  user = { id: user.id, role: user.role, name: user.name, plot: user.plot }
  set({ user })
  write('sessionStorage', KEY.session, { user })
  await append('login', { plot: user.plot })
  return { ok: true }
}

export function logout() {
  if (state.mode === 'local' && state.user) append('logout', { plot: state.user.plot })
  stream?.close()
  stream = null
  write('sessionStorage', KEY.session, null)
  set({ user: null, token: null, pending: [], events: state.mode === 'server' ? [] : state.events })
}

export async function addUser({ id, name, pin, role }) {
  const key = id.trim().toLowerCase()
  if (!/^[a-z0-9._-]{3,30}$/.test(key)) return { ok: false, error: 'User ID needs 3 to 30 letters or numbers' }
  if (!/^\d{4,12}$/.test(pin)) return { ok: false, error: 'PIN needs at least 4 digits' }
  if (!name.trim()) return { ok: false, error: 'Enter a name' }
  if (state.mode === 'server') {
    try {
      await api('users', { id: key, name, pin, role })
      return { ok: true }
    } catch (e) {
      return { ok: false, error: e.message }
    }
  }
  if (DEMO_STAFF.some((s) => s.id === key) || state.events.some((e) => e.type === 'user' && e.data.id === key)) return { ok: false, error: 'That user ID is taken' }
  return append('user', { data: { id: key, name: name.trim(), role, pin: sha256(`${key}:${pin}`) } })
}

// The basic-phone line. On the server this is the very code a real SMS goes through.
export async function phoneLine(plot, text, channel) {
  if (state.mode === 'server') {
    try {
      return await api('phone', { plot, text, channel })
    } catch (e) {
      return { reply: e.message }
    }
  }
  const village = derive(state.events)
  const out = converse({ village, phone: phoneOf(plot), text, weather: sampleWeather(village.sky === 'cloudy'), channel })
  const farmer = { name: village.byId[plot].farmer, role: 'farmer' }
  appendLocal('sms', plot, { dir: 'in', phone: phoneOf(plot), text: String(text).slice(0, 300), channel }, farmer)
  for (const e of out.events) appendLocal(e.type, e.plot, e.data, farmer)
  appendLocal('sms', plot, { dir: 'out', phone: phoneOf(plot), text: out.reply, channel, lang: out.lang }, { name: 'AgriVision line', role: 'system' })
  return { reply: out.reply, lang: out.lang }
}

export async function checkRecords() {
  if (state.mode === 'server') return api('chain')
  const r = verifyChain(state.events)
  return { ok: r.ok, count: state.events.length, why: r.why }
}
export async function checkLot(lot) {
  if (state.mode === 'server') return (await api(`verify?lot=${encodeURIComponent(lot.id)}`)).ok
  return verifyChain(state.events).ok && fingerprint(derive(state.events).log, lot.plot, lot.id) === lot.print
}
export const serverInfo = () => api('info')

// ---------- short messages ----------
let toasts = []
const toastListeners = new Set()
export function toast(text, tone = 'ok') {
  if (!text) return
  const t = { id: uid(), text, tone }
  toasts = [...toasts.slice(-2), t]
  toastListeners.forEach((f) => f())
  setTimeout(() => {
    toasts = toasts.filter((x) => x !== t)
    toastListeners.forEach((f) => f())
  }, 3600)
}
export const useToasts = () => useSyncExternalStore((f) => (toastListeners.add(f), () => toastListeners.delete(f)), () => toasts)

export function useStore() {
  const s = useSyncExternalStore(subscribe, () => state)
  const [tick, setTick] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setTick((n) => n + 1), 60000)
    return () => clearInterval(t)
  }, [])
  const events = useMemo(() => (s.pending.length ? [...s.events, ...s.pending] : s.events), [s.events, s.pending])
  const village = useMemo(() => derive(events), [events, tick])
  return { mode: s.mode, user: s.user, online: s.online, pending: s.pending.length, events, village }
}

export { simDate }
