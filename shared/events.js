// What can happen, who may do it, and the hash chain that makes the record tamper-evident.
// The browser and the server both import this file, so the rules cannot drift apart.
import { sha256 } from './sha256.js'

export const ROLES = ['farmer', 'volunteer', 'officer', 'buyer', 'admin']

// own: a farmer may only write this for their own plot.
export const TYPES = {
  login: { roles: ROLES },
  logout: { roles: ROLES },
  download: { roles: ['officer', 'farmer', 'admin'] },
  help: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  photo: { roles: ['farmer', 'volunteer', 'officer'], own: true, plot: true },
  grade: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  water: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  lot: { roles: ['farmer'], own: true, plot: true },
  deal: { roles: ['farmer'], own: true, plot: true },
  book: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  unbook: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  expense: { roles: ['farmer'], own: true, plot: true },
  task: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  claim: { roles: ['farmer', 'volunteer'], own: true, plot: true },
  guard: { roles: ['farmer', 'volunteer', 'admin'], own: true, plot: true },
  claimSeen: { roles: ['officer', 'admin'], plot: true },
  verdict: { roles: ['officer'], plot: true },
  correct: { roles: ['officer'], plot: true },
  warn: { roles: ['officer', 'admin'], plot: true },
  offer: { roles: ['buyer'], plot: true },
  sms: { roles: ['system', 'farmer', 'admin'], own: true, plot: true },
  sky: { roles: ['admin'] },
  wind: { roles: ['admin'] },
  clock: { roles: ['admin'] },
  reset: { roles: ['admin'] },
  user: { roles: ['admin'] },
}

// Returns null when allowed, otherwise a short reason.
export function forbidden(user, type, plot) {
  const rule = TYPES[type]
  if (!rule) return 'unknown action'
  if (!user || !rule.roles.includes(user.role)) return `your role cannot do "${type}"`
  if (rule.plot && !plot) return 'a plot is required'
  if (rule.own && user.role === 'farmer' && user.plot !== plot) return 'farmers can only act on their own plot'
  return null
}

const TEXT = 600 // longest free text kept
const THUMB = 90_000 // longest inline picture, in characters

// Returns null when the data is acceptable.
export function invalid(type, data = {}) {
  if (data && typeof data !== 'object') return 'data must be an object'
  const d = data || {}
  for (const [k, v] of Object.entries(d)) {
    if (typeof v === 'string' && v.length > (k === 'src' || k === 'heat' ? THUMB : TEXT)) return `${k} is too long`
    if (typeof v === 'number' && !Number.isFinite(v)) return `${k} is not a number`
  }
  if (JSON.stringify(d).length > 2 * THUMB + 20000) return 'record is too large'
  const positive = (k) => typeof d[k] === 'number' && d[k] > 0
  const need = {
    lot: () => positive('qtl') && positive('price') && d.grade,
    offer: () => positive('price') && typeof d.lot === 'string',
    deal: () => typeof d.lot === 'string' && typeof d.offer === 'string',
    water: () => positive('mm') && d.mm < 500,
    expense: () => positive('amount') && typeof d.label === 'string' && d.label,
    sky: () => d.sky === 'clear' || d.sky === 'cloudy',
    clock: () => positive('hours') && d.hours <= 24 * 60,
    warn: () => Array.isArray(d.to),
    verdict: () => typeof d.confirmed === 'boolean',
    correct: () => typeof d.photo === 'string' && typeof d.label === 'string',
    claim: () => typeof d.cause === 'string' && d.percent > 0 && d.percent <= 100,
    book: () => typeof d.machine === 'string' && typeof d.day === 'string',
    user: () => typeof d.id === 'string' && typeof d.name === 'string' && ROLES.includes(d.role),
  }[type]
  return need && !need() ? `missing or invalid details for "${type}"` : null
}

// Keys are sorted before hashing, so storage that reorders them cannot break the chain.
export const stable = (v) =>
  Array.isArray(v)
    ? `[${v.map(stable)}]`
    : v && typeof v === 'object'
      ? `{${Object.keys(v).sort().filter((k) => v[k] !== undefined).map((k) => JSON.stringify(k) + ':' + stable(v[k]))}}`
      : JSON.stringify(v ?? null)

export const hashOf = ({ hash, seq, ...rest }) => sha256(stable(rest))

export const uid = () => Math.random().toString(36).slice(2, 10) + Math.random().toString(36).slice(2, 8)

// Each writer (a device, or the village server) keeps its own chain.
export function verifyChain(list) {
  const last = {}
  for (const e of list) {
    if (hashOf(e) !== e.hash) return { ok: false, bad: e, why: 'changed' }
    if (e.prev !== (last[e.dev] || 'start')) return { ok: false, bad: e, why: 'missing' }
    last[e.dev] = e.hash
  }
  return { ok: true, count: list.length }
}

// What each role is allowed to read. Other people's money, pictures and phone numbers stay private.
export function redact(e, viewer) {
  if (!viewer || viewer.role === 'officer' || viewer.role === 'admin' || viewer.role === 'volunteer') return e
  const mine = viewer.role === 'farmer' && e.plot === viewer.plot
  if (mine) return e
  if (['expense', 'sms', 'claim', 'task', 'login', 'logout', 'download', 'user'].includes(e.type)) return null
  if (viewer.role === 'buyer' && ['help', 'guard'].includes(e.type)) return null
  if (e.data?.src || e.data?.heat) return { ...e, data: { ...e.data, src: undefined, heat: undefined }, redacted: true }
  return e
}
