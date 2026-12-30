// The village record on disk: one JSON line per event, plus the accounts. No database to install.
import fs from 'node:fs'
import path from 'node:path'
import { randomBytes, scryptSync, timingSafeEqual } from 'node:crypto'
import { PLOTS } from '../shared/plots.js'
import { phoneOf } from '../shared/engine.js'
import { hashOf, uid, verifyChain } from '../shared/events.js'

const STAFF = [
  ['volunteer', '2222', 'volunteer', 'Kavitha (Volunteer)'],
  ['officer', '3333', 'officer', 'Dr. Rao (Demo Officer)'],
  ['admin', '4444', 'admin', 'Team Nakshatra'],
  ['buyer', '5555', 'buyer', 'Suresh Traders (Demo)'],
]

export function hashPin(pin, salt = randomBytes(12).toString('hex')) {
  return `${salt}:${scryptSync(String(pin), salt, 32).toString('hex')}`
}
export function checkPin(pin, stored) {
  const [salt, hex] = String(stored).split(':')
  if (!salt || !hex) return false
  const given = scryptSync(String(pin), salt, 32)
  const want = Buffer.from(hex, 'hex')
  return given.length === want.length && timingSafeEqual(given, want)
}

export function openStore(dir) {
  fs.mkdirSync(dir, { recursive: true })
  const eventsFile = path.join(dir, 'events.jsonl')
  const usersFile = path.join(dir, 'users.json')
  const secretFile = path.join(dir, 'secret.key')

  if (!fs.existsSync(secretFile)) fs.writeFileSync(secretFile, randomBytes(32).toString('hex'), { mode: 0o600 })
  const secret = fs.readFileSync(secretFile, 'utf8').trim()

  let users
  if (fs.existsSync(usersFile)) users = JSON.parse(fs.readFileSync(usersFile, 'utf8'))
  else {
    users = [
      ...PLOTS.map((p) => ({ id: phoneOf(p.id), role: 'farmer', name: p.farmer, plot: p.id, pin: hashPin('1111') })),
      ...STAFF.map(([id, pin, role, name]) => ({ id, role, name, pin: hashPin(pin) })),
    ]
    fs.writeFileSync(usersFile, JSON.stringify(users, null, 1))
  }

  const events = []
  let damaged = 0
  if (fs.existsSync(eventsFile)) {
    for (const line of fs.readFileSync(eventsFile, 'utf8').split('\n')) {
      if (!line.trim()) continue
      try {
        events.push(JSON.parse(line))
      } catch {
        damaged++ // a half-written last line after a power cut
      }
    }
  }
  const ids = new Map(events.map((e) => [e.id, e]))
  let last = events.at(-1)?.hash || 'start'
  let seq = events.at(-1)?.seq || 0

  return {
    dir,
    secret,
    events,
    damaged,
    users: () => users,
    findUser: (id) => users.find((u) => u.id === id),
    addUser(user) {
      users = [...users, user]
      fs.writeFileSync(usersFile, JSON.stringify(users, null, 1))
    },
    has: (id) => ids.get(id),
    // Stamps time, writer and chain link. Callers must have checked permissions first.
    append({ id, type, plot, data }, who) {
      const e = { id: id || uid(), dev: 'server', seq: ++seq, at: Date.now(), type, actor: who.name, role: who.role, prev: last, ...(plot && { plot }), ...(data && { data }) }
      e.hash = hashOf(e)
      last = e.hash
      events.push(e)
      ids.set(e.id, e)
      fs.appendFileSync(eventsFile, JSON.stringify(e) + '\n')
      return e
    },
    verify: () => verifyChain(events),
  }
}
