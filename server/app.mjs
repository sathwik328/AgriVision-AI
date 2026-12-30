// HTTP API, live stream, SMS webhook, public passport page and static files. Node built-ins only.
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import zlib from 'node:zlib'
import { createHmac, timingSafeEqual } from 'node:crypto'
import { checkPin, hashPin, openStore } from './store.mjs'
import { passportPage } from './passport.mjs'
import { gatewayConfigured, sendSms } from './sms.mjs'
import { forbidden, invalid, redact, ROLES, uid } from '../shared/events.js'
import { derive, fingerprint, phoneOf } from '../shared/engine.js'
import { PLOT_BY_ID } from '../shared/plots.js'
import { fetchWeather, sampleWeather } from '../shared/farm.js'
import { converse } from '../shared/bot.js'

const SESSION_HOURS = 12
const MAX_BODY = 400_000
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.woff': 'font/woff', '.bin': 'application/octet-stream', '.txt': 'text/plain; charset=utf-8', '.wasm': 'application/wasm' }
const GZIP = new Set(['.html', '.js', '.css', '.json', '.svg', '.bin', '.webmanifest', '.txt'])

export function lanUrls(port) {
  return Object.values(os.networkInterfaces())
    .flat()
    .filter((i) => i && i.family === 'IPv4' && !i.internal)
    .map((i) => `http://${i.address}:${port}`)
}

export function createApp({ dataDir, distDir, port = () => 8787, log = () => {}, liveWeather = true } = {}) {
  const store = openStore(dataDir)
  const clients = new Set()
  const attempts = new Map()
  const zipped = new Map()
  let weather = null

  const village = () => derive(store.events)

  // ---------- sessions ----------
  const sign = (text) => createHmac('sha256', store.secret).update(text).digest('base64url')
  const issue = (u) => {
    const body = Buffer.from(JSON.stringify({ id: u.id, exp: Date.now() + SESSION_HOURS * 3600000 })).toString('base64url')
    return `${body}.${sign(body)}`
  }
  const userOf = (token) => {
    const [body, mac] = String(token || '').split('.')
    if (!body || !mac) return null
    const want = sign(body)
    if (mac.length !== want.length || !timingSafeEqual(Buffer.from(mac), Buffer.from(want))) return null
    try {
      const { id, exp } = JSON.parse(Buffer.from(body, 'base64url'))
      if (exp < Date.now()) return null
      return store.findUser(id) || null
    } catch {
      return null
    }
  }
  const publicUser = (u) => ({ id: u.id, role: u.role, name: u.name, ...(u.plot && { plot: u.plot }) })

  // Five wrong PINs from one address for one account lock it for five minutes.
  function throttled(key) {
    const now = Date.now()
    const hit = attempts.get(key)
    if (hit && now - hit.first > 300_000) attempts.delete(key)
    return (attempts.get(key)?.count || 0) >= 5
  }
  const failed = (key) => {
    const hit = attempts.get(key) || { first: Date.now(), count: 0 }
    hit.count++
    attempts.set(key, hit)
  }

  // ---------- live updates ----------
  function broadcast(event) {
    for (const c of clients) {
      const safe = redact(event, c.user)
      if (safe) c.res.write(`id: ${safe.seq}\ndata: ${JSON.stringify(safe)}\n\n`)
    }
  }
  const record = (item, who) => {
    const e = store.append(item, who)
    broadcast(e)
    return e
  }
  const beat = setInterval(() => clients.forEach((c) => c.res.write(': ping\n\n')), 25_000)
  beat.unref?.()

  // ---------- rules that need the whole village ----------
  function conflicts(item, who) {
    const v = village()
    const d = item.data || {}
    if (item.type === 'offer' || item.type === 'deal') {
      const lot = v.lots.find((l) => l.id === d.lot)
      if (!lot || lot.plot !== item.plot) return 'no such lot'
      if (lot.deal) return 'this lot is already sold'
      if (item.type === 'deal' && !lot.offers.some((o) => o.id === d.offer)) return 'no such offer'
    }
    if (item.type === 'lot' && v.lots.some((l) => l.plot === item.plot && !l.deal)) return 'this plot already has a lot on sale'
    if (item.type === 'book' && v.bookings.some((b) => b.machine === d.machine && b.day === d.day)) return 'that slot is taken'
    if (item.type === 'unbook' && !v.bookings.some((b) => b.id === d.id && b.plot === item.plot)) return 'no such booking'
    if (item.type === 'correct' && !v.allPhotos.some((p) => p.id === d.photo && p.plot === item.plot)) return 'no such photo'
    if (item.type === 'sms' && who.role === 'farmer') return 'use the phone line'
    if (item.type === 'user') return 'create accounts through /api/users'
    return null
  }

  async function weatherNow(sky) {
    if (!liveWeather) return sampleWeather(sky === 'cloudy')
    if (weather && Date.now() - weather.at < 30 * 60_000) return weather
    try {
      weather = await fetchWeather()
      return weather
    } catch {
      return sampleWeather(sky === 'cloudy')
    }
  }

  // Phone line: used by the webhook (a real SMS) and by the in-app simulator.
  async function phoneLine({ phone, text, channel, real }) {
    const v = village()
    const out = converse({ village: v, phone, text, weather: await weatherNow(v.sky), channel })
    if (!out.plot) {
      if (real) await sendSms(phone, out.reply, log)
      return { reply: out.reply, known: false }
    }
    const farmer = { name: PLOT_BY_ID[out.plot].farmer, role: 'farmer' }
    const system = { name: 'AgriVision line', role: 'system' }
    record({ type: 'sms', plot: out.plot, data: { dir: 'in', phone: phoneOf(out.plot), text: String(text).slice(0, 300), channel } }, farmer)
    for (const e of out.events) record(e, farmer)
    record({ type: 'sms', plot: out.plot, data: { dir: 'out', phone: phoneOf(out.plot), text: out.reply, channel, lang: out.lang, real } }, system)
    if (real) await sendSms(phone, out.reply, log)
    return { reply: out.reply, known: true, lang: out.lang }
  }

  // Warnings and officer decisions also go out as real SMS when a gateway is set up.
  async function notifyBySms(e) {
    if (!gatewayConfigured()) return
    const v = village()
    if (e.type === 'warn') {
      for (const id of e.data.to) await sendSms(phoneOf(id), `AgriVision: ${e.actor} warns that crop stress was found near your plot ${id}. Check your leaves today.`, log)
    }
    if (e.type === 'verdict') {
      await sendSms(phoneOf(e.plot), `AgriVision: ${e.actor} ${e.data.confirmed ? 'confirmed stress' : 'found no problem'} on plot ${e.plot}. ${e.data.note || ''}`.trim(), log)
    }
    if (e.type === 'offer') {
      const lot = v.lots.find((l) => l.id === e.data.lot)
      if (lot) await sendSms(phoneOf(lot.plot), `AgriVision: ${e.actor} offers Rs ${e.data.price} per quintal for your ${lot.crop}.`, log)
    }
  }

  // ---------- plumbing ----------
  const send = (res, status, body, headers = {}) => {
    const text = typeof body === 'string' ? body : JSON.stringify(body)
    res.writeHead(status, { 'Content-Type': typeof body === 'string' ? 'text/html; charset=utf-8' : 'application/json', 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-store', ...headers })
    res.end(text)
  }
  const readBody = (req) =>
    new Promise((resolve, reject) => {
      let size = 0
      const parts = []
      req.on('data', (c) => {
        size += c.length
        if (size > MAX_BODY) {
          reject(Object.assign(new Error('too large'), { status: 413 }))
          req.destroy()
        } else parts.push(c)
      })
      req.on('end', () => {
        const raw = Buffer.concat(parts).toString('utf8')
        if (!raw) return resolve({})
        try {
          resolve((req.headers['content-type'] || '').includes('x-www-form-urlencoded') ? Object.fromEntries(new URLSearchParams(raw)) : JSON.parse(raw))
        } catch {
          reject(Object.assign(new Error('not valid JSON'), { status: 400 }))
        }
      })
      req.on('error', reject)
    })
  const bearer = (req, url) => userOf(req.headers.authorization?.replace(/^Bearer /, '') || url.searchParams.get('token'))
  const isPrivate = (ip = '') => /^(::1|::ffff:127\.|127\.|::ffff:10\.|10\.|::ffff:192\.168\.|192\.168\.|::ffff:172\.(1[6-9]|2\d|3[01])\.|172\.(1[6-9]|2\d|3[01])\.)/.test(ip)

  async function api(req, res, url) {
    const route = `${req.method} ${url.pathname}`
    if (route === 'GET /api/health') return send(res, 200, { ok: true, app: 'agrivision', records: store.events.length })
    if (route === 'GET /api/info') return send(res, 200, { urls: lanUrls(port()), smsGateway: gatewayConfigured() })

    // Cross-site pages must not be able to write with a visitor's session.
    if (req.method === 'POST' && url.pathname !== '/api/sms/inbound') {
      const origin = req.headers.origin
      if (origin && new URL(origin).host !== req.headers.host) return send(res, 403, { error: 'cross-site request refused' })
      if (!(req.headers['content-type'] || '').includes('application/json')) return send(res, 415, { error: 'send JSON' })
    }

    if (route === 'POST /api/login') {
      const { role, id, pin } = await readBody(req)
      let key = String(id || '').trim().toLowerCase()
      if (role === 'farmer') key = key.replace(/\D/g, '').slice(-10)
      const lock = `${req.socket.remoteAddress}|${key}`
      if (throttled(lock)) return send(res, 429, { error: 'Too many wrong PINs. Wait five minutes.' })
      const user = store.findUser(key)
      if (!user || user.role !== role || !checkPin(pin, user.pin)) {
        failed(lock)
        return send(res, 401, { error: 'That ID and PIN do not match this role.' })
      }
      attempts.delete(lock)
      record({ type: 'login', plot: user.plot }, user)
      return send(res, 200, { token: issue(user), user: publicUser(user) })
    }

    if (route === 'POST /api/sms/inbound') {
      const secret = process.env.SMS_SECRET
      if (secret ? url.searchParams.get('key') !== secret : !isPrivate(req.socket.remoteAddress)) return send(res, 403, { error: 'refused' })
      const body = await readBody(req)
      // Accepts { from, text } or the Android "SMS Gateway" webhook { event, payload: { phoneNumber | sender, message } }.
      if (body.event && body.event !== 'sms:received') return send(res, 200, { ignored: body.event })
      const phone = body.from || body.payload?.sender || body.payload?.phoneNumber
      const text = body.text ?? body.payload?.message
      if (!phone || text == null) return send(res, 400, { error: 'need a phone number and a message' })
      return send(res, 200, await phoneLine({ phone, text, channel: 'sms', real: true }))
    }

    const user = bearer(req, url)
    if (!user) return send(res, 401, { error: 'Please log in again.' })

    if (route === 'GET /api/events') {
      const since = Number(url.searchParams.get('since') || 0)
      return send(res, 200, { events: store.events.filter((e) => e.seq > since).map((e) => redact(e, user)).filter(Boolean), seq: store.events.at(-1)?.seq || 0 })
    }
    if (route === 'GET /api/stream') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store', Connection: 'keep-alive', 'X-Accel-Buffering': 'no' })
      const client = { res, user }
      const since = Number(req.headers['last-event-id'] || url.searchParams.get('since') || 0)
      res.write('retry: 2000\n\n')
      for (const e of store.events.filter((x) => x.seq > since)) {
        const safe = redact(e, user)
        if (safe) res.write(`id: ${safe.seq}\ndata: ${JSON.stringify(safe)}\n\n`)
      }
      clients.add(client)
      req.on('close', () => clients.delete(client))
      return
    }
    if (route === 'POST /api/events') {
      const { events = [] } = await readBody(req)
      if (!Array.isArray(events) || events.length > 50) return send(res, 400, { error: 'send up to 50 events' })
      const accepted = []
      const rejected = []
      for (const item of events) {
        const id = typeof item?.id === 'string' && item.id.length < 40 ? item.id : uid()
        const old = store.has(id)
        if (old) {
          accepted.push(redact(old, user) || { id })
          continue
        }
        const clean = { id, type: String(item?.type || ''), plot: PLOT_BY_ID[item?.plot] ? item.plot : undefined, data: item?.data }
        const reason = forbidden(user, clean.type, clean.plot) || invalid(clean.type, clean.data) || conflicts(clean, user)
        if (reason) {
          rejected.push({ id, reason })
          continue
        }
        // The server, not the phone, seals a lot's field record.
        if (clean.type === 'lot') clean.data = { ...clean.data, print: fingerprint(village().log, clean.plot) }
        const e = record(clean, user)
        accepted.push(e)
        notifyBySms(e).catch((err) => log(`sms: ${err.message}`))
      }
      return send(res, 200, { accepted, rejected })
    }
    if (route === 'POST /api/phone') {
      // The in-app basic-phone simulator, going through the same code as a real SMS.
      const { plot, text, channel } = await readBody(req)
      if (user.role === 'farmer' && plot !== user.plot) return send(res, 403, { error: 'not your number' })
      if (!['farmer', 'admin', 'volunteer'].includes(user.role) || !PLOT_BY_ID[plot]) return send(res, 403, { error: 'not allowed' })
      return send(res, 200, await phoneLine({ phone: phoneOf(plot), text, channel: channel === 'call' ? 'call' : 'sms', real: false }))
    }
    if (route === 'POST /api/users') {
      if (user.role !== 'admin') return send(res, 403, { error: 'admin only' })
      const { id, name, pin, role } = await readBody(req)
      const key = String(id || '').trim().toLowerCase()
      if (!/^[a-z0-9._-]{3,30}$/.test(key)) return send(res, 400, { error: 'User ID needs 3 to 30 letters or numbers' })
      if (!/^\d{4,12}$/.test(String(pin))) return send(res, 400, { error: 'PIN needs at least 4 digits' })
      if (!ROLES.includes(role) || role === 'farmer' || !String(name || '').trim()) return send(res, 400, { error: 'name and a staff role are required' })
      if (store.findUser(key)) return send(res, 409, { error: 'That user ID is taken' })
      store.addUser({ id: key, role, name: String(name).trim().slice(0, 60), pin: hashPin(pin) })
      record({ type: 'user', data: { id: key, role, name: String(name).trim().slice(0, 60) } }, user)
      return send(res, 200, { ok: true })
    }
    if (route === 'GET /api/chain') {
      const c = store.verify()
      return send(res, 200, { ok: c.ok, count: store.events.length, why: c.why })
    }
    if (route === 'GET /api/verify') {
      const v = village()
      const lot = v.lots.find((l) => l.id === url.searchParams.get('lot'))
      if (!lot) return send(res, 404, { error: 'no such lot' })
      return send(res, 200, { ok: store.verify().ok && fingerprint(v.log, lot.plot, lot.id) === lot.print })
    }
    return send(res, 404, { error: 'no such route' })
  }

  function file(req, res, url) {
    if (req.method !== 'GET' && req.method !== 'HEAD') return send(res, 405, { error: 'method not allowed' })
    let rel
    try {
      rel = decodeURIComponent(url.pathname).replace(/^\/+/, '') || 'index.html'
    } catch {
      return send(res, 400, { error: 'bad path' })
    }
    let full = path.resolve(distDir, rel)
    if (full !== path.resolve(distDir) && !full.startsWith(path.resolve(distDir) + path.sep)) return send(res, 403, { error: 'refused' })
    if (!fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      if (path.extname(rel)) return send(res, 404, { error: 'not found' })
      full = path.join(distDir, 'index.html')
    }
    if (!fs.existsSync(full)) return send(res, 503, '<p>The app is not built yet. Run <code>npm install</code> then <code>npm run build</code>.</p>')
    const ext = path.extname(full)
    let body = fs.readFileSync(full)
    const headers = { 'Content-Type': TYPES[ext] || 'application/octet-stream', 'X-Content-Type-Options': 'nosniff', 'Cache-Control': full.includes(`${path.sep}assets${path.sep}`) ? 'public, max-age=31536000, immutable' : 'no-cache' }
    if (GZIP.has(ext) && /gzip/.test(req.headers['accept-encoding'] || '')) {
      const key = `${full}:${fs.statSync(full).mtimeMs}`
      if (!zipped.has(key)) zipped.set(key, zlib.gzipSync(body))
      body = zipped.get(key)
      headers['Content-Encoding'] = 'gzip'
    }
    res.writeHead(200, headers)
    res.end(req.method === 'HEAD' ? undefined : body)
  }

  async function handler(req, res, next) {
    let url
    try {
      url = new URL(req.url, 'http://x')
    } catch {
      return send(res, 400, { error: 'bad request' })
    }
    try {
      if (url.pathname.startsWith('/api/')) return await api(req, res, url)
      if (url.pathname.startsWith('/verify/')) return send(res, 200, passportPage(village(), store, url.pathname.slice(8)))
      if (next) return next()
      return file(req, res, url)
    } catch (e) {
      log(`error: ${e.stack || e.message}`)
      if (!res.headersSent) send(res, e.status || 500, { error: e.status ? e.message : 'something went wrong on the server' })
      else res.end()
    }
  }
  handler.store = store
  handler.close = () => {
    clearInterval(beat)
    clients.forEach((c) => c.res.end())
    clients.clear()
  }
  return handler
}
