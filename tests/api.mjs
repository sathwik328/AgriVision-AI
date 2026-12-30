// Server rules: logins, who may do what, the sealed record and the SMS door.   npm test
import assert from 'node:assert/strict'
import http from 'node:http'
import { mkdtempSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createApp } from '../server/app.mjs'

const dir = mkdtempSync(path.join(os.tmpdir(), 'agv-'))
const app = createApp({ dataDir: dir, distDir: path.join(dir, 'dist'), liveWeather: false })
const server = http.createServer(app)
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${server.address().port}`
let passed = 0

async function call(url, { body, token, headers = {} } = {}) {
  const r = await fetch(base + url, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { ...(body !== undefined && { 'Content-Type': 'application/json' }), ...(token && { Authorization: `Bearer ${token}` }), ...headers },
    body: body === undefined ? undefined : typeof body === 'string' ? body : JSON.stringify(body),
  })
  const text = await r.text()
  let json
  try {
    json = JSON.parse(text)
  } catch {
    json = text
  }
  return { status: r.status, json }
}
async function check(name, fn) {
  await fn()
  passed++
  console.log('ok ', name)
}
const login = async (role, id, pin) => (await call('/api/login', { body: { role, id, pin } })).json.token
const send = async (token, type, plot, data) => (await call('/api/events', { token, body: { events: [{ id: `t${Math.random().toString(36).slice(2)}`, type, plot, data }] } })).json

await check('health', async () => assert.equal((await call('/api/health')).json.app, 'agrivision'))
await check('wrong PIN is refused', async () => assert.equal((await call('/api/login', { body: { role: 'officer', id: 'officer', pin: '0000' } })).status, 401))
await check('records need a login', async () => assert.equal((await call('/api/events')).status, 401))

const farmer = await login('farmer', '9000000006', '1111')
const officer = await login('officer', 'officer', '3333')
const buyer = await login('buyer', 'buyer', '5555')
const admin = await login('admin', 'admin', '4444')
await check('every demo role can log in', async () => assert.ok(farmer && officer && buyer && admin && (await login('volunteer', 'volunteer', '2222'))))

await check('a farmer cannot write for another plot', async () => assert.equal((await send(farmer, 'help', 'P-101', {})).rejected.length, 1))
await check('a farmer cannot act as officer', async () => assert.equal((await send(farmer, 'verdict', 'P-106', { confirmed: true })).rejected.length, 1))
await check('bad values are refused', async () => assert.equal((await send(farmer, 'expense', 'P-106', { label: 'x', amount: -5 })).rejected.length, 1))

let lot
await check('list, offer, accept', async () => {
  lot = (await send(farmer, 'lot', 'P-106', { qtl: 10, price: 2400, grade: 'FAQ' })).accepted[0]
  assert.ok(lot.data.print, 'server seals the lot')
  const offer = (await send(buyer, 'offer', 'P-106', { lot: lot.id, price: 2500 })).accepted[0]
  assert.equal((await send(farmer, 'deal', 'P-106', { lot: lot.id, offer: offer.id })).accepted.length, 1)
})
await check('the passport checks out', async () => {
  assert.equal((await call(`/api/verify?lot=${lot.id}`, { token: buyer })).json.ok, true)
  const page = await call(`/verify/${lot.id}`)
  assert.equal(page.status, 200)
  assert.match(page.json, /P-106/)
})
await check('officer decision reaches the farmer', async () => {
  assert.equal((await send(officer, 'verdict', 'P-106', { confirmed: true, note: 'Spray this evening' })).accepted.length, 1)
  const mine = (await call('/api/events', { token: farmer })).json.events
  assert.ok(mine.some((e) => e.type === 'verdict' && e.data.note === 'Spray this evening'))
})
await check('private records stay private', async () => {
  await send(farmer, 'expense', 'P-106', { label: 'Urea', amount: 800 })
  const seen = (await call('/api/events', { token: buyer })).json.events
  assert.ok(!seen.some((e) => ['expense', 'login', 'sms'].includes(e.type)))
})
await check('a text message gets an answer and files a damage report', async () => {
  const out = await call('/api/sms/inbound', { body: { from: '+919000000006', text: '63' } })
  assert.equal(out.status, 200)
  assert.ok(out.json.reply.length > 10)
  assert.ok((await call('/api/events', { token: officer })).json.events.some((e) => e.type === 'claim' && e.plot === 'P-106'))
})
await check('the gateway webhook format is understood', async () => {
  const out = await call('/api/sms/inbound', { body: { event: 'sms:received', payload: { sender: '9000000007', message: '1' } } })
  assert.equal(out.json.known, true)
})
await check('cross-site writes are refused', async () =>
  assert.equal((await call('/api/events', { token: farmer, body: { events: [] }, headers: { Origin: 'http://evil.example' } })).status, 403))
await check('admin adds a person who can then log in', async () => {
  assert.equal((await call('/api/users', { token: admin, body: { id: 'vol.two', name: 'Second Volunteer', pin: '7777', role: 'volunteer' } })).status, 200)
  assert.ok(await login('volunteer', 'vol.two', '7777'))
})
await check('the sealed record is intact', async () => assert.equal((await call('/api/chain', { token: admin })).json.ok, true))
await check('a changed record is caught', async () => {
  const victim = app.store.events.find((e) => e.type === 'expense')
  victim.data.amount = 8
  assert.equal((await call('/api/chain', { token: admin })).json.ok, false)
  victim.data.amount = 800
})
await check('files outside the app are not served', async () => assert.notEqual((await call('/..%2f..%2fetc%2fpasswd')).status, 200))
await check('five wrong PINs lock that login', async () => {
  for (let i = 0; i < 5; i++) await call('/api/login', { body: { role: 'buyer', id: 'buyer', pin: '1' } })
  assert.equal((await call('/api/login', { body: { role: 'buyer', id: 'buyer', pin: '5555' } })).status, 429)
})

console.log(`\n${passed} server checks passed`)
app.close()
server.closeAllConnections()
server.close()
rmSync(dir, { recursive: true, force: true })
