#!/usr/bin/env node
// AgriVision village server.  Run:  node server/server.mjs   (no npm install needed)
import http from 'node:http'
import path from 'node:path'
import { exec } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { createApp, lanUrls } from './app.mjs'
import { gatewayConfigured, pollInbox } from './sms.mjs'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
let port = Number(process.env.PORT || 8787)
const log = (m) => console.log(`${new Date().toISOString().slice(11, 19)} ${m}`)
const app = createApp({ dataDir: process.env.DATA_DIR || path.join(root, 'data'), distDir: path.join(root, 'dist'), port: () => port, log })
const server = http.createServer(app)

server.on('error', (e) => {
  if (e.code === 'EADDRINUSE' && !process.env.PORT && port < 8800) return server.listen(++port, '0.0.0.0')
  console.error(e.message)
  process.exit(1)
})
server.listen(port, '0.0.0.0', () => {
  console.log('\n  AgriVision village server is running\n')
  if (process.argv.includes('--open')) exec(`${process.platform === 'win32' ? 'start ""' : process.platform === 'darwin' ? 'open' : 'xdg-open'} http://localhost:${port}`)
  console.log(`  On this computer:   http://localhost:${port}`)
  for (const url of lanUrls(port)) console.log(`  On the same Wi-Fi:  ${url}`)
  console.log(`\n  Records: ${app.store.events.length} (chain ${app.store.verify().ok ? 'intact' : 'BROKEN'})`)
  console.log('  Demo PINs: farmer 1111, volunteer 2222, officer 3333, admin 4444, buyer 5555')
  console.log(`  Real SMS: ${gatewayConfigured() ? 'gateway set up' : 'off (see README)'}\n`)
  pollInbox((phone, text) => fetch(`http://127.0.0.1:${port}/api/sms/inbound${process.env.SMS_SECRET ? `?key=${process.env.SMS_SECRET}` : ''}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ from: phone, text }) }), log)
})
for (const signal of ['SIGINT', 'SIGTERM'])
  process.on(signal, () => {
    app.close()
    server.close(() => process.exit(0))
    setTimeout(() => process.exit(0), 500).unref()
  })
