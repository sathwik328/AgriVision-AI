// Optional real SMS through the free "SMS Gateway for Android" app (sms-gate.app) on any Android phone.
// Set SMS_URL (e.g. http://192.168.1.10:8080), SMS_USER and SMS_PASS, then SMS_POLL=1 to read replies.
const env = () => ({ url: process.env.SMS_URL?.replace(/\/$/, ''), user: process.env.SMS_USER, pass: process.env.SMS_PASS })

export const gatewayConfigured = () => {
  const { url, user, pass } = env()
  return !!(url && user && pass)
}
const auth = () => ({ Authorization: `Basic ${Buffer.from(`${env().user}:${env().pass}`).toString('base64')}` })

export async function sendSms(phone, text, log = () => {}) {
  if (!gatewayConfigured()) return false
  const to = String(phone).replace(/\D/g, '').slice(-10)
  if (to.startsWith('900000000')) return false // demo numbers never leave the server
  try {
    const r = await fetch(`${env().url}/message`, {
      method: 'POST',
      headers: { ...auth(), 'Content-Type': 'application/json' },
      body: JSON.stringify({ textMessage: { text }, phoneNumbers: [`+91${to}`] }),
      signal: AbortSignal.timeout(8000),
    })
    if (!r.ok) log(`sms: gateway answered ${r.status}`)
    return r.ok
  } catch (e) {
    log(`sms: ${e.message}`)
    return false
  }
}

// Webhooks from the phone need HTTPS, so on a local network the server reads the inbox instead.
export function pollInbox(onMessage, log = () => {}, everyMs = 5000) {
  if (!gatewayConfigured() || !process.env.SMS_POLL) return () => {}
  const seen = new Set()
  let primed = false
  const tick = async () => {
    try {
      const r = await fetch(`${env().url}/inbox?limit=20`, { headers: auth(), signal: AbortSignal.timeout(6000) })
      if (!r.ok) return log(`sms: inbox answered ${r.status}`)
      const list = await r.json()
      for (const m of [...list].reverse()) {
        if (seen.has(m.id)) continue
        seen.add(m.id)
        const phone = m.sender || m.phoneNumber
        const text = m.contentPreview ?? m.message ?? m.content
        if (primed && phone && text != null) await onMessage(phone, text)
      }
      primed = true
    } catch (e) {
      log(`sms: ${e.message}`)
    }
  }
  tick()
  const timer = setInterval(tick, everyMs)
  timer.unref?.()
  return () => clearInterval(timer)
}
