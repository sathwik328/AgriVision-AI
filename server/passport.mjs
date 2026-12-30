// The page a buyer sees after scanning the QR on a farmer's sacks. Public, and only about that lot.
import { fingerprint, simDate } from '../shared/engine.js'
import { MSP } from '../shared/farm.js'

const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c])

export function passportPage(village, store, lotId) {
  const lot = village.lots.find((l) => l.id === lotId)
  const shell = (body) => `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Crop passport</title><style>body{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f6f6fc;color:#17134a}main{max-width:30rem;margin:auto;padding:1.25rem}h1{font-size:1.9rem;margin:.2rem 0 1rem}dl{display:grid;grid-template-columns:auto 1fr;gap:.45rem 1rem;margin:0}dt{color:#5b5a7a}dd{margin:0;font-weight:600;text-align:right}.ok,.bad{border-radius:8px;padding:.8rem 1rem;margin:1.2rem 0;font-weight:700}.ok{background:#dbeafe;color:#1d4ed8}.bad{background:#fde1e8;color:#a81743}p.small{color:#5b5a7a;font-size:.85rem}</style><main>${body}</main></html>`
  if (!lot) return shell('<h1>No such lot</h1><p>This code does not match any lot on this village server.</p>')
  const p = village.byId[lot.plot]
  const intact = store.verify().ok && fingerprint(village.log, lot.plot, lot.id) === lot.print
  const verdict = p.verdict
  const rows = [
    ['Farmer', p.farmer],
    ['Plot', `${p.id}, ${p.area} ha`],
    ['Crop', lot.crop],
    ['Quantity', `${lot.qtl} quintals`],
    ['Grain check', lot.grade === 'faq' ? 'Meets the quality limit' : 'Below the quality limit'],
    ['Foreign matter', `${lot.foreign}%`],
    ['Moisture', `${lot.moisture}%`],
    ['Asking price', `₹${lot.price} per quintal`],
    ['Government support price', `₹${MSP[lot.crop] ?? '-'} per quintal`],
    ['Field check', verdict ? `${verdict.confirmed ? 'Stress confirmed' : 'No stress'} by ${verdict.by}` : 'No officer visit'],
    ['Listed', simDate(lot.at)],
    ['Status', lot.deal ? `Sold at ₹${lot.deal.price}` : 'On sale'],
  ]
  return shell(`<h1>Crop passport</h1><dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>
<div class="${intact ? 'ok' : 'bad'}">${intact ? 'Records match. Nothing was edited since the lot was listed.' : 'Records do NOT match. Ask the farmer and the officer before buying.'}</div>
<p class="small">Fingerprint ${esc(lot.print)}. The grain check is a phone-photo screening, not a laboratory certificate. Prototype by Team Nakshatra.</p>`)
}
