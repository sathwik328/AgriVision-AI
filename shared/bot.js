// The basic-phone line: the same answers as the app, over SMS or "press 1" calls.
import { translator } from './i18n.js'
import { MSP, hourLabel, sprayWindow, waterPlan } from './farm.js'
import { plotOfPhone } from './engine.js'
import { uid } from './events.js'

export function statusKind(village, p) {
  if (p.verdict?.confirmed && p.status !== 'recovering') return 'verified'
  if (p.status === 'hidden') return 'held'
  if (p.status === 'stress') return village.inCluster.has(p.id) ? 'alert' : 'single'
  return p.status
}

export function answer(topic, village, p, weather, lang) {
  const t = translator(lang)
  if (topic === 'water') {
    const plan = waterPlan(p, weather, village.given[p.id])
    return plan.action === 'water' ? t('ans.water', { mm: plan.deficit, hours: plan.hours }) : t(plan.action === 'wait' ? 'ans.wait' : 'ans.nowater')
  }
  if (topic === 'spray') {
    const w = sprayWindow(weather.hours)
    return w ? t('ans.spray', { when: `${t(w.day ? 'tomorrow' : 'today')} ${hourLabel(w.from)} – ${hourLabel(w.to)}` }) : t('ans.nospray')
  }
  if (topic === 'price') return t('ans.price', { crop: t(`crop.${p.crop}`), msp: MSP[p.crop] })
  if (topic === 'field') {
    const kind = statusKind(village, p)
    return `${t(`msg.${kind}.body`)} ${t(`msg.${kind}.step`)}`
  }
  return t('ask.unknown', { phone: '1800-180-1551' })
}

const TOPICS = {
  water: /water|irrigat|neeru|paani|pani\b|నీరు|నీళ్|నీటి|पानी|सिंचाई/i,
  spray: /spray|medicine|pesticide|mandu|dawa|మందు|పిచికారీ|छिड़क|दवा/i,
  price: /price|rate|sell|msp|dhara|bhav|ధర|రేటు|అమ్మ|भाव|दाम|बेच/i,
  field: /safe|disease|field|crop|leaf|status|polam|khet|సురక్షిత|పొలం|తెగులు|ఆకు|सुरक्षित|रोग|खेत|पत्त/i,
}
export const topicOf = (q) => ['water', 'spray', 'price', 'field'].find((k) => TOPICS[k].test(q)) || null

const CAUSES = { 61: 'hail', 62: 'flood', 63: 'wind', 64: 'pest', 65: 'animal', 66: 'fire' }
const causeMenu = (lang) => {
  const t = translator(lang)
  return `${t('claim.cause')} ${Object.entries(CAUSES).map(([n, c]) => `${n} ${t(`cause.${c}`)}`).join(', ')}.`
}
const DIGITS = { '౦': 0, '౧': 1, '౨': 2, '౩': 3, '౪': 4, '౫': 5, '౬': 6, '०': 0, '१': 1, '२': 2, '३': 3, '४': 4, '५': 5, '६': 6 }

export function langOf(village, plot) {
  return village.sms.findLast((m) => m.plot === plot && m.lang)?.lang || 'te'
}

// Returns the reply, the records to append, and the plot (null if the number is unknown).
export function converse({ village, phone, text, weather, channel = 'sms' }) {
  const plot = plotOfPhone(phone)
  if (!plot) return { plot: null, lang: 'te', reply: translator('te')('sms.unknown'), events: [] }
  const p = village.byId[plot]
  const raw = String(text ?? '').trim().slice(0, 300)
  const key = raw.replace(/[౦-౯०-९]/g, (d) => DIGITS[d] ?? d).toLowerCase()
  let lang = langOf(village, plot)
  const events = []
  const newLang = /^(te|telugu|తెలుగు)$/.test(key) ? 'te' : /^(hi|hindi|हिन्दी|हिंदी)$/.test(key) ? 'hi' : /^(en|english)$/.test(key) ? 'en' : null
  const t = translator(newLang || lang)
  let reply
  if (newLang) {
    lang = newLang
    reply = `${t('sms.lang')} ${t('sms.menu')}`
  } else if (key === '1' || topicOf(raw) === 'field') reply = answer('field', village, p, weather, lang)
  else if (key === '2' || topicOf(raw) === 'water') reply = answer('water', village, p, weather, lang)
  else if (key === '3' || topicOf(raw) === 'spray') reply = answer('spray', village, p, weather, lang)
  else if (key === '4' || topicOf(raw) === 'price') reply = answer('price', village, p, weather, lang)
  else if (key === '5' || /help|sahayam|madad|సహాయం|मदद/i.test(raw)) {
    events.push({ type: 'help', plot, data: { via: channel } })
    reply = t('sms.help')
  } else if (key === '6') reply = causeMenu(lang)
  else if (CAUSES[key]) {
    const ref = `AG-${uid().slice(0, 6).toUpperCase()}`
    events.push({ type: 'claim', plot, data: { cause: CAUSES[key], date: null, percent: 50, note: 'Reported by phone. Ask the farmer for details.', ref, via: channel } })
    reply = t('sms.damage', { ref })
  } else reply = t('sms.menu')
  return { plot, lang, reply, events }
}
