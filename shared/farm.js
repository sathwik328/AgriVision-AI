// Farm arithmetic used by the app, the SMS line and the server. Every number can be traced to its inputs.

export const SOWN_DAYS = 54 // days after sowing on the replay date
export const PLACE = { lat: 17.97, lon: 79.59, name: 'Warangal' }
export const ACRES_PER_HA = 2.471

// Crop coefficients by growth stage, rounded from FAO-56.
export function stage(crop, days) {
  if (crop === 'Paddy') return days < 30 ? ['early', 1.05] : days < 90 ? ['flowering', 1.2] : ['ripening', 0.9]
  return days < 20 ? ['seedling', 0.3] : days < 50 ? ['growing', 0.75] : days < 90 ? ['tasselling', 1.2] : ['ripening', 0.6]
}

export function sampleWeather(wet) {
  const et0 = wet ? [4.8, 4.6, 4.2, 2.8, 3.1, 3.5] : [5.2, 5.4, 5.1, 5.0, 4.8, 4.6]
  const rain = wet ? [0, 0, 1, 18, 12, 5] : [0, 0, 1, 0, 0, 2]
  const hours = Array.from({ length: 48 }, (_, i) => {
    const h = i % 24
    const day = Math.max(0, Math.sin(((h - 6) / 24) * Math.PI * 2))
    return { h, temp: Math.round(24 + day * 10), wind: Math.round(6 + day * 12 + (wet ? 4 : 0)), rain: wet ? 55 + (i % 4) * 10 : h > 17 && i > 24 ? 40 : 10 }
  })
  return { past: et0.slice(0, 3).map((e, i) => ({ et0: e, rain: rain[i] })), next: et0.slice(3).map((e, i) => ({ et0: e, rain: rain[i + 3] })), hours, live: false, wet }
}

export async function fetchWeather() {
  const url = `https://api.open-meteo.com/v1/forecast?latitude=${PLACE.lat}&longitude=${PLACE.lon}&daily=et0_fao_evapotranspiration,precipitation_sum&hourly=temperature_2m,wind_speed_10m,precipitation_probability&current=relative_humidity_2m,wind_speed_10m,wind_direction_10m&past_days=3&forecast_days=3&timezone=Asia%2FKolkata`
  const r = await fetch(url, { signal: AbortSignal.timeout(7000) })
  if (!r.ok) throw new Error(`weather ${r.status}`)
  const j = await r.json()
  const day = j.daily.time.map((_, i) => ({ et0: j.daily.et0_fao_evapotranspiration[i], rain: j.daily.precipitation_sum[i] }))
  const hours = j.hourly.time.slice(72, 120).map((t, i) => ({ h: +t.slice(11, 13), temp: Math.round(j.hourly.temperature_2m[72 + i]), wind: Math.round(j.hourly.wind_speed_10m[72 + i]), rain: j.hourly.precipitation_probability[72 + i] }))
  const c = j.current
  return { past: day.slice(0, 3), next: day.slice(3), hours, live: true, wind: { from: c.wind_direction_10m, speed: c.wind_speed_10m, humidity: c.relative_humidity_2m }, at: Date.now() }
}

// Soil deficit = crop water use (ET0 x Kc) - rain over 3 days - water already given.
export function waterPlan(plot, weather, givenMm = 0, pumpLpm = 600) {
  const [name, kc] = stage(plot.crop, SOWN_DAYS)
  const used = weather.past.reduce((s, d) => s + d.et0 * kc, 0)
  const rain = weather.past.reduce((s, d) => s + d.rain * 0.8, 0)
  const deficit = Math.max(0, used - rain - givenMm)
  const coming = weather.next.slice(0, 2).reduce((s, d) => s + d.rain * 0.8, 0)
  const trigger = plot.crop === 'Paddy' ? 12 : 10
  const action = deficit < trigger ? 'none' : coming >= deficit * 0.7 ? 'wait' : 'water'
  const litres = Math.round(deficit * plot.area * 10000) // 1 mm on 1 ha = 10,000 L
  return { stage: name, kc, used: +used.toFixed(1), rain: +rain.toFixed(1), deficit: +deficit.toFixed(1), coming: +coming.toFixed(1), action, litres, pumpLpm, hours: +(litres / (pumpLpm * 60)).toFixed(1) }
}

export const goodToSpray = (x) => x.h >= 6 && x.h <= 18 && x.wind < 15 && x.rain < 30 && x.temp < 34

// First run of at least two good hours in the next 48.
export function sprayWindow(hours) {
  for (let i = 0; i < hours.length - 1; i++) {
    if (!goodToSpray(hours[i]) || !goodToSpray(hours[i + 1])) continue
    let j = i + 1
    while (j + 1 < hours.length && goodToSpray(hours[j + 1])) j++
    return { day: i < 24 ? 0 : 1, from: hours[i].h, to: (hours[j].h + 1) % 24 }
  }
  return null
}

export const hourLabel = (h) => `${h % 12 || 12} ${h < 12 || h === 24 ? 'AM' : 'PM'}`

// Minimum support price, Kharif marketing season 2026-27 (PIB, 13 May 2026), rupees per quintal.
export const MSP = { Maize: 2410, Paddy: 2441 }
export const YIELD = { Maize: 5, Paddy: 5.5 } // assumed tonnes per hectare

// Sell now or store? Storage rent, weight loss and interest on the money all count.
export function holdOrSell({ qtl, price, later, months, rent }) {
  const now = qtl * price
  const kept = qtl * (1 - 0.01 * months)
  const hold = kept * later - qtl * rent * months - now * 0.01 * months
  return { now: Math.round(now), hold: Math.round(hold), gain: Math.round(hold - now) }
}

// District general recommendation for Warangal, kg per hectare (ICAR, soil-health-card data 2023-25).
export const NPK = { Paddy: { n: 85, p: 50, k: 20 }, Maize: { n: 120, p: 60, k: 50 } }
export const BAG = { urea: 45, dap: 50, mop: 50 }
export const PRICE = { urea: 266.5, dap: 1350, mop: 1700 } // rupees per bag; shop prices vary

// DAP supplies all the phosphorus and part of the nitrogen; urea makes up the rest; MOP supplies potash.
export function fertiliser(crop, acres, price = PRICE) {
  const need = NPK[crop]
  const ha = acres / ACRES_PER_HA
  const dap = (need.p * ha) / 0.46
  const urea = Math.max(0, need.n * ha - dap * 0.18) / 0.46
  const mop = (need.k * ha) / 0.6
  const kg = { urea, dap, mop }
  const rows = Object.entries(kg).map(([k, v]) => ({ key: k, kg: Math.round(v), bags: +(v / BAG[k]).toFixed(1), cost: Math.round((v / BAG[k]) * price[k]) }))
  const splits =
    crop === 'Paddy'
      ? [{ when: 'planting', day: 0, dap: 1, mop: 0.5, urea: 1 / 3 }, { when: 'tillering', day: 22, dap: 0, mop: 0, urea: 1 / 3 }, { when: 'panicle', day: 48, dap: 0, mop: 0.5, urea: 1 / 3 }]
      : [{ when: 'sowing', day: 0, dap: 1, mop: 1, urea: 1 / 3 }, { when: 'knee', day: 30, dap: 0, mop: 0, urea: 1 / 3 }, { when: 'tassel', day: 52, dap: 0, mop: 0, urea: 1 / 3 }]
  return {
    rows,
    total: rows.reduce((s, r) => s + r.cost, 0),
    splits: splits.map((s) => ({ when: s.when, day: s.day, urea: Math.round(urea * s.urea), dap: Math.round(dap * s.dap), mop: Math.round(mop * s.mop) })),
  }
}

// Field work by days after sowing (maize) or transplanting (paddy).
export const CALENDAR = {
  Maize: [
    { id: 'm-weed1', day: 18, key: 'task.weed' },
    { id: 'm-faw', day: 25, key: 'task.armyworm' },
    { id: 'm-n1', day: 30, key: 'task.urea1' },
    { id: 'm-n2', day: 52, key: 'task.urea2' },
    { id: 'm-water', day: 60, key: 'task.silkWater' },
    { id: 'm-harvest', day: 105, key: 'task.harvestMaize' },
    { id: 'm-dry', day: 108, key: 'task.dry' },
  ],
  Paddy: [
    { id: 'p-gap', day: 8, key: 'task.gapFill' },
    { id: 'p-weed', day: 18, key: 'task.weed' },
    { id: 'p-n1', day: 22, key: 'task.urea1' },
    { id: 'p-n2', day: 48, key: 'task.urea2' },
    { id: 'p-blast', day: 58, key: 'task.blast' },
    { id: 'p-drain', day: 100, key: 'task.drain' },
    { id: 'p-harvest', day: 112, key: 'task.harvestPaddy' },
    { id: 'p-dry', day: 115, key: 'task.dry' },
  ],
}

export function calendar(crop, sownAt, done = {}, now = Date.now()) {
  return CALENDAR[crop].map((task) => {
    const at = sownAt + task.day * 86400000
    return { ...task, at, done: !!done[task.id], late: !done[task.id] && now > at + 3 * 86400000, soon: !done[task.id] && at - now < 7 * 86400000 && now <= at + 3 * 86400000 }
  })
}

// An .ics file, so reminders live in the phone's own calendar and ring without internet.
export function ics(tasks, title) {
  const day = (ms) => new Date(ms + 5.5 * 3600000).toISOString().slice(0, 10).replace(/-/g, '')
  const clean = (s) => String(s).replace(/[\\;,]/g, (c) => `\\${c}`).replace(/\n/g, '\\n')
  const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15) + 'Z'
  return [
    'BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//AgriVision AI//EN', 'CALSCALE:GREGORIAN',
    ...tasks.flatMap((t) => ['BEGIN:VEVENT', `UID:${t.id}@agrivision`, `DTSTAMP:${stamp}`, `DTSTART;VALUE=DATE:${day(t.at)}`, `SUMMARY:${clean(title(t))}`, 'BEGIN:VALARM', 'ACTION:DISPLAY', 'TRIGGER:PT7H', `DESCRIPTION:${clean(title(t))}`, 'END:VALARM', 'END:VEVENT']),
    'END:VCALENDAR', '',
  ].join('\r\n')
}

// Telangana farmer schemes, checked 29 December 2026. `check` returns yes, no or ask.
export const SCHEMES_CHECKED = '29 December 2026'
export const SCHEMES = [
  { id: 'bharosa', amount: (f) => Math.round(f.acres * 12000), check: (f) => (f.owns ? 'yes' : 'no'), url: 'https://rythubharosa.telangana.gov.in' },
  { id: 'pmkisan', amount: () => 6000, check: (f) => (!f.owns ? 'no' : f.taxpayer ? 'no' : 'yes'), url: 'https://pmkisan.gov.in' },
  { id: 'bima', amount: () => 500000, check: (f) => (f.age >= 18 && f.age <= 59 ? 'ask' : 'no') },
  { id: 'kcc', check: () => 'yes', url: 'https://www.myscheme.gov.in/schemes/kcc' },
  { id: 'pmfby', check: () => 'soon', url: 'https://pmfby.gov.in' },
  { id: 'kmy', amount: () => 36000, check: (f) => (f.age >= 18 && f.age <= 40 && f.acres <= 5 && !f.taxpayer ? 'yes' : 'no'), url: 'https://pmkmy.gov.in' },
  { id: 'soil', check: () => 'yes', url: 'https://soilhealth.dac.gov.in' },
]

export const HELPLINES = [
  { id: 'kcc', phone: '18001801551' }, // Kisan Call Centre
  { id: 'pmfby', phone: '14447' }, // crop insurance helpline
  { id: 'emergency', phone: '112' },
]
