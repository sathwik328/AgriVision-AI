// Grain check by image processing, in the browser. No trained model: it separates
// objects from a plain dark cloth, then sorts them by colour, size and shape.
// Shares are by visible area, which is only a stand-in for share by weight.

export const FAQ = {
  Maize: { foreign: 1, damaged: 1.5, broken: 3, moisture: 14 },
  Paddy: { foreign: 2, damaged: 5, broken: 3, moisture: 17 },
}
export const KIND = {
  good: { label: 'Good grain', color: '#2563eb' },
  broken: { label: 'Broken / small', color: '#f59e0b' },
  damaged: { label: 'Damaged', color: '#e11d48' },
  husk: { label: 'Husk / straw', color: '#c026d3' },
  stone: { label: 'Stones', color: '#06b6d4' },
  dust: { label: 'Dust', color: '#a3a3a3' },
}

const rand = (seed) => () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646
const cache = {}

export function sampleGrain(crop = 'Maize', dirty = false) {
  const key = `${crop}${dirty}`
  if (cache[key]) return cache[key]
  const c = document.createElement('canvas')
  c.width = 640
  c.height = 440
  const g = c.getContext('2d')
  const r = rand(dirty ? 911 : 137)
  g.fillStyle = '#1b2433'
  g.fillRect(0, 0, 640, 440)
  const oval = (x, y, rx, ry, a, fill) => {
    g.fillStyle = fill
    g.beginPath()
    g.ellipse(x, y, rx, ry, a, 0, Math.PI * 2)
    g.fill()
  }
  const paddy = crop === 'Paddy'
  const [rx, ry] = paddy ? [17, 6] : [13, 11]
  const gold = paddy ? '#c9a24a' : '#e8a81c'
  let n = 0
  for (let row = 0; row < 11; row++)
    for (let col = 0; col < 15; col++, n++) {
      const x = 33 + col * 41 + r() * 4 - 2
      const y = 26 + row * 39 + r() * 4 - 2
      const a = paddy ? r() * 1.2 - 0.6 : r() * 3
      if (dirty && n % 23 === 5) oval(x, y, 17, 7, a, '#d9cfb0')
      else if (dirty && n % 41 === 9) oval(x, y, 11, 9, a, '#8d8d92')
      else if (dirty && n % 29 === 3) {
        g.strokeStyle = '#cdbf8a'
        g.lineWidth = 4
        g.beginPath()
        g.moveTo(x - 17, y - 8)
        g.lineTo(x + 17, y + 8)
        g.stroke()
      } else if (n % (dirty ? 27 : 160) === 11) oval(x, y, rx, ry, a, '#6b3f1f')
      else if (n % (dirty ? 13 : 90) === 7) oval(x, y, rx * 0.55, ry * 0.7, a, gold)
      else {
        oval(x, y, rx, ry, a, gold)
        oval(x - 2, y - 2, rx * 0.45, ry * 0.4, a, paddy ? '#d8b663' : '#f4c24a')
      }
      if (dirty && n % 4 === 0) oval(x + 20, y + 19, 2, 2, 0, '#a89878')
    }
  return (cache[key] = c.toDataURL('image/png'))
}

const load = (src) =>
  new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = () => reject(new Error('This file could not be read as an image'))
    img.src = src
  })

function hsv(r, g, b) {
  const max = Math.max(r, g, b)
  const d = max - Math.min(r, g, b)
  let h = 0
  if (d) h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4
  return [(h * 60 + 360) % 360, max ? d / max : 0, max / 255]
}
const median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)] || 0

export async function gradeGrain(src, crop) {
  const img = await load(src)
  const scale = Math.min(1, 640 / Math.max(img.width, img.height))
  const w = Math.max(1, Math.round(img.width * scale))
  const h = Math.max(1, Math.round(img.height * scale))
  const c = document.createElement('canvas')
  c.width = w
  c.height = h
  const g = c.getContext('2d', { willReadFrequently: true })
  g.drawImage(img, 0, 0, w, h)
  const d = g.getImageData(0, 0, w, h).data

  // the cloth colour is read from the picture's border
  const edge = [[], [], []]
  for (let x = 0; x < w; x += 3)
    for (const y of [1, h - 2]) edge.forEach((list, k) => list.push(d[(y * w + x) * 4 + k]))
  for (let y = 0; y < h; y += 3)
    for (const x of [1, w - 2]) edge.forEach((list, k) => list.push(d[(y * w + x) * 4 + k]))
  const bg = edge.map(median)

  const fg = new Uint8Array(w * h)
  let filled = 0
  for (let i = 0; i < w * h; i++) {
    const dist = Math.hypot(d[i * 4] - bg[0], d[i * 4 + 1] - bg[1], d[i * 4 + 2] - bg[2])
    if (dist > 60) {
      fg[i] = 1
      filled++
    }
  }

  const blobs = []
  const stack = []
  for (let start = 0; start < w * h; start++) {
    if (!fg[start]) continue
    fg[start] = 0
    stack.push(start)
    const b = { n: 0, x: 0, y: 0, xx: 0, yy: 0, xy: 0, r: 0, g: 0, b: 0, x0: w, y0: h, x1: 0, y1: 0 }
    while (stack.length) {
      const i = stack.pop()
      const x = i % w
      const y = (i / w) | 0
      b.n++
      b.x += x
      b.y += y
      b.xx += x * x
      b.yy += y * y
      b.xy += x * y
      b.r += d[i * 4]
      b.g += d[i * 4 + 1]
      b.b += d[i * 4 + 2]
      b.x0 = Math.min(b.x0, x)
      b.x1 = Math.max(b.x1, x)
      b.y0 = Math.min(b.y0, y)
      b.y1 = Math.max(b.y1, y)
      for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
        if (j >= 0 && j < w * h && fg[j]) {
          fg[j] = 0
          stack.push(j)
        }
    }
    if (b.n >= 4) blobs.push(b)
  }

  const big = blobs.filter((b) => b.n >= 40)
  const typical = median(big.map((b) => b.n))
  for (const b of blobs) {
    const [hue, sat, val] = hsv(b.r / b.n, b.g / b.n, b.b / b.n)
    const cxx = b.xx / b.n - (b.x / b.n) ** 2
    const cyy = b.yy / b.n - (b.y / b.n) ** 2
    const cxy = b.xy / b.n - (b.x / b.n) * (b.y / b.n)
    const root = Math.sqrt((cxx - cyy) ** 2 + 4 * cxy ** 2)
    const long = Math.sqrt((cxx + cyy + root) / Math.max(0.2, cxx + cyy - root))
    b.kind =
      b.n < typical * 0.18 ? 'dust'
      : sat < 0.14 ? 'stone'
      : long > 5 || (sat < 0.42 && val > 0.55) ? 'husk'
      : val < 0.55 || hue > 75 ? 'damaged'
      : b.n < typical * 0.65 ? 'broken'
      : 'good'
    b.count = b.kind === 'good' && b.n > typical * 1.7 ? Math.round(b.n / typical) : 1
  }

  const total = blobs.reduce((s, b) => s + b.n, 0)
  const area = (kind) => blobs.reduce((s, b) => s + (b.kind === kind ? b.n : 0), 0)
  const count = (kind) => blobs.reduce((s, b) => s + (b.kind === kind ? b.count : 0), 0)
  const pct = (n) => +((n / Math.max(1, total)) * 100).toFixed(1)
  const grainArea = area('good') + area('broken') + area('damaged')
  const grains = count('good') + count('broken') + count('damaged')
  if (grains < 25 || grainArea / Math.max(1, total) < 0.6 || filled / (w * h) > 0.65) return { ok: false }

  g.lineWidth = 2
  for (const b of blobs) {
    if (b.kind === 'good') continue
    g.strokeStyle = KIND[b.kind].color
    g.strokeRect(b.x0 - 2, b.y0 - 2, b.x1 - b.x0 + 4, b.y1 - b.y0 + 4)
  }
  const foreign = area('husk') + area('stone') + area('dust')
  return {
    ok: true,
    crop,
    overlay: c.toDataURL('image/jpeg', 0.82),
    grains,
    counts: Object.fromEntries(Object.keys(KIND).map((k) => [k, count(k)])),
    foreign: pct(foreign),
    damaged: pct(area('damaged')),
    broken: pct(area('broken')),
    // winnowing and sieving remove husk and dust, not stones
    afterWinnow: +((area('stone') / Math.max(1, total - area('husk') - area('dust'))) * 100).toFixed(1),
  }
}

export function verdictFor(result, moisture) {
  const limit = FAQ[result.crop]
  const fails = []
  if (result.foreign > limit.foreign) fails.push('foreign')
  if (result.damaged > limit.damaged) fails.push('damaged')
  if (result.broken > limit.broken) fails.push('broken')
  if (moisture > limit.moisture) fails.push('moisture')
  return { pass: fails.length === 0, fails, limit }
}
