// Small synchronous SHA-256, so the record chain also works on plain http and file://.
const K = []
const H0 = []
for (let n = 2; K.length < 64; n++) {
  let prime = true
  for (let d = 2; d * d <= n; d++) if (n % d === 0) prime = false
  if (!prime) continue
  if (H0.length < 8) H0.push((Math.sqrt(n) * 2 ** 32) >>> 0)
  K.push((Math.cbrt(n) * 2 ** 32) >>> 0)
}
const rot = (x, n) => (x >>> n) | (x << (32 - n))

export function sha256(text) {
  const bytes = new TextEncoder().encode(text)
  const size = ((bytes.length + 72) >> 6) << 6
  const buf = new Uint8Array(size)
  buf.set(bytes)
  buf[bytes.length] = 0x80
  const view = new DataView(buf.buffer)
  view.setUint32(size - 4, (bytes.length * 8) >>> 0)
  view.setUint32(size - 8, Math.floor(bytes.length / 2 ** 29))
  const h = H0.slice()
  const w = new Uint32Array(64)
  for (let off = 0; off < size; off += 64) {
    for (let i = 0; i < 64; i++) {
      if (i < 16) w[i] = view.getUint32(off + i * 4)
      else {
        const x = w[i - 15]
        const y = w[i - 2]
        w[i] = w[i - 16] + (rot(x, 7) ^ rot(x, 18) ^ (x >>> 3)) + w[i - 7] + (rot(y, 17) ^ rot(y, 19) ^ (y >>> 10))
      }
    }
    let [a, b, c, d, e, f, g, k] = h
    for (let i = 0; i < 64; i++) {
      const t1 = (k + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0
      const t2 = ((rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0
      k = g
      g = f
      f = e
      e = (d + t1) | 0
      d = c
      c = b
      b = a
      a = (t1 + t2) | 0
    }
    ;[a, b, c, d, e, f, g, k].forEach((v, i) => (h[i] = (h[i] + v) >>> 0))
  }
  return h.map((v) => v.toString(16).padStart(8, '0')).join('')
}
