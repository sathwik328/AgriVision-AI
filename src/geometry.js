import { GRID, PLOT_BY_ID, TOTAL_AREA } from '../shared/plots.js'

// Parcel widths follow plot area, row heights follow row totals, and neighbours share vertices,
// so the map is contiguous and roughly to scale. `transposed` turns it upright for phones.
export function buildParcels(transposed) {
  const rows = GRID.map((row) => row.map((id) => PLOT_BY_ID[id].area))
  const rowSum = rows.map((a) => a.reduce((s, x) => s + x, 0))
  const vs = [0]
  rowSum.forEach((s) => vs.push(vs[vs.length - 1] + s / TOTAL_AREA))

  const cuts = rows.map((areas, r) => {
    let acc = 0
    return [0, ...areas.map((a, i) => {
      acc += a / rowSum[r]
      return i === areas.length - 1 ? 1 : acc
    })]
  })
  const slant = (r, i) => (i === 0 || i === cuts[r].length - 1 ? 0 : ((r + i) % 2 ? 0.01 : -0.01))
  const top = (r, i) => +(cuts[r][i] + slant(r, i)).toFixed(4)
  const bottom = (r, i) => +(cuts[r][i] - slant(r, i)).toFixed(4)

  const boundary = vs.map((v, k) => {
    const us = new Set([0, 1])
    if (k > 0) cuts[k - 1].forEach((_, i) => us.add(bottom(k - 1, i)))
    if (k < rows.length) cuts[k].forEach((_, i) => us.add(top(k, i)))
    const amp = k === 0 || k === rows.length ? 0.006 : 0.016
    return [...us].sort((a, b) => a - b).map((u) => [u, v + Math.sin(u * 11 + k * 2.3) * amp])
  })

  const width = transposed ? 420 : 960
  const height = transposed ? 640 : 560
  const pad = 14
  const hubStrip = 40
  const toXY = ([u, v]) => {
    const [a, b] = transposed ? [v, u] : [u, v]
    return [+(pad + a * (width - 2 * pad)).toFixed(1), +(pad + b * (height - 2 * pad - hubStrip)).toFixed(1)]
  }

  const polys = {}
  const centres = {}
  GRID.forEach((row, r) =>
    row.forEach((id, i) => {
      const upper = boundary[r].filter(([u]) => u >= top(r, i) && u <= top(r, i + 1))
      const lower = boundary[r + 1].filter(([u]) => u >= bottom(r, i) && u <= bottom(r, i + 1)).reverse()
      const pts = [...upper, ...lower]
      polys[id] = pts.map(toXY)
      centres[id] = toXY([(cuts[r][i] + cuts[r][i + 1]) / 2, (vs[r] + vs[r + 1]) / 2])
    }),
  )
  return { polys, centres, width, height, hub: [width / 2, height - 22] }
}
