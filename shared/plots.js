// Mock smallholder records. All names, coordinates and readings are placeholders.
export const VILLAGE = {
  name: 'Warangal Rural Cluster',
  crops: 'Maize & Paddy',
  state: 'Telangana',
  season: 'Kharif 2026 (simulated replay)',
}

// 3 rows x 4 columns. Plots that share an edge in this grid are neighbours.
export const GRID = [
  ['P-101', 'P-102', 'P-103', 'P-104'],
  ['P-105', 'P-106', 'P-107', 'P-108'],
  ['P-109', 'P-110', 'P-111', 'P-112'],
]

const RAW = [
  ['P-101', 'Padma B.', 'పద్మ బి.', 'पद्मा बी.', 'Paddy', 0.8],
  ['P-102', 'Srinivas K.', 'శ్రీనివాస్ కె.', 'श्रीनिवास के.', 'Maize', 1.2],
  ['P-103', 'Venkatesh M.', 'వెంకటేష్ ఎం.', 'वेंकटेश एम.', 'Maize', 0.6],
  ['P-104', 'Anjali R.', 'అంజలి ఆర్.', 'अंजलि आर.', 'Paddy', 1.0],
  ['P-105', 'Yadagiri P.', 'యాదగిరి పి.', 'यादगिरि पी.', 'Paddy', 0.9],
  ['P-106', 'Ramesh G.', 'రమేష్ జి.', 'रमेश जी.', 'Maize', 1.5],
  ['P-107', 'Lakshmi D.', 'లక్ష్మి డి.', 'लक्ष्मी डी.', 'Maize', 0.7],
  ['P-108', 'Sunitha T.', 'సునీత టి.', 'सुनीता टी.', 'Paddy', 1.1],
  ['P-109', 'Mallesh N.', 'మల్లేష్ ఎన్.', 'मल्लेश एन.', 'Paddy', 0.8],
  ['P-110', 'Komuraiah E.', 'కొమురయ్య ఇ.', 'कोमुरय्या ई.', 'Maize', 1.3],
  ['P-111', 'Swaroopa V.', 'స్వరూప వి.', 'स्वरूपा वी.', 'Maize', 0.6],
  ['P-112', 'Radhika S.', 'రాధిక ఎస్.', 'राधिका एस.', 'Paddy', 0.9],
]

export const PLOTS = RAW.map(([id, farmer, farmerTe, farmerHi, crop, area]) => {
  const r = GRID.findIndex((row) => row.includes(id))
  const c = GRID[r].indexOf(id)
  return {
    id,
    farmer,
    names: { en: farmer, te: farmerTe, hi: farmerHi },
    crop,
    area,
    row: r,
    col: c,
    gps: { lat: +(17.9712 - r * 0.0011).toFixed(4), lon: +(79.5934 + c * 0.0012).toFixed(4) },
  }
})

export const PLOT_BY_ID = Object.fromEntries(PLOTS.map((p) => [p.id, p]))
export const PLOT_IDS = PLOTS.map((p) => p.id)
export const TOTAL_AREA = PLOTS.reduce((s, p) => s + p.area, 0)

export function neighbours(id) {
  const p = PLOT_BY_ID[id]
  return [
    [p.row - 1, p.col],
    [p.row, p.col - 1],
    [p.row, p.col + 1],
    [p.row + 1, p.col],
  ]
    .map(([r, c]) => GRID[r]?.[c])
    .filter(Boolean)
}
