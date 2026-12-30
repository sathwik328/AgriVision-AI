// Every text key the screens ask for must exist in all three languages:  node tests/keys.mjs
import { readFileSync, readdirSync, statSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..')
const { STR } = await import('../shared/i18n.js')
await import('../src/strings.js')
const files = (d) => readdirSync(d).flatMap((f) => (statSync(path.join(d, f)).isDirectory() ? files(path.join(d, f)) : [path.join(d, f)]))
const missing = new Set()
const dynamic = new Set()
for (const f of [...files(path.join(root, 'src')), path.join(root, 'shared/bot.js'), path.join(root, 'shared/farm.js')].filter((f) => /\.jsx?$/.test(f))) {
  const code = readFileSync(f, 'utf8')
  for (const m of code.matchAll(/\btt?\(\s*'([a-zA-Z0-9_.]+)'/g)) if (!STR[m[1]]) missing.add(`${m[1]} (${path.basename(f)})`)
  for (const m of code.matchAll(/\btt?\([^()]*\?\s*'([a-z0-9_.]+)'\s*:\s*'([a-z0-9_.]+)'/g)) for (const k of [m[1], m[2]]) if (!STR[k]) missing.add(`${k} (${path.basename(f)})`)
  for (const m of code.matchAll(/\btt?\(\s*`([^`]+)`/g)) dynamic.add(m[1])
}
for (const [k, v] of Object.entries(STR)) if (v.length !== 3 || v.some((x) => !x)) missing.add(`${k} lacks a language`)
console.log('missing:', [...missing])
console.log('built from parts:', [...dynamic].join('  '))

// The keys built from parts, spelled out.
const { PLOTS } = await import('../shared/plots.js')
const farm = await import('../shared/farm.js')
const classes = JSON.parse(readFileSync(path.join(root, 'src/assets/model.json'))).classes
const crops = [...new Set(PLOTS.map((p) => p.crop))]
const sets = [
  ['role.', ['farmer', 'volunteer', 'officer', 'buyer', 'admin']],
  ['crop.', ['Maize', 'Paddy', 'Tomato', 'Potato', 'Capsicum']],
  ['d.', classes],
  ['s.', ['healthy', ...classes.filter((c) => !/_healthy$|^other_leaf$|^not_a_leaf$/.test(c))]],
  ['grain.', ['foreign', 'damaged', 'broken', 'moist']],
  ['an.', ['boar', 'monkey', 'cattle', 'deer', 'elephant', 'peacock', 'porcupine']],
  ['st.', ['alert', 'single', 'watch', 'held', 'healthy', 'recovering', 'verified']],
  ['msg.', ['alert', 'single', 'watch', 'held', 'healthy', 'recovering', 'verified'].flatMap((k) => [`${k}.body`, `${k}.step`])],
  ['more.', ['claim', 'calendar', 'fert', 'schemes', 'machines', 'phone', 'call', 'passport', 'whatsapp']],
  ['cause.', ['hail', 'flood', 'wind', 'pest', 'animal', 'fire']],
  ['cal.from.', crops],
  ['fert.', crops.flatMap((c) => farm.fertiliser(c, 1).splits.map((s) => s.when))],
  ['fert.', ['urea', 'dap', 'mop']],
  ['task.', crops.flatMap((c) => farm.calendar(c, Date.now(), {}, Date.now()).map((x) => x.key.replace('task.', '')))],
  ['sch.', farm.SCHEMES.flatMap((s) => [s.id, `${s.id}.what`])],
  ['sch.', ['yes', 'ask', 'soon', 'no']],
  ['m.', ['drone', 'harvester', 'dryer', 'winnower']],
  ['call.', farm.HELPLINES.map((h) => h.id)],
  ['step.', ['noticed', 'photo', 'officer', 'recovery']],
  ['ask.q.', ['water', 'spray', 'field', 'price']],
  ['water.', ['now', 'wait', 'none']],
  ['stage.', crops.flatMap((c) => [10, 30, 54, 75, 100].map((d) => farm.stage(c, d)).map((x) => x?.key?.replace('stage.', '') || x?.name || x).filter((x) => typeof x === 'string'))],
]
const gaps = sets.flatMap(([prefix, list]) => list.map((k) => prefix + k)).filter((k) => !STR[k])
console.log('missing built keys:', [...new Set(gaps)])
