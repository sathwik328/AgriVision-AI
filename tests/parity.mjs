// Checks the browser engine against PyTorch on the same inputs: node tests/parity.mjs <dir with x.bin and expected.json>
import { readFileSync } from 'node:fs'
import * as tf from '@tensorflow/tfjs-core'
import '@tensorflow/tfjs-backend-cpu'
import { createNet, toInput } from '../src/net.js'

const dir = process.argv[2]
const meta = JSON.parse(readFileSync(new URL('../src/assets/model.json', import.meta.url)))
const file = readFileSync(new URL('../src/assets/model.bin', import.meta.url))
const net = createNet(meta, file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength))
await tf.setBackend('cpu')
const x = readFileSync(`${dir}/x.bin`)
const expected = JSON.parse(readFileSync(`${dir}/expected.json`))
const size = 224 * 224 * 3
let worst = 0
let agree = 0
const N = 16
for (let n = 0; n < N; n++) {
  const logits = tf.tidy(() => Array.from(net.leaf(toInput(x.subarray(n * size, (n + 1) * size), 3)).logits.dataSync()))
  logits.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - expected.logits[n][i]))))
  const best = (a) => a.indexOf(Math.max(...a))
  agree += best(logits) === best(expected.logits[n]) ? 1 : 0
}
let guard = 0
for (let n = 0; n < 4; n++) {
  const out = tf.tidy(() => Array.from(net.guard(toInput(x.subarray(n * size, (n + 1) * size), 3)).dataSync()))
  guard += out.indexOf(Math.max(...out)) === expected.guard[n][0] ? 1 : 0
}
console.log(`leaf: same answer ${agree}/${N}, largest logit difference ${worst.toFixed(4)}; guard: same answer ${guard}/4`)
process.exit(agree === N && worst < 0.01 && guard === 4 ? 0 : 1)
