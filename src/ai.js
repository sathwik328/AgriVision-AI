// On-device leaf and animal recognition. Photos never leave the phone for this step.
import * as tf from '@tensorflow/tfjs-core'
import '@tensorflow/tfjs-backend-webgl'
import '@tensorflow/tfjs-backend-cpu'
import meta from './assets/model.json'
import modelUrl from './assets/model.bin?url'
import { createNet, toInput } from './net.js'

export const CARD = meta

async function bytes(url) {
  // The single-file demo inlines the weights as a data URL, which is decoded without fetch.
  if (url.startsWith('data:')) {
    const bin = atob(url.slice(url.indexOf(',') + 1))
    const out = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i)
    return out.buffer
  }
  const res = await fetch(url)
  if (!res.ok) throw new Error('model download failed')
  return res.arrayBuffer()
}

let ready = null
export function loadAi() {
  ready ??= (async () => {
    try {
      if (!(await tf.setBackend('webgl'))) throw new Error('no webgl')
      await tf.ready()
    } catch {
      await tf.setBackend('cpu')
      await tf.ready()
    }
    const net = createNet(meta, await bytes(modelUrl))
    net.prepare()
    return net
  })().catch((e) => {
    ready = null
    throw e
  })
  return ready
}

export async function loadImage(src) {
  const img = new Image()
  img.decoding = 'async'
  img.src = src
  await img.decode()
  return img
}

// Centre square of a picture, redrawn at `size` pixels.
function square(source, size) {
  const w = source.naturalWidth || source.videoWidth || source.width
  const h = source.naturalHeight || source.videoHeight || source.height
  const side = Math.min(w, h)
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(source, (w - side) / 2, (h - side) / 2, side, side, 0, 0, size, size)
  return canvas
}

export const thumbnail = (source, size = 320) => square(source, size).toDataURL('image/jpeg', 0.72)

const pixels = (source) => square(square(source, 256), 224).getContext('2d').getImageData(0, 0, 224, 224).data

export const CROP_KEY = { Maize: 'maize', Paddy: 'rice', Tomato: 'tomato', Potato: 'potato', Capsicum: 'capsicum' }
const CROPS = Object.values(CROP_KEY)
const cropOf = (label) => CROPS.find((c) => label.startsWith(c + '_')) || null

// The app knows which crop is on the plot, so the answer is chosen among that crop's classes unless
// the network is confident it is looking at something else. Same rule as ml/export.py.
function decide(p, crop) {
  const all = p.map((v, i) => ({ i, label: meta.classes[i], p: v })).sort((a, b) => b.p - a.p)
  const top = all[0]
  const own = crop ? all.filter((x) => x.label.startsWith(crop + '_')) : []
  const mass = own.reduce((s, x) => s + x.p, 0)
  const other = cropOf(top.label)
  const elsewhere = (top.label === 'not_a_leaf' && top.p >= meta.threshold) || (other && other !== crop && top.p >= meta.threshold && mass < 0.15)
  if (!own.length || elsewhere) return { ranked: all, unsure: top.p < meta.threshold }
  const ranked = own.map((x) => ({ ...x, p: x.p / Math.max(mass, 1e-9) }))
  return { ranked, unsure: ranked[0].p < meta.threshold || mass < 0.3 }
}

export async function classify(source, plotCrop) {
  const net = await loadAi()
  const began = performance.now()
  const data = pixels(source)
  let choice
  const cam = tf.tidy(() => {
    const { logits, maps } = net.leaf(toInput(data))
    const p = Array.from(tf.softmax(tf.div(logits, meta.temperature)).dataSync())
    choice = decide(p, CROP_KEY[plotCrop])
    return tf.relu(net.cam(maps, choice.ranked[0].i))
  })
  const heat = Array.from(await cam.data())
  cam.dispose()
  const top = choice.ranked.slice(0, 3).map((x) => ({ label: x.label, p: +x.p.toFixed(3) }))
  const peak = Math.max(...heat, 1e-6)
  return {
    label: top[0].label,
    crop: cropOf(top[0].label),
    conf: top[0].p,
    unsure: choice.unsure,
    top,
    heat: heat.map((v) => +(v / peak).toFixed(2)),
    ms: Math.round(performance.now() - began),
  }
}

// ImageNet class numbers of animals that damage crops.
const ANIMALS = {
  boar: [341, 342, 343],
  monkey: Array.from({ length: 13 }, (_, i) => 370 + i),
  cattle: [345, 346, 347],
  deer: [351, 352, 353],
  elephant: [101, 385, 386],
  peacock: [84],
  porcupine: [334],
}

export async function detectAnimal(source) {
  const net = await loadAi()
  const data = pixels(source)
  const probs = tf.tidy(() => tf.softmax(net.guard(toInput(data))))
  const p = await probs.data()
  probs.dispose()
  const scores = Object.entries(ANIMALS)
    .map(([animal, ids]) => ({ animal, p: ids.reduce((s, i) => s + p[i], 0) }))
    .sort((a, b) => b.p - a.p)
  const best = scores[0]
  return { animal: best.p >= 0.3 ? best.animal : null, p: +best.p.toFixed(2) }
}
