// MobileNetV3-Small written out in TensorFlow.js. Weights are int8 per channel with batch
// normalisation already folded in (see ml/export.py). Pure module so Node can test it.
import * as tf from '@tensorflow/tfjs-core'

// [kernel, expand, channels, squeeze-excite, hard-swish, stride] for features[1..11]
const CFG = [
  [3, 1, 16, 1, 0, 2], [3, 4.5, 24, 0, 0, 2], [3, 3.67, 24, 0, 0, 1], [5, 4, 40, 1, 1, 2], [5, 6, 40, 1, 1, 1], [5, 6, 40, 1, 1, 1],
  [5, 3, 48, 1, 1, 1], [5, 3, 48, 1, 1, 1], [5, 6, 96, 1, 1, 2], [5, 6, 96, 1, 1, 1], [5, 6, 96, 1, 1, 1],
]
const CUT = 9
const div8 = (v) => {
  const n = Math.max(8, Math.floor((v + 4) / 8) * 8)
  return n < 0.9 * v ? n + 8 : n
}

export function createNet(meta, buffer) {
  const cache = new Map()

  function weight(name) {
    if (cache.has(name)) return cache.get(name)
    const [shape, offset] = meta.tensors[name]
    const n = shape[0]
    const per = shape.reduce((a, b) => a * b, 1) / n
    const scale = new Float32Array(buffer.slice(offset, offset + 4 * n))
    const bias = new Float32Array(buffer.slice(offset + 4 * n, offset + 8 * n))
    const q = new Int8Array(buffer, offset + 8 * n, n * per)
    const w = new Float32Array(n * per)
    let filter
    if (shape.length === 2) {
      const inputs = shape[1]
      for (let o = 0; o < n; o++) for (let i = 0; i < inputs; i++) w[i * n + o] = q[o * inputs + i] * scale[o]
      filter = tf.tensor2d(w, [inputs, n])
    } else {
      const [, inputs, k] = shape
      if (name.endsWith('.dw')) {
        for (let c = 0; c < n; c++) for (let p = 0; p < k * k; p++) w[p * n + c] = q[c * k * k + p] * scale[c]
        filter = tf.tensor4d(w, [k, k, n, 1])
      } else {
        for (let o = 0; o < n; o++)
          for (let i = 0; i < inputs; i++)
            for (let p = 0; p < k * k; p++) w[(p * inputs + i) * n + o] = q[(o * inputs + i) * k * k + p] * scale[o]
        filter = tf.tensor4d(w, [k, k, inputs, n])
      }
    }
    // keep: weights outlive whichever tidy first asked for them
    const out = { w: tf.keep(filter), b: tf.keep(tf.tensor1d(bias)) }
    cache.set(name, out)
    return out
  }

  const hsig = (x) => tf.div(tf.relu6(tf.add(x, 3)), 6)
  const hswish = (x) => tf.mul(x, hsig(x))
  const fc = (x, name) => {
    const p = weight(name)
    return tf.add(tf.matMul(x, p.w), p.b)
  }
  function conv(x, name, stride = 1) {
    const p = weight(name)
    const pad = p.w.shape[0] >> 1
    const padded = pad ? tf.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]]) : x
    const y = name.endsWith('.dw') ? tf.depthwiseConv2d(padded, p.w, stride, 'valid') : tf.conv2d(padded, p.w, stride, 'valid')
    return tf.add(y, p.b)
  }
  function squeeze(x, name) {
    const y = hsig(fc(tf.relu(fc(tf.mean(x, [1, 2]), name + '.se1')), name + '.se2'))
    return tf.mul(x, tf.reshape(y, [y.shape[0], 1, 1, y.shape[1]]))
  }

  function blocks(x, prefix, from, to) {
    let inp = from === 1 ? 16 : div8(CFG[from - 2][2])
    let h = x
    for (let i = from; i < to; i++) {
      const [, expand, channels, se, hs, stride] = CFG[i - 1]
      const out = div8(channels)
      const hidden = div8(inp * expand)
      const act = hs ? hswish : tf.relu
      const name = prefix + i
      let y = h
      if (hidden !== inp) {
        y = act(conv(y, name + '.expand'))
        y = conv(y, name + '.dw', stride)
        if (se) y = squeeze(y, name)
        y = act(y)
      } else {
        y = act(conv(y, name + '.dw', stride))
        if (se) y = squeeze(y, name)
      }
      y = conv(y, name + '.project')
      h = stride === 1 && inp === out ? tf.add(h, y) : y
      inp = out
    }
    return h
  }

  const stem = (x) => blocks(hswish(conv(x, 'f0', 2)), 'f', 1, CUT)

  return {
    // x: normalised [n, 224, 224, 3]. Returns the leaf logits and the last feature map.
    leaf(x) {
      const maps = hswish(conv(blocks(stem(x), 't', CUT, 12), 'tconv'))
      return { logits: fc(tf.mean(maps, [1, 2]), 'head'), maps }
    },
    // The untouched ImageNet network, used to spot animals.
    guard(x) {
      const maps = hswish(conv(blocks(stem(x), 'o', CUT, 12), 'oconv'))
      return fc(hswish(fc(tf.mean(maps, [1, 2]), 'fc1')), 'fc2')
    },
    // Class activation map: where in the photo the winning class came from.
    cam(maps, classIndex) {
      const p = weight('head')
      const w = tf.slice(p.w, [0, classIndex], [-1, 1])
      const [, h, wd, c] = maps.shape
      return tf.reshape(tf.matMul(tf.reshape(maps, [h * wd, c]), w), [h, wd])
    },
    prepare: () => Object.keys(meta.tensors).forEach(weight),
  }
}

export const MEAN = [0.485, 0.456, 0.406]
export const STD = [0.229, 0.224, 0.225]

// RGBA or RGB bytes of a 224 x 224 picture to a normalised tensor.
export function toInput(bytes, channels = 4) {
  const out = new Float32Array(224 * 224 * 3)
  for (let i = 0; i < 224 * 224; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = (bytes[i * channels + c] / 255 - MEAN[c]) / STD[c]
  return tf.tensor4d(out, [1, 224, 224, 3])
}
