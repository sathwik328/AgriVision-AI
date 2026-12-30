// Scroll-driven 3D story: orbit -> village -> outbreak -> warning -> recovery.
import * as THREE from 'three'

const STRESS = [5, 6, 9]
const WATCH = [1, 10]
const C = { healthy: new THREE.Color('#f5d06a'), watch: new THREE.Color('#f97316'), stress: new THREE.Color('#e11d48') }
// camera position and target for each story section
const SHOTS = [
  [[0, 16, 30], [0, 6, 0]],
  [[0, 17, 15], [0, 0, 1]],
  [[-8, 7, 9], [-1, 0, 0]],
  [[10, 11, 13], [0, 1, 0]],
  [[0, 9, 19], [0, 0, 0]],
]
const ease = (x) => x * x * (3 - 2 * x)
const clamp = (x) => Math.min(1, Math.max(0, x))

export function createScene(canvas, progress) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true })
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75))
  const scene = new THREE.Scene()
  scene.background = new THREE.Color('#0d0b2b')
  scene.fog = new THREE.Fog('#0d0b2b', 34, 75)
  const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 200)
  scene.add(new THREE.HemisphereLight('#d9d6ff', '#171338', 1.5))
  const sun = new THREE.DirectionalLight('#fff3d0', 1.8)
  sun.position.set(8, 14, 6)
  scene.add(sun)

  const mat = (color, extra) => new THREE.MeshStandardMaterial({ color, roughness: 0.75, ...extra })
  const add = (geo, material, x = 0, y = 0, z = 0, parent = scene) => {
    const m = new THREE.Mesh(geo, material)
    m.position.set(x, y, z)
    parent.add(m)
    return m
  }

  add(new THREE.CylinderGeometry(16, 17, 0.6, 64), mat('#262257'), 0, -0.55, 0)

  // 12 plots with crop stalks
  const stalk = new THREE.ConeGeometry(0.11, 0.6, 5)
  stalk.translate(0, 0.3, 0)
  const dummy = new THREE.Object3D()
  const plots = []
  for (let i = 0; i < 12; i++) {
    const x = ((i % 4) - 1.5) * 4.2
    const z = (Math.floor(i / 4) - 1) * 4.2
    const soil = add(new THREE.BoxGeometry(3.9, 0.3, 3.9), mat('#5b4252'), x, -0.1, z)
    const leaves = new THREE.InstancedMesh(stalk, mat('#ffffff'), 64)
    for (let k = 0; k < 64; k++) {
      dummy.position.set(x - 1.6 + (k % 8) * 0.46 + Math.sin(k * 7 + i) * 0.07, 0.05, z - 1.6 + Math.floor(k / 8) * 0.46)
      dummy.scale.setScalar(0.75 + ((k * 13 + i * 5) % 10) / 22)
      dummy.updateMatrix()
      leaves.setMatrixAt(k, dummy.matrix)
    }
    scene.add(leaves)
    plots.push({ x, z, soil, leaves })
  }

  // village huts with a signal hub
  for (const [x, z] of [[-10, 8], [-8.2, 9.6], [9.5, 8.5], [11, 6.5]]) {
    add(new THREE.BoxGeometry(1.4, 0.9, 1.2), mat('#e9d9b8'), x, 0.2, z)
    add(new THREE.ConeGeometry(1.15, 0.8, 4), mat('#a5452e'), x, 1.05, z).rotation.y = Math.PI / 4
  }
  const hub = new THREE.Vector3(0, 2.6, 9)
  add(new THREE.CylinderGeometry(0.08, 0.16, 2.8, 8), mat('#cbd5d1'), 0, 1.1, 9)
  const beacon = add(new THREE.SphereGeometry(0.3, 16, 16), mat('#fde68a', { emissive: '#f59e0b' }), hub.x, hub.y, hub.z)

  // satellite and its scan cone
  const sat = new THREE.Group()
  add(new THREE.BoxGeometry(1.1, 0.8, 0.8), mat('#e8ecef', { metalness: 0.5 }), 0, 0, 0, sat)
  for (const side of [-1.7, 1.7]) add(new THREE.BoxGeometry(2, 0.05, 0.9), mat('#2b5fd9', { emissive: '#0d2466' }), side, 0, 0, sat)
  scene.add(sat)
  const beam = add(new THREE.ConeGeometry(3.6, 11, 4, 1, true), new THREE.MeshBasicMaterial({ color: '#a5b4fc', transparent: true, opacity: 0.13, side: THREE.DoubleSide, depthWrite: false }))
  beam.rotation.y = Math.PI / 4

  // warning rings and radio arcs from the stressed plots
  const rings = STRESS.map((i) => {
    const r = add(new THREE.RingGeometry(0.9, 1, 48), new THREE.MeshBasicMaterial({ color: '#ff5a4f', transparent: true, side: THREE.DoubleSide }), plots[i].x, 0.9, plots[i].z)
    r.rotation.x = -Math.PI / 2
    return r
  })
  const arcs = [...STRESS, ...WATCH].map((i) => {
    const from = new THREE.Vector3(plots[i].x, 0.6, plots[i].z)
    const mid = from.clone().lerp(hub, 0.5).setY(5.5)
    const curve = new THREE.QuadraticBezierCurve3(from, mid, hub)
    const tube = add(new THREE.TubeGeometry(curve, 40, 0.05, 6), new THREE.MeshBasicMaterial({ color: '#ffd166' }))
    const dot = add(new THREE.SphereGeometry(0.18, 10, 10), new THREE.MeshBasicMaterial({ color: '#fff' }))
    return { curve, tube, dot, count: tube.geometry.index.count }
  })

  const stars = new THREE.BufferGeometry()
  stars.setAttribute('position', new THREE.Float32BufferAttribute(Array.from({ length: 1200 }, (_, i) => (i % 3 === 1 ? 8 + ((i * 97) % 500) / 12 : (((i * 7919) % 1000) / 1000 - 0.5) * 110)), 3))
  scene.add(new THREE.Points(stars, new THREE.PointsMaterial({ color: '#c7d2fe', size: 0.14 })))

  const pos = new THREE.Vector3()
  const look = new THREE.Vector3()
  const a = new THREE.Vector3()
  const b = new THREE.Vector3()
  const tint = new THREE.Color()
  let shown = progress()
  let frame
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches

  function draw(ms) {
    const t = still ? 0 : ms / 1000
    const w = canvas.clientWidth
    const h = canvas.clientHeight
    if (canvas.width !== Math.floor(w * renderer.getPixelRatio()) || canvas.height !== Math.floor(h * renderer.getPixelRatio())) {
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    shown += (progress() - shown) * (still ? 1 : 0.08)
    const s = shown * (SHOTS.length - 1)
    const i = Math.min(SHOTS.length - 2, Math.floor(s))
    const k = ease(clamp(s - i))
    pos.copy(a.fromArray(SHOTS[i][0]).lerp(b.fromArray(SHOTS[i + 1][0]), k))
    look.copy(a.fromArray(SHOTS[i][1]).lerp(b.fromArray(SHOTS[i + 1][1]), k))
    const tall = camera.aspect < 1
    camera.position.copy(pos).multiplyScalar(tall ? 1.75 : 1)
    camera.position.x += Math.sin(t * 0.25) * 0.5
    camera.lookAt(look)
    // shift the village aside so it does not sit under the text
    if (tall) camera.setViewOffset(w, h, 0, -h * 0.14, w, h)
    else camera.setViewOffset(w, h, -w * 0.17, 0, w, h)

    const sick = clamp((s - 0.9) / 1.1)
    const heal = clamp((s - 3.2) / 0.8)
    plots.forEach((p, n) => {
      const target = STRESS.includes(n) ? C.stress : WATCH.includes(n) ? C.watch : C.healthy
      tint.copy(C.healthy).lerp(target, sick * (1 - heal))
      p.leaves.material.color.copy(tint)
    })
    sat.position.set(Math.sin(t * 0.35) * 7, 11.5, Math.cos(t * 0.35) * 3 - 1)
    sat.rotation.y = Math.sin(t * 0.35) * 0.4
    beam.position.set(sat.position.x, sat.position.y - 5.6, sat.position.z)
    beam.material.opacity = 0.14 * (1 - clamp(s - 2))
    beacon.scale.setScalar(1 + Math.sin(t * 4) * 0.18)
    rings.forEach((r, n) => {
      const q = (t * 0.6 + n / 3) % 1
      r.scale.setScalar(1 + q * 3)
      r.material.opacity = (1 - q) * sick * (1 - heal)
    })
    const warn = clamp((s - 2.2) / 0.8) * (1 - heal)
    arcs.forEach((arc, n) => {
      arc.tube.geometry.setDrawRange(0, Math.floor(arc.count * warn))
      arc.dot.visible = warn > 0.95
      arc.curve.getPoint((t * 0.5 + n * 0.2) % 1, arc.dot.position)
    })
    renderer.render(scene, camera)
    frame = requestAnimationFrame(draw)
  }
  frame = requestAnimationFrame(draw)

  return () => {
    cancelAnimationFrame(frame)
    scene.traverse((o) => {
      o.geometry?.dispose()
      o.material?.dispose()
    })
    renderer.dispose()
  }
}
