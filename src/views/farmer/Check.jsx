import { useEffect, useRef, useState } from 'react'
import { Camera, ImageUp, Leaf, Wheat, PawPrint, Eye, EyeOff, Siren, Video, VideoOff } from 'lucide-react'
import { Button, Panel, Tabs, Field, Meter, Listen, useLang, useSession } from '../../ui.jsx'
import { FAQ, KIND, gradeGrain, sampleGrain, verdictFor } from '../../grain.js'
import { toast } from '../../store.js'
import { simDate } from '../../../shared/engine.js'
import { neighbours } from '../../../shared/plots.js'
import samples from '../../assets/samples.json'

const SAMPLE_URLS = import.meta.glob('../../assets/samples/*.jpg', { eager: true, query: '?url', import: 'default' })
const CROP_OF = { maize: 'Maize', rice: 'Paddy', tomato: 'Tomato', potato: 'Potato', capsicum: 'Capsicum' }

export default function Check({ plot, go }) {
  const { t } = useLang()
  const [kind, setKind] = useState('leaf')
  return (
    <div className="space-y-4">
      <Tabs value={kind} onChange={setKind} options={[{ value: 'leaf', label: t('check.leaf'), icon: Leaf }, { value: 'grain', label: t('check.grain'), icon: Wheat }, { value: 'guard', label: t('check.guard'), icon: PawPrint }]} />
      {kind === 'leaf' && <LeafCheck plot={plot} />}
      {kind === 'grain' && <GrainCheck plot={plot} go={go} />}
      {kind === 'guard' && <Guard plot={plot} />}
    </div>
  )
}

function Pick({ onPick, label, id }) {
  const { t } = useLang()
  const camera = useRef(null)
  const upload = useRef(null)
  const take = (e) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => onPick(reader.result, 'camera')
    reader.readAsDataURL(file)
  }
  return (
    <div className="flex flex-wrap gap-2">
      <input ref={camera} type="file" accept="image/*" capture="environment" hidden onChange={take} />
      <input ref={upload} type="file" accept="image/*" hidden onChange={take} data-testid={id} />
      <Button kind="sun" icon={Camera} onClick={() => camera.current.click()}>{label || t('check.camera')}</Button>
      <Button icon={ImageUp} onClick={() => upload.current.click()}>{t('check.upload')}</Button>
    </div>
  )
}

export function HeatPhoto({ src, heat, show, alt = '' }) {
  const canvas = useRef(null)
  useEffect(() => {
    if (!heat || !canvas.current) return
    const ctx = canvas.current.getContext('2d')
    const n = Math.round(Math.sqrt(heat.length))
    const image = ctx.createImageData(n, n)
    heat.forEach((v, i) => {
      // marigold where it looked a little, chilli red where it looked most
      image.data.set([v > 0.6 ? 196 : 245, v > 0.6 ? 33 : 168, v > 0.6 ? 75 : 0, Math.round(Math.max(0, v - 0.15) * 200)], i * 4)
    })
    ctx.putImageData(image, 0, 0)
  }, [heat, show])
  return (
    <div className="relative aspect-square w-full overflow-hidden rounded-xl bg-ink">
      <img src={src} alt={alt} className="size-full object-cover" />
      {heat && show && <canvas ref={canvas} width="7" height="7" className="absolute inset-0 size-full" />}
    </div>
  )
}

export function LeafCheck({ plot, onSaved }) {
  const { t } = useLang()
  const { append } = useSession()
  const [state, setState] = useState(null)
  const [show, setShow] = useState(true)
  const busy = state && (state.phase === 'loading' || state.phase === 'looking')

  const run = async (src, source) => {
    setState({ phase: 'loading', src })
    try {
      const ai = await import('../../ai.js')
      await ai.loadAi()
      setState({ phase: 'looking', src })
      await new Promise((r) => setTimeout(r, 30))
      const img = await ai.loadImage(src)
      const result = await ai.classify(img, plot.crop)
      const thumb = ai.thumbnail(img)
      let saved = false
      if (result.label !== 'not_a_leaf') {
        const { label, crop, conf, unsure, top, heat } = result
        saved = (await append('photo', { plot: plot.id, data: { src: thumb, heat, ai: { label, crop, conf, unsure, top }, source } })).ok
      }
      setState({ phase: 'done', src: thumb, result, saved })
      onSaved?.(result)
    } catch (e) {
      console.error(e)
      setState({ phase: 'error', src })
    }
  }

  return (
    <Panel>
      <p className="m-0 mb-3 text-lg font-bold">{t('leaf.tips')}</p>
      <Pick onPick={run} id="leaf-file" />

      {state && (
        <div className="rise mt-4 grid gap-4 sm:grid-cols-[minmax(0,260px)_1fr]" data-testid="leaf-result">
          <div className="mx-auto w-full max-w-60 sm:max-w-none">
            <HeatPhoto src={state.src} heat={state.result?.heat} show={show && !state.result?.unsure} />
            {state.result && !state.result.unsure && state.result.label !== 'not_a_leaf' && (
              <Button small className="mt-2" icon={show ? EyeOff : Eye} onClick={() => setShow(!show)}>{show ? t('leaf.hide') : t('leaf.where')}</Button>
            )}
          </div>
          <div>
            {busy && <p className="m-0 animate-pulse text-xl font-bold">{t(state.phase === 'loading' ? 'leaf.loading' : 'leaf.looking')}</p>}
            {state.phase === 'error' && <p role="alert" className="m-0 text-xl font-bold text-chilli">{t('check.failed')}</p>}
            {state.phase === 'done' && <Result result={state.result} saved={state.saved} plot={plot} />}
          </div>
        </div>
      )}

      {!busy && (
        <>
          <p className="mt-5 mb-2 text-sm font-bold text-muted">{t('check.samples')}</p>
          <div className="grid grid-cols-4 gap-2 sm:grid-cols-5">
            {samples.map((s) => (
              <button key={s.file} type="button" data-testid={`sample-${s.file.replace('.jpg', '')}`} onClick={() => run(SAMPLE_URLS[`../../assets/samples/${s.file}`], 'sample')} className="overflow-hidden rounded-xl border-2 border-line hover:border-ink">
                <img src={SAMPLE_URLS[`../../assets/samples/${s.file}`]} alt={t(`d.${s.cls}`)} className="aspect-square w-full object-cover" />
              </button>
            ))}
          </div>
          <p className="mt-2 mb-0 text-xs text-muted">{t('leaf.samples')}</p>
        </>
      )}
    </Panel>
  )
}

function Result({ result, saved, plot }) {
  const { t } = useLang()
  const { label, unsure, conf, top, crop, ms } = result
  const simple = (key, textKey) => (
    <>
      <h3 className="sign m-0 text-3xl">{t(key)}</h3>
      <p className="mt-2 font-semibold">{t(textKey)}</p>
    </>
  )
  if (label === 'not_a_leaf') return simple('leaf.notleaf', 'leaf.notleafText')
  const others = top.slice(unsure ? 0 : 1).filter((x) => x.p >= 0.05 && x.label !== 'not_a_leaf')
  const healthy = label.endsWith('_healthy')
  const step = healthy ? t('s.healthy') : t(`s.${label}`)
  const title = unsure ? t('leaf.unsure') : label === 'other_leaf' ? t('leaf.otherleaf') : t(`d.${label}`)
  const found = crop && CROP_OF[crop]

  return (
    <div className="space-y-2">
      <h3 className="sign m-0 text-4xl" data-testid="diagnosis" data-label={label}>{title}</h3>
      {unsure && <p className="m-0 font-semibold">{t('leaf.unsureText')}</p>}
      {label === 'other_leaf' && !unsure && <p className="m-0 font-semibold">{t('leaf.otherleafText')}</p>}
      {!unsure && label !== 'other_leaf' && (
        <>
          <p className="m-0 font-bold">{t('leaf.sure', { p: Math.min(99, Math.round(conf * 100)) })}</p>
          <Meter value={conf * 100} color={healthy ? 'var(--color-sky2)' : 'var(--color-chilli)'} />
          {found && found !== plot.crop && <p className="m-0 rounded-lg bg-marigold/25 p-2 font-bold">{t('leaf.mismatch', { found: t(`crop.${found}`), crop: t(`crop.${plot.crop}`) })}</p>}
          <div className="rounded-xl border-2 border-ink p-3">
            <p className="m-0 text-sm font-bold text-muted">{t('leaf.firstStep')}</p>
            <p className="m-0 mb-2 text-lg font-bold">{step}</p>
            <Listen sentences={[t(`d.${label}`), step]} />
          </div>
        </>
      )}
      {others.length > 0 && (
        <p className="m-0 text-sm text-muted">
          {t('leaf.also')}: {others.map((x) => `${t(`d.${x.label}`)} ${Math.min(99, Math.round(x.p * 100))}%`).join(', ')}
        </p>
      )}
      <p className="m-0 text-sm font-semibold text-muted">{t('leaf.confirm')}</p>
      <p className="m-0 text-xs text-muted">{t('leaf.onDevice', { s: (ms / 1000).toFixed(1) })}{saved ? `. ${t('leaf.sent')}` : ''}</p>
    </div>
  )
}

function GrainCheck({ plot, go }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const [grade, setGrade] = useState(null)
  const [busy, setBusy] = useState(false)
  const [moisture, setMoisture] = useState(FAQ[plot.crop].moisture)
  const [saved, setSaved] = useState(!!village.grades[plot.id])
  const run = async (src) => {
    setBusy(true)
    setSaved(false)
    await new Promise((r) => setTimeout(r, 30))
    try {
      setGrade(await gradeGrain(src, plot.crop))
    } catch {
      setGrade({ ok: false })
    }
    setBusy(false)
  }
  const v = grade?.ok ? verdictFor(grade, moisture) : null
  const advice = !v ? null : v.pass ? 'grain.ready' : v.fails.includes('moisture') ? 'grain.dry' : v.fails.includes('foreign') && grade.afterWinnow <= v.limit.foreign && v.fails.length === 1 ? 'grain.winnow' : 'grain.sort'
  const save = async () => {
    const data = { pass: v.pass, foreign: grade.foreign, damaged: grade.damaged, broken: grade.broken, moisture, grains: grade.grains }
    if ((await append('grade', { plot: plot.id, data })).ok) (setSaved(true), toast(t('saved')))
  }

  return (
    <Panel>
      <p className="m-0 mb-3 text-lg font-bold">{t('grain.take')}</p>
      <Pick onPick={run} id="grain-file" />
      <div className="mt-2 flex flex-wrap gap-2">
        <Button small onClick={() => run(sampleGrain(plot.crop, false))} data-testid="grain-clean">{t('grain.clean')}</Button>
        <Button small onClick={() => run(sampleGrain(plot.crop, true))} data-testid="grain-dusty">{t('grain.dusty')}</Button>
      </div>
      <Field label={`${t('grain.moisture')}: ${moisture}%`} className="mt-3">
        <input type="range" min="8" max="24" step="0.5" value={moisture} onChange={(e) => (setMoisture(+e.target.value), setSaved(false))} />
      </Field>
      {busy && <p className="animate-pulse text-lg font-bold">{t('grain.counting')}</p>}
      {grade && !grade.ok && !busy && <p role="alert" className="mt-3 font-bold text-chilli">{t('grain.notGrain')}</p>}
      {v && !busy && (
        <div className="rise mt-4 space-y-3" data-testid="grain-result">
          <p className="painted sign m-0 px-4 py-3 text-3xl" style={{ background: v.pass ? '#1d5fd6' : '#f5a800', color: v.pass ? '#fff' : '#17134a' }}>{t(advice)}</p>
          <img src={grade.overlay} alt="" className="w-full rounded-xl" />
          <table>
            <tbody>
              {[['foreign', grade.foreign], ['damaged', grade.damaged], ['broken', grade.broken], ['moist', moisture]].map(([k, value]) => {
                const limit = v.limit[k === 'moist' ? 'moisture' : k]
                return (
                  <tr key={k}>
                    <td className="font-bold">{t(`grain.${k}`)}</td>
                    <td className={`font-extrabold ${value > limit ? 'text-chilli' : ''}`}>{value}%</td>
                    <td className="text-muted">{t('grain.max', { v: limit })}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm font-semibold">
            <span>{t('grain.count', { n: grade.grains })}</span>
            {Object.entries(KIND).filter(([k]) => grade.counts[k]).map(([k, x]) => (
              <span key={k} className="flex items-center gap-1"><i className="size-3 rounded-sm border-2" style={{ borderColor: x.color }} />{grade.counts[k]} {x.label}</span>
            ))}
          </div>
          {grade.foreign > grade.afterWinnow && <p className="m-0 font-bold">{t('grain.gain', { a: grade.foreign, b: grade.afterWinnow })}</p>}
          <details className="text-sm text-muted">
            <summary className="font-bold">{t('how')}</summary>
            {t('grain.how')}
          </details>
          <div className="flex flex-wrap gap-2">
            <Button kind="primary" onClick={save} disabled={saved} data-testid="grain-save">{saved ? t('saved') : t('save')}</Button>
            <Button onClick={() => go('sell')}>{t('grain.sell')}</Button>
          </div>
        </div>
      )}
    </Panel>
  )
}

function siren() {
  const Audio = window.AudioContext || window.webkitAudioContext
  if (!Audio) return
  const ctx = new Audio()
  const osc = ctx.createOscillator()
  const gain = ctx.createGain()
  osc.type = 'square'
  gain.gain.value = 0.15
  osc.connect(gain).connect(ctx.destination)
  for (let i = 0; i < 6; i++) osc.frequency.setValueAtTime(i % 2 ? 620 : 980, ctx.currentTime + i * 0.3)
  osc.start()
  osc.stop(ctx.currentTime + 1.8)
  osc.onended = () => ctx.close()
}

function Guard({ plot }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const [watching, setWatching] = useState(false)
  const [note, setNote] = useState('')
  const [alarm, setAlarm] = useState(true)
  const [shot, setShot] = useState(null)
  const video = useRef(null)
  const lastSeen = useRef({})
  const alarmRef = useRef(alarm)
  alarmRef.current = alarm

  const report = async (animal, p, thumb) => {
    if (Date.now() - (lastSeen.current[animal] || 0) < 60000) return
    lastSeen.current[animal] = Date.now()
    if (alarmRef.current) siren()
    const res = await append('guard', { plot: plot.id, data: { animal, p, src: thumb } })
    if (res.ok) toast(`${t('guard.seen', { animal: t(`an.${animal}`) })}. ${t('guard.alerted')}`, 'bad')
  }

  const check = async (source) => {
    const ai = await import('../../ai.js')
    const result = await ai.detectAnimal(source)
    const thumb = ai.thumbnail(source, 240)
    setShot({ thumb, ...result })
    setNote(result.animal ? t('guard.seen', { animal: t(`an.${result.animal}`) }) : t('guard.none'))
    if (result.animal) await report(result.animal, result.p, thumb)
  }

  const test = async (src) => {
    setNote(t('guard.moving'))
    try {
      const ai = await import('../../ai.js')
      await check(await ai.loadImage(src))
    } catch {
      setNote(t('check.failed'))
    }
  }

  // Watch the camera: look for movement cheaply, and only then ask the network what it is.
  useEffect(() => {
    if (!watching) return
    let stream
    let timer
    let stopped = false
    let previous
    let checking = false
    const small = document.createElement('canvas')
    small.width = 48
    small.height = 36
    const ctx = small.getContext('2d', { willReadFrequently: true })
    ;(async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
        if (stopped) return stream.getTracks().forEach((x) => x.stop())
        video.current.srcObject = stream
        await video.current.play()
        const ai = await import('../../ai.js')
        await ai.loadAi()
        setNote(t('guard.watching'))
        timer = setInterval(async () => {
          if (checking || video.current.readyState < 2) return
          ctx.drawImage(video.current, 0, 0, 48, 36)
          const d = ctx.getImageData(0, 0, 48, 36).data
          let change = 0
          if (previous) for (let i = 0; i < d.length; i += 4) change += Math.abs(d[i + 1] - previous[i + 1])
          previous = d
          if (change / (48 * 36) < 6) return
          checking = true
          setNote(t('guard.moving'))
          await check(video.current).catch(() => {})
          checking = false
        }, 800)
      } catch {
        setNote(t('guard.nocam'))
        setWatching(false)
      }
    })()
    return () => {
      stopped = true
      clearInterval(timer)
      stream?.getTracks().forEach((x) => x.stop())
    }
  }, [watching])

  const near = new Set([plot.id, ...neighbours(plot.id)])
  const history = village.sightings.filter((s) => near.has(s.plot)).slice(-5).reverse()

  return (
    <Panel title={t('guard.title')}>
      <p className="mt-0 font-semibold">{t('guard.intro')}</p>
      <div className="flex flex-wrap items-center gap-2">
        <Button kind={watching ? 'danger' : 'primary'} icon={watching ? VideoOff : Video} onClick={() => (setWatching(!watching), setNote(''))}>{watching ? t('guard.stop') : t('guard.start')}</Button>
        <Pick onPick={test} label={t('guard.test')} id="guard-file" />
        <label className="flex items-center gap-2 font-bold"><input type="checkbox" checked={alarm} onChange={(e) => setAlarm(e.target.checked)} /> <Siren className="size-4" /> {t('guard.siren')}</label>
      </div>
      <video ref={video} playsInline muted className={`mt-3 w-full rounded-xl bg-ink ${watching ? '' : 'hidden'}`} />
      {shot && !watching && <img src={shot.thumb} alt="" className="mt-3 w-40 rounded-xl" />}
      <p className="mb-0 text-lg font-bold" data-testid="guard-note" aria-live="polite">{note}</p>
      {history.length > 0 && (
        <>
          <h3 className="mb-1 text-base font-bold">{t('guard.history')}</h3>
          <ul className="m-0 list-none space-y-1 p-0">
            {history.map((s) => <li key={s.id} className="rounded-lg bg-paper px-3 py-1.5 font-semibold">{t(`an.${s.animal}`)}, {s.plot}, {simDate(s.at)}</li>)}
          </ul>
        </>
      )}
      <p className="mb-0 text-sm text-muted">{t('guard.honest')}</p>
    </Panel>
  )
}
