import { useMemo, useRef, useState } from 'react'
import { Play, Check, RotateCcw, ArrowLeft } from 'lucide-react'
import { Button, Panel, Session, VillageMap, useLang, rupees } from '../ui.jsx'
import Farmer from './Farmer.jsx'
import { HeatPhoto } from './farmer/Check.jsx'
import { describe, who } from './staff/common.js'
import { toast } from '../store.js'
import { gradeGrain, sampleGrain, verdictFor } from '../grain.js'
import { forbidden, hashOf, invalid, uid, verifyChain } from '../../shared/events.js'
import { derive, fingerprint, phoneOf, simDate } from '../../shared/engine.js'
import { converse } from '../../shared/bot.js'
import { sampleWeather } from '../../shared/farm.js'
import { neighbours } from '../../shared/plots.js'

const SAMPLE = import.meta.glob('../assets/samples/*.jpg', { eager: true, query: '?url', import: 'default' })
const HERO = 'P-106'

// A private copy of the village. Nothing done here touches real records.
function useSandbox() {
  const [events, setEvents] = useState([])
  const ref = useRef([])
  const village = useMemo(() => derive(events), [events])
  const add = (who_, type, plot, data) => {
    const reason = who_.role !== 'system' && (forbidden(who_, type, plot) || invalid(type, data))
    if (reason) {
      toast(reason, 'bad')
      return { ok: false, error: reason }
    }
    const list = ref.current
    const e = { id: uid(), dev: 'demo', at: Date.now(), type, actor: who_.name, role: who_.role, prev: list.at(-1)?.hash || 'start', ...(plot && { plot }), ...(data && { data }) }
    if (type === 'lot') e.data = { ...data, print: fingerprint(list, plot) }
    e.hash = hashOf(e)
    ref.current = [...list, e]
    setEvents(ref.current)
    return { ok: true, id: e.id }
  }
  const reset = () => ((ref.current = []), setEvents([]))
  return { events, village, add, reset, list: ref }
}

export default function Judge({ onExit }) {
  const { lang } = useLang()
  const box = useSandbox()
  const [plot, setPlot] = useState(HERO)
  const tab = useState('today')
  const [step, setStep] = useState(0)
  const [busy, setBusy] = useState(false)
  const [shown, setShown] = useState(null)

  const farmerOf = (id) => ({ role: 'farmer', plot: id, name: derive([]).byId[id].farmer })
  const officer = { role: 'officer', name: 'Officer Priya' }
  const admin = { role: 'admin', name: 'Admin' }
  const buyer = { role: 'buyer', name: 'Sai Traders' }
  const live = () => derive(box.list.current)

  const talk = (id, text, channel) => {
    const village = live()
    const out = converse({ village, phone: phoneOf(id), text, weather: sampleWeather(village.sky === 'cloudy'), channel })
    box.add(farmerOf(id), 'sms', id, { dir: 'in', phone: phoneOf(id), text, channel })
    for (const e of out.events) box.add(farmerOf(id), e.type, e.plot, e.data)
    box.add({ role: 'system', name: 'AgriVision line' }, 'sms', id, { dir: 'out', phone: phoneOf(id), text: out.reply, channel, lang: out.lang })
    return out
  }

  const STEPS = [
    {
      title: 'Monsoon clouds hide the village',
      line: 'A satellite cannot see through cloud, so the map stops guessing.',
      run: () => {
        setPlot(HERO)
        tab[1]('today')
        box.add(admin, 'sky', null, { sky: 'cloudy' })
      },
    },
    {
      title: 'Shanta photographs one leaf',
      line: 'The AI reads it on the phone. No internet, no server.',
      run: async () => {
        setPlot(HERO)
        tab[1]('today')
        const ai = await import('../ai.js')
        const img = await ai.loadImage(SAMPLE['../assets/samples/maize_northern_blight.jpg'])
        const r = await ai.classify(img, 'Maize')
        const src = ai.thumbnail(img)
        box.add(farmerOf(HERO), 'photo', HERO, { src, heat: r.heat, ai: { label: r.label, crop: r.crop, conf: r.conf, unsure: r.unsure, top: r.top }, source: 'sample' })
        setShown({ kind: 'photo', src, heat: r.heat, text: `${r.label.replaceAll('_', ' ')}, ${Math.min(99, Math.round(r.conf * 100))}% sure, ${(r.ms / 1000).toFixed(1)} s on this device` })
      },
    },
    {
      title: 'The officer confirms and advises',
      line: 'A person decides. The AI only sorts the queue.',
      run: () => {
        box.add(officer, 'verdict', HERO, { confirmed: true, note: 'Remove the worst leaves and spray the advised fungicide this evening.' })
        setShown({ kind: 'text', text: 'Damage confirmed. The advice now shows and can be heard on her phone.' })
      },
    },
    {
      title: 'Neighbours hear before they see spots',
      line: 'Every touching plot gets a warning.',
      run: () => {
        const to = neighbours(HERO)
        box.add(officer, 'warn', HERO, { to })
        setPlot(to[0])
        tab[1]('today')
        setShown({ kind: 'text', text: `Warning sent to ${to.join(', ')}. The phone now shows ${to[0]}.` })
      },
    },
    {
      title: 'A farmer with a basic phone sends 1',
      line: 'Same answer by SMS, in Telugu.',
      run: () => {
        const id = neighbours(HERO)[0]
        talk(id, 'TE', 'sms')
        const out = talk(id, '1', 'sms')
        setShown({ kind: 'sms', ask: '1', text: out.reply })
      },
    },
    {
      title: 'At night an animal walks in',
      line: 'The field camera rings and tells the neighbours. Simulated here.',
      run: () => {
        setPlot(HERO)
        box.add(farmerOf(HERO), 'guard', HERO, { animal: 'boar', p: 0.8 })
        setShown({ kind: 'text', text: 'Wild boar alert sent to the plots next to P-106.' })
      },
    },
    {
      title: 'At harvest, grain is graded from a photo',
      line: 'Winnowing first gets a better price.',
      run: async () => {
        setPlot(HERO)
        const dirty = await gradeGrain(sampleGrain('Maize', true), 'Maize')
        const clean = await gradeGrain(sampleGrain('Maize', false), 'Maize')
        const v = verdictFor(clean, 13)
        box.add(farmerOf(HERO), 'grade', HERO, { pass: v.pass, foreign: clean.foreign, damaged: clean.damaged, broken: clean.broken, moisture: 13, grains: clean.grains })
        setShown({ kind: 'text', text: `Before winnowing ${dirty.foreign}% husk and dust, after ${clean.foreign}%.` })
      },
    },
    {
      title: 'A buyer offers, she accepts',
      line: 'No middleman needed to agree a price.',
      run: () => {
        setPlot(HERO)
        tab[1]('sell')
        const lot = box.add(farmerOf(HERO), 'lot', HERO, { qtl: 40, price: 2410, grade: 'FAQ', moisture: 13 })
        const offer = box.add(buyer, 'offer', HERO, { lot: lot.id, price: 2460 })
        box.add(farmerOf(HERO), 'deal', HERO, { lot: lot.id, offer: offer.id })
        setShown({ kind: 'text', text: `Sold 40 quintals at ₹2,460: ${rupees(40 * 2460)}.` })
      },
    },
    {
      title: 'The buyer checks the record',
      line: 'Any changed or removed entry would break the seal.',
      run: () => {
        const lot = live().lots.at(-1)
        const ok = verifyChain(box.list.current).ok && fingerprint(live().log, lot.plot, lot.id) === lot.print
        setShown({ kind: 'text', text: ok ? `All ${box.list.current.length} records intact. Fingerprint ${lot.print}.` : 'Records do not match.' })
      },
    },
  ]

  const run = async (i) => {
    setBusy(true)
    try {
      await STEPS[i].run()
      setStep(i + 1)
    } catch (e) {
      console.error(e)
      toast('That step could not run on this device', 'bad')
    }
    setBusy(false)
  }

  const session = {
    user: { ...farmerOf(plot), id: plot },
    village: box.village,
    events: box.events,
    append: async (type, { plot: p, data } = {}) => box.add(farmerOf(plot), type, p, data),
    phoneLine: async (p, text, channel) => talk(p, text, channel),
    checkLot: async (lot) => verifyChain(box.list.current).ok && fingerprint(live().log, lot.plot, lot.id) === lot.print,
    serverMode: false,
  }

  return (
    <div className="mx-auto max-w-7xl px-3 py-4">
      <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <Button small icon={ArrowLeft} onClick={onExit}>Exit demo</Button>
        <h1 className="sign m-0 text-3xl">One season in nine steps</h1>
        <Button small icon={RotateCcw} onClick={() => (box.reset(), setStep(0), setShown(null), setPlot(HERO), tab[1]('today'))}>Start again</Button>
      </header>
      <div className="grid gap-4 lg:grid-cols-[320px_390px_1fr]">
        <ol className="m-0 list-none space-y-2 p-0">
          {STEPS.map((s, i) => (
            <li key={s.title} className={`rounded-xl border-2 p-3 ${i === step ? 'border-ink bg-white' : 'border-line bg-white/60'}`}>
              <div className="flex items-start gap-2">
                <b className="sign w-6 text-2xl text-brand">{i < step ? <Check className="size-5" /> : i + 1}</b>
                <div className="flex-1">
                  <p className="m-0 font-bold">{s.title}</p>
                  {i === step && (
                    <>
                      <p className="m-0 mb-2 text-sm text-muted">{s.line}</p>
                      <Button small kind="sun" icon={Play} disabled={busy} data-testid="step-run" onClick={() => run(i)}>{busy ? 'Working' : 'Do it'}</Button>
                    </>
                  )}
                </div>
              </div>
            </li>
          ))}
        </ol>

        <section aria-label="Farmer phone" className="mx-auto w-full max-w-[390px]">
          <div className="rounded-[2.2rem] border-[10px] border-ink bg-paper">
            <div className="h-[720px] overflow-y-auto rounded-[1.6rem] px-3 pt-3" lang={lang}>
              <Session.Provider value={session}>
                <Farmer key={plot} embedded tabState={tab} />
              </Session.Provider>
            </div>
          </div>
        </section>

        <div className="space-y-4">
          {shown && (
            <Panel className="rise" data-testid="shown">
              {shown.kind === 'photo' && <div className="mb-2 max-w-56"><HeatPhoto src={shown.src} heat={shown.heat} show /></div>}
              {shown.kind === 'sms' && <p className="m-0 mb-2 ml-auto w-fit rounded-lg bg-ink px-3 py-1 font-bold text-white">{shown.ask}</p>}
              <p className="m-0 text-lg font-bold">{shown.text}</p>
            </Panel>
          )}
          <Panel title="Village radar" action={<span className="text-xs font-bold text-muted">Satellite values are simulated</span>}>
            <VillageMap village={box.village} selected={plot} onSelect={setPlot} tall={false} />
          </Panel>
          <Panel title="Record">
            {box.events.length === 0 && <p className="m-0 text-muted">Each action appears here, sealed.</p>}
            <ul className="m-0 max-h-56 list-none overflow-y-auto p-0 text-sm">
              {box.events.slice().reverse().map((e) => (
                <li key={e.id} className="border-b border-line py-1"><b>{e.plot} {describe(e)}</b><span className="block text-muted">{who(e)}, {simDate(e.at)}, seal {e.hash.slice(0, 8)}</span></li>
              ))}
            </ul>
          </Panel>
        </div>
      </div>
    </div>
  )
}
