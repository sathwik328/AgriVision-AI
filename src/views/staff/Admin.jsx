import { useEffect, useState } from 'react'
import QRCode from 'qrcode'
import { ShieldCheck, FileDown, FlaskRound, Cloud, Clock, RotateCcw, Megaphone, UserPlus } from 'lucide-react'
import { Button, Chip, Field, Meter, Panel, Sheet, Tabs, VillageMap, rupees, useSession } from '../../ui.jsx'
import { HeatPhoto } from '../farmer/Check.jsx'
import { CARD } from './card.js'
import { csv, describe, label, when, who } from './common.js'
import { DEMO_STAFF, serverInfo, toast } from '../../store.js'
import { saveFile } from '../../platform.js'
import { DEFAULT_MONEY, STATUS, money, phoneOf, simDate } from '../../../shared/engine.js'
import { verifyChain } from '../../../shared/events.js'
import { neighbours } from '../../../shared/plots.js'

const TABS = ['Village', 'Spread', 'Impact', 'Records', 'People', 'AI', 'Phones', 'Demo']

export default function Admin() {
  const [tab, setTab] = useState('Village')
  const View = { Village, Spread, Impact, Records, People, AI: ModelCard, Phones, Demo }[tab]
  return (
    <div className="space-y-4">
      <Tabs value={tab} onChange={setTab} options={TABS.map((t) => ({ value: t, label: t }))} />
      <View />
    </div>
  )
}

function Stat({ value, name, tone }) {
  return (
    <div className="rounded-2xl border border-line bg-white p-3">
      <p className={`sign m-0 text-5xl ${tone || ''}`}>{value}</p>
      <p className="m-0 font-bold text-muted">{name}</p>
    </div>
  )
}

function Village() {
  const { village, append } = useSession()
  const [filter, setFilter] = useState('all')
  const [picked, setPicked] = useState(null)
  const count = (s) => village.plots.filter((p) => p.status === s).length
  const plot = picked && village.byId[picked]
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat value={count('stress')} name="Stressed plots" tone="text-chilli" />
        <Stat value={count('hidden')} name="Under cloud" />
        <Stat value={village.plots.filter((p) => p.stage === 'review' || p.stage === 'photo').length} name="Waiting for the officer" />
        <Stat value={village.plots.filter((p) => p.overdue).length} name="Past 48 hours" tone="text-chilli" />
      </div>
      <Panel
        title="Village radar"
        action={<span className="text-xs font-bold text-muted">Satellite values are simulated</span>}
      >
        <div className="mb-3 flex flex-wrap gap-2">
          {['all', ...Object.keys(STATUS)].map((s) => (
            <Button key={s} small kind={filter === s ? 'primary' : 'ghost'} aria-pressed={filter === s} onClick={() => setFilter(s)}>{s === 'all' ? 'All' : STATUS[s].label}</Button>
          ))}
        </div>
        {filter === 'all' ? (
          <VillageMap village={village} selected={picked} onSelect={setPicked} />
        ) : (
          <ul className="m-0 grid list-none gap-2 p-0 sm:grid-cols-2">
            {village.plots.filter((p) => p.status === filter).map((p) => (
              <li key={p.id}><Button className="w-full" onClick={() => setPicked(p.id)}>{p.id} {p.farmer}</Button></li>
            ))}
            {count(filter) === 0 && <li className="text-muted">No plot is in this state.</li>}
          </ul>
        )}
      </Panel>
      {village.clusters.length > 0 && (
        <Panel title="Stress that is spreading">
          {village.clusters.map((c) => {
            const next = [...new Set(c.flatMap(neighbours))].filter((id) => !c.includes(id))
            return (
              <div key={c.join()} className="flex flex-wrap items-center justify-between gap-2 border-b border-line py-2">
                <p className="m-0 font-bold">{c.join(', ')}<small className="block font-medium text-muted">Next to them: {next.join(', ')}</small></p>
                <Button small kind="sun" icon={Megaphone} data-testid="cluster-warn" onClick={async () => (await append('warn', { plot: c[0], data: { to: next } })).ok && toast(`Warning sent to ${next.length} farmers`)}>Warn neighbours</Button>
              </div>
            )
          })}
        </Panel>
      )}
      {plot && (
        <Sheet title={`${plot.id} ${plot.farmer}`} onClose={() => setPicked(null)}>
          <Chip status={plot.status} />
          <p className="m-0 font-semibold">{plot.crop}, {plot.area} ha, phone {phoneOf(plot.id)}. Signal confidence {Math.round(plot.conf * 100)}%.</p>
          {plot.photo?.src && <div className="max-w-60"><HeatPhoto src={plot.photo.src} heat={plot.photo.heat} show={plot.photo.ai && !plot.photo.ai.unsure} /></div>}
          {plot.photo?.ai && <p className="m-0 font-bold">{plot.photo.ai.unsure ? 'AI is not sure' : label(plot.photo.ai.label)} {Math.min(99, Math.round(plot.photo.ai.conf * 100))}%</p>}
          <p className="m-0">{plot.verdict ? `Officer: ${plot.verdict.confirmed ? 'damage confirmed' : 'no damage'}, ${simDate(plot.verdict.at)}` : 'No officer decision yet.'}</p>
        </Sheet>
      )}
    </>
  )
}

const DIRECTIONS = ['North', 'North-east', 'East', 'South-east', 'South', 'South-west', 'West', 'North-west']

function Spread() {
  const { village, append } = useSession()
  const [wind, setWind] = useState(village.wind || { from: 225, speed: 12, humidity: 78 })
  return (
    <Panel title="Where it could go next">
      <div className="grid gap-3 sm:grid-cols-3">
        <Field label="Wind from">
          <select value={wind.from} onChange={(e) => setWind({ ...wind, from: +e.target.value })}>
            {DIRECTIONS.map((d, i) => <option key={d} value={i * 45}>{d}</option>)}
          </select>
        </Field>
        <Field label={`Wind ${wind.speed} km/h`}><input type="range" min="0" max="40" value={wind.speed} onChange={(e) => setWind({ ...wind, speed: +e.target.value })} /></Field>
        <Field label={`Humidity ${wind.humidity}%`}><input type="range" min="30" max="100" value={wind.humidity} onChange={(e) => setWind({ ...wind, humidity: +e.target.value })} /></Field>
      </div>
      <Button small className="my-2" onClick={async () => (await append('wind', { data: wind })).ok && toast('Wind reading saved')}>Save this reading</Button>
      <VillageMap village={village} wind={wind} showSpread />
      <p className="mb-0 text-sm text-muted">The percentages come from a simple rule using distance, crop, wind and humidity. It is not a tested disease model; use it to choose where to look.</p>
    </Panel>
  )
}

function Impact() {
  const { village } = useSession()
  const [a, setA] = useState(DEFAULT_MONEY)
  const r = money(village, a)
  const fields = [['maizeYield', 'Maize yield, t/ha'], ['paddyYield', 'Paddy yield, t/ha'], ['maizePrice', 'Maize price, ₹/q'], ['paddyPrice', 'Paddy price, ₹/q'], ['loss', 'Loss if unchecked, %'], ['saved', 'Of that, saved by acting early, %'], ['fee', 'Cost per plot per season, ₹']]
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Panel title="Assumptions">
        <div className="grid grid-cols-2 gap-2">
          {fields.map(([k, name]) => <Field key={k} label={name}><input type="number" min="0" value={a[k]} onChange={(e) => setA({ ...a, [k]: +e.target.value })} /></Field>)}
        </div>
        <Button small className="mt-2" onClick={() => setA(DEFAULT_MONEY)}>Reset</Button>
      </Panel>
      <Panel title="This village, this season">
        <div className="grid grid-cols-2 gap-3">
          <Stat value={r.plots} name="Plots exposed" />
          <Stat value={rupees(r.atRisk)} name="Crop value at risk" tone="text-chilli" />
          <Stat value={rupees(r.saved)} name="Could be saved" tone="text-sky2" />
          <Stat value={rupees(r.cost)} name="Cost for 12 plots" />
        </div>
        <p className="text-xl font-extrabold" data-testid="ratio">{r.ratio ? `₹${r.ratio.toFixed(1)} saved for every rupee spent` : 'Nothing is at risk right now'}</p>
        <p className="m-0 text-sm text-muted">Value at risk = area × yield × 10 quintals a tonne × price × loss. These are assumptions to discuss, not measured results.</p>
      </Panel>
    </div>
  )
}

function Records() {
  const { village, events, checkRecords, append } = useSession()
  const [type, setType] = useState('')
  const [plot, setPlot] = useState('')
  const [result, setResult] = useState(null)
  const rows = events.filter((e) => (!type || e.type === type) && (!plot || e.plot === plot)).slice().reverse()
  const types = [...new Set(events.map((e) => e.type))].sort()

  const tamper = () => {
    const i = events.findIndex((e) => e.data && !e.pending)
    if (i < 0) return setResult({ ok: false, text: 'Make any record first, then try again.' })
    const copy = events.filter((e) => !e.pending).map((e, j) => (j === i ? { ...e, actor: 'someone else' } : e))
    const check = verifyChain(copy)
    setResult({ ok: check.ok, text: check.ok ? 'Not detected' : `Changing one name on a copy was caught: record ${i + 1} of ${copy.length} no longer matches its seal.` })
  }

  return (
    <Panel title={`Every action is recorded (${events.length})`}>
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Action"><select value={type} onChange={(e) => setType(e.target.value)}><option value="">All</option>{types.map((x) => <option key={x}>{x}</option>)}</select></Field>
        <Field label="Plot"><select value={plot} onChange={(e) => setPlot(e.target.value)}><option value="">All</option>{village.plots.map((p) => <option key={p.id}>{p.id}</option>)}</select></Field>
        <Button icon={ShieldCheck} data-testid="verify" onClick={async () => {
          const r = await checkRecords()
          setResult({ ok: r.ok, text: r.ok ? `All ${r.count} records are intact.` : 'A record was changed or removed.' })
        }}>Check seals</Button>
        <Button icon={FlaskRound} data-testid="tamper" onClick={tamper}>Try tampering</Button>
        <Button icon={FileDown} onClick={async () => {
          try {
            await saveFile('agrivision-records.csv', csv([['time', 'user', 'role', 'action', 'plot', 'seal'], ...rows.map((e) => [new Date(e.at).toISOString(), e.actor, e.role, describe(e), e.plot || '', e.hash])]), 'text/csv')
            await append('download', { data: { what: 'record list' } })
          } catch (e) {
            toast(e.message, 'bad')
          }
        }}>CSV</Button>
      </div>
      {result && <p role="status" data-testid="verify-result" className={`font-extrabold ${result.ok ? 'text-sky2' : 'text-chilli'}`}>{result.text}</p>}
      <div className="mt-3 max-h-[60vh] overflow-auto">
        <table data-testid="records">
          <thead><tr><th>Time</th><th>Who</th><th>What</th><th>Plot</th><th>Seal</th></tr></thead>
          <tbody>
            {rows.slice(0, 200).map((e) => (
              <tr key={e.id}><td className="whitespace-nowrap">{when(e)}</td><td>{who(e)}</td><td>{describe(e)}</td><td>{e.plot}</td><td className="font-mono text-xs">{e.pending ? 'waiting' : e.hash.slice(0, 10)}</td></tr>
            ))}
          </tbody>
        </table>
        {rows.length === 0 && <p className="text-muted">No records match.</p>}
      </div>
    </Panel>
  )
}

function People() {
  const { village, addUser } = useSession()
  const [form, setForm] = useState({ id: '', name: '', pin: '', role: 'volunteer' })
  const [error, setError] = useState('')
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })
  const staff = [...DEMO_STAFF, ...village.users]
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Panel title="Staff and buyers">
        <table>
          <tbody>{staff.map((s) => <tr key={s.id}><td className="font-bold">{s.name}</td><td>{s.id}</td><td>{s.role}</td></tr>)}</tbody>
        </table>
        <p className="mb-0 text-sm text-muted">Farmers log in with their plot's phone number.</p>
      </Panel>
      <Panel title="Add a person">
        <form className="space-y-2" onSubmit={async (e) => {
          e.preventDefault()
          const r = await addUser(form)
          setError(r.ok ? '' : r.error)
          if (r.ok) (setForm({ id: '', name: '', pin: '', role: form.role }), toast('Person added'))
        }}>
          <Field label="Name"><input value={form.name} onChange={set('name')} required maxLength={60} data-testid="user-name" /></Field>
          <Field label="User ID"><input value={form.id} onChange={set('id')} required maxLength={30} data-testid="user-id" /></Field>
          <Field label="PIN"><input type="password" inputMode="numeric" value={form.pin} onChange={set('pin')} required maxLength={12} data-testid="user-pin" /></Field>
          <Field label="Role"><select value={form.role} onChange={set('role')}>{['volunteer', 'officer', 'buyer', 'admin'].map((r) => <option key={r}>{r}</option>)}</select></Field>
          {error && <p role="alert" className="m-0 font-bold text-chilli">{error}</p>}
          <Button kind="primary" type="submit" icon={UserPlus} data-testid="user-add">Add</Button>
        </form>
      </Panel>
    </div>
  )
}

const pct = (v) => (v == null ? '-' : `${Math.round(v * 100)}%`)
const GROUPS = { lab: 'Lab-style leaf photos (PlantVillage)', rice: 'Rice photos from other collections', field: 'Real field photos (PlantDoc)', notLeaf: 'Things that are not leaves' }

function ModelCard() {
  return (
    <>
      <Panel title="How good is the leaf AI, honestly">
        <p className="mt-0 font-semibold">{CARD.network}. Trained on {CARD.trainImages.toLocaleString('en-IN')} photos, tested on {CARD.testImages.toLocaleString('en-IN')} it never saw. It says "not sure" below {pct(CARD.threshold)}.</p>
        <div className="overflow-x-auto">
          <table>
            <thead><tr><th>Tested on</th><th>Photos</th><th>Right</th><th>Answers</th><th>Right when it answers</th></tr></thead>
            <tbody>
              {Object.entries(CARD.test).map(([k, v]) => (
                <tr key={k}><td className="font-bold">{GROUPS[k]}</td><td>{v.n}</td><td className="font-extrabold">{pct(v.accuracy)}</td><td>{pct(v.answered)}</td><td>{pct(v.accuracyWhenAnswered)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <h3 className="mb-1 text-base font-bold">When the plot's crop is known, as in this app</h3>
        <div className="overflow-x-auto">
          <table>
            <tbody>
              {Object.entries(CARD.withCrop).map(([k, v]) => (
                <tr key={k}><td className="font-bold">{GROUPS[k]}</td><td>{v.n}</td><td className="font-extrabold">{pct(v.accuracy)}</td><td>{pct(v.answered)}</td><td>{pct(v.accuracyWhenAnswered)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mb-0 font-bold text-chilli">Field photos are much harder than lab photos, and rice is the weakest. That is why an officer confirms every case.</p>
      </Panel>
      <Panel title="Each disease">
        {Object.entries(CARD.perClass).map(([c, [n, acc]]) => (
          <div key={c} className="grid grid-cols-[1fr_8rem_3rem] items-center gap-2 py-1">
            <span className="font-semibold">{label(c)} <small className="text-muted">({n})</small></span>
            <Meter value={acc * 100} color={acc >= 0.8 ? 'var(--color-brand)' : 'var(--color-chilli)'} />
            <b className="text-right">{pct(acc)}</b>
          </div>
        ))}
      </Panel>
      <Panel title="Where the photos came from">
        <p className="m-0 text-sm">PlantVillage (Mohanty et al. 2016, CC BY-SA 3.0), PlantDoc (Singh et al. 2020), two public rice disease collections on GitHub, and ImageNet samples for "not a leaf". Starting weights: MobileNetV3-Small (MIT).</p>
      </Panel>
    </>
  )
}

function Phones() {
  const { serverMode } = useSession()
  const [info, setInfo] = useState(null)
  const [qr, setQr] = useState('')
  useEffect(() => {
    if (!serverMode) return
    serverInfo().then(async (i) => {
      setInfo(i)
      if (i.urls[0]) setQr(await QRCode.toDataURL(i.urls[0], { margin: 1, width: 260 }))
    }).catch(() => {})
  }, [serverMode])
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Panel title="Open on a farmer's phone">
        {!serverMode && <p className="m-0 font-semibold">This copy runs only in this browser. Start the village server (<code>node server/server.mjs</code>) to let phones on the same Wi-Fi use it together.</p>}
        {serverMode && (
          <>
            {qr && <img src={qr} alt="QR code with the village server address" className="w-52 rounded-xl border-2 border-ink" />}
            {info?.urls.map((u) => <p key={u} className="m-0 text-lg font-bold break-all">{u}</p>)}
            <p className="mb-0 text-sm text-muted">The phone must be on the same Wi-Fi. Camera and microphone need https on a phone, so use the file upload there, or put the server behind a tunnel.</p>
          </>
        )}
      </Panel>
      <Panel title="SMS for basic phones">
        <p className="mt-0 font-bold">{info?.smsGateway ? 'An SMS gateway is configured.' : 'No SMS gateway yet. The simulator in the farmer app shows the replies.'}</p>
        <ol className="m-0 pl-5 font-semibold">
          <li>Install "SMS Gateway for Android" on a spare phone with a SIM.</li>
          <li>Turn on its local server and copy the address, user and password.</li>
          <li>Start the server with <code>SMS_URL</code>, <code>SMS_USER</code>, <code>SMS_PASS</code> and <code>SMS_POLL=1</code>.</li>
        </ol>
        <p className="mb-0 text-sm text-muted">Not tested against a real SIM in this build.</p>
      </Panel>
    </div>
  )
}

function Demo() {
  const { village, append } = useSession()
  const [sure, setSure] = useState(false)
  return (
    <Panel title="Controls for the demonstration">
      <div className="flex flex-wrap gap-2">
        <Button icon={Cloud} data-testid="clouds" onClick={async () => (await append('sky', { data: { sky: village.sky === 'cloudy' ? 'clear' : 'cloudy' } })).ok && toast(village.sky === 'cloudy' ? 'Sky cleared' : 'Clouds moved in')}>{village.sky === 'cloudy' ? 'Clear the sky' : 'Bring clouds'}</Button>
        {[6, 24, 120].map((h) => (
          <Button key={h} icon={Clock} data-testid={`clock-${h}`} onClick={async () => (await append('clock', { data: { hours: h } })).ok && toast(`Clock moved ${h} hours`)}>+{h} hours</Button>
        ))}
        <Button kind={sure ? 'danger' : 'ghost'} icon={RotateCcw} data-testid="reset" onClick={async () => {
          if (!sure) return setSure(true)
          if ((await append('reset', {})).ok) toast('Demo data reset')
          setSure(false)
        }}>{sure ? 'Press again to reset' : 'Reset demo data'}</Button>
      </div>
      <p className="mb-0 font-semibold">Demo time: {simDate(village.now)}. Sky: {village.sky}.</p>
    </Panel>
  )
}
