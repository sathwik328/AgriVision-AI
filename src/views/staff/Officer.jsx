import { useState } from 'react'
import { Check, X, Megaphone, Download, Phone, FileDown, Eye } from 'lucide-react'
import { Button, Chip, Field, Panel, VillageMap, useSession } from '../../ui.jsx'
import { HeatPhoto } from '../farmer/Check.jsx'
import { CARD } from './card.js'
import { describe, label, t, when, who } from './common.js'
import { saveFile } from '../../platform.js'
import { toast } from '../../store.js'
import { fingerprint, phoneOf, simDate } from '../../../shared/engine.js'
import { neighbours } from '../../../shared/plots.js'

const waiting = (p) => (p.stage === 'photo' || p.stage === 'review') && !p.verdict

export default function Officer() {
  const { village } = useSession()
  const claimPlots = new Set(village.claims.filter((c) => !c.seen).map((c) => c.plot))
  const queue = village.plots.filter((p) => waiting(p) || claimPlots.has(p.id)).sort((a, b) => (a.hoursLeft ?? 999) - (b.hoursLeft ?? 999))
  const [picked, setPicked] = useState(null)
  const plot = village.byId[picked || queue[0]?.id || 'P-106']

  const exportTraining = () => {
    const rows = village.allPhotos
      .map((p) => ({ plot: p.plot, image: p.src, ai: p.ai?.label, correct: village.corrections[p.id]?.label }))
      .filter((r) => r.correct && r.image)
    if (!rows.length) return toast('Correct at least one photo first', 'bad')
    saveFile('agrivision-corrections.json', JSON.stringify(rows), 'application/json').catch((e) => toast(e.message, 'bad'))
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
      <div className="space-y-4">
        <Panel title={`To do (${queue.length})`}>
          {queue.length === 0 && <p className="m-0 text-muted">Nothing is waiting. New photos and visit requests appear here.</p>}
          <ul className="m-0 list-none space-y-2 p-0" data-testid="queue">
            {queue.map((p) => (
              <li key={p.id}>
                <button type="button" data-testid={`queue-${p.id}`} onClick={() => setPicked(p.id)} className={`flex w-full items-center justify-between gap-2 rounded-xl border-2 px-3 py-2 text-left ${plot.id === p.id ? 'border-ink bg-paper' : 'border-line'}`}>
                  <span className="font-bold">{p.id} {p.farmer}<small className="block font-medium text-muted">{claimPlots.has(p.id) ? 'Damage report' : p.stage === 'photo' ? 'Needs a photo' : 'Needs your decision'}</small></span>
                  {p.hoursLeft != null && <span className={`text-sm font-extrabold ${p.overdue ? 'text-chilli' : ''}`}>{p.overdue ? 'Late' : `${Math.ceil(p.hoursLeft)} h left`}</span>}
                </button>
              </li>
            ))}
          </ul>
        </Panel>
        <Panel title="The AI against your decisions">
          <p className="sign m-0 text-4xl">{village.agreement.rate == null ? 'No cases yet' : `${village.agreement.rate}% agreed`}</p>
          <p className="m-0 mb-2 text-sm text-muted">{village.agreement.agreed} of {village.agreement.judged} photos. Tested accuracy: {Math.round(CARD.withCrop.lab.accuracy * 100)}% on lab-style photos, {Math.round(CARD.withCrop.field.accuracy * 100)}% on field photos.</p>
          <Button small icon={FileDown} onClick={exportTraining}>Export corrected photos</Button>
        </Panel>
        <Panel title="Pick any plot"><VillageMap village={village} selected={plot.id} onSelect={setPicked} tall={false} /></Panel>
      </div>
      <Case key={plot.id} plot={plot} />
    </div>
  )
}

function Case({ plot }) {
  const { village, append, serverMode } = useSession()
  const [note, setNote] = useState('')
  const [fix, setFix] = useState('')
  const [warned, setWarned] = useState(() => neighbours(plot.id))
  const [heat, setHeat] = useState(true)
  const photo = plot.photo
  const correction = photo && village.corrections[photo.id]
  const claims = village.claims.filter((c) => c.plot === plot.id).reverse()
  const records = village.log.filter((e) => e.plot === plot.id && !['login', 'logout'].includes(e.type)).reverse()

  const decide = async (confirmed) => {
    const res = await append('verdict', { plot: plot.id, data: { confirmed, note: note.trim() } })
    if (res.ok) {
      toast(confirmed ? 'Damage confirmed. The farmer has been told.' : 'Marked as no damage.')
      setNote('')
    }
  }

  const download = async () => {
    const rows = [...records].reverse().map((e) => `<tr><td>${when(e)}</td><td>${who(e)}</td><td>${esc(describe(e))}</td><td><code>${e.hash.slice(0, 16)}</code></td></tr>`).join('')
    const html = `<!doctype html><meta charset="utf-8"><title>Evidence ${plot.id}</title><style>body{font-family:system-ui;margin:32px;color:#17134a}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px;text-align:left;vertical-align:top}img{width:220px}</style>
<h1>AgriVision AI field record: ${plot.id}</h1><p>${esc(plot.farmer)}, ${plot.crop}, ${plot.area} ha. Prepared ${simDate(village.now)}. Record fingerprint <code>${fingerprint(village.log, plot.id)}</code></p>
${photo?.src ? `<p><img src="${photo.src}" alt="leaf"><br>AI reading: ${photo.ai ? `${label(photo.ai.label)} (${Math.round(photo.ai.conf * 100)}%)` : 'none'}</p>` : ''}
<table><tr><th>Time</th><th>Who</th><th>What</th><th>Seal</th></tr>${rows}</table>
<p>This is a village record kept by the AgriVision prototype. It is not an insurance or government document.</p>`
    try {
      await saveFile(`evidence-${plot.id}.html`, html, 'text/html')
      await append('download', { plot: plot.id, data: { what: 'evidence file' } })
    } catch (e) {
      toast(e.message, 'bad')
    }
  }

  return (
    <div className="space-y-4" data-testid="case">
      <Panel>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="sign m-0 text-3xl">{plot.id} {plot.farmer}</h2>
          <Chip status={plot.status} />
        </div>
        <p className="m-0 mb-3 font-semibold text-muted">{plot.crop}, {plot.area} ha. {plot.help ? 'Asked for a visit. ' : ''}{plot.drop > 0 ? `Vigour down ${plot.drop}% on the simulated satellite feed.` : ''}</p>
        <div className="grid gap-4 md:grid-cols-[minmax(0,260px)_1fr]">
          <div>
            {photo?.src ? (
              <>
                <HeatPhoto src={photo.src} heat={photo.heat} show={heat && photo.ai && !photo.ai.unsure} alt={`Leaf from ${plot.id}`} />
                <Button small className="mt-2" icon={Eye} onClick={() => setHeat(!heat)}>{heat ? 'Hide where the AI looked' : 'Show where the AI looked'}</Button>
              </>
            ) : (
              <p className="m-0 rounded-xl bg-paper p-6 text-center font-semibold text-muted">No photo yet</p>
            )}
          </div>
          <div className="space-y-3">
            {photo?.ai && (
              <div>
                <p className="m-0 text-xl font-extrabold">{photo.ai.unsure ? 'AI is not sure' : label(photo.ai.label)} {Math.min(99, Math.round(photo.ai.conf * 100))}%</p>
                <p className="m-0 text-sm text-muted">{photo.ai.top?.slice(1).map((x) => `${label(x.label)} ${Math.round(x.p * 100)}%`).join(', ')}</p>
                <p className="m-0 text-sm text-muted">Sent by {photo.by}, {simDate(photo.at)}</p>
                {correction && <p className="m-0 font-bold text-brand">Corrected to {label(correction.label)}</p>}
              </div>
            )}
            {photo && (
              <form className="flex items-end gap-2" onSubmit={async (e) => (e.preventDefault(), fix && (await append('correct', { plot: plot.id, data: { photo: photo.id, label: fix } })).ok && toast('Correction saved'))}>
                <Field label="If the AI is wrong, what is it?" className="flex-1">
                  <select value={fix} onChange={(e) => setFix(e.target.value)} data-testid="fix">
                    <option value="">Choose</option>
                    {CARD.classes.map((c) => <option key={c} value={c}>{label(c)}</option>)}
                  </select>
                </Field>
                <Button type="submit" disabled={!fix} data-testid="fix-save">Save</Button>
              </form>
            )}
            <Field label="Advice to the farmer (they see and hear this)">
              <textarea rows="2" maxLength={300} value={note} onChange={(e) => setNote(e.target.value)} data-testid="advice" />
            </Field>
            <div className="flex flex-wrap gap-2">
              <Button kind="danger" icon={Check} onClick={() => decide(true)} data-testid="confirm">Confirm damage</Button>
              <Button icon={X} onClick={() => decide(false)} data-testid="reject">No damage</Button>
              <Button icon={Download} onClick={download} data-testid="evidence">Evidence file</Button>
              <a className="inline-flex items-center gap-2 rounded-xl border-2 border-line bg-white px-4 py-2 font-bold text-ink no-underline" href={`tel:${phoneOf(plot.id)}`}><Phone className="size-5" /> Call</a>
            </div>
            {plot.verdict && <p className="m-0 font-bold" data-testid="verdict">Decision: {plot.verdict.confirmed ? 'damage confirmed' : 'no damage'} by {plot.verdict.by}, {simDate(plot.verdict.at)}</p>}
            {!serverMode && <p className="m-0 text-xs text-muted">Demo numbers are not real phones.</p>}
          </div>
        </div>
      </Panel>

      <Panel title="Warn the neighbours">
        <div className="flex flex-wrap items-center gap-3">
          {neighbours(plot.id).map((id) => (
            <label key={id} className="flex items-center gap-1.5 font-bold">
              <input type="checkbox" checked={warned.includes(id)} onChange={(e) => setWarned(e.target.checked ? [...warned, id] : warned.filter((x) => x !== id))} />
              {id} {village.byId[id].farmer}
            </label>
          ))}
          <Button small kind="sun" icon={Megaphone} disabled={!warned.length} data-testid="warn" onClick={async () => (await append('warn', { plot: plot.id, data: { to: warned } })).ok && toast(`Warning sent to ${warned.join(', ')}`)}>Send warning</Button>
        </div>
      </Panel>

      {claims.length > 0 && (
        <Panel title="Damage reports from the farmer">
          {claims.map((c) => (
            <div key={c.id} className="flex flex-wrap items-center gap-3 border-b border-line py-2">
              {c.src && <img src={c.src} alt="" className="size-20 rounded-lg object-cover" />}
              <p className="m-0 flex-1 font-semibold">{c.ref}: {c.cause}, {c.percent}% on {c.date}<small className="block text-muted">{c.note}</small></p>
              {c.seen ? <span className="text-sm font-bold text-brand">Seen by {c.seen.by}</span> : <Button small kind="primary" data-testid="claim-seen" onClick={() => append('claimSeen', { plot: plot.id, data: { claim: c.id } })}>Mark as seen</Button>}
            </div>
          ))}
        </Panel>
      )}

      <Panel title="What happened on this plot">
        {records.length === 0 && <p className="m-0 text-muted">No records yet.</p>}
        <ul className="m-0 max-h-64 list-none overflow-y-auto p-0">
          {records.slice(0, 30).map((e) => (
            <li key={e.id} className="border-b border-line py-1.5 text-sm"><b>{describe(e)}</b><span className="block text-muted">{who(e)}, {when(e)}</span></li>
          ))}
        </ul>
      </Panel>
    </div>
  )
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c])
