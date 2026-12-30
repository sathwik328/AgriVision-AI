import { useState } from 'react'
import { Camera } from 'lucide-react'
import { Button, Chip, Panel, Sheet, VillageMap, useSession } from '../../ui.jsx'
import { LeafCheck } from '../farmer/Check.jsx'
import { simDate } from '../../../shared/engine.js'
import { neighbours } from '../../../shared/plots.js'

export default function Volunteer() {
  const { village } = useSession()
  const [shoot, setShoot] = useState(null)
  const visits = village.plots.filter((p) => p.help && !p.verdict)

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="space-y-4">
        <Panel title="Photograph these first">
          <p className="mt-0 text-sm text-muted">One photo here tells the village the most: the answer is uncertain and neighbours depend on it.</p>
          {village.scout.length === 0 && <p className="m-0 font-semibold">Every doubtful plot has a photo. Well done.</p>}
          {village.scout.map((s, i) => {
            const p = village.byId[s.id]
            return (
              <div key={s.id} className="mb-2 flex items-center gap-3 rounded-xl border-2 border-line p-3">
                <b className="sign text-3xl text-brand">{i + 1}</b>
                <p className="m-0 flex-1 font-bold">{p.id} {p.farmer}<small className="block font-medium text-muted">{Math.round(s.q * 100)}% chance of damage, {neighbours(p.id).length} plots next to it</small></p>
                <Button small kind="sun" icon={Camera} data-testid={`scout-${p.id}`} onClick={() => setShoot(p.id)}>Photo</Button>
              </div>
            )
          })}
        </Panel>
        <Panel title={`Visit requests (${visits.length})`}>
          {visits.length === 0 && <p className="m-0 text-muted">No farmer is waiting for a visit.</p>}
          {visits.map((p) => (
            <div key={p.id} className="mb-2 flex items-center gap-3 rounded-xl border-2 border-line p-3">
              <p className="m-0 flex-1 font-bold">{p.id} {p.farmer}<small className="block font-medium text-muted">Asked {simDate(p.help)}{p.hoursLeft != null ? `, ${p.overdue ? 'now late' : `${Math.ceil(p.hoursLeft)} h left`}` : ''}</small></p>
              <Button small icon={Camera} onClick={() => setShoot(p.id)}>Photo</Button>
            </div>
          ))}
        </Panel>
      </div>
      <Panel title="Village">
        <p className="mt-0 text-sm text-muted">Tap a plot to photograph it for the farmer.</p>
        <VillageMap village={village} onSelect={setShoot} />
      </Panel>
      {shoot && (
        <Sheet title={`${shoot} ${village.byId[shoot].farmer}`} onClose={() => setShoot(null)}>
          <Chip status={village.byId[shoot].status} />
          <LeafCheck plot={village.byId[shoot]} />
        </Sheet>
      )}
    </div>
  )
}
