import { useState } from 'react'
import { ShieldCheck } from 'lucide-react'
import { Button, Field, Panel, rupees, useSession } from '../../ui.jsx'
import { MSP } from '../../../shared/farm.js'
import { simDate } from '../../../shared/engine.js'
import { toast } from '../../store.js'

export default function Buyer() {
  const { village, user } = useSession()
  const open = village.lots.filter((l) => !l.deal).reverse()
  const mine = village.lots.filter((l) => l.offers.some((o) => o.by === user.name)).reverse()
  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_360px]">
      <Panel title={`Lots for sale (${open.length})`}>
        {open.length === 0 && <p className="m-0 text-muted">No lot is listed yet. A farmer lists one after grading the grain.</p>}
        <div className="space-y-3">
          {open.map((lot) => <Lot key={lot.id} lot={lot} />)}
        </div>
      </Panel>
      <Panel title="Your offers">
        {mine.length === 0 && <p className="m-0 text-muted">You have not made an offer yet.</p>}
        {mine.map((lot) => {
          const offer = lot.offers.filter((o) => o.by === user.name).at(-1)
          const won = lot.deal && lot.deal.by === user.name
          return (
            <p key={lot.id} className="m-0 border-b border-line py-2 font-bold">
              {lot.plot}: {lot.qtl} q at {rupees(offer.price)}
              <small className={`block ${won ? 'text-sky2' : 'text-muted'}`}>{won ? `Accepted. Pay ${rupees(offer.price * lot.qtl)}` : lot.deal ? 'Sold to another buyer' : 'Waiting for the farmer'}</small>
            </p>
          )
        })}
      </Panel>
    </div>
  )
}

function Lot({ lot }) {
  const { village, append, checkLot } = useSession()
  const plot = village.byId[lot.plot]
  const msp = MSP[plot.crop]
  const [price, setPrice] = useState(lot.price)
  const [check, setCheck] = useState(null)
  return (
    <article className="rounded-2xl border-2 border-line p-3" data-testid={`lot-${lot.plot}`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <p className="m-0 text-xl font-extrabold">{lot.qtl} quintals of {plot.crop.toLowerCase()}<small className="block text-base font-semibold text-muted">{lot.plot} {plot.farmer}, listed {simDate(lot.at)}</small></p>
        <p className="m-0 text-right text-xl font-extrabold">{rupees(lot.price)}<small className="block text-sm font-semibold text-muted">support price {rupees(msp)}</small></p>
      </div>
      <p className="my-2 font-semibold">{lot.grade === 'FAQ' ? 'Meets the fair average quality limit' : 'Below the quality limit'}{lot.moisture != null ? `, moisture ${lot.moisture}%` : ''}</p>
      <div className="flex flex-wrap items-end gap-2">
        <Button small icon={ShieldCheck} data-testid="buyer-check" onClick={async () => setCheck(await checkLot(lot).catch(() => false))}>Check records</Button>
        {check != null && <span role="status" className={`font-extrabold ${check ? 'text-sky2' : 'text-chilli'}`}>{check ? 'Records unchanged since listing' : 'Records do not match'}</span>}
      </div>
      <form className="mt-2 flex items-end gap-2" onSubmit={async (e) => (e.preventDefault(), (await append('offer', { plot: lot.plot, data: { lot: lot.id, price: +price } })).ok && toast('Offer sent to the farmer'))}>
        <Field label="Your price per quintal" className="flex-1"><input type="number" min="1" max="100000" value={price} onChange={(e) => setPrice(e.target.value)} required data-testid="offer-price" /></Field>
        <Button kind="primary" type="submit" data-testid="offer-send">Offer {rupees(price * lot.qtl)}</Button>
      </form>
    </article>
  )
}
