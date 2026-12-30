import { useState } from 'react'
import { QrCode, Check } from 'lucide-react'
import { Button, Panel, Field, Sheet, useLang, useSession, rupees } from '../../ui.jsx'
import Passport from './Passport.jsx'
import { MSP, YIELD, holdOrSell } from '../../../shared/farm.js'
import { toast } from '../../store.js'
import { simDate } from '../../../shared/engine.js'

export default function Sell({ plot, go }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const msp = MSP[plot.crop]
  const grade = village.grades[plot.id]
  const lots = village.lots.filter((l) => l.plot === plot.id).reverse()
  const [qtl, setQtl] = useState(Math.round(YIELD[plot.crop] * plot.area * 10))
  const [price, setPrice] = useState(msp)
  const [passport, setPassport] = useState(null)

  const list = async (e) => {
    e.preventDefault()
    const data = { qtl: +qtl, price: +price, grade: grade.pass ? 'FAQ' : 'below', moisture: grade.moisture }
    if ((await append('lot', { plot: plot.id, data })).ok) toast(t('sell.listed'))
  }

  return (
    <div className="space-y-4">
      <Panel>
        <p className="m-0 text-sm font-bold text-muted">{t('sell.msp')} ({t(`crop.${plot.crop}`)})</p>
        <p className="sign m-0 text-6xl" data-testid="msp">{rupees(msp)}</p>
        {grade ? (
          <p className={`m-0 font-bold ${grade.pass ? 'text-sky2' : 'text-chilli'}`}>{grade.pass ? t('sell.faq') : t('sell.belowFaq')}</p>
        ) : (
          <Button kind="sun" className="mt-2" onClick={() => go('check')}>{t('sell.gradeFirst')}</Button>
        )}
        {grade && (
          <form onSubmit={list} className="mt-3 grid grid-cols-2 items-end gap-2">
            <Field label={t('sell.qtl')}><input type="number" min="1" max="2000" required value={qtl} onChange={(e) => setQtl(e.target.value)} data-testid="lot-qtl" /></Field>
            <Field label={t('sell.price')}><input type="number" min="1" max="100000" required value={price} onChange={(e) => setPrice(e.target.value)} data-testid="lot-price" /></Field>
            <p className="m-0 font-bold">{rupees(qtl * price)}<small className={`block ${price >= msp ? 'text-sky2' : 'text-chilli'}`}>{t(price >= msp ? 'sell.above' : 'sell.below', { v: rupees(Math.abs(price - msp)) })}</small></p>
            <Button kind="primary" type="submit" data-testid="lot-list">{t('sell.list')}</Button>
          </form>
        )}
      </Panel>

      {lots.length > 0 && (
        <Panel title={t('sell.offers')}>
          <ul className="m-0 list-none space-y-3 p-0">
            {lots.map((lot) => (
              <li key={lot.id} className="rounded-xl border-2 border-line p-3">
                <div className="flex items-center justify-between gap-2">
                  <p className="m-0 font-bold">{lot.qtl} q, {rupees(lot.price)}<small className="block font-medium text-muted">{simDate(lot.at)}</small></p>
                  <Button small icon={QrCode} onClick={() => setPassport(lot)} data-testid="open-passport">{t('pass.title')}</Button>
                </div>
                {lot.deal ? (
                  <p className="mb-0 font-extrabold text-sky2">{t('sell.sold', { buyer: lot.deal.by, amount: rupees(lot.deal.price * lot.qtl) })}</p>
                ) : lot.offers.length ? (
                  lot.offers.map((o) => (
                    <div key={o.id} className="mt-2 flex items-center justify-between gap-2 rounded-lg bg-paper p-2">
                      <span className="font-bold">{o.by}: {rupees(o.price)}</span>
                      <Button small kind="primary" icon={Check} data-testid="accept-offer" onClick={async () => (await append('deal', { plot: plot.id, data: { lot: lot.id, offer: o.id } })).ok && toast(t('saved'))}>{t('sell.accept')}</Button>
                    </div>
                  ))
                ) : (
                  <p className="mb-0 text-muted">{t('sell.noOffers')}</p>
                )}
              </li>
            ))}
          </ul>
        </Panel>
      )}

      <HoldOrSell qtl={+qtl || 0} msp={msp} />
      <Khata plot={plot} />
      {passport && (
        <Sheet title={t('pass.title')} onClose={() => setPassport(null)}>
          <Passport lot={passport} />
        </Sheet>
      )}
    </div>
  )
}

function HoldOrSell({ qtl, msp }) {
  const { t } = useLang()
  const [later, setLater] = useState(Math.round(msp * 1.08))
  const [months, setMonths] = useState(3)
  const [rent, setRent] = useState(12)
  const r = holdOrSell({ qtl, price: msp, later: +later || 0, months: +months || 0, rent: +rent || 0 })
  return (
    <Panel title={t('hold.title')}>
      <div className="grid grid-cols-3 gap-2">
        <Field label={t('hold.later')}><input type="number" min="0" value={later} onChange={(e) => setLater(e.target.value)} /></Field>
        <Field label={t('hold.months')}><input type="number" min="1" max="12" value={months} onChange={(e) => setMonths(e.target.value)} /></Field>
        <Field label={t('hold.rent')}><input type="number" min="0" value={rent} onChange={(e) => setRent(e.target.value)} /></Field>
      </div>
      <p className={`mb-1 text-xl font-extrabold ${r.gain > 0 ? 'text-sky2' : 'text-chilli'}`} data-testid="hold">{t(r.gain > 0 ? 'hold.store' : 'hold.now', { v: rupees(Math.abs(r.gain)) })}</p>
      <details className="text-sm text-muted">
        <summary className="font-bold">{t('how')}</summary>
        {t('hold.how')}
      </details>
    </Panel>
  )
}

function Khata({ plot }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const [label, setLabel] = useState('')
  const [amount, setAmount] = useState('')
  const spent = village.expenses[plot.id] || []
  const lots = village.lots.filter((l) => l.plot === plot.id)
  const out = spent.reduce((s, x) => s + x.amount, 0)
  const sold = lots.reduce((s, l) => s + (l.deal ? l.deal.price * l.qtl : 0), 0)
  const expected = lots.reduce((s, l) => s + (l.deal ? 0 : l.price * l.qtl), 0)

  const add = async (e) => {
    e.preventDefault()
    if ((await append('expense', { plot: plot.id, data: { label: label.trim(), amount: +amount } })).ok) {
      setLabel('')
      setAmount('')
      toast(t('khata.added'))
    }
  }

  return (
    <Panel title={t('khata.title')}>
      <form onSubmit={add} className="grid grid-cols-[1fr_8rem_auto] items-end gap-2">
        <Field label={t('khata.on')}><input value={label} onChange={(e) => setLabel(e.target.value)} required maxLength={60} data-testid="expense-label" /></Field>
        <Field label={t('khata.amount')}><input type="number" min="1" value={amount} onChange={(e) => setAmount(e.target.value)} required data-testid="expense-amount" /></Field>
        <Button kind="primary" type="submit" data-testid="expense-add">{t('add')}</Button>
      </form>
      {spent.length === 0 && <p className="mb-0 text-sm text-muted">{t('khata.empty')}</p>}
      <ul className="my-2 list-none p-0">
        {spent.slice(-6).reverse().map((x, i) => (
          <li key={i} className="flex justify-between border-b border-line py-1.5"><span>{x.label}</span><b>{rupees(x.amount)}</b></li>
        ))}
      </ul>
      <div className="grid grid-cols-2 gap-2 text-center sm:grid-cols-4">
        {[['khata.spent', out], ['khata.sold', sold], ['khata.expected', expected], ['khata.profit', sold - out]].map(([k, v]) => (
          <div key={k} className="rounded-xl bg-paper p-2">
            <p className="m-0 text-sm font-bold text-muted">{t(k)}</p>
            <p className={`sign m-0 text-2xl ${k === 'khata.profit' && v < 0 ? 'text-chilli' : ''}`} data-testid={k}>{rupees(v)}</p>
          </div>
        ))}
      </div>
    </Panel>
  )
}
