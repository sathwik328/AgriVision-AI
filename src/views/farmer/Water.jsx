import { useState } from 'react'
import { Droplets, SprayCan, RefreshCw } from 'lucide-react'
import { Button, Panel, Field, useLang, useSession } from '../../ui.jsx'
import { hourLabel, sprayWindow, waterPlan } from '../../../shared/farm.js'
import { toast } from '../../store.js'

export default function Water({ plot, weather, live, setLive }) {
  const { t } = useLang()
  const { village, append } = useSession()
  const [pump, setPump] = useState(600)
  const given = village.given[plot.id] || 0
  const plan = waterPlan(plot, weather, given, pump > 0 ? pump : 600)
  const window_ = sprayWindow(weather.hours)
  const tone = plan.action === 'water' ? ['#1d5fd6', '#fff'] : plan.action === 'wait' ? ['#cfd6e4', '#17134a'] : ['#fff', '#17134a']

  return (
    <div className="space-y-4">
      <section className="painted p-5" style={{ background: tone[0], color: tone[1] }} data-testid="water-sign">
        <h1 className="sign m-0 text-5xl">{t(`water.${plan.action === 'water' ? 'now' : plan.action}`)}</h1>
        <div className="mt-3 grid grid-cols-3 gap-2 text-center">
          {[[plan.deficit, 'water.mm'], [plan.litres.toLocaleString('en-IN'), 'water.litres'], [plan.hours, 'water.hours']].map(([v, k]) => (
            <div key={k}>
              <p className="sign m-0 text-4xl" data-testid={k}>{v}</p>
              <p className="m-0 text-sm font-bold opacity-85">{t(k)}</p>
            </div>
          ))}
        </div>
        <Button kind="sun" className="mt-4" icon={Droplets} disabled={plan.deficit <= 0} data-testid="water-did" onClick={async () => (await append('water', { plot: plot.id, data: { mm: plan.deficit } })).ok && toast(t('water.saved'))}>
          {t('water.did')}
        </Button>
      </section>

      <Panel title={t('spray.title')}>
        <p className="m-0 flex items-center gap-3 text-2xl font-extrabold" data-testid="spray">
          <SprayCan className="size-7 text-brand" />
          {window_ ? `${t(window_.day ? 'tomorrow' : 'today')} ${hourLabel(window_.from)} – ${hourLabel(window_.to)}` : t('spray.none')}
        </p>
        <div className="mt-3 flex h-12 items-end gap-px" aria-hidden="true">
          {weather.hours.map((h, i) => (
            <i key={i} className={`flex-1 rounded-t ${h.h >= 6 && h.h <= 18 && h.wind < 15 && h.rain < 30 && h.temp < 34 ? 'bg-brand' : 'bg-line'}`} style={{ height: `${30 + Math.min(70, h.wind * 3)}%` }} />
          ))}
        </div>
        <p className="mb-0 font-semibold">{t('spray.only')}</p>
        <details className="text-sm text-muted">
          <summary className="font-bold">{t('how')}</summary>
          {t('spray.how')}
        </details>
      </Panel>

      <Panel title={live ? t('water.liveData') : t('water.sampleData')} action={<Button small icon={RefreshCw} onClick={() => setLive(!live)} aria-pressed={live} data-testid="live-weather">{live ? t('water.sampleData') : t('water.live')}</Button>}>
        <div className="grid grid-cols-3 gap-2 text-center text-sm font-bold">
          {weather.next.slice(0, 3).map((d, i) => (
            <div key={i} className="rounded-xl bg-paper p-2">
              <p className="m-0 text-muted">{i === 0 ? t('today') : i === 1 ? t('tomorrow') : '+2'}</p>
              <p className="m-0 text-lg">{Math.round(d.rain)} mm</p>
            </div>
          ))}
        </div>
        <Field label={`L/min`} className="mt-3 max-w-32">
          <input type="number" min="50" max="3000" value={pump} onChange={(e) => setPump(+e.target.value)} />
        </Field>
        <details className="mt-2 text-sm text-muted">
          <summary className="font-bold">{t('how')}</summary>
          {t('water.how', { stage: t(`stage.${plan.stage}`), kc: plan.kc, used: plan.used, rain: plan.rain, given, area: plot.area }).replace('600', pump)}
        </details>
      </Panel>
    </div>
  )
}
