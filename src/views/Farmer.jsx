import { useEffect, useRef, useState } from 'react'
import { Home, ScanLine, Droplets, IndianRupee, Grid3x3 } from 'lucide-react'
import { Tabs, useLang, useSession } from '../ui.jsx'
import Today, { alertText } from './farmer/Today.jsx'
import Check from './farmer/Check.jsx'
import Water from './farmer/Water.jsx'
import Sell from './farmer/Sell.jsx'
import More from './farmer/More.jsx'
import { fetchWeather, sampleWeather } from '../../shared/farm.js'
import { toast } from '../store.js'

export default function Farmer({ embedded, tabState }) {
  const { t } = useLang()
  const { user, village } = useSession()
  const plot = village.byId[user.plot]
  const own = useState('today')
  const [tab, setTab] = tabState || own
  const [open, setOpen] = useState(null)
  const [live, setLive] = useState(false)
  const [real, setReal] = useState(null)
  const seen = useRef(null)

  useEffect(() => {
    if (!live) return
    fetchWeather()
      .then(setReal)
      .catch(() => {
        setLive(false)
        toast(t('water.unreachable'), 'bad')
      })
  }, [live])
  const weather = (live && real) || sampleWeather(village.sky === 'cloudy')

  // Ring the phone once for each new alert.
  useEffect(() => {
    const ids = plot.inbox.map((a) => a.id)
    if (seen.current) {
      for (const a of plot.inbox.filter((x) => !seen.current.has(x.id)).slice(0, 2)) {
        toast(alertText(a, t))
        navigator.vibrate?.([120, 60, 120])
        try {
          if (Notification.permission === 'granted') new Notification('AgriVision AI', { body: alertText(a, t), icon: './icons/icon-192.png' })
        } catch {
          // some phones only allow notifications from a service worker; the in-app alert is already shown
        }
      }
    }
    seen.current = new Set(ids)
  }, [plot.inbox.map((a) => a.id).join()])

  const go = (to) => {
    setTab(to)
    setOpen(null)
    if (!embedded) scrollTo({ top: 0 })
  }
  const tabs = [
    { value: 'today', label: t('tab.today'), icon: Home },
    { value: 'check', label: t('tab.check'), icon: ScanLine },
    { value: 'water', label: t('tab.water'), icon: Droplets },
    { value: 'sell', label: t('tab.sell'), icon: IndianRupee },
    { value: 'more', label: t('tab.more'), icon: Grid3x3 },
  ]

  return (
    <div className={embedded ? '' : 'mx-auto max-w-2xl px-3 pt-4 pb-28 md:pb-10'}>
      {!embedded && <Tabs value={tab} onChange={go} options={tabs} className="mb-4 hidden md:flex" />}
      {tab === 'today' && <Today plot={plot} go={go} weather={weather} />}
      {tab === 'check' && <Check plot={plot} go={go} />}
      {tab === 'water' && <Water plot={plot} weather={weather} live={live} setLive={setLive} />}
      {tab === 'sell' && <Sell plot={plot} go={go} />}
      {tab === 'more' && <More plot={plot} open={open} setOpen={setOpen} />}
      <nav aria-label="Sections" className={embedded ? 'sticky bottom-0 -mx-3 mt-4 grid grid-cols-5 border-t-2 border-ink bg-white' : 'fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t-2 border-ink bg-white pb-[env(safe-area-inset-bottom)] md:hidden'}>
        {tabs.map(({ value, label, icon: Icon }) => (
          <button key={value} type="button" data-testid={`nav-${value}`} aria-current={tab === value ? 'page' : undefined} onClick={() => go(value)} className={`flex flex-col items-center gap-0.5 py-2 text-xs font-bold ${tab === value ? 'bg-marigold text-ink' : 'text-muted'}`}>
            <Icon className="size-5" />
            {label}
          </button>
        ))}
      </nav>
    </div>
  )
}
