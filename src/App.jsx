import { lazy, Suspense, useEffect, useState } from 'react'
import { Sprout, LogOut, Cloud, CloudOff, Server, Smartphone } from 'lucide-react'
import { Lang, Session, Toasts, Button, useLang } from './ui.jsx'
import { addUser, append, checkLot, checkRecords, login, logout, phoneLine, useStore } from './store.js'
import { LANGS } from '../shared/i18n.js'
import Login from './views/Login.jsx'
import Farmer from './views/Farmer.jsx'
import Officer from './views/staff/Officer.jsx'
import Volunteer from './views/staff/Volunteer.jsx'
import Buyer from './views/staff/Buyer.jsx'
import Admin from './views/staff/Admin.jsx'
import Judge from './views/Judge.jsx'

const Landing = lazy(() => import('./views/Landing.jsx'))
const APPS = { farmer: Farmer, volunteer: Volunteer, officer: Officer, buyer: Buyer, admin: Admin }

const readHash = () => location.hash.replace(/^#\/?/, '') || 'home'

function useRoute() {
  const [route, setRoute] = useState(readHash)
  useEffect(() => {
    const on = () => setRoute(readHash())
    addEventListener('hashchange', on)
    return () => removeEventListener('hashchange', on)
  }, [])
  const go = (to) => {
    setRoute(to)
    try {
      location.hash = `/${to}`
    } catch {
      // some embedded previews do not allow changing the address
    }
    scrollTo(0, 0)
  }
  return [route, go]
}

export default function App() {
  const store = useStore()
  const [route, go] = useRoute()
  const [lang, setLang] = useState(() => {
    try {
      return localStorage.getItem('agv4.lang') || 'en'
    } catch {
      return 'en'
    }
  })
  useEffect(() => {
    document.documentElement.lang = lang
    try {
      localStorage.setItem('agv4.lang', lang)
    } catch {
      // private mode: the choice lasts until the page is closed
    }
  }, [lang])

  const session = {
    user: store.user,
    village: store.village,
    events: store.events,
    append,
    phoneLine,
    checkLot,
    checkRecords,
    addUser,
    serverMode: store.mode === 'server',
  }

  let page
  if (route === 'demo') page = <Judge onExit={() => go(store.user ? 'app' : 'home')} />
  else if (route === 'home')
    page = (
      <Suspense fallback={<div className="h-dvh bg-[#0d0b2b]" />}>
        <Landing user={store.user} onEnter={() => go(store.user ? 'app' : 'login')} onDemo={() => go('demo')} />
      </Suspense>
    )
  else if (store.mode === 'checking') page = <p className="p-8 text-center font-bold">Opening AgriVision</p>
  else if (!store.user) page = <Login onHome={() => go('home')} onDemo={() => go('demo')} />
  else page = <Shell store={store} go={go} />

  return (
    <Lang.Provider value={{ lang, setLang }}>
      <Session.Provider value={session}>
        {page}
        <Toasts />
      </Session.Provider>
    </Lang.Provider>
  )
}

function Shell({ store, go }) {
  const { lang, setLang, t } = useLang()
  const { user } = store
  const Role = APPS[user.role]
  const farmer = user.role === 'farmer'
  const server = store.mode === 'server'
  const sync = !server ? [Smartphone, 'Saved on this device'] : !store.online ? [CloudOff, `Offline, ${store.pending} waiting`] : store.pending ? [Cloud, `Sending ${store.pending}`] : [Server, 'Village server']
  const SyncIcon = sync[0]
  return (
    <div className="min-h-dvh">
      <header className="sticky top-0 z-20 border-b-2 border-ink bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-2 gap-y-1 px-3 py-2">
          <button type="button" onClick={() => go('home')} className="flex items-center gap-1.5 text-lg font-extrabold">
            <Sprout className="size-6 text-brand" /> AgriVision
          </button>
          <span className="truncate font-bold text-muted">{farmer ? '' : user.name}</span>
          <span className="ml-auto flex items-center gap-1 text-sm font-bold text-muted" title={sync[1]} data-testid="sync">
            <SyncIcon className="size-4" /> <span className="hidden sm:inline">{sync[1]}</span>
          </span>
          {farmer && (
            <select aria-label="Language" value={lang} onChange={(e) => setLang(e.target.value)} className="w-auto py-1 text-sm font-bold" data-testid="lang">
              {LANGS.map((l) => <option key={l.key} value={l.key}>{l.label}</option>)}
            </select>
          )}
          <Button small icon={LogOut} data-testid="logout" aria-label={farmer ? t('logout') : 'Log out'} onClick={() => (logout(), go('login'))}>
            <span className="hidden sm:inline">{farmer ? t('logout') : 'Log out'}</span>
          </Button>
        </div>
      </header>
      {farmer ? (
        <main lang={lang}><Role /></main>
      ) : (
        <main lang="en" className="mx-auto max-w-7xl px-3 py-4"><Role /></main>
      )}
    </div>
  )
}
