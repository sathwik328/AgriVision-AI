import { useState } from 'react'
import { Sprout, Tractor, Footprints, ClipboardCheck, ShoppingBasket, Settings2 } from 'lucide-react'
import { Button, Field, useLang } from '../ui.jsx'
import { DEMO_STAFF, login } from '../store.js'
import { LANGS } from '../../shared/i18n.js'
import { PLOTS } from '../../shared/plots.js'
import { phoneOf } from '../../shared/engine.js'

const ROLES = [
  ['farmer', Tractor],
  ['volunteer', Footprints],
  ['officer', ClipboardCheck],
  ['buyer', ShoppingBasket],
  ['admin', Settings2],
]

export default function Login({ onHome, onDemo }) {
  const { t, lang, setLang } = useLang()
  const [role, setRole] = useState('farmer')
  const [plot, setPlot] = useState('P-106')
  const [id, setId] = useState('')
  const [pin, setPin] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const pick = (r) => (setRole(r), setId(''), setPin(''), setError(''))
  const demo = () => {
    if (role === 'farmer') {
      setId(phoneOf(plot))
      setPin('1111')
    } else {
      const s = DEMO_STAFF.find((x) => x.role === role)
      setId(s.id)
      setPin(s.pin)
    }
    setError('')
  }
  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    const result = await login(role, id, pin)
    setBusy(false)
    if (!result.ok) setError(result.error)
  }

  return (
    <div className="min-h-dvh px-4 py-5">
      <header className="mx-auto flex max-w-3xl items-center justify-between gap-3">
        <button type="button" onClick={onHome} className="flex items-center gap-2 text-lg font-extrabold">
          <Sprout className="size-6 text-brand" /> AgriVision AI
        </button>
        <div className="flex gap-1">
          {LANGS.map((l) => (
            <button key={l.key} type="button" lang={l.key} aria-pressed={lang === l.key} onClick={() => setLang(l.key)} className={`rounded-lg px-2.5 py-1.5 text-sm font-bold ${lang === l.key ? 'bg-ink text-white' : 'hover:bg-white'}`}>
              {l.label}
            </button>
          ))}
        </div>
      </header>

      <main className="mx-auto mt-8 grid max-w-3xl gap-6 md:grid-cols-[1fr_1fr]" lang={lang}>
        <div>
          <h1 className="sign m-0 mb-4 text-5xl">{t('login.title')}</h1>
          <div className="space-y-2">
            {ROLES.map(([r, Icon]) => (
              <button key={r} type="button" data-testid={`role-${r}`} aria-pressed={role === r} onClick={() => pick(r)} className={`flex w-full items-center gap-3 rounded-xl border-2 px-4 py-3 text-left text-lg font-bold ${role === r ? 'border-ink bg-marigold' : 'border-line bg-white hover:border-brand'}`}>
                <Icon className="size-6" /> {t(`role.${r}`)}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={submit} className="painted self-start bg-white p-5">
          <h2 className="sign m-0 mb-4 text-3xl">{t(`role.${role}`)}</h2>
          <div className="space-y-3">
            {role === 'farmer' ? (
              <>
                <Field label={t('plot')}>
                  <select value={plot} onChange={(e) => (setPlot(e.target.value), setId(''), setPin(''))}>
                    {PLOTS.map((p) => <option key={p.id} value={p.id}>{p.id} {p.names[lang]} ({t(`crop.${p.crop}`)})</option>)}
                  </select>
                </Field>
                <Field label={t('login.phone')}><input inputMode="numeric" autoComplete="tel" value={id} onChange={(e) => setId(e.target.value)} required data-testid="login-id" /></Field>
              </>
            ) : (
              <Field label={t('login.id')}><input autoComplete="username" value={id} onChange={(e) => setId(e.target.value)} required data-testid="login-id" /></Field>
            )}
            <Field label={t('login.pin')}><input type="password" inputMode="numeric" autoComplete="current-password" value={pin} onChange={(e) => setPin(e.target.value)} required data-testid="login-pin" /></Field>
            {error && <p role="alert" className="m-0 font-bold text-chilli">{error}</p>}
            <Button kind="primary" type="submit" disabled={busy} className="w-full" data-testid="login-go">{t('login.go')}</Button>
            <Button kind="plain" small onClick={demo} data-testid="login-demo">{t('login.demo')}</Button>
          </div>
        </form>
      </main>
      <p className="mx-auto mt-6 max-w-3xl">
        <Button kind="ghost" onClick={onDemo}>Watch the guided demo</Button>
      </p>
    </div>
  )
}
