import { createContext, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { X, Volume2, Square } from 'lucide-react'
import { buildParcels } from './geometry.js'
import { STATUS, spread } from '../shared/engine.js'
import { LANGS, translator } from '../shared/i18n.js'
import { useToasts } from './store.js'
import { useIvrPlayer } from './speech.js'
import './strings.js'

// Language is a per-viewer choice; the session is whoever is using the screen (real or demo).
export const Lang = createContext({ lang: 'en', setLang: () => {} })
export const Session = createContext(null)
export const useSession = () => useContext(Session)
export function useLang() {
  const { lang, setLang } = useContext(Lang)
  const t = useMemo(() => translator(lang), [lang])
  return { lang, setLang, t, voice: LANGS.find((l) => l.key === lang)?.voice || 'en-IN' }
}

const KINDS = {
  primary: 'bg-brand text-white hover:bg-ink border-brand',
  sun: 'bg-marigold text-ink hover:brightness-95 border-ink',
  ghost: 'bg-white text-ink hover:bg-paper border-line',
  danger: 'bg-chilli text-white hover:brightness-95 border-chilli',
  plain: 'bg-transparent text-brand hover:underline border-transparent',
}
export function Button({ kind = 'ghost', small, icon: Icon, className = '', children, ...props }) {
  return (
    <button type="button" className={`inline-flex items-center justify-center gap-2 rounded-xl border-2 font-bold transition ${small ? 'px-3 py-1.5 text-sm' : 'min-h-12 px-4 py-2.5'} ${KINDS[kind]} ${className}`} {...props}>
      {Icon && <Icon className={small ? 'size-4' : 'size-5'} aria-hidden="true" />}
      {children}
    </button>
  )
}

export function Panel({ title, action, className = '', children, ...props }) {
  return (
    <section className={`rounded-2xl border border-line bg-white p-4 ${className}`} {...props}>
      {(title || action) && (
        <header className="mb-3 flex items-center justify-between gap-3">
          {title && <h2 className="sign text-xl">{title}</h2>}
          {action}
        </header>
      )}
      {children}
    </section>
  )
}

export function Field({ label, children, className = '' }) {
  return (
    <label className={`block text-sm font-semibold text-muted ${className}`}>
      {label}
      <div className="mt-1 text-base font-medium text-ink">{children}</div>
    </label>
  )
}

export function Tabs({ value, onChange, options, className = '' }) {
  return (
    <div role="tablist" className={`flex gap-1 overflow-x-auto rounded-2xl border border-line bg-white p-1 ${className}`}>
      {options.map(({ value: v, label, icon: Icon, badge }) => (
        <button key={v} role="tab" type="button" aria-selected={value === v} data-testid={`tab-${v}`} onClick={() => onChange(v)} className={`relative flex min-w-0 flex-1 items-center justify-center gap-1.5 rounded-xl px-3 py-2 text-sm font-bold whitespace-nowrap ${value === v ? 'bg-ink text-white' : 'text-muted hover:bg-paper'}`}>
          {Icon && <Icon className="size-4" aria-hidden="true" />}
          {label}
          {badge > 0 && <span className="ml-0.5 rounded-full bg-chilli px-1.5 text-xs text-white">{badge}</span>}
        </button>
      ))}
    </div>
  )
}

export function Sheet({ title, onClose, children, wide }) {
  const box = useRef(null)
  useEffect(() => {
    const before = document.activeElement
    box.current?.focus()
    const key = (e) => e.key === 'Escape' && onClose()
    addEventListener('keydown', key)
    document.body.style.overflow = 'hidden'
    return () => {
      removeEventListener('keydown', key)
      document.body.style.overflow = ''
      before?.focus?.()
    }
  }, [])
  return (
    <div className="fixed inset-0 z-40 flex items-end justify-center bg-ink/60 sm:items-center sm:p-4" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={box} role="dialog" aria-modal="true" aria-label={title} tabIndex={-1} className={`rise flex max-h-[92dvh] w-full flex-col rounded-t-3xl bg-paper sm:rounded-3xl ${wide ? 'sm:max-w-3xl' : 'sm:max-w-lg'}`}>
        <header className="flex items-center justify-between gap-3 border-b border-line px-4 py-3">
          <h2 className="sign text-2xl">{title}</h2>
          <button type="button" onClick={onClose} aria-label="Close" className="rounded-full p-2 hover:bg-white">
            <X className="size-6" />
          </button>
        </header>
        <div className="space-y-3 overflow-y-auto p-4">{children}</div>
      </div>
    </div>
  )
}

export function Toasts() {
  const list = useToasts()
  return (
    <div aria-live="polite" className="pointer-events-none fixed inset-x-0 bottom-20 z-50 flex flex-col items-center gap-2 px-4 md:bottom-6">
      {list.map((t) => (
        <p key={t.id} className={`rise m-0 max-w-md rounded-xl px-4 py-2.5 text-sm font-bold text-white shadow-lg ${t.tone === 'bad' ? 'bg-chilli' : 'bg-ink'}`}>
          {t.text}
        </p>
      ))}
    </div>
  )
}

export function Chip({ status, children }) {
  const s = STATUS[status] || STATUS.healthy
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-sm font-bold" style={{ background: s.fill, color: s.ink }}>
      <i className="size-2 rounded-full" style={{ background: s.color }} />
      {children ?? s.label}
    </span>
  )
}

export function Meter({ value, color = 'var(--color-brand)' }) {
  return (
    <div className="h-2.5 overflow-hidden rounded-full bg-paper" role="img" aria-label={`${Math.round(value)} percent`}>
      <div className="h-full rounded-full transition-[width] duration-500" style={{ width: `${Math.max(0, Math.min(100, value))}%`, background: color }} />
    </div>
  )
}

export function Listen({ sentences, label }) {
  const { voice, t } = useLang()
  const player = useIvrPlayer(sentences, voice)
  const playing = player.status === 'playing'
  return (
    <div>
      <Button small icon={playing ? Square : Volume2} onClick={playing ? player.stop : player.toggle}>
        {playing ? t('stop') : label || t('listen')}
      </Button>
      {playing && (
        <p className="mt-2 rounded-lg bg-white/90 p-2 text-sm font-semibold text-ink">
          {sentences[player.index]}
          {player.readAlong && <span className="mt-1 block text-xs font-medium text-muted">{t('listen.read')}</span>}
        </p>
      )}
    </div>
  )
}

export function useNarrow(width = 700) {
  const [narrow, setNarrow] = useState(() => matchMedia(`(max-width: ${width}px)`).matches)
  useEffect(() => {
    const m = matchMedia(`(max-width: ${width}px)`)
    const on = () => setNarrow(m.matches)
    m.addEventListener('change', on)
    return () => m.removeEventListener('change', on)
  }, [width])
  return narrow
}

const points = (list) => list.map((p) => p.join(',')).join(' ')

// Contiguous village map. Colour is status; a ring marks plots at risk; the hatched ones are under cloud.
export function VillageMap({ village, selected, onSelect, wind, mine, lang = 'en', tall: forceTall, showSpread }) {
  const narrow = useNarrow(560)
  const tall = forceTall ?? narrow
  const geo = useMemo(() => buildParcels(tall), [tall])
  const risk = showSpread && wind ? spread(village, wind) : null
  return (
    <svg viewBox={`0 0 ${geo.width} ${geo.height}`} className="w-full select-none" role="group" aria-label="Village map" data-testid="map">
      <defs>
        <pattern id="cloud" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="10" height="10" fill="#e2e8f0" />
          <line x1="0" y1="0" x2="0" y2="10" stroke="#94a3b8" strokeWidth="4" />
        </pattern>
      </defs>
      <rect width={geo.width} height={geo.height} rx="18" fill="#efeefa" />
      {village.plots.map((p) => {
        const s = STATUS[p.status]
        const chance = risk?.[p.id]
        const [x, y] = geo.centres[p.id]
        const size = tall ? 17 : 19
        return (
          <g key={p.id} onClick={() => onSelect?.(p.id)} className={onSelect ? 'cursor-pointer' : ''} tabIndex={onSelect ? 0 : undefined} role={onSelect ? 'button' : undefined} aria-label={`${p.id} ${p.names[lang]} ${s.label}`} data-testid={`plot-${p.id}`} onKeyDown={(e) => onSelect && (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onSelect(p.id))}>
            <polygon points={points(geo.polys[p.id])} fill={p.status === 'hidden' ? 'url(#cloud)' : s.fill} stroke={selected === p.id || mine === p.id ? '#17134a' : village.atRisk.has(p.id) ? '#d97706' : '#ffffff'} strokeWidth={selected === p.id || mine === p.id ? 7 : village.atRisk.has(p.id) ? 4 : 3} strokeDasharray={village.atRisk.has(p.id) && selected !== p.id && mine !== p.id ? '9 6' : undefined} />
            <circle cx={x} cy={y - size * 1.7} r={6} fill={s.color} />
            <text x={x} y={y} textAnchor="middle" fontSize={size} fontWeight="800" fill="#17134a">{p.id}</text>
            <text x={x} y={y + size * 1.15} textAnchor="middle" fontSize={size * 0.8} fontWeight="600" fill="#59557f">{p.names[lang]}</text>
            {chance != null && <text x={x} y={y + size * 2.3} textAnchor="middle" fontSize={size * 0.9} fontWeight="800" fill={chance >= 30 ? '#c4214b' : '#59557f'}>{chance}%</text>}
          </g>
        )
      })}
    </svg>
  )
}

export const rupees = (n) => '₹' + Math.round(n).toLocaleString('en-IN')
