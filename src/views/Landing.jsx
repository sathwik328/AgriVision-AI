import { useEffect, useRef, useState } from 'react'
import { ChevronDown, Sprout } from 'lucide-react'
import { createScene } from '../scene.js'

const STORY = [
  ['AgriVision AI', 'Eyes on every field, from seed to sale.'],
  ['Grow with less water', 'Know today whether the field needs it.'],
  ['One photo warns a village', 'The AI reads the leaf on the phone itself.'],
  ['Harvest clean grain', 'Count the husk and stones before the buyer does.'],
  ['Sell with proof', 'Every step is sealed in a record a buyer can check.'],
]

export default function Landing({ onEnter, onDemo, user }) {
  const box = useRef(null)
  const canvas = useRef(null)
  const progress = useRef(0)
  const [step, setStep] = useState(0)
  const [flat, setFlat] = useState(false)

  useEffect(() => {
    try {
      return createScene(canvas.current, () => progress.current)
    } catch {
      setFlat(true)
    }
  }, [])

  const onScroll = () => {
    const el = box.current
    progress.current = el.scrollTop / Math.max(1, el.scrollHeight - el.clientHeight)
    setStep(Math.round(progress.current * (STORY.length - 1)))
  }

  return (
    <div className="relative h-dvh overflow-hidden bg-[#0d0b2b] text-white">
      <canvas ref={canvas} aria-hidden="true" className="absolute inset-0 size-full" />
      {flat && <div className="absolute inset-0 bg-[#1c1754]" />}
      <div ref={box} onScroll={onScroll} className="absolute inset-0 snap-y snap-proximity overflow-y-auto" data-testid="story">
        {STORY.map(([title, line], i) => (
          <section key={title} className="flex h-dvh snap-start items-end px-6 pb-28 md:items-center md:px-16 md:pb-0">
            <div className={`max-w-xl transition duration-700 [text-shadow:0_2px_24px_#0d0b2b] ${step === i ? 'translate-y-0 opacity-100' : 'translate-y-10 opacity-0'}`}>
              {i === 0 ? <h1 className="sign m-0 text-7xl md:text-9xl">{title}</h1> : <h2 className="sign m-0 text-5xl md:text-7xl">{title}</h2>}
              <p className="mt-3 text-xl font-semibold text-white/90 md:text-2xl">{line}</p>
              {(i === 0 || i === STORY.length - 1) && (
                <div className="mt-7 flex flex-wrap gap-3 [text-shadow:none]">
                  <button type="button" onClick={onEnter} className="rounded-xl border-2 border-white bg-marigold px-7 py-3.5 text-lg font-extrabold text-ink hover:brightness-105">
                    {user ? `Continue as ${user.name}` : 'Open the app'}
                  </button>
                  <button type="button" onClick={onDemo} className="rounded-xl border-2 border-white/60 px-6 py-3.5 text-lg font-bold hover:bg-white/10">
                    Watch the guided demo
                  </button>
                </div>
              )}
            </div>
          </section>
        ))}
      </div>
      <header className="pointer-events-none absolute inset-x-0 top-0 flex items-center justify-between p-4">
        <p className="m-0 flex items-center gap-2 text-lg font-extrabold"><Sprout className="size-6 text-marigold" /> AgriVision AI</p>
        <button type="button" onClick={onEnter} className="pointer-events-auto rounded-xl border border-white/40 px-4 py-2 text-sm font-bold hover:bg-white/10">Log in</button>
      </header>
      <div className="pointer-events-none absolute inset-x-0 bottom-3 flex flex-col items-center gap-1.5 text-sm font-semibold text-white/70">
        <span className="flex gap-1.5">{STORY.map((_, i) => <i key={i} className={`h-1.5 rounded-full transition-all ${step === i ? 'w-6 bg-marigold' : 'w-1.5 bg-white/40'}`} />)}</span>
        {step < STORY.length - 1 && <span className="flex items-center gap-1">Scroll <ChevronDown className="size-4" /></span>}
      </div>
    </div>
  )
}
