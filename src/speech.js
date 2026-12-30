import { useCallback, useEffect, useRef, useState } from 'react'

const synth = typeof window !== 'undefined' ? window.speechSynthesis : null

function findVoice(prefix) {
  const voices = synth?.getVoices?.() || []
  const match = (v, code) => v.lang.toLowerCase().replace('_', '-').startsWith(code)
  return (prefix === 'en' && voices.find((v) => match(v, 'en-in'))) || voices.find((v) => match(v, prefix))
}

const seconds = (s) => Math.max(1.8, s.length / 13)

// Speaks a script sentence by sentence. Without a matching voice it runs a timed read-along.
export function useIvrPlayer(sentences, voiceLang) {
  const [status, setStatus] = useState('idle')
  const [index, setIndex] = useState(0)
  const [frac, setFrac] = useState(0)
  const [hasVoice, setHasVoice] = useState(() => !!findVoice(voiceLang))
  const [failed, setFailed] = useState(false)
  const run = useRef(0)
  const timers = useRef([])
  const silentRef = useRef(false)

  useEffect(() => {
    const update = () => setHasVoice(!!findVoice(voiceLang))
    update()
    synth?.addEventListener?.('voiceschanged', update)
    return () => synth?.removeEventListener?.('voiceschanged', update)
  }, [voiceLang])

  const halt = useCallback(() => {
    run.current++
    timers.current.forEach((t) => clearTimeout(t))
    timers.current = []
    synth?.cancel()
  }, [])

  const script = sentences.join(' ')

  const playFrom = useCallback(
    (i) => {
      halt()
      const token = run.current
      if (i >= sentences.length) {
        setStatus('done')
        setIndex(sentences.length)
        setFrac(0)
        return
      }
      setStatus('playing')
      setIndex(i)
      setFrac(0)
      const length = seconds(sentences[i])
      const began = Date.now()
      const tick = () => {
        if (token !== run.current) return
        setFrac(Math.min(0.95, (Date.now() - began) / 1000 / length))
        timers.current.push(setTimeout(tick, 120))
      }
      tick()
      const next = () => token === run.current && playFrom(i + 1)
      const readAlong = () => timers.current.push(setTimeout(next, length * 1000))
      const voice = !silentRef.current && findVoice(voiceLang)
      if (!voice) return void readAlong()

      const u = new SpeechSynthesisUtterance(sentences[i].replace(/P-(\d)/g, 'P $1'))
      u.voice = voice
      u.lang = voice.lang
      u.rate = 0.92
      let started = false
      const giveUp = () => {
        if (token !== run.current || silentRef.current) return
        silentRef.current = true
        setFailed(true)
        synth.cancel()
        readAlong()
      }
      u.onstart = () => (started = true)
      u.onend = () => !silentRef.current && next()
      u.onerror = giveUp
      synth.speak(u)
      timers.current.push(setTimeout(() => !started && giveUp(), 2500))
    },
    [script, voiceLang, halt],
  )

  const stop = useCallback(() => {
    halt()
    setStatus('idle')
    setIndex(0)
    setFrac(0)
  }, [halt])

  useEffect(() => {
    silentRef.current = false
    setFailed(false)
    stop()
    return halt
  }, [script, voiceLang, stop, halt])

  const toggle = () => {
    if (status === 'playing') {
      halt()
      setStatus('paused')
    } else {
      playFrom(status === 'paused' ? index : 0)
    }
  }

  const progress = status === 'done' ? 1 : Math.min(1, (index + frac) / sentences.length)

  return { status, index, progress, toggle, stop, replay: () => playFrom(0), readAlong: !hasVoice || failed }
}
