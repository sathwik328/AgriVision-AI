import { createRoot } from 'react-dom/client'
import '@fontsource-variable/anek-latin/wdth.css'
import '@fontsource-variable/anek-telugu/wdth.css'
import '@fontsource-variable/anek-devanagari/wdth.css'
import './index.css'
import './strings.js'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(<App />)

// Installable and usable offline when served as a website.
if (__PWA__ && import.meta.env.PROD && 'serviceWorker' in navigator && !window.__SINGLE__ && location.protocol !== 'file:') {
  addEventListener('load', () => navigator.serviceWorker.register('./sw.js').catch(() => {}))
}
