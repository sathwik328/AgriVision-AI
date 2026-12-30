import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { VitePWA } from 'vite-plugin-pwa'
import { viteSingleFile } from 'vite-plugin-singlefile'

const PWA_LINKS = [
  '<link rel="manifest" href="./manifest.webmanifest" />',
  '<link rel="icon" href="./icons/icon.svg" type="image/svg+xml" />',
  '<link rel="apple-touch-icon" href="./icons/icon-192.png" />',
].join('\n    ')

// `npm run build`        -> dist/         installable, offline-capable PWA for any static host
// `npm run build:single` -> dist-single/  one HTML file that opens by double-click
export default defineConfig(({ mode }) => {
  const single = mode === 'single'
  return {
    base: './',
    define: { __PWA__: JSON.stringify(!single) },
    publicDir: single ? false : 'public',
    build: { outDir: single ? 'dist-single' : 'dist', chunkSizeWarningLimit: 1500 },
    plugins: [
      // woff2 is enough for current browsers and keeps the single file smaller
      {
        name: 'woff2-only',
        enforce: 'pre',
        transform: (code, id) =>
          id.includes('@fontsource') && id.split('?')[0].endsWith('.css')
            ? code
                .replace(/,\s*url\([^)]+\.woff\) format\('woff'\)/g, '')
                // drop subsets the app never shows; Latin letters and the rupee sign come from Anek Latin
                .replace(/(?:\/\*[^*]*\*\/\s*)?@font-face\s*{[^}]*-(?:vietnamese|extra|telugu-latin|telugu-latin-ext|devanagari-latin|devanagari-latin-ext)-wdth[^}]*}/g, '')
            : null,
      },
      react(),
      tailwindcss(),
      // the one-file demo keeps its records in the browser and never looks for a server
      { name: 'pwa-links', transformIndexHtml: (html) => html.replace('<!--pwa-links-->', single ? '<script>window.__SINGLE__=true</script>' : PWA_LINKS) },
      // `npm run dev` serves the village API too, so localhost has real logins and live sync
      {
        name: 'village-api',
        apply: 'serve',
        async configureServer(server) {
          const { createApp } = await import('./server/app.mjs')
          const app = createApp({ dataDir: 'data', distDir: 'dist', port: () => server.config.server.port })
          server.middlewares.use((req, res, next) => app(req, res, next))
          server.httpServer?.on('close', app.close)
        },
      },
      single
        ? viteSingleFile()
        : VitePWA({
            injectRegister: null,
            filename: 'sw.js',
            manifest: false,
            workbox: {
              globPatterns: ['**/*.{js,css,html,svg,png,jpg,woff2,webmanifest,bin}'],
              maximumFileSizeToCacheInBytes: 8 * 1024 * 1024,
              navigateFallbackDenylist: [/^\/api\//, /^\/verify\//],
              cleanupOutdatedCaches: true,
            },
          }),
    ],
  }
})
