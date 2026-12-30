// The hosted preview runs in a sandboxed frame that blocks window.print, plain downloads
// and service workers. A normal web host supports all three.
export const isSandboxed = typeof window.claude?.use === 'function'

export async function saveFile(filename, text, type) {
  const blob = new Blob([text], { type })
  if (isSandboxed) {
    const downloads = await window.claude.use('downloads')
    if (!downloads) throw new Error('Downloads are not available in this view')
    await downloads.save({ filename, data: blob })
    return
  }
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
