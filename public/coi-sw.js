// Cross-origin isolation shim for static hosts that cannot send COOP/COEP headers (GitHub Pages).
// It re-serves same-origin responses with the isolation headers, so SharedArrayBuffer and the
// parallel 3D solver become available. Without it the solver runs single-threaded.
self.addEventListener('install', () => self.skipWaiting())
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()))
self.addEventListener('fetch', event => {
  const { request } = event
  if (request.cache === 'only-if-cached' && request.mode !== 'same-origin') return
  if (new URL(request.url).origin !== self.location.origin) return
  event.respondWith(fetch(request).then(response => {
    if (response.status === 0 || response.type === 'opaque') return response
    const headers = new Headers(response.headers)
    headers.set('Cross-Origin-Opener-Policy', 'same-origin')
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp')
    headers.set('Cross-Origin-Resource-Policy', 'same-origin')
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
  }))
})
