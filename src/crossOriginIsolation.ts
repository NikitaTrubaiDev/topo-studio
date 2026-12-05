/** Set by vite.config.ts: true only for the GitHub Pages build, which cannot send COOP/COEP headers. */
declare const __COI_SERVICE_WORKER__: boolean

const reloadKey = 'topostudio-coi-reload'

/**
 * Cross-origin isolation enables SharedArrayBuffer, which the parallel 3D solver needs (Phase 18.6b).
 * The dev and preview servers send the headers. The static Pages build registers `coi-sw.js` instead,
 * which adds them, and reloads once so the page is served through it. Any failure leaves the page
 * as it is: the solver then runs on one thread.
 */
export function ensureCrossOriginIsolation(scope: Window = window) {
  if (!__COI_SERVICE_WORKER__ || scope.crossOriginIsolated || !scope.isSecureContext) return
  const container = scope.navigator.serviceWorker
  if (!container) return
  let storage: Storage | undefined
  try { storage = scope.sessionStorage } catch { /* blocked storage: never reload */ }
  container.register(`${import.meta.env.BASE_URL}coi-sw.js`).then(() => {
    if (!storage || storage.getItem(reloadKey)) return
    const reload = () => {
      storage.setItem(reloadKey, '1')
      scope.location.reload()
    }
    if (container.controller) reload()
    else container.addEventListener('controllerchange', reload, { once: true })
  }).catch(() => { /* stay single-threaded */ })
}
