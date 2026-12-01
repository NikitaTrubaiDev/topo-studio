import { useEffect, useMemo, useRef, useState } from 'react'
import type { ImplicitFieldInput } from '../solver3d/implicitSdf'
import type { ImplicitExportRequest3D, ImplicitFieldRequest3D, ImplicitWorkerEvent3D } from '../workers/protocol3d'

export function requestImplicit3D(request: ImplicitExportRequest3D, receive: (event: ImplicitWorkerEvent3D) => void) {
  let worker: Worker | undefined
  let live = true
  function finish(event: ImplicitWorkerEvent3D) {
    if (!live) return
    live = false
    worker?.terminate()
    receive(event)
  }
  try {
    worker = new Worker(new URL('../workers/surface3dWorker.ts', import.meta.url), { type: 'module' })
    worker.onmessage = ({ data }: MessageEvent<ImplicitWorkerEvent3D>) => finish(data)
    worker.onerror = () => finish({ type: 'error' })
    worker.postMessage(request)
  } catch {
    finish({ type: 'error' })
  }
  return () => {
    if (live) worker?.terminate()
    live = false
  }
}

/** Keep one job in flight and coalesce updates into the latest request. */
export function useImplicitPreview3D<Request extends ImplicitFieldRequest3D | ImplicitExportRequest3D>(request: Request | undefined) {
  const submit = useRef<(request: Request) => void>(undefined)
  const [latest, setLatest] = useState<{ request: Request; event: ImplicitWorkerEvent3D }>()
  const enabled = !!request

  useEffect(() => {
    if (!enabled) { setLatest(undefined); return }
    let worker: Worker | undefined
    let pending: Request | undefined, inFlight: Request | undefined
    let failed = false
    function next() {
      if (!pending || inFlight) return
      inFlight = pending
      pending = undefined
      if (!failed && worker) {
        try {
          worker.postMessage(inFlight)
          return
        } catch {
          failed = true
        }
      }
      complete({ type: 'error' })
    }
    function complete(event: ImplicitWorkerEvent3D) {
      if (!inFlight) return
      setLatest({ request: inFlight, event })
      inFlight = undefined
      next()
    }
    try {
      worker = new Worker(new URL('../workers/surface3dWorker.ts', import.meta.url), { type: 'module' })
      worker.onmessage = ({ data }: MessageEvent<ImplicitWorkerEvent3D>) => complete(data)
      worker.onerror = () => {
        failed = true
        complete({ type: 'error' })
      }
    } catch {
      failed = true
    }
    submit.current = source => { pending = source; next() }
    return () => {
      inFlight = pending = undefined
      worker?.terminate()
      submit.current = undefined
    }
  }, [enabled])

  useEffect(() => { if (request) submit.current?.(request) }, [request])
  return latest
}

export function useImplicitField3D(input: ImplicitFieldInput | undefined) {
  const request = useMemo<ImplicitFieldRequest3D | undefined>(() => input && { type: 'implicit-field', input }, [input])
  const latest = useImplicitPreview3D(request)
  const source = latest?.request.input
  const compatible = input && source && input.grid === source.grid && input.elementType === source.elementType &&
    input.mesh === source.mesh && input.passive === source.passive && Boolean(input.phi) === Boolean(source.phi) &&
    input.analyticalFeatures === source.analyticalFeatures &&
    (input.skeletalIteration === undefined) === (source.skeletalIteration === undefined)
  return {
    field: compatible && latest.event.type === 'implicit-field' ? latest.event.field : undefined,
    current: !!input && source === input,
    failed: !!input && source === input && latest?.event.type === 'error',
  }
}
