import { useCallback, useEffect, useRef, useState } from 'react'
import { implicitFieldFactor, type ImplicitFieldInput } from '../solver3d/implicitSdf'
import type { ImplicitExportFormat, ImplicitExportResult } from '../solver3d/implicitExport'
import type { ImplicitExportRequest3D, ImplicitFieldRequest3D, ImplicitWorkerEvent3D } from '../workers/protocol3d'

/** Field, settings and resolution of an implicit export; a new object identity invalidates every cached format. */
export type ImplicitExportBase3D = Pick<ImplicitExportRequest3D, 'field' | 'settings' | 'resolution'>
type ImplicitExportCache3D = {
  base: ImplicitExportBase3D
  results: Partial<Record<ImplicitExportFormat, ImplicitExportResult>>
  pending?: ImplicitExportFormat
  error?: Extract<ImplicitWorkerEvent3D, { type: 'error' }>
}

/**
 * Single-format implicit export: each requested format is serialized on its own
 * (`formats: [format]`) and kept for the current base, so a second format never
 * rebuilds the first. One job runs at a time. A new base (field, settings or
 * resolution) or an undefined base (dialog closed, field not ready) drops the
 * cache and cancels the job in flight. `ready` is called with each finished file.
 */
export function useImplicitExport3D(base: ImplicitExportBase3D | undefined,
  ready?: (format: ImplicitExportFormat, result: ImplicitExportResult) => void) {
  const [cache, setCache] = useState<ImplicitExportCache3D>()
  const deliver = useRef(ready)
  useEffect(() => { deliver.current = ready })
  const current = base && cache?.base === base ? cache : undefined
  const pending = current?.pending
  // Release stale buffers as soon as the base changes or the dialog closes.
  useEffect(() => { setCache(prior => prior && prior.base !== base ? undefined : prior) }, [base])
  useEffect(() => {
    if (!base || !pending) return
    return requestImplicit3D({ type: 'implicit-export', ...base, formats: [pending] }, event => {
      setCache(prior => prior?.base !== base ? prior : event.type === 'implicit-export'
        ? { base, results: { ...prior.results, [pending]: event.result } }
        : { base, results: prior.results, error: event.type === 'error' ? event : { type: 'error' } })
      if (event.type === 'implicit-export') deliver.current?.(pending, event.result)
    })
  }, [base, pending])
  const request = useCallback((format: ImplicitExportFormat) => {
    if (!base) return
    setCache(prior => ({ base, results: prior?.base === base ? prior.results : {}, pending: format }))
  }, [base])
  const results = current?.results
  return { results: results ?? {}, pending, error: current?.error, request,
    /** Any cached result: surface extraction and validation do not depend on the format. */
    summary: results && (results.stl ?? results.obj ?? results.threeMf) }
}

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

/** Preview fields are rebuilt at most this often while a solve streams frames (≤ 4 Hz). */
export const implicitPreviewIntervalMs = 250
/** Without an explicit settled flag, a field input unchanged for this long (or for
 * twice the recent frame interval, whichever is longer) counts as paused. */
export const implicitSettleMs = 600

type FieldQuality = 'preview' | 'final'
export type ImplicitFieldResult3D = { input: ImplicitFieldInput; quality: FieldQuality; event: ImplicitWorkerEvent3D }

/** Only the organic styles reconstruct above 2×, and only when a finer factor fits. */
export function wantsFinalImplicitField(input: ImplicitFieldInput, maxTextureSize?: number) {
  return input.elementType === 'hex8' && (!!input.phi || input.skeletalIteration !== undefined)
    && implicitFieldFactor([input.grid.nelx, input.grid.nely, input.grid.nelz], 'final', maxTextureSize) > 2
}

export interface ImplicitFieldScheduler3D {
  /** Submit the latest input; `settled` is true when paused or done, false while running. */
  update(input: ImplicitFieldInput, settled?: boolean): void
  dispose(): void
}

/**
 * Stream 2× preview fields for the latest input, throttled to ≤ 4 Hz, and
 * replace them with one final-quality build (3–4×) once the input settles:
 * immediately when `settled` is true (paused or done), after an idle period
 * when `settled` is undefined, and never while it is false. A newer input
 * cancels a final build in flight, so previews never wait behind it, and a
 * failed final build keeps the preview.
 */
export function createImplicitFieldScheduler3D({ spawn, publish, maxTextureSize, now = () => Date.now() }: {
  spawn: () => Worker
  publish: (result: ImplicitFieldResult3D) => void
  maxTextureSize?: number
  now?: () => number
}): ImplicitFieldScheduler3D {
  let worker: Worker | undefined, failed = false, disposed = false
  let target: ImplicitFieldInput | undefined, rest: boolean | undefined
  let inFlight: { input: ImplicitFieldInput; quality: FieldQuality } | undefined
  let previewed: ImplicitFieldInput | undefined, finalized: ImplicitFieldInput | undefined
  let lastPost = -Infinity, lastInput = -Infinity, interval = 0
  let throttle: ReturnType<typeof setTimeout> | undefined, idle: ReturnType<typeof setTimeout> | undefined

  function start() {
    try {
      const created = spawn()
      worker = created
      created.onmessage = ({ data }: MessageEvent<ImplicitWorkerEvent3D>) => { if (worker === created) complete(data) }
      created.onerror = () => {
        if (worker !== created) return
        // A failed final build must not take the preview worker down with it.
        if (inFlight?.quality === 'final') restart()
        else failed = true
        complete({ type: 'error' })
      }
    } catch {
      failed = true
    }
  }
  function restart() {
    worker?.terminate()
    worker = undefined
    start()
  }
  function send(source: ImplicitFieldInput, quality: FieldQuality) {
    inFlight = { input: source, quality }
    if (quality === 'preview') lastPost = now()
    const request: ImplicitFieldRequest3D = { type: 'implicit-field',
      input: quality === 'final' ? { ...source, quality, ...(maxTextureSize !== undefined && { maxTextureSize }) } : source }
    if (!failed && worker) {
      try {
        worker.postMessage(request)
        return
      } catch {
        failed = true
      }
    }
    complete({ type: 'error' })
  }
  function complete(event: ImplicitWorkerEvent3D) {
    const job = inFlight
    if (!job || disposed) return
    inFlight = undefined
    if (job.quality === 'final') {
      finalized = job.input
      if (event.type !== 'error') publish({ ...job, event })
    } else {
      previewed = job.input
      publish({ ...job, event })
    }
    schedule()
  }
  function schedule() {
    clearTimeout(throttle)
    clearTimeout(idle)
    throttle = idle = undefined
    if (!target || disposed) return
    if (inFlight) {
      // A newer frame supersedes a slow final build in flight.
      if (inFlight.quality === 'final' && inFlight.input !== target) {
        inFlight = undefined
        restart()
      } else return
    }
    if (previewed !== target) {
      const wait = lastPost + implicitPreviewIntervalMs - now()
      if (wait > 0) throttle = setTimeout(schedule, wait)
      else send(target, 'preview')
      return
    }
    if (finalized === target || rest === false || !wantsFinalImplicitField(target, maxTextureSize)) return
    if (rest) send(target, 'final')
    else {
      const source = target
      idle = setTimeout(() => {
        if (target === source && !inFlight && finalized !== source) send(source, 'final')
      }, Math.min(5000, Math.max(implicitSettleMs, 2 * interval)))
    }
  }
  start()
  return {
    update(source, settled) {
      if (source !== target) {
        const time = now()
        if (Number.isFinite(lastInput)) interval = 0.5 * interval + 0.5 * Math.min(5000, time - lastInput)
        lastInput = time
        target = source
      }
      rest = settled
      schedule()
    },
    dispose() {
      disposed = true
      clearTimeout(throttle)
      clearTimeout(idle)
      target = inFlight = undefined
      worker?.terminate()
      worker = undefined
    },
  }
}

/**
 * The implicit field for the latest input: 2× previews at ≤ 4 Hz, then one
 * final-quality build once the input settles (see createImplicitFieldScheduler3D).
 * Pass `settled` = paused or done when known; otherwise an idle period counts.
 */
export function useImplicitField3D(input: ImplicitFieldInput | undefined, settled?: boolean, maxTextureSize?: number) {
  const scheduler = useRef<ImplicitFieldScheduler3D>(undefined)
  const args = useRef({ input, settled })
  useEffect(() => { args.current = { input, settled } })
  const [latest, setLatest] = useState<ImplicitFieldResult3D>()
  const enabled = !!input

  useEffect(() => {
    if (!enabled) { setLatest(undefined); return }
    const current = createImplicitFieldScheduler3D({
      spawn: () => new Worker(new URL('../workers/surface3dWorker.ts', import.meta.url), { type: 'module' }),
      publish: setLatest, maxTextureSize, now: () => typeof performance === 'undefined' ? Date.now() : performance.now(),
    })
    scheduler.current = current
    // A restart (new texture limit) resumes with the current input.
    if (args.current.input) current.update(args.current.input, args.current.settled)
    return () => {
      current.dispose()
      scheduler.current = undefined
    }
  }, [enabled, maxTextureSize])

  useEffect(() => { if (input) scheduler.current?.update(input, settled) }, [input, settled])
  const source = latest?.input
  const compatible = input && source && input.grid === source.grid && input.elementType === source.elementType &&
    input.mesh === source.mesh && input.passive === source.passive && Boolean(input.phi) === Boolean(source.phi) &&
    input.analyticalFeatures === source.analyticalFeatures &&
    (input.skeletalIteration === undefined) === (source.skeletalIteration === undefined)
  return {
    field: compatible && latest.event.type === 'implicit-field' ? latest.event.field : undefined,
    current: !!input && source === input,
    failed: !!input && source === input && latest?.event.type === 'error',
    /** Whether the shown field is the final-quality reconstruction of the current input. */
    final: !!input && source === input && latest?.quality === 'final' && latest.event.type === 'implicit-field',
  }
}
