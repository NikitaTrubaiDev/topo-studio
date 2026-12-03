import { useEffect, useRef, useState } from 'react'

type SurfaceResult<Job, Event> = { request: Job; event: Event | undefined }

export function createLatestSurfaceQueue3D<Job, Event>(spawn: () => Worker, message: (job: Job) => unknown,
  publish: (result: SurfaceResult<Job, Event>) => void) {
  let worker: Worker | undefined
  let pending: Job | undefined, inFlight: Job | undefined, lastRequest: Job | undefined
  let lastPost = -Infinity, throttleMs = 0
  let timer: ReturnType<typeof setTimeout> | undefined

  function terminate() {
    const previous = worker
    worker = undefined
    previous?.terminate()
  }

  function finish(event?: Event) {
    const request = inFlight
    inFlight = undefined
    if (request !== undefined) publish({ request, event })
    post()
  }

  function post() {
    clearTimeout(timer)
    if (inFlight !== undefined || pending === undefined) return
    const wait = lastPost + throttleMs - Date.now()
    if (wait > 0) {
      timer = setTimeout(post, wait)
      return
    }
    inFlight = lastRequest = pending
    pending = undefined
    lastPost = Date.now()
    try {
      if (!worker) {
        const instance = worker = spawn()
        instance.onmessage = ({ data }: MessageEvent<Event>) => {
          if (worker === instance) finish(data)
        }
        instance.onerror = () => {
          if (worker !== instance) return
          terminate()
          finish()
        }
      }
      worker.postMessage(message(inFlight))
    } catch {
      terminate()
      finish()
    }
  }

  return {
    update(request: Job, interval: number) {
      throttleMs = interval
      if (request !== lastRequest) pending = request
      else pending = undefined
      post()
    },
    dispose() {
      clearTimeout(timer)
      pending = inFlight = lastRequest = undefined
      terminate()
    },
  }
}

function spawnSurfaceWorker3D() {
  return new Worker(new URL('../workers/surface3dWorker.ts', import.meta.url), { type: 'module' })
}

export function useLatestSurfaceJob3D<Job, Event>(request: Job | undefined, throttleMs: number, message: (job: Job) => unknown) {
  const [result, setResult] = useState<SurfaceResult<Job, Event>>()
  const queue = useRef<ReturnType<typeof createLatestSurfaceQueue3D<Job, Event>>>(undefined)
  const enabled = request !== undefined
  useEffect(() => {
    if (!enabled) return
    const instance = createLatestSurfaceQueue3D<Job, Event>(spawnSurfaceWorker3D, message, setResult)
    queue.current = instance
    return () => {
      queue.current = undefined
      instance.dispose()
    }
  }, [enabled, message])
  useEffect(() => {
    if (request !== undefined) queue.current?.update(request, throttleMs)
  }, [request, throttleMs, message])
  return result
}
