import { afterEach, expect, it, vi } from 'vitest'
import { createLatestSurfaceQueue3D } from '../surfaceJobs3d'

function harness() {
  const workers: ManualSurfaceWorker[] = []
  class ManualSurfaceWorker {
    onmessage?: (event: { data: string }) => void
    onerror?: () => void
    postMessage = vi.fn()
    terminate = vi.fn()
    reply(data: string) { this.onmessage?.({ data }) }
  }
  const publish = vi.fn()
  const queue = createLatestSurfaceQueue3D<number, string>(() => {
    const worker = new ManualSurfaceWorker()
    workers.push(worker)
    return worker as unknown as Worker
  }, job => ({ input: job }), publish)
  return { workers, queue, publish }
}

afterEach(() => vi.useRealTimers())

it('publishes the running result, coalesces pending requests and reuses the worker', () => {
  vi.useFakeTimers()
  const { queue, workers, publish } = harness()
  expect(workers).toHaveLength(0)
  queue.update(1, 220)
  queue.update(2, 220)
  queue.update(3, 220)
  const [worker] = workers
  expect(worker.postMessage.mock.calls).toEqual([[{ input: 1 }]])
  worker.reply('first')
  expect(publish.mock.calls).toEqual([[{ request: 1, event: 'first' }]])
  vi.advanceTimersByTime(219)
  expect(worker.postMessage).toHaveBeenCalledTimes(1)
  vi.advanceTimersByTime(1)
  expect(worker.postMessage).toHaveBeenLastCalledWith({ input: 3 })
  expect(workers).toHaveLength(1)
  worker.reply('latest')
  expect(publish).toHaveBeenLastCalledWith({ request: 3, event: 'latest' })
  queue.update(3, 0)
  expect(worker.postMessage).toHaveBeenCalledTimes(2)
  queue.dispose()
  expect(worker.terminate).toHaveBeenCalledOnce()
})

it('posts a pending job immediately on pause and recovers from crashes and post failures', () => {
  vi.useFakeTimers()
  const { queue, workers, publish } = harness()
  queue.update(1, 220)
  workers[0].reply('first')
  queue.update(2, 220)
  expect(workers[0].postMessage).toHaveBeenCalledTimes(1)
  queue.update(2, 0)
  expect(workers[0].postMessage).toHaveBeenLastCalledWith({ input: 2 })
  workers[0].onerror?.()
  expect(publish).toHaveBeenLastCalledWith({ request: 2, event: undefined })
  expect(workers[0].terminate).toHaveBeenCalledOnce()
  expect(workers).toHaveLength(1)
  queue.update(3, 0)
  workers[1].reply('recovered')
  workers[1].postMessage.mockImplementationOnce(() => { throw new Error('post failed') })
  queue.update(4, 0)
  expect(publish).toHaveBeenLastCalledWith({ request: 4, event: undefined })
  expect(workers[1].terminate).toHaveBeenCalledOnce()
  queue.update(5, 0)
  workers[2].reply('recovered again')
  expect(publish).toHaveBeenLastCalledWith({ request: 5, event: 'recovered again' })
  queue.dispose()
})
