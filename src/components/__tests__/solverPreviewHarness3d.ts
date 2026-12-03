import { act } from 'react'
import { elementCount } from '../../solver3d/types3d'
import type { Preview3D, WorkerCommand3D } from '../../workers/protocol3d'

type PreviewWorker = {
  postMessage: { mock: { calls: readonly (readonly [unknown])[] } }
  onmessage?: (event: { data: Preview3D }) => void
}

export function latestPreviewCommand3D(worker: PreviewWorker) {
  return worker.postMessage.mock.calls.map(([command]) => command).reverse()
    .find((command): command is Extract<WorkerCommand3D, { type: 'preview' }> =>
      !!command && typeof command === 'object' && 'type' in command && command.type === 'preview')
}

export function acknowledgePreview3D(worker: PreviewWorker) {
  const command = latestPreviewCommand3D(worker)
  if (!command) return
  const { grid, elementType } = command.problem
  act(() => worker.onmessage?.({ data: { type: 'preview', requestId: command.requestId,
    density: new Float64Array(elementCount(grid, elementType)).fill(0.4) } }))
}
