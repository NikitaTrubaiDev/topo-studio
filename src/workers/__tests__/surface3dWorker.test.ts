import { afterEach, expect, it, vi } from 'vitest'
import { exportObj3D, exportStl3D } from '../../solver3d/export3d'
import { defaultImplicitSettings } from '../../solver3d/implicitSdf'
import type { ImplicitExportRequest3D, ImplicitFieldRequest3D, ImplicitWorkerEvent3D, SurfaceEvent3D, SurfaceRequest3D } from '../protocol3d'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
})

it('transfers the packed field and validated implicit download buffers', async () => {
  const events: ImplicitWorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: ImplicitFieldRequest3D | ImplicitExportRequest3D }) => void) | undefined,
    postMessage(event: ImplicitWorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
      expect(transfer.every(buffer => buffer.byteLength === 0)).toBe(true)
    },
  }
  vi.stubGlobal('self', scope)
  await import('../surface3dWorker')
  scope.onmessage!({ data: { type: 'implicit-field', input: {
    grid: { nelx: 2, nely: 1, nelz: 1, widthMm: 12, heightMm: 3, depthMm: 4 },
    elementType: 'hex8', density: Float64Array.of(1, 0.2), passive: { void: Uint8Array.of(0, 1) }, threshold: 0.5,
  } } })
  const [packed] = events
  if (packed?.type !== 'implicit-field') throw new Error('Expected packed field')
  expect(packed.field.rgba).toHaveLength(8)
  expect(packed.field.voidSdf).toHaveLength(2)
  scope.onmessage!({ data: { type: 'implicit-export', field: packed.field, settings: defaultImplicitSettings, resolution: 64 } })
  const [, exported] = events
  if (exported?.type !== 'implicit-export') throw new Error('Expected implicit export')
  expect(exported.result.valid).toEqual({ stl: true, obj: true })
  expect(new DataView(exported.result.stl!).getUint32(80, true)).toBe(exported.result.triangles)
  expect(new TextDecoder().decode(exported.result.obj)).toContain('# TopoStudio 3D | millimetres')
})

it('transfers a tagged surface with cached STL and OBJ validation, and tags failures', async () => {
  const events: SurfaceEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: SurfaceRequest3D }) => void) | undefined,
    postMessage(event: SurfaceEvent3D, transfer: ArrayBuffer[]) {
      if (event.type === 'surface') expect(transfer).toEqual([event.surface.vertices.buffer, event.surface.triangles.buffer])
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../surface3dWorker')
  const request: SurfaceRequest3D = {
    requestId: 7, density: Float64Array.of(1, 0, 0, 0, 0), threshold: 0.5, smoothing: 4, elementType: 'tet4',
    grid: { nelx: 1, nely: 1, nelz: 1, widthMm: 2, heightMm: 3, depthMm: 4 },
  }
  scope.onmessage!({ data: request })
  const [result] = events
  expect(result).toMatchObject({ type: 'surface', requestId: 7, valid: { obj: true, stl: true } })
  if (result.type !== 'surface') throw new Error('Expected surface result')
  const { surface } = result
  expect(exportStl3D(surface, true)).toEqual(exportStl3D(surface))
  expect(exportObj3D(surface, true)).toBe(exportObj3D(surface))
  scope.onmessage!({ data: { ...request, requestId: 8, density: Float64Array.of(1) } })
  expect(events[1]).toEqual({ type: 'error', requestId: 8 })
})
