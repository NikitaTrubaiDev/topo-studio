// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import type { ImplicitExportRequest3D, ImplicitFieldRequest3D, ImplicitWorkerEvent3D, Preview3D, SurfaceEvent3D, SurfaceRequest3D, WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import * as exports3D from '../../solver3d/export3d'
import * as downloads from '../ExportDialog'
import { nodePosition } from '../../solver3d/types3d'
import { LengthUnitContext } from '../../i18n'
import App from '../../App'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import Workbench3D from '../Workbench3D'

vi.mock('../Viewport3D', async importOriginal => ({
  ...await importOriginal<typeof import('../Viewport3D')>(),
  Viewport3D: () => null,
}))

class ManualWorker {
  static instances: ManualWorker[] = []
  onmessage?: (event: { data: WorkerEvent3D | SurfaceEvent3D | ImplicitWorkerEvent3D }) => void
  postMessage = vi.fn<(command: WorkerCommand3D | SurfaceRequest3D | ImplicitExportRequest3D | ImplicitFieldRequest3D) => void>()
  terminate = vi.fn()
  constructor() { ManualWorker.instances.push(this) }
}

let mount: HTMLDivElement
let root: ReturnType<typeof createRoot>

beforeEach(() => {
  ManualWorker.instances = []
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('Worker', ManualWorker)
  mount = document.body.appendChild(document.createElement('div'))
  root = createRoot(mount)
  act(() => root.render(<Workbench3D active header={transport => transport} />))
})

afterEach(() => {
  act(() => root.unmount())
  mount.remove()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function select(id: string, value: string) {
  const select = mount.querySelector<HTMLSelectElement>(id)!
  act(() => {
    select.value = value
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

function slide(id: string, value: string) {
  const slider = mount.querySelector<HTMLInputElement>(id)!
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(slider, value)
    slider.dispatchEvent(new Event('input', { bubbles: true }))
  })
}

function preview(worker: ManualWorker, extra: Partial<Preview3D> = {}) {
  const command = latestPreviewCommand3D(worker)
  if (!command) throw new Error('Expected preview command')
  const density = Float64Array.of(1)
  act(() => worker.onmessage?.({ data: { type: 'preview', requestId: command.requestId, density, ...extra } }))
  return command
}

function button(label: string) {
  const scope = label.startsWith('.') ? mount.querySelector('dialog')! : mount
  return Array.from(scope.querySelectorAll('button')).find(button => button.textContent?.includes(label))!
}

it.each(['1e155', '1e-200'])('rejects %s N in both the magnitude editor and an existing nodal load', value => {
  const magnitude = mount.querySelector<HTMLInputElement>('label.force-input-3d input')!
  const loadY = mount.querySelectorAll<HTMLInputElement>('.load-list-3d input')[1]
  for (const field of [magnitude, loadY]) {
    const original = field.value
    act(() => {
      field.focus()
      field.value = value
      field.blur()
    })
    expect(field.value).toBe(original)
    expect(mount.querySelector('[role="alert"]')?.textContent).toContain('Enter a finite force magnitude')
  }
  expect(ManualWorker.instances).toHaveLength(1)
})

it.each([['FEM', Workbench3D, 'cm', 10], ['SDF', ImplicitWorkbench3D, 'm', 1000]] as const)(
  'applies a coordinate load and a coordinate support through the shared %s panel',
  (_, Workbench, unit, scale) => {
    act(() => root.render(<LengthUnitContext.Provider value={unit}><Workbench active header={transport => transport} /></LengthUnitContext.Provider>))
    const solver = ManualWorker.instances.at(-1)!
    const request = () => {
      const command = latestPreviewCommand3D(solver)
      if (!command) throw new Error('Expected preview command')
      return command.problem
    }
    const { grid } = request()
    const point = [grid.widthMm, grid.heightMm / 2, grid.depthMm / 2]
    for (const [i, axis] of ['x', 'y', 'z'].entries()) slide(`.boundary-coordinates-3d input[name="${axis}"]`, String(point[i] / scale))
    const apply = () => {
      acknowledgePreview3D(solver)
      act(() => mount.querySelector<HTMLButtonElement>('.boundary-coordinates-3d button[type="submit"]')!.click())
    }
    apply()
    expect(request().loadCases[0].loads).toMatchObject([{ kind: 'force', target: { kind: 'point', center: point } }])
    const support = Array.from(mount.querySelectorAll<HTMLButtonElement>('.boundary-editor-3d button'))
      .find(button => button.textContent === 'Support')!
    act(() => support.click())
    slide('.boundary-coordinates-3d input[name="radius"]', String(5 / scale))
    apply()
    expect(request().supportRegions).toMatchObject([{ kind: 'fixed', target: { kind: 'point', center: point, radiusMm: 5 } }])
    acknowledgePreview3D(solver)
    act(() => button('Undo').click())
    expect(request().supportRegions).toBeUndefined()
    acknowledgePreview3D(solver)
    act(() => button('Redo').click())
    expect(request().supportRegions).toHaveLength(1)
  })

it('keeps controls responsive during high-resolution nonlinear Tet4 preview and rejects stale replies', () => {
  const first = ManualWorker.instances[0]
  expect(button('Play').disabled).toBe(true)
  expect(mount.textContent).toContain('Preparing 3D preview')
  select('#preset-3d', 'archBridge3d')
  select('#element-type-3d', 'tet4')
  select('#resolution-3d', '2')
  act(() => mount.querySelector<HTMLInputElement>('aside input[type="checkbox"]')!.click())
  slide('#rmin-3d', '4')
  expect(ManualWorker.instances).toEqual([first])
  expect(first.postMessage).toHaveBeenCalledTimes(1)
  preview(first, { issue: 'aspectRatio3dError' })
  expect(button('Play').disabled).toBe(true)
  expect(mount.querySelector('[role="alert"]')).toBeNull()
  const request = latestPreviewCommand3D(first)
  expect(request).toMatchObject({ type: 'preview', problem: {
    elementType: 'tet4', grid: { nelx: 64, nely: 32, nelz: 24 }, params: { heaviside: true, rmin: 4 },
  } })
  expect(first.terminate).not.toHaveBeenCalled()
  expect(first.postMessage).toHaveBeenCalledTimes(2)
  const current = preview(first)
  expect(current.requestId).toBeGreaterThan(1)
  expect(button('Play').disabled).toBe(false)
  expect(mount.textContent).not.toContain('Preparing 3D preview')
  act(() => button('Play').click())
  expect(first.postMessage).toHaveBeenLastCalledWith({ type: 'start' })
}, 15_000)

it.each(['hex8', 'tet4'])('keeps the solver engine control active after completing %s', elementType => {
  if (elementType === 'tet4') {
    acknowledgePreview3D(ManualWorker.instances.at(-1)!)
    select('#element-type-3d', elementType)
  }
  const worker = ManualWorker.instances.at(-1)!
  preview(worker)
  const receive = (data: WorkerEvent3D) => act(() => worker.onmessage?.({ data }))
  receive({ type: 'engine', engine: 'wasm' })
  act(() => button('Play').click())
  receive({ type: 'frame', snapshot: {
    iteration: 1, density: Float64Array.of(0.4), vonMises: Float64Array.of(1), displacements: [],
    compliance: 12, volFrac: 0.4, change: 0.01, maxVonMises: 1, p95VonMises: 1, done: true, iterMs: 5,
    metrics: { mass: 4, initialMass: 10, saved: 60, maxDeflection: 1 },
  } })
  expect(worker.terminate).not.toHaveBeenCalled()
  const engine = mount.querySelector<HTMLButtonElement>('#solver-engine-3d')!
  expect(engine.disabled).toBe(false)
  act(() => engine.click())
  expect(worker.postMessage).toHaveBeenLastCalledWith({ type: 'engine', engine: 'js' })
  receive({ type: 'engine', engine: 'js' })
  expect(engine.dataset.engine).toBe('js')
  act(() => engine.click())
  expect(worker.postMessage).toHaveBeenLastCalledWith({ type: 'engine', engine: 'wasm' })
  receive({ type: 'engine', engine: 'wasm' })
  expect(engine.dataset.engine).toBe('wasm')
})

it('coalesces surface jobs and downloads all formats using the latest cached validation', () => {
  const serializeStl = vi.spyOn(exports3D, 'exportStl3D')
  const serializeObj = vi.spyOn(exports3D, 'exportObj3D')
  const serialize3mf = vi.spyOn(exports3D, 'export3mf3D')
  const download = vi.spyOn(downloads, 'download').mockImplementation(() => {})
  preview(ManualWorker.instances[0])
  act(() => mount.querySelector<HTMLButtonElement>('.export-trigger')!.click())
  const first = ManualWorker.instances.at(-1)!
  const firstRequest = first.postMessage.mock.calls[0][0] as SurfaceRequest3D
  expect(firstRequest).toMatchObject({ threshold: 0.5, smoothing: 4 })
  expect(button('.STL').disabled).toBe(true)
  expect(mount.textContent).toContain('Preparing CAD surface')
  slide('#threshold-3d', '0.6')
  const latest = ManualWorker.instances.at(-1)!
  expect(latest).toBe(first)
  expect(first.postMessage).toHaveBeenCalledTimes(1)
  expect(first.terminate).not.toHaveBeenCalled()

  const surface = {
    vertices: Float64Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1),
    triangles: Uint32Array.of(1, 2, 3, 0, 3, 2, 0, 1, 3, 0, 2, 1),
  }
  const event = { type: 'surface', surface, valid: { obj: true, stl: true } } as const
  act(() => first.onmessage?.({ data: { ...event, requestId: firstRequest.requestId } }))
  expect(button('.STL').disabled).toBe(true)
  const latestRequest = latest.postMessage.mock.lastCall![0] as SurfaceRequest3D
  expect(latestRequest.threshold).toBe(0.6)
  expect(latestRequest.requestId).toBeGreaterThan(firstRequest.requestId)
  act(() => latest.onmessage?.({ data: { ...event, requestId: latestRequest.requestId } }))
  expect(button('.STL').disabled || button('.OBJ').disabled).toBe(false)
  act(() => { button('.STL').click(); button('.OBJ').click(); button('.3MF').click() })
  expect(serializeStl).toHaveBeenCalledExactlyOnceWith(surface, true)
  expect(serializeObj).toHaveBeenCalledExactlyOnceWith(surface, true)
  expect(serialize3mf).toHaveBeenCalledExactlyOnceWith(surface, true)
  expect(download).toHaveBeenCalledTimes(3)
  expect(latest.postMessage).toHaveBeenCalledTimes(2)
})

it('exports the organic level set directly and cancels superseded export resolutions', () => {
  const download = vi.spyOn(downloads, 'download').mockImplementation(() => {})
  act(() => root.render(<ImplicitWorkbench3D active header={transport => transport} />))
  const solver = ManualWorker.instances.at(-1)!
  acknowledgePreview3D(solver)
  act(() => button('Liquid Level-Set').click())
  const phi = Float64Array.of(1)
  preview(solver, { phi })
  expect(mount.querySelector('#implicit-lattice-3d')).toBeNull()
  const packer = ManualWorker.instances.at(-1)!
  expect(packer.postMessage).toHaveBeenCalledWith(expect.objectContaining({ type: 'implicit-field', input: expect.objectContaining({ phi }) }))
  const field = { size: [120, 60, 40], dimensions: [1, 1, 1], rgba: Float32Array.of(0.6, 0.5, 100, -100),
    hasSolid: false, stressReference: 10 } as const
  act(() => packer.onmessage?.({ data: { type: 'implicit-field', field: {
    ...field, size: [...field.size], dimensions: [...field.dimensions], slopes: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
  } } }))
  const workers = ManualWorker.instances.length
  act(() => mount.querySelector<HTMLButtonElement>('.export-trigger')!.click())
  expect(mount.querySelector('dialog h2')?.textContent).toContain('Liquid Level-Set')
  // Nothing is serialized until a format is chosen.
  expect(ManualWorker.instances).toHaveLength(workers)
  act(() => button('.STL').click())
  const first = ManualWorker.instances.at(-1)!
  expect(first.postMessage).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'implicit-export', resolution: 96, formats: ['stl'],
    settings: expect.objectContaining({ style: 'organicBionic', blendMm: 2.5 }) }))
  expect(button('.OBJ').disabled).toBe(true)
  select('#implicit-export-resolution-3d', '128')
  expect(first.terminate).toHaveBeenCalled()
  expect(ManualWorker.instances.at(-1)).toBe(first)
  expect(button('.STL').disabled).toBe(false)
  act(() => button('.STL').click())
  const latest = ManualWorker.instances.at(-1)!
  expect(latest.postMessage).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ type: 'implicit-export', resolution: 128, formats: ['stl'] }))
  const stl = new ArrayBuffer(84)
  const data = { type: 'implicit-export', result: { triangles: 4, vertices: 4, valid: { stl: true, obj: true }, stl, obj: undefined, threeMf: undefined } } as const
  act(() => first.onmessage?.({ data }))
  expect(download).not.toHaveBeenCalled()
  act(() => latest.onmessage?.({ data }))
  expect(download.mock.calls).toEqual([[stl, 'stl', 'model/stl', 'topostudio-implicit']])
})

it('defaults to the balanced skeletal bracket and keeps explicitly selected lattice settings', () => {
  act(() => root.render(<ImplicitWorkbench3D active header={transport => transport} />))
  const solver = ManualWorker.instances.at(-1)!
  expect(mount.querySelector('aside select')?.id).toBe('implicit-preset-3d')
  expect(mount.querySelector<HTMLSelectElement>('#implicit-preset-3d')?.value).toBe('boltBracket3d')
  expect(mount.querySelector<HTMLSelectElement>('#implicit-quality-3d')?.value).toBe('1')
  expect(mount.querySelector<HTMLInputElement>('#implicit-volfrac-3d')?.value).toBe('0.18')
  expect(mount.querySelector<HTMLInputElement>('#implicit-volfrac-3d')?.min).toBe('0.08')
  expect(button('Skeletal Bionic (SIMP → SDF)').getAttribute('aria-pressed')).toBe('true')
  expect(mount.querySelector<HTMLSelectElement>('#implicit-finish-3d')?.selectedOptions[0].text).toBe('Machined Titanium')
  expect(mount.querySelector('#implicit-surface-tension-3d')).toBeNull()
  expect(mount.querySelector('#implicit-filter-radius-3d')).not.toBeNull()
  expect(mount.querySelector('#widthMm-implicit-3d')).not.toBeNull()
  expect(mount.querySelector('#implicit-lattice-3d')).toBeNull()
  expect(ManualWorker.instances.at(-1)?.postMessage).toHaveBeenCalledWith(expect.objectContaining({
    type: 'preview',
    problem: expect.objectContaining({ grid: expect.objectContaining({ nelx: 48, nely: 24, nelz: 16 }),
      params: expect.objectContaining({ penal: 3, heaviside: true, rmin: 1.55 }) }),
  }))
  expect(mount.querySelector('#element-type-3d')).toBeNull()
  expect(mount.querySelector('details')?.open).toBe(false)
  expect(mount.querySelectorAll('.section-planes-3d input')).toHaveLength(3)
  acknowledgePreview3D(solver)
  act(() => button('TPMS Lattice').click())
  expect(mount.querySelector('#implicit-surface-tension-3d')).toBeNull()
  select('#implicit-lattice-3d', 'lidinoid')
  for (const [quality, nelx] of [['2', 64], ['0', 32], ['1', 48], ['3', 96]] as const) {
    acknowledgePreview3D(solver)
    select('#implicit-quality-3d', quality)
    expect(solver.postMessage).toHaveBeenLastCalledWith(expect.objectContaining({
      type: 'preview', problem: expect.objectContaining({ elementType: 'hex8', grid: expect.objectContaining({ nelx }) }),
    }))
    expect(mount.querySelector<HTMLSelectElement>('#implicit-lattice-3d')?.value).toBe('lidinoid')
  }
})

it('pauses the outgoing solver before preparing another 3D workbench and preserves each tab’s settings', async () => {
  await act(async () => root.render(<App />))
  const tabs = Array.from(mount.querySelectorAll<HTMLButtonElement>('[role="tab"]'))
  expect(tabs.map(tab => tab.textContent)).toEqual(['2D', '3D (FEM)', '3D Implicit (SDF)'])
  act(() => button('RU').click())
  expect(tabs.map(tab => tab.textContent)).toEqual(['2D', '3D (МКЭ)', '3D Неявная (SDF)'])
  act(() => button('EN').click())
  act(() => button('Play').click())
  const planar = ManualWorker.instances.at(-1)!
  expect(planar.postMessage).toHaveBeenLastCalledWith({ type: 'start' })
  await act(async () => tabs[1].click())
  expect(planar.postMessage).toHaveBeenLastCalledWith({ type: 'pause' })
  expect(ManualWorker.instances.at(-1)).toBe(planar)
  await act(async () => planar.onmessage?.({ data: { type: 'paused' } }))
  await act(async () => { await vi.dynamicImportSettled() })
  const fem = ManualWorker.instances.at(-1)!
  preview(fem)
  act(() => button('Play').click())
  expect(fem.postMessage).toHaveBeenLastCalledWith({ type: 'start' })
  const count = ManualWorker.instances.length
  await act(async () => tabs[2].click())
  expect(fem.postMessage).toHaveBeenLastCalledWith({ type: 'pause' })
  expect(ManualWorker.instances).toHaveLength(count)
  expect(tabs[2].getAttribute('aria-selected')).toBe('true')
  await act(async () => fem.onmessage?.({ data: { type: 'paused' } }))
  await act(async () => { await vi.dynamicImportSettled() })
  const organic = ManualWorker.instances.at(-1)!
  expect(organic).not.toBe(fem)
  preview(organic, { phi: Float64Array.of(1) })
  expect(button('Play').disabled).toBe(true)
  act(() => button('TPMS Lattice').click())
  const implicit = organic
  preview(implicit)
  act(() => implicit.onmessage?.({ data: { type: 'engine', engine: 'wasm' } }))
  select('#implicit-lattice-3d', 'schwarzP')
  act(() => button('Play').click())
  act(() => tabs[1].click())
  expect(implicit.postMessage).toHaveBeenLastCalledWith({ type: 'pause' })
  expect(button('Play').disabled).toBe(true)
  act(() => implicit.onmessage?.({ data: { type: 'paused' } }))
  expect(button('Play').disabled).toBe(false)
  act(() => tabs[2].click())
  expect(mount.querySelector<HTMLSelectElement>('#implicit-lattice-3d')?.value).toBe('schwarzP')
})

it('keeps edited adaptive loads at the same normalized position when height changes from 60 to 80 mm', () => {
  const worker = ManualWorker.instances.at(-1)!
  acknowledgePreview3D(worker)
  select('#element-type-3d', 'adaptiveTet4')
  acknowledgePreview3D(worker)
  const loadY = mount.querySelectorAll<HTMLInputElement>('.load-list-3d input')[1]
  act(() => {
    loadY.focus()
    loadY.value = '-123'
    loadY.blur()
  })
  const prior = preview(worker).problem
  expect(prior.loadCases[0].forces[0].fy).toBe(-123)
  expect(button('Undo').disabled).toBe(false)
  const height = mount.querySelector<HTMLInputElement>('#heightMm-3d')!
  act(() => {
    height.focus()
    height.value = '80'
    height.blur()
  })
  const next = preview(worker).problem
  expect(next.grid.nely).toBeGreaterThan(prior.grid.nely)
  expect(next.grid.nelx * next.grid.nely * next.grid.nelz).toBeLessThanOrEqual(24 * 12 * 8)
  const oldLoad = prior.loadCases[0].forces[0], newLoad = next.loadCases[0].forces[0]
  expect(newLoad.node).not.toBe(oldLoad.node)
  expect(newLoad.fy).toBe(-123)
  expect(nodePosition(prior.grid, oldLoad.node)).toEqual([120, 30, 20])
  expect(nodePosition(next.grid, newLoad.node)).toEqual([120, 40, 20])
  expect(button('Undo').disabled).toBe(true)
})
