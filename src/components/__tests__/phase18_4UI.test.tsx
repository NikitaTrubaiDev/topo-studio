// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { boundaryHistory3D, changeBoundary3D } from '../../solver3d/design3d'
import * as implicitSdf from '../../solver3d/implicitSdf'
import { makePreset3D, presetGrid3D } from '../../solver3d/presets3d'
import { elementCount, type SimpProblem3D } from '../../solver3d/types3d'
import type { ImplicitFieldRequest3D, ImplicitWorkerEvent3D, TimedSnapshot3D, WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import { eraseCandidates3D, eraseSegmentContinuous3D, touchEraseCapsule3D } from '../boundaryErase3d'
import { cameraGesture } from '../camera3d'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import { useImplicitField3D } from '../implicitWorker3D'
import { eraseBoundaryEntries3D, type BoundaryEntry3D } from '../LoadsConstraints3D'
import { implicitFrameQuality3D, type Viewport3D } from '../Viewport3D'
import Workbench3D from '../Workbench3D'
import { stablePreview3D, useImplicitFill3D } from '../workbenchPreview3d'
import { latestPreviewCommand3D } from './solverPreviewHarness3d'

const mocks = vi.hoisted(() => ({ viewport: vi.fn(), chart: vi.fn() }))
vi.mock('../Viewport3D', async original => {
  const actual = await original<typeof import('../Viewport3D')>()
  return { ...actual, Viewport3D: (props: Parameters<typeof Viewport3D>[0]) => {
    mocks.viewport(props)
    return <actual.Viewport3D {...props} active={false} />
  } }
})
vi.mock('../ConvergenceChart', () => ({ ConvergenceChart: (props: unknown) => { mocks.chart(props); return null } }))

class ManualWorker {
  static instances: ManualWorker[] = []
  onmessage?: (event: { data: WorkerEvent3D | ImplicitWorkerEvent3D }) => void
  onerror?: () => void
  postMessage = vi.fn<(command: WorkerCommand3D | ImplicitFieldRequest3D) => void>()
  terminate = vi.fn()
  constructor() { ManualWorker.instances.push(this) }
}

let mount: HTMLDivElement
let root: ReturnType<typeof createRoot>
beforeEach(() => {
  vi.clearAllMocks()
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('Worker', ManualWorker)
  ManualWorker.instances = []
  mount = document.body.appendChild(document.createElement('div'))
  root = createRoot(mount)
})
afterEach(() => {
  act(() => root.unmount())
  mount.remove()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const button = (label: string, scope: ParentNode = mount) =>
  [...scope.querySelectorAll('button')].find(item => item.textContent?.trim().endsWith(label))!
const viewport = (): Parameters<typeof Viewport3D>[0] => mocks.viewport.mock.lastCall![0]
const solver = () => ManualWorker.instances.filter(worker => latestPreviewCommand3D(worker)).at(-1)!
const fieldWorker = () => ManualWorker.instances.find(worker => worker.postMessage.mock.calls[0]?.[0].type === 'implicit-field')!
const receive = (worker: ManualWorker, data: WorkerEvent3D | ImplicitWorkerEvent3D) => act(() => worker.onmessage?.({ data }))
const perfText = () => mount.querySelector('.perf-hud-3d')?.textContent
const samples = (): { iteration: number; compliance: number }[] => mocks.chart.mock.lastCall![0].samples
const field: implicitSdf.ImplicitField = { size: [120, 60, 40], dimensions: [1, 1, 1], stressReference: 1, hasSolid: false,
  rgba: Float32Array.of(0.4, 0, 1, 1), slopes: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]] }

function acknowledge(worker: ManualWorker, density?: Float64Array, passive?: SimpProblem3D['passive']) {
  const command = latestPreviewCommand3D(worker)!
  receive(worker, { type: 'preview', requestId: command.requestId,
    density: density ?? new Float64Array(elementCount(command.problem.grid, command.problem.elementType)).fill(0.4), passive })
  return command.problem
}

function snapshot(iteration: number, iterMs = 5, done = false, stress = false): TimedSnapshot3D {
  return { iteration, iterMs, done, density: Float64Array.of(0.3), vonMises: stress ? Float64Array.of(1) : new Float64Array(),
    displacements: [], compliance: iteration + iterMs, volFrac: 0.3, change: 0.02, maxVonMises: 1, p95VonMises: 1,
    metrics: { mass: 3, initialMass: 10, saved: 70, maxDeflection: 1 } }
}

it('keeps auto in draft throughout a solve and honors a selected quality', () => {
  expect(implicitFrameQuality3D('auto', false, true)).toBe('draft')
  expect(implicitFrameQuality3D('auto', true, false)).toBe('draft')
  expect(implicitFrameQuality3D('auto', false, false)).toBe('studio')
  expect(implicitFrameQuality3D('studio', true, true)).toBe('studio')
  expect(implicitFrameQuality3D('draft', false, false)).toBe('draft')
  expect(cameraGesture('nx', 0, false, false)).toBeUndefined()
  expect(cameraGesture('nx', 0, true, false)).toBe('pan')
  expect(cameraGesture('nx', 1, false, false)).toBe('orbit')
})

it('holds fill while running, samples the latest field every second and recomputes exactly on pause', () => {
  vi.useFakeTimers()
  const estimate = vi.spyOn(implicitSdf, 'estimateImplicitFill').mockImplementation((_, __, n) => n === 4096 ? 0.4 : 0.3)
  const settings = implicitSdf.defaultImplicitSettings
  function Fill({ running, input, organic }: { running: boolean; input: implicitSdf.ImplicitField; organic?: number }) {
    return <output>{useImplicitFill3D(input, settings, running, organic)}</output>
  }
  const render = (running: boolean, input = field, organic?: number) => act(() => root.render(<Fill {...{ running, input, organic }} />))
  render(false)
  expect(estimate).toHaveBeenLastCalledWith(field, settings, 4096)
  render(true)
  act(() => vi.advanceTimersByTime(600))
  const latest = { ...field }
  render(true, latest)
  act(() => vi.advanceTimersByTime(399))
  expect(estimate).toHaveBeenCalledTimes(1)
  expect(mount.textContent).toBe('0.4')
  act(() => vi.advanceTimersByTime(1))
  expect(estimate).toHaveBeenLastCalledWith(latest, settings, 1024)
  expect(mount.textContent).toBe('0.3')
  render(false, latest)
  expect(estimate).toHaveBeenLastCalledWith(latest, settings, 4096)
  act(() => vi.advanceTimersByTime(2000))
  expect(estimate).toHaveBeenCalledTimes(3)
  render(true, latest, 0.7)
  act(() => vi.advanceTimersByTime(2000))
  expect(mount.textContent).toBe('0.7')
  expect(estimate).toHaveBeenCalledTimes(3)
})

it('keeps the previous field visible during a passive-only change and recognizes the new field when it arrives', () => {
  vi.useFakeTimers()
  let state: ReturnType<typeof useImplicitField3D>
  const input: implicitSdf.ImplicitFieldInput = { density: Float64Array.of(0.4), grid: presetGrid3D([1, 1, 1]), elementType: 'hex8', threshold: 0.5 }
  function Field({ input }: { input: implicitSdf.ImplicitFieldInput }) {
    state = useImplicitField3D(input, false)
    return null
  }
  act(() => root.render(<Field input={input} />))
  const worker = fieldWorker()
  receive(worker, { type: 'implicit-field', field })
  expect(state!).toMatchObject({ field, current: true })
  const edited = { ...input, passive: { void: Uint8Array.of(1) } }
  act(() => root.render(<Field input={edited} />))
  expect(state!.field).toBe(field)
  expect(state!.current).toBe(false)
  expect(state!.final).toBe(false)
  act(() => vi.advanceTimersByTime(250))
  expect(worker.postMessage).toHaveBeenCalledTimes(2)
  const newField = { ...field, voidSdf: Float32Array.of(1) }
  receive(worker, { type: 'implicit-field', field: newField })
  expect(state!.field).toBe(newField)
  expect(state!.current).toBe(true)
})

it('reuses unchanged structured preview arrays and replaces changed masks or phi', () => {
  const a = { type: 'preview' as const, requestId: 1, density: Float64Array.of(0.4), phi: Float64Array.of(1),
    passive: { solid: Uint8Array.of(0), void: Uint8Array.of(0) } }
  const b = { ...structuredClone(a), requestId: 2 }
  const next = stablePreview3D(a, b)
  expect(next.requestId).toBe(2)
  expect(next.density).toBe(a.density)
  expect(next.phi).toBe(a.phi)
  expect(next.passive).toBe(a.passive)
  const changedMask = { ...b, passive: { ...b.passive, solid: Uint8Array.of(1) } }
  const changedPhi = { ...b, phi: undefined }
  expect(stablePreview3D(a, changedMask)).toBe(changedMask)
  expect(stablePreview3D(a, changedPhi)).toBe(changedPhi)
})

it('reuses an idle Arch Bridge worker and field across boundary edits, gates stale replies and replaces a busy worker', () => {
  vi.useFakeTimers()
  act(() => root.render(<ImplicitWorkbench3D active header={transport => transport} />))
  const worker = solver()
  const preset = mount.querySelector<HTMLSelectElement>('#implicit-preset-3d')!
  act(() => { preset.value = 'archBridge3d'; preset.dispatchEvent(new Event('change', { bubbles: true })) })
  acknowledge(worker)
  const pending = latestPreviewCommand3D(worker)!
  const density = new Float64Array(elementCount(pending.problem.grid)).fill(0.4)
  const passive = { solid: new Uint8Array(density.length), void: new Uint8Array(density.length) }
  const original = acknowledge(worker, density, passive)
  receive(worker, { type: 'engine', engine: 'wasm' })
  const packer = fieldWorker()
  receive(packer, { type: 'implicit-field', field })
  expect(viewport().implicit?.field).toBe(field)
  const edit = (node: number) => act(() => viewport().editor.regions!.remove({ kind: 'nodalSupport', node }))
  edit(original.supports[0].node)
  const edited = latestPreviewCommand3D(worker)!
  expect(solver()).toBe(worker)
  expect(edited.problem.supports).toEqual(original.supports.slice(1))
  expect(worker.terminate).not.toHaveBeenCalled()
  receive(worker, { type: 'frame', snapshot: snapshot(7) })
  receive(worker, { type: 'paused' })
  receive(worker, { type: 'engine', engine: 'js' })
  expect(viewport().frame).toBeUndefined()
  expect(viewport().density).toBe(density)
  expect(viewport().implicit?.pending).toBe(false)
  expect(mount.textContent).not.toContain('Preparing implicit surface')
  expect(button('Play').disabled).toBe(true)
  acknowledge(worker, density.slice(), structuredClone(passive))
  expect(button('Play').disabled).toBe(true)
  receive(worker, { type: 'engine', engine: 'wasm' })
  expect(button('Play').disabled).toBe(false)
  expect(viewport().density).toBe(density)
  expect(packer.postMessage).toHaveBeenCalledTimes(1)
  act(() => button('Play').click())
  expect(worker.postMessage.mock.calls.slice(-2).map(([command]) => command)).toEqual([edited, { type: 'start' }])
  expect(viewport().solving).toBe(true)
  receive(worker, { type: 'frame', snapshot: snapshot(8) })
  edit(original.supports[1].node)
  act(() => vi.advanceTimersByTime(66))
  expect(worker.terminate).toHaveBeenCalledOnce()
  expect(solver()).not.toBe(worker)
  expect(latestPreviewCommand3D(solver())?.problem.supports).toEqual(original.supports.slice(2))
  expect(viewport().frame).toBeUndefined()
})

it('batches frames without dropping convergence samples and flushes before pause or a done frame', () => {
  vi.useFakeTimers()
  act(() => root.render(<ImplicitWorkbench3D active header={transport => transport} />))
  const worker = solver()
  acknowledge(worker)
  receive(worker, { type: 'engine', engine: 'wasm' })
  const editor = viewport().editor
  act(() => button('Play').click())
  for (const frame of [snapshot(1, 10), snapshot(2, 20), snapshot(2, 99, false, true), snapshot(3, 30)]) {
    receive(worker, { type: 'frame', snapshot: frame })
  }
  expect(samples()).toEqual([])
  act(() => vi.advanceTimersByTime(65))
  expect(viewport().frame).toBeUndefined()
  act(() => vi.advanceTimersByTime(1))
  expect(viewport().frame?.iteration).toBe(3)
  expect(viewport().editor).toBe(editor)
  expect(samples().map(({ iteration, compliance }) => [iteration, compliance])).toEqual([[1, 11], [2, 101], [3, 33]])
  receive(worker, { type: 'frame', snapshot: snapshot(4, 40) })
  receive(worker, { type: 'frame', snapshot: snapshot(4, 99) })
  receive(worker, { type: 'paused' })
  expect(samples().map(sample => sample.iteration)).toEqual([1, 2, 3, 4])
  expect(samples().at(-1)?.compliance).toBe(103)
  expect(perfText()).toContain('40 ms')
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(5) })
  receive(worker, { type: 'frame', snapshot: snapshot(6, 50, true) })
  expect(samples().map(sample => sample.iteration)).toEqual([1, 2, 3, 4, 5, 6])
  expect(viewport().solving).toBe(false)
})

it('exposes an accessible eraser, makes a multi-support stroke one undo step and ignores an empty stroke', () => {
  act(() => root.render(<Workbench3D active header={transport => transport} />))
  const worker = solver()
  const problem = acknowledge(worker)
  const toolbar = mount.querySelector('.boundary-tools-3d')!
  act(() => button('Erase', toolbar).click())
  expect(viewport().editor.tool).toBe('erase')
  expect(toolbar.querySelector('input[type="range"]')?.getAttribute('aria-valuetext')).toMatch(/ mm$/)
  expect(toolbar.querySelector('[aria-label="Boundary target"]')).toBeNull()
  act(() => button('Supports', toolbar).click())
  expect(button('Supports', toolbar).getAttribute('aria-pressed')).toBe('true')
  const erase = (entries: BoundaryEntry3D[]) => act(() => viewport().editor.regions!.erase!.apply(entries))
  erase([])
  expect(button('Undo').disabled).toBe(true)
  erase(problem.supports.slice(0, 50).map(({ node }) => ({ kind: 'nodalSupport', node })))
  expect(viewport().problem.supports).toHaveLength(problem.supports.length - 50)
  act(() => button('Undo').click())
  expect(viewport().problem.supports).toEqual(problem.supports)
  expect(button('Undo').disabled).toBe(true)
})

it('caps Arch Bridge load lists and clears all cases with one undo', () => {
  act(() => root.render(<Workbench3D active header={transport => transport} />))
  const preset = mount.querySelector<HTMLSelectElement>('#preset-3d')!
  act(() => { preset.value = 'archBridge3d'; preset.dispatchEvent(new Event('change', { bubbles: true })) })
  const problem = viewport().problem
  const count = problem.loadCases[0].forces.length
  expect(count).toBeGreaterThan(60)
  expect(mount.querySelectorAll('.load-list-3d input')).toHaveLength(180)
  expect(mount.querySelector('details .load-list-3d')).toBeNull()
  act(() => button(`Show all (${count})`).click())
  expect(mount.querySelectorAll('.load-list-3d input')).toHaveLength(count * 3)
  act(() => button('Clear all loads').click())
  expect(viewport().problem.loadCases.every(load => !load.forces.length && !load.loads?.length)).toBe(true)
  expect(button('Clear all loads').disabled).toBe(true)
  act(() => button('Undo').click())
  expect(viewport().problem.loadCases).toEqual(problem.loadCases)
})

it('allows a fast surface sweep and rejects a silhouette jump with little pointer motion', () => {
  expect(eraseSegmentContinuous3D(30, 200, 150, 37, 720, 1)).toBe(true)
  expect(eraseSegmentContinuous3D(40, 4, 190, 37, 720, 1)).toBe(false)
})

it('brush filters and sweeps a capsule, and bulk erase uses original indices in each case', () => {
  const preset = makePreset3D('cantilever3d', presetGrid3D([8, 8, 8]))
  const target = { kind: 'point' as const, center: [5, 0, 0] as const }
  const force = (node: number) => ({ node, fx: 0, fy: -1, fz: 0 })
  const gravity = { kind: 'gravity' as const, id: 'gravity', acceleration: [0, -9.81, 0] as const }
  const problem: SimpProblem3D = { ...preset,
    supportRegions: [{ id: 'support', kind: 'fixed', target }],
    keepInRegions: [{ id: 'pad', number: 1, target }],
    loadCases: [{ id: 'case-1', forces: [force(0), force(1), force(2), force(3)], loads: [gravity,
      { id: 'force', kind: 'force', target, vector: [0, -1, 0] }] },
    { id: 'case-2', forces: [force(4), force(5), force(6)] }],
  }
  const kind = (target: Parameters<typeof eraseCandidates3D>[1]) => new Set(eraseCandidates3D(problem, target).entries.map(entry => entry.kind))
  expect(kind('supports')).toEqual(new Set(['nodalSupport', 'support']))
  expect(kind('loads')).toEqual(new Set(['nodalLoad', 'load']))
  expect(kind('all')).toEqual(new Set(['nodalSupport', 'support', 'nodalLoad', 'load', 'keepIn']))
  expect(eraseCandidates3D(problem, 'all').entries).not.toContainEqual({ kind: 'load', caseId: 'case-1', id: 'gravity' })
  const swept = new Set<BoundaryEntry3D>()
  touchEraseCapsule3D(eraseCandidates3D(problem, 'all'), swept, { x: 0, y: 0, z: 0 }, { x: 10, y: 0, z: 0 }, 0.1, () => {})
  expect([...swept]).toContainEqual({ kind: 'keepIn', id: 'pad' })
  const entries: BoundaryEntry3D[] = [
    { kind: 'nodalLoad', caseId: 'case-1', index: 0 }, { kind: 'nodalLoad', caseId: 'case-1', index: 2 },
    { kind: 'nodalLoad', caseId: 'case-2', index: 0 }, { kind: 'nodalLoad', caseId: 'case-2', index: 1 },
  ]
  const next = eraseBoundaryEntries3D(problem, entries)
  expect(next.loadCases.map(load => load.forces.map(force => force.node))).toEqual([[1, 3], [6]])
  expect(next.loadCases[0].loads).toBe(problem.loadCases[0].loads)
  expect(eraseBoundaryEntries3D(problem, [{ kind: 'support', id: 'missing' }])).toBe(problem)
  const start = boundaryHistory3D(problem)
  const erased = eraseBoundaryEntries3D(problem, problem.supports.slice(0, 50).map(({ node }) => ({ kind: 'nodalSupport', node })))
  const history = changeBoundary3D(start, erased)
  expect(history.past.length).toBe(1)
  expect(changeBoundary3D(history, 'undo').present).toBe(problem)
})
