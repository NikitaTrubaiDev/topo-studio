import { afterEach, expect, it, vi } from 'vitest'
import { decodeValue, encodeValue } from '../../project/codec3d'
import { materials } from '../../solver/presets'
import { defaultParams3D, makePreset3D, presetCoarseSequencingGrid3D, presetGrid3D, presetSymmetry3D, presetVolumeFraction3D,
  resolvePresetGrid3D, skeletalFilterRadius3D, skeletalParams3D, type Preset3D } from '../../solver3d/presets3d'
import { SurfacePicking3D, stockSurface3D } from '../../solver3d/surfacePicking3d'
import { Simp3D } from '../../solver3d/simp3d'
import { elementCount, nodeIndex3D, squareFootprint3D, type Grid3D, type SimpParams3D, type SimpProblem3D, type Snapshot3D } from '../../solver3d/types3d'
import type { WorkerCommand3D, WorkerEvent3D } from '../protocol3d'

async function restoreHarness(engine: 'js' | 'wasm' = 'js', steps = 1) {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) { events.push(structuredClone(event, { transfer })) },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const problem = makePreset3D('cantilever3d', presetGrid3D([6, 4, 4]),
    { ...defaultParams3D, heaviside: true, changeTol: 0, solveTolerance: 'strict' })
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  const frame = () => {
    const event = events.filter(event => event.type === 'frame').at(-1)
    if (event?.type !== 'frame') throw new Error('Missing frame')
    return event.snapshot
  }
  if (engine === 'wasm') {
    const wasm = await import('../../solver3d/wasmBackend')
    const backend = await wasm.loadWasmBackend3D()
    if (!backend) throw new Error('Missing WASM backend')
    vi.spyOn(wasm, 'loadWasmBackend3D').mockResolvedValue(backend)
  }
  send({ type: 'preview', problem, requestId: 50, engine })
  await Promise.resolve()
  for (let i = 0; i < steps; i++) send({ type: 'step' })
  const initial = frame()
  send({ type: 'capture', requestId: 51 })
  const captured = events.at(-1)
  if (captured?.type !== 'captured') throw new Error('Missing capture')
  expect(captured.requestId).toBe(51)
  return { events, frame, initial, problem, send, captured }
}

it.each(['js', 'wasm'] as const)('round-trips a %s worker checkpoint and continues within PCG tolerance', async engine => {
  const { events, frame, initial, problem, send, captured } = await restoreHarness(engine, 10)
  const encoded = encodeValue(captured.solver)
  const solver = decodeValue(JSON.parse(JSON.stringify(encoded))) as typeof captured.solver
  expect(encodeValue(solver)).toEqual(encoded)
  send({ type: 'step' })
  const expected = frame()
  send({ type: 'step' })
  const expectedNext = frame()
  send({ type: 'preview', problem, requestId: 52, engine })
  await Promise.resolve()
  send({ type: 'restore', requestId: 53, frame: initial, solver })
  expect(events.at(-1)).toEqual({ type: 'restored', requestId: 53, engine })
  send({ type: 'verify', requestId: 54, threshold: 0.3 })
  expect(events.at(-1)).toMatchObject({ type: 'verified', requestId: 54 })
  send({ type: 'capture', requestId: 55 })
  const restored = events.at(-1)
  if (restored?.type !== 'captured') throw new Error('Missing restored capture')
  expect(encodeValue(restored.solver)).toEqual(encoded)
  for (const reference of [expected, expectedNext]) {
    send({ type: 'step' })
    const actual = frame()
    expect(actual.iteration).toBe(reference.iteration)
    expect(actual.beta).toBe(reference.beta)
    const densityDelta = reference.density.reduce((max, value, i) => Math.max(max, Math.abs(value - actual.density[i])), 0)
    // Strict PCG uses a 1e-6 residual tolerance after iteration 10.
    expect(densityDelta).toBeLessThanOrEqual(1e-6)
    expect(Math.abs(actual.compliance / reference.compliance - 1)).toBeLessThanOrEqual(1e-6)
  }
})

it('keeps the preview usable after a scoped restore dimension error', async () => {
  vi.useFakeTimers()
  const { events, frame, initial, problem, send } = await restoreHarness()
  send({ type: 'preview', problem, requestId: 52 })
  send({ type: 'restore', requestId: 53, frame: { ...initial, density: initial.density.slice(1) } })
  expect(events.at(-1)).toEqual({ type: 'error', issue: 'settings3dError', requestId: 53, recoverable: true })
  send({ type: 'start' })
  vi.advanceTimersToNextTimer()
  expect(frame().iteration).toBe(1)
  send({ type: 'reset' })
})

it('continues a restored worker with a new stress limit', async () => {
  const { events, frame, initial, problem, send, captured } = await restoreHarness()
  send({ type: 'preview', problem, requestId: 52 })
  send({ type: 'restore', requestId: 53, frame: initial, solver: captured.solver })
  send({ type: 'continue', stressConstraint: { maxStressMPa: 25 }, extraIterations: 20 })
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { done: false, stressConstraint: { limitMPa: 25 } } })
  send({ type: 'step' })
  expect(frame().iteration).toBe(initial.iteration + 1)
})

it('previews and starts a second problem on the same worker without carrying over the first run', async () => {
  vi.useFakeTimers()
  const { events, frame, initial, send } = await restoreHarness()
  const problem = makePreset3D('cantilever3d', presetGrid3D([8, 4, 4]), { ...defaultParams3D, volFrac: 0.6 })
  const independent = new Simp3D(problem)
  send({ type: 'start', display: true })
  send({ type: 'preview', problem, requestId: 60, engine: 'js' })
  const preview = events.find(event => event.type === 'preview' && event.requestId === 60)
  if (preview?.type !== 'preview') throw new Error('Missing second preview')
  expect(preview.passive).toEqual(independent.passiveMasks)
  const expectedDensity = independent.initialDensity()
  expect(preview.density).toHaveLength(expectedDensity.length)
  expect(preview.density.every((value, i) => Math.abs(value - expectedDensity[i]) < 1e-14)).toBe(true)
  expect(vi.getTimerCount()).toBe(0)
  send({ type: 'verify', requestId: 61, threshold: 0.5 })
  expect(events.at(-1)).toMatchObject({ type: 'error', issue: 'settings3dError', requestId: 61 })
  send({ type: 'start' })
  vi.advanceTimersToNextTimer()
  const actual = frame()
  const expected = independent.step()
  expect(actual.iteration).toBe(1)
  expect(actual.density.length).not.toBe(initial.density.length)
  expect(Array.from(actual.density)).toEqual(Array.from(expected.density))
  expect(actual.compliance).toBe(expected.compliance)
  send({ type: 'reset' })
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.resetModules()
})

it('posts preview while WASM is pending and ignores readiness from a superseded request', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const wasm = await import('../../solver3d/wasmBackend')
  const backend = await wasm.loadWasmBackend3D()
  expect(backend).toBeDefined()
  let resolve!: (backend: Awaited<ReturnType<typeof wasm.loadWasmBackend3D>>) => void
  const pending = new Promise<typeof backend>(done => { resolve = done })
  vi.spyOn(wasm, 'loadWasmBackend3D').mockReturnValueOnce(pending)
  await import('../simp3dWorker')
  const problem = makePreset3D('cantilever3d', presetGrid3D([6, 4, 4]))
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })

  send({ type: 'preview', problem, requestId: 17, engine: 'wasm' })
  expect(events).toEqual([expect.objectContaining({ type: 'preview', requestId: 17, density: expect.any(Float64Array) })])
  send({ type: 'step' })
  expect(events[1]).toMatchObject({ type: 'frame', snapshot: { iteration: 1 } })
  send({ type: 'engine', engine: 'js' })
  resolve(backend)
  await pending
  expect(events.filter(event => event.type === 'engine')).toEqual([{ type: 'engine', engine: 'js' }])
  expect(events.filter(event => event.type === 'preview')).toHaveLength(1)
})

it('routes a structured oblique preview to JS immediately and restores SIMD after removal', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const wasm = await import('../../solver3d/wasmBackend')
  const backend = await wasm.loadWasmBackend3D()
  expect(backend).toBeDefined()
  const loadBackend = vi.spyOn(wasm, 'loadWasmBackend3D').mockResolvedValue(backend)
  await import('../simp3dWorker')
  const grid = presetGrid3D([6, 4, 4])
  const cartesian = makePreset3D('cantilever3d', grid)
  const node = nodeIndex3D(grid, 6, 2, 2)
  const oblique = { ...cartesian, supports: [...cartesian.supports,
    { node, fixX: false, fixY: false, fixZ: false, directions: [[0.6, 0.8, 0] as const] }] }
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem: oblique, requestId: 20, engine: 'wasm' })
  expect(events.at(-1)).toEqual({ type: 'engine', engine: 'js' })
  expect(loadBackend).not.toHaveBeenCalled()
  send({ type: 'step' })
  const frame = events.find(event => event.type === 'frame')
  expect(frame?.snapshot.compliance).toBeGreaterThan(0)
  const displacement = frame!.snapshot.displacements[0]
  expect(0.6 * displacement[3 * node] + 0.8 * displacement[3 * node + 1]).toBeCloseTo(0, 13)

  send({ type: 'preview', problem: cartesian, requestId: 21, engine: 'wasm' })
  await Promise.resolve()
  expect(events.at(-1)).toEqual({ type: 'engine', engine: 'wasm' })
  expect(loadBackend).toHaveBeenCalledTimes(1)
  send({ type: 'step' })
  expect(events.filter(event => event.type === 'frame')).toHaveLength(2)
  send({ type: 'reset' })
})

it.each(['hex8', 'tet4'] as const)('switches engines after a finished %s run without restarting it', async elementType => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const wasm = await import('../../solver3d/wasmBackend')
  const backend = await wasm.loadWasmBackend3D()
  expect(backend).toBeDefined()
  const tracked = new wasm.WasmBackend3D({ ...backend!.abi })
  const drop = vi.spyOn(tracked.abi, 'solver_drop')
  vi.spyOn(wasm, 'loadWasmBackend3D').mockResolvedValue(tracked)
  await import('../simp3dWorker')
  const problem = makePreset3D('cantilever3d', presetGrid3D([6, 4, 4]),
    { ...defaultParams3D, maxIter: 1 }, undefined, elementType)
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })

  send({ type: 'preview', problem, requestId: 19, engine: 'wasm' })
  await Promise.resolve()
  expect(events.at(-1)).toEqual({ type: 'engine', engine: 'wasm' })
  send({ type: 'step' })
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { iteration: 1, done: true } })
  send({ type: 'engine', engine: 'js' })
  expect(events.at(-1)).toEqual({ type: 'engine', engine: 'js' })
  expect(drop).toHaveBeenCalledTimes(1)
  send({ type: 'engine', engine: 'wasm' })
  await Promise.resolve()
  expect(events.at(-1)).toEqual({ type: 'engine', engine: 'wasm' })
  send({ type: 'step' })
  expect(events.at(-1)).toEqual({ type: 'done' })
  expect(events.filter(event => event.type === 'frame')).toHaveLength(1)
  send({ type: 'reset' })
})

it('transfers frames and preserves warm state across step, pause, and resume until reset', async () => {
  vi.useFakeTimers()
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      if (event.type === 'frame') expect(transfer).toHaveLength(2 + event.snapshot.displacements.length)
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const grid = presetGrid3D([6, 4, 4])
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, maxIter: 3, changeTol: 0 })
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'init', problem })
  send({ type: 'step' })
  expect(events[0]).toMatchObject({ type: 'frame', snapshot: { iteration: 1, done: false } })
  expect(events[1]).toEqual({ type: 'paused' })
  expect(vi.getTimerCount()).toBe(0)
  send({ type: 'start' })
  vi.advanceTimersToNextTimer()
  send({ type: 'pause' })
  expect(events[2]).toMatchObject({ type: 'frame', snapshot: { iteration: 2, done: false } })
  expect(vi.getTimerCount()).toBe(0)
  send({ type: 'start' })
  vi.runAllTimers()
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { iteration: 3, done: true } })
  expect(vi.getTimerCount()).toBe(0)
  send({ type: 'step' })
  expect(events.at(-1)).toEqual({ type: 'done' })
  send({ type: 'init', problem })
  send({ type: 'start' })
  send({ type: 'reset' })
  vi.runAllTimers()
  expect(events.at(-1)).toEqual({ type: 'done' })
  send({ type: 'init', problem })
  send({ type: 'step' })
  expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: { iteration: 1 } })
})

it('reports the final true relative residual when PCG fails', async () => {
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage: vi.fn<(event: WorkerEvent3D) => void>(),
  }
  vi.stubGlobal('self', scope)
  const { Pcg3D } = await import('../../solver3d/pcg3d')
  const solve = vi.spyOn(Pcg3D.prototype, 'solve').mockReturnValue({ converged: false, iterations: 4000, relativeResidual: 0.0125 })
  try {
    await import('../simp3dWorker')
    const problem = makePreset3D('cantilever3d', presetGrid3D([6, 4, 4]))
    scope.onmessage!({ data: { type: 'init', problem } })
    scope.onmessage!({ data: { type: 'step' } })
    expect(scope.postMessage.mock.calls[0][0]).toEqual({ type: 'error', issue: 'solve3dError', relativeResidual: 0.0125 })
  } finally {
    solve.mockRestore()
  }
})

it('tags sequenced frames and recovers lite displays on request, pause and step', async () => {
  vi.useFakeTimers()
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const grid = { ...presetGrid3D([8, 4, 4]), widthMm: 40, heightMm: 20, depthMm: 20 }
  const problem = makePreset3D('cantilever3d', grid, {
    ...defaultParams3D, liteFrames: true, sequencing: { coarseGrid: [4, 2, 2], iterations: 3 }, maxIter: 6, changeTol: 0,
  })
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem, requestId: 90 })
  expect(events.at(-1)).toMatchObject({ type: 'preview', density: new Float64Array(128).fill(problem.params.volFrac) })
  send({ type: 'start' })
  vi.advanceTimersToNextTimer()
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: {
    iteration: 1, stage: 'coarse', grid: { nelx: 4, nely: 2, nelz: 2 }, vonMises: new Float64Array(0), displacements: [],
  } })
  send({ type: 'step', display: true })
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: {
    iteration: 1, stage: 'coarse', vonMises: expect.any(Float64Array), displacements: [expect.any(Float64Array)],
  } })
  vi.advanceTimersToNextTimer()
  send({ type: 'pause' })
  expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: {
    iteration: 2, stage: 'coarse', displacements: [expect.any(Float64Array)],
  } })
  expect(events.at(-1)).toEqual({ type: 'paused' })
  send({ type: 'step' })
  expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: { iteration: 3, stage: 'coarse', done: false } })
  send({ type: 'step' })
  expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: {
    iteration: 4, stage: 'fine', grid, displacements: [expect.any(Float64Array)],
  } })
  send({ type: 'start' })
  vi.runAllTimers()
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { iteration: 6, stage: 'fine', done: true } })
})

it('previews the printed field and publishes printability through the run and continuation', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[] = []) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const { Simp3D } = await import('../../solver3d/simp3d')
  const problem = makePreset3D('cantilever3d', presetGrid3D([8, 4, 4]),
    { ...defaultParams3D, heaviside: true, overhang: '+Y', maxIter: 3, changeTol: 0 })
  expect(problem.passive?.solid?.some(Boolean)).toBeFalsy()
  const expected = new Simp3D(problem)
  await import('../simp3dWorker')
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem, requestId: 18 })
  expect(events[0]).toMatchObject({ type: 'preview', requestId: 18, density: expected.initialDensity(), overhang: { direction: '+Y' } })
  send({ type: 'step' })
  expect(events[1]).toMatchObject({ type: 'frame', snapshot: { iteration: 1, density: expected.step().density, overhang: { direction: '+Y' } } })
  for (const stressConstraint of [{ maxStressMPa: 200 }, undefined]) {
    send({ type: 'continue', stressConstraint })
    expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: {
      iteration: 1, density: expected.initialDensity(), overhang: { direction: '+Y' },
    } })
  }
})

it('strips a conflicting build filter from level-set preview and init commands', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[] = []) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const problem = makePreset3D('cantilever3d', presetGrid3D([8, 4, 4]),
    { ...defaultParams3D, volFrac: 0.35, symmetry: 'y', overhang: '+Y' })
  const levelSet = { surfaceTension: 0.24 }
  await import('../simp3dWorker')
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', requestId: 19, problem, levelSet })
  expect(events[0]).toMatchObject({ type: 'preview', requestId: 19, phi: expect.any(Float64Array) })
  expect(events[0]).not.toHaveProperty('issue')
  expect(events[0]).not.toHaveProperty('overhang')
  send({ type: 'init', problem, levelSet })
  send({ type: 'step' })
  const frame = events.find(event => event.type === 'frame')
  expect(frame).toMatchObject({ type: 'frame', snapshot: { phi: expect.any(Float64Array) } })
  expect(frame).not.toHaveProperty('snapshot.overhang')
})

it('transfers the tagged nonlinear Tet4 starting field and reuses solver state for Step', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      if (event.type === 'preview') expect(transfer).toEqual([event.density.buffer])
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const { Simp3D } = await import('../../solver3d/simp3d')
  const problem = makePreset3D('archBridge3d', presetGrid3D([12, 6, 4]),
    { ...defaultParams3D, rmin: 4, heaviside: true }, undefined, 'tet4')
  const expected = new Simp3D(problem)
  await import('../simp3dWorker')
  scope.onmessage!({ data: { type: 'preview', problem, requestId: 41 } })
  expect(events[0]).toMatchObject({ type: 'preview', requestId: 41, density: expected.initialDensity(), passive: expected.passiveMasks })
  scope.onmessage!({ data: { type: 'step' } })
  expect(events[1]).toMatchObject({ type: 'frame', snapshot: { iteration: 1, density: expected.step().density } })
}, 15000)

it.each([undefined, { surfaceTension: .24 }])('previews the effective face skin and reports an infeasible target (%j)', async levelSet => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const grid = presetGrid3D([8, 4, 4])
  const base = makePreset3D('cantilever3d', grid)
  const pick = new SurfacePicking3D(stockSurface3D(grid, base.passive!.void!), grid)
  const target = pick.faceNear([grid.widthMm, grid.heightMm / 2, grid.depthMm / 2])!
  const problem: SimpProblem3D = { ...base, loadCases: [{ id: 'case-1', forces: [],
    loads: [{ id: 'pressure', kind: 'pressure', target, pressureMPa: 1 }] }] }
  scope.onmessage!({ data: { type: 'preview', problem, requestId: 51, levelSet } })
  scope.onmessage!({ data: { type: 'preview', problem: { ...problem, params: { ...problem.params, volFrac: .05 } }, requestId: 52, levelSet } })
  expect(events[0]).toMatchObject({ type: 'preview', requestId: 51 })
  expect(events[1]).toMatchObject({ type: 'preview', requestId: 52, issue: 'volume3dError' })
  for (const event of events) {
    if (event.type !== 'preview') throw new Error('Missing preserved face preview')
    expect(event.passive?.solid?.reduce((sum, bit) => sum + bit, 0)).toBe(grid.nely * grid.nelz)
    expect(event.density.every((rho, e) => e % grid.nelx !== grid.nelx - 1 || rho === 1)).toBe(true)
  }
})

it('generates adaptive geometry before solving and continues the same iteration history after AMR', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const grid = { ...presetGrid3D([12, 6, 4]), widthMm: 60, heightMm: 30, depthMm: 20 }
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, rmin: 1, changeTol: 0 }, undefined, 'adaptiveTet4')
  problem.adaptive = { maxLevel: 2, refineLoads: false, refineFeatures: false }
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem, requestId: 72 })
  const generated = events[0]
  expect(generated).toMatchObject({ type: 'preview', requestId: 72, mesh: { stats: { elements: expect.any(Number) } } })
  if (generated.type !== 'preview' || !generated.mesh) throw new Error('Missing adaptive preview')
  expect(generated.density).toHaveLength(generated.mesh.stats.elements)
  send({ type: 'step' })
  expect(events[1]).toMatchObject({ type: 'frame', snapshot: { iteration: 1 } })
  send({ type: 'refine', threshold: 0.5 })
  const refined = events.at(-1)
  expect(refined).toMatchObject({ type: 'refined', snapshot: { iteration: 1 } })
  if (refined?.type !== 'refined') throw new Error('Missing AMR frame')
  expect(refined.mesh.stats.elements).toBeGreaterThan(generated.mesh.stats.elements)
  expect(refined.snapshot.volFrac).toBeCloseTo(problem.params.volFrac, 7)
  send({ type: 'step' })
  expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: { iteration: 2 } })
  send({ type: 'reset' })
  send({ type: 'preview', problem, requestId: 73 })
  expect(events.at(-1)).toMatchObject({ type: 'preview', requestId: 73, mesh: { stats: { elements: generated.mesh.stats.elements } } })
}, 15000)

it('rejects AMR when the replacement filter exceeds its budget and keeps the existing run', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  const { Simp3D } = await import('../../solver3d/simp3d')
  const step = Simp3D.prototype.step
  const uniformStress = vi.spyOn(Simp3D.prototype, 'step').mockImplementation(function (this: InstanceType<typeof Simp3D>, advance) {
    const snapshot = step.call(this, advance)
    snapshot.vonMises.fill(1)
    return snapshot
  })
  try {
    await import('../simp3dWorker')
    const grid = { ...presetGrid3D([24, 12, 4]), widthMm: 120, heightMm: 60, depthMm: 20 }
    const params = { ...defaultParams3D, rmin: 50, maxIter: 3, changeTol: 0 }
    const problem = makePreset3D('cantilever3d', grid, params, undefined, 'adaptiveTet4')
    problem.adaptive = { maxLevel: 1, refineLoads: false, refineFeatures: false }
    const baseline = new Simp3D(problem)
    const first = baseline.step()
    const second = baseline.step()
    const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
    send({ type: 'init', problem })
    send({ type: 'step' })
    expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: { iteration: 1, density: first.density } })
    send({ type: 'refine' })
    expect(events.at(-1)).toEqual({ type: 'error', issue: 'adaptiveBudget3dError', recoverable: true })
    send({ type: 'step' })
    expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: { iteration: 2, density: second.density, compliance: second.compliance } })
  } finally {
    uniformStress.mockRestore()
  }
}, 15000)

it('keeps a finished run at maxIter after a no-op adaptive refinement', async () => {
  vi.useFakeTimers()
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const grid = { ...presetGrid3D([2, 2, 2]), widthMm: 10, heightMm: 10, depthMm: 10 }
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, maxIter: 1 }, undefined, 'adaptiveTet4')
  problem.adaptive = { maxLevel: 1, refineLoads: true, refineFeatures: false }
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem, requestId: 1 })
  expect(events[0]).toMatchObject({ type: 'preview', mesh: { stats: { levelCounts: [0, 96, 0] } } })
  send({ type: 'step' })
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { done: true, iteration: 1 } })
  send({ type: 'refine' })
  expect(events.at(-1)).toEqual({ type: 'done' })
  send({ type: 'start' })
  expect(vi.getTimerCount()).toBe(0)
  send({ type: 'step' })
  expect(events.at(-1)).toEqual({ type: 'done' })
  expect(events.filter(event => event.type === 'frame')).toHaveLength(1)
})

it('continues a finished compliance run in place with a stress limit instead of restarting it', async () => {
  vi.useFakeTimers()
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const problem = makePreset3D('cantilever3d', presetGrid3D([8, 4, 4]), { ...defaultParams3D, maxIter: 12, changeTol: 0 })
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  const frames = () => events.flatMap(event => event.type === 'frame' ? [event.snapshot] : [])
  // Nothing to continue before a run exists.
  send({ type: 'continue', stressConstraint: { maxStressMPa: 100 } })
  expect(events.at(-1)).toEqual({ type: 'error', issue: 'settings3dError', recoverable: true })
  send({ type: 'preview', problem, requestId: 1 })
  send({ type: 'start' })
  vi.runAllTimers()
  const final = frames().at(-1)!
  expect(final).toMatchObject({ iteration: 12, done: true })
  expect(final.stressConstraint).toBeUndefined()

  // A far-off limit measures the compliance design; a second continuation then enforces 80% of that peak.
  send({ type: 'continue', stressConstraint: { maxStressMPa: 1e6 }, extraIterations: 1 })
  // Only the status frame answers, so a 'start' queued right behind it is not reported as paused.
  expect(events.at(-1)).toMatchObject({ type: 'frame' })
  const measured = frames().at(-1)!
  expect(measured).toMatchObject({ iteration: 12, done: false, converged: false, stressConstraint: { active: true, satisfied: true } })
  const peak = measured.stressConstraint!.peakMPa
  send({ type: 'continue', stressConstraint: { maxStressMPa: 0.8 * peak }, extraIterations: 20 })
  const status = frames().at(-1)!
  expect(status).toMatchObject({ iteration: 12, done: false, vonMises: expect.any(Float64Array),
    stressConstraint: { active: true, satisfied: false, limitMPa: 0.8 * peak } })
  send({ type: 'step' })
  expect(frames().at(-1)).toMatchObject({ iteration: 13, stressConstraint: { active: true } })
  send({ type: 'start' })
  vi.runAllTimers()
  const done = frames().at(-1)!
  expect(done).toMatchObject({ iteration: 32, done: true, stressConstraint: { active: true, limitMPa: 0.8 * peak } })
  expect(done.stressConstraint!.peakMPa).toBeLessThan(peak)
  // Verification runs on the continued design.
  send({ type: 'verify', requestId: 5, threshold: 0.5 })
  expect(events.at(-1)).toMatchObject({ type: 'verified', requestId: 5 })
  send({ type: 'reset' })
}, 120_000)

it('rejects a continuation on the coarse sequencing stage or while running and keeps the run', async () => {
  vi.useFakeTimers()
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  const grid = { ...presetGrid3D([8, 4, 4]), widthMm: 40, heightMm: 20, depthMm: 20 }
  const problem = makePreset3D('cantilever3d', grid, {
    ...defaultParams3D, sequencing: { coarseGrid: [4, 2, 2], iterations: 3 }, maxIter: 6, changeTol: 0,
  })
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem, requestId: 2 })
  send({ type: 'step' })
  expect(events.at(-2)).toMatchObject({ type: 'frame', snapshot: { iteration: 1, stage: 'coarse' } })
  send({ type: 'continue', stressConstraint: { maxStressMPa: 50 } })
  expect(events.at(-1)).toEqual({ type: 'error', issue: 'settings3dError', recoverable: true })
  send({ type: 'start' })
  send({ type: 'continue', stressConstraint: { maxStressMPa: 50 } })
  expect(events.at(-1)).toEqual({ type: 'error', issue: 'settings3dError', recoverable: true })
  vi.runAllTimers()
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { iteration: 6, stage: 'fine', done: true } })
  // On the fine stage of a finished run it continues; a failed continuation of a finished run re-reports done.
  send({ type: 'continue', stressConstraint: { maxStressMPa: 50 }, extraIterations: 0 })
  expect(events.slice(-2)).toEqual([{ type: 'error', issue: 'settings3dError', recoverable: true }, { type: 'done' }])
  const continued = events.length
  send({ type: 'continue', stressConstraint: { maxStressMPa: 50 }, extraIterations: 2 })
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { iteration: 6, stage: 'fine', done: false,
    stressConstraint: { active: true, limitMPa: 50 } } })
  send({ type: 'start' })
  vi.runAllTimers()
  expect(events.slice(continued).some(event => event.type === 'paused')).toBe(false)
  expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { iteration: 8, stage: 'fine', done: true } })
})

/** The skeletal (3D Implicit / FEM Skeletal Bionic) problem the workbench builds for a structured preset grid. */
function skeletalPresetProblem(preset: Preset3D, grid: Grid3D, sequencing = presetCoarseSequencingGrid3D(preset, grid)) {
  const symmetry = presetSymmetry3D(preset, true)
  const params: SimpParams3D = { ...defaultParams3D, ...skeletalParams3D, volFrac: presetVolumeFraction3D(preset, true),
    symmetry: symmetry === 'xzDiag' && !squareFootprint3D(grid) ? 'xz' : symmetry, rmin: skeletalFilterRadius3D(grid),
    ...(sequencing && { sequencing }) }
  return makePreset3D(preset, grid, params, materials.steel)
}

it.each([
  // Resized Ultra presets that failed on Start with attachment3dError: the resolver now picks non-sequencing grids.
  ['suspensionUpright', { widthMm: 120, heightMm: 60, depthMm: 120 }, 'resolved', [56, 24, 56], undefined],
  ['droneFrame', { widthMm: 1000, heightMm: 100, depthMm: 80 }, 'resolved', [248, 25, 20], undefined],
  // The previously selected grids, whose 2:1 coarse stage loses an attachment: Start falls back to the fine grid.
  ['suspensionUpright', { widthMm: 120, heightMm: 60, depthMm: 120 }, 'previous', [58, 28, 58], [29, 14, 29]],
  ['droneFrame', { widthMm: 1000, heightMm: 100, depthMm: 80 }, 'previous', [248, 24, 16], [124, 12, 8]],
  // A resized preset whose coarse stage stays valid still sequences.
  ['aeroBracket', { widthMm: 1000, heightMm: 100, depthMm: 80 }, 'resolved', [280, 24, 24], [140, 12, 12]],
] as const)('previews and starts a resized Ultra Skeletal Bionic %s %o on the %s grid without an error', async (preset, size, mode, counts, coarseGrid) => {
  vi.useFakeTimers()
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) { events.push(structuredClone(event, { transfer })) },
  }
  vi.stubGlobal('self', scope)
  await import('../simp3dWorker')
  // The worker's own module instance: a stub iteration (a multi-case Ultra solve takes minutes in JS) still
  // goes through the worker's sequencing wrapper, which tags coarse-stage frames with their stage and grid.
  const workerSimp = (await import('../../solver3d/simp3d')).Simp3D
  const step = vi.spyOn(workerSimp.prototype, 'step').mockImplementation(function (this: InstanceType<typeof workerSimp>) {
    const elements = elementCount(this.problem.grid)
    return { iteration: 1, density: new Float64Array(elements).fill(0.5), vonMises: new Float64Array(0), displacements: [],
      compliance: 1, volFrac: 0.5, change: 1, maxVonMises: 0, p95VonMises: 0, metrics: {} as Snapshot3D['metrics'], done: false }
  })
  const resolved = resolvePresetGrid3D(preset, 3, false, size).grid
  const grid = mode === 'resolved' ? resolved : { ...size, nelx: counts[0], nely: counts[1], nelz: counts[2] }
  expect([grid.nelx, grid.nely, grid.nelz]).toEqual(counts)
  const problem = skeletalPresetProblem(preset, grid, mode === 'resolved' ? undefined : { coarseGrid: [...coarseGrid!], iterations: 40 })
  expect(problem.params.sequencing?.coarseGrid).toEqual(coarseGrid && [...coarseGrid])
  const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
  send({ type: 'preview', problem, requestId: 120 })
  expect(events.at(-1)).toMatchObject({ type: 'preview', requestId: 120 })
  expect(events.at(-1)).not.toHaveProperty('issue')
  send({ type: 'start' })
  vi.advanceTimersToNextTimer()
  send({ type: 'pause' })
  expect(events.filter(event => event.type === 'error')).toEqual([])
  expect(step).toHaveBeenCalledTimes(1)
  const frame = events.filter(event => event.type === 'frame').at(-1)
  if (frame?.type !== 'frame') throw new Error('Missing frame')
  if (mode === 'resolved' && coarseGrid) {
    // Sequenced: the first frame runs on the coarse stage.
    expect(frame.snapshot).toMatchObject({ stage: 'coarse', grid: { nelx: coarseGrid[0], nely: coarseGrid[1], nelz: coarseGrid[2] } })
  } else {
    // Not sequenced (or fallen back): a plain fine-grid frame without a stage tag.
    expect(frame.snapshot.stage).toBeUndefined()
    expect(frame.snapshot.density).toHaveLength(elementCount(grid))
  }
  send({ type: 'reset' })
}, 120_000)
