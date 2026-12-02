import { expect, it, vi } from 'vitest'
import { defaultParams3D, makePreset3D, presetGrid3D, presetSymmetry3D, presetVolumeFraction3D, resolvePresetGrid3D, skeletalParams3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { prolongDesign3D, SequencedSimp3D } from '../sequencing3d'
import { projectDensity3D, volumeThreshold3D } from '../filter3d'
import { elementCount, elementIndex, type SimpProblem3D } from '../types3d'
import { loadWasmBackend3D } from '../wasmBackend'

function symmetricProblem(): SimpProblem3D {
  const grid = { nelx: 8, nely: 4, nelz: 4, widthMm: 40, heightMm: 20, depthMm: 20 }
  const solid = new Uint8Array(elementCount(grid))
  const voidMask = new Uint8Array(solid.length)
  solid[elementIndex(grid, 1, 1, 0)] = 1
  voidMask[elementIndex(grid, 4, 1, 0)] = 1
  const params = { ...defaultParams3D, symmetry: 'z' as const, heaviside: true, betaMax: 32,
    continuation: 'adaptive' as const, penalStart: 1.5, solveTolerance: 'adaptive' as const, liteFrames: true,
    changeTol: 0, maxIter: 140 }
  return { ...makePreset3D('cantilever3d', grid, params), passive: { solid, void: voidMask } }
}

function expectField(problem: SimpProblem3D, setup: ReturnType<typeof validateProblem3D>,
  density: Float64Array, volFrac: number) {
  expect(Math.abs(volFrac / problem.params.volFrac - 1)).toBeLessThan(1e-6)
  expect(density.every((rho, e) => rho === density[setup.representatives[e]] &&
    (!setup.solid[e] || rho === 1) && (!setup.voidMask[e] || rho === 0))).toBe(true)
}

it('matches projected volume with an asymmetric threshold and retains exact passive values', () => {
  const density = Float64Array.of(0.1, 0.2, 0.5, 0.9, 0.7)
  const weights = Float64Array.of(0.5, 1, 2, 0, 0)
  const derivative = new Float64Array(density.length)
  const target = 0.75
  const eta = volumeThreshold3D(density, weights, 16, target, 0.5, 1e-10)
  expect(eta).toBeGreaterThan(0.5)
  projectDensity3D(density, derivative, 16, Uint8Array.of(0, 0, 0, 1, 0), Uint8Array.of(0, 0, 0, 0, 1), eta)
  expect(density.reduce((sum, rho, e) => sum + weights[e] * rho, 0)).toBeCloseTo(target, 9)
  expect(Array.from(density.slice(3))).toEqual([1, 0])
  expect(Array.from(derivative.slice(3))).toEqual([0, 0])
})

it('advances all adaptive stages with exact symmetry, passive masks and volume', async () => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const problem = symmetricProblem()
  const setup = validateProblem3D(problem)
  expect(setup).toHaveProperty('voidEliminable', true)
  const solver = new Simp3D(problem, undefined, undefined, backend)
  const counts = new Map<number, number>()
  const solve = vi.spyOn(Analysis3D.prototype, 'solve')
  try {
    for (let i = 1; i <= problem.params.maxIter; i++) {
      const snapshot = solver.step()
      counts.set(snapshot.beta!, (counts.get(snapshot.beta!) ?? 0) + 1)
      expectField(problem, setup, snapshot.density, snapshot.volFrac)
      expect(snapshot.vonMises.length).toBe(i % 5 === 0 || snapshot.done ? setup.solid.length : 0)
      expect(snapshot.done).toBe(i === problem.params.maxIter)
    }
    expect(solver.engine).toBe('wasm')
    expect([...counts.keys()]).toEqual([1, 2, 4, 8, 16, 32])
    for (const [beta, count] of counts) {
      if (beta < 32) expect(count >= 8 && count <= 25).toBe(true)
    }
    expect(solve.mock.calls[0].slice(1)).toEqual([1.5, 1e-3, false])
    expect(solve.mock.calls[10][2]).toBe(1e-4)
    expect(solve.mock.calls[19][1]).toBe(3)
    expect(solve.mock.calls.at(-1)?.[2]).toBe(1e-6)
  } finally {
    solve.mockRestore()
    solver.setBackend()
  }
})

it.each([1, 32])('keeps strict hard-void JS and WASM results interchangeable and deterministic at beta %i', async beta => {
  const problem = symmetricProblem()
  problem.params.solveTolerance = 'strict'
  const setup = validateProblem3D(problem)
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const warmup = new Simp3D(problem)
  for (let i = 0; i < (beta === 32 ? 80 : 0); i++) warmup.step()
  const state = { ...warmup.continuationState(), beta }
  const js = new Simp3D(problem, state)
  const repeated = new Simp3D(problem, state)
  const wasm = new Simp3D(problem, state, undefined, backend)
  try {
    for (let i = 0; i < 10; i++) {
      const expected = js.step(true, true)
      const actual = wasm.step(true, true)
      expect(expected).toEqual(repeated.step(true, true))
      expect(wasm.engine).toBe('wasm')
      expectField(problem, setup, actual.density, actual.volFrac)
      expect(Math.abs(actual.compliance / expected.compliance - 1)).toBeLessThan(1e-4)
      expect(actual.density.every((rho, e) => Math.abs(rho - expected.density[e]) < 1e-4)).toBe(true)
      expect(actual.vonMises.every((stress, e) => !setup.voidMask[e] || stress === 0)).toBe(true)
    }
  } finally {
    wasm.setBackend()
  }
})

it('confirms early convergence with a strict solve before reporting done', () => {
  const problem = symmetricProblem()
  Object.assign(problem.params, { betaMax: 1, changeTol: 0.2 })
  const solver = new Simp3D(problem)
  const solve = vi.spyOn(Analysis3D.prototype, 'solve')
  try {
    let snapshot
    do { snapshot = solver.step() } while (!snapshot.done)
    expect(snapshot.iteration).toBe(20)
    expect(snapshot.change).toBeLessThanOrEqual(problem.params.changeTol)
    expect(solve.mock.calls.slice(-2).map(args => args[2])).toEqual([1e-4, 1e-6])
    expect(snapshot.vonMises).toHaveLength(snapshot.density.length)
  } finally {
    solve.mockRestore()
  }
})

it('interpolates cell centres and reapplies fine-grid symmetry, volume and passive masks', () => {
  const coarse = presetGrid3D([2, 1, 1])
  const fine = presetGrid3D([4, 1, 1])
  expect(prolongDesign3D(coarse, fine, [0, 1])).toEqual(Float64Array.of(0, 0.25, 0.75, 1))
  const problem = symmetricProblem()
  problem.params.sequencing = { coarseGrid: [4, 2, 2], iterations: 3 }
  const solver = new SequencedSimp3D(problem)
  for (let i = 1; i <= 3; i++) {
    const snapshot = solver.step()
    expect(snapshot).toMatchObject({ stage: 'coarse', iteration: i, done: false, grid: { nelx: 4, nely: 2, nelz: 2 } })
    expect(snapshot.density).toHaveLength(16)
  }
  const snapshot = solver.step()
  expect(snapshot).toMatchObject({ stage: 'fine', iteration: 4, beta: 1, grid: problem.grid })
  expectField(problem, validateProblem3D(problem), snapshot.density, snapshot.volFrac)
})

it.runIf(!!process.env.W2_BENCH)('profiles the drone with Phase 15 or W2 settings', async () => {
  const mode = process.env.W2_BENCH
  const name = 'droneFrame'
  const { grid } = resolvePresetGrid3D(name, mode === 'sequence' || mode === 'direct' ? 3 : 1)
  const base = { ...defaultParams3D, ...skeletalParams3D, volFrac: presetVolumeFraction3D(name), symmetry: presetSymmetry3D(name) }
  const params = mode === 'baseline' ? base : { ...base, continuation: 'adaptive' as const, betaMax: 32,
    penalStart: 1.5, solveTolerance: 'adaptive' as const, liteFrames: mode !== 'full', maxIter: 140 }
  const backend = await loadWasmBackend3D()
  if (!backend) throw new Error('WASM unavailable')
  const problem = makePreset3D(name, grid, params)
  const coarseIterations = Number(process.env.W2_BENCH_COARSE_ITERS ?? 95)
  const coarseGrid: [number, number, number] = process.env.W2_BENCH_NESTED ? [31, 9, 31] : [42, 12, 42]
  const solver = mode === 'sequence' ? new SequencedSimp3D({ ...problem,
    params: { ...params, sequencing: { coarseGrid, iterations: coarseIterations } } }, backend)
    : new Simp3D(problem, undefined, undefined, backend)
  let femMs = 0, ocMs = 0, stressMs = 0
  for (const [object, method, record] of [
    [Analysis3D.prototype, 'solve', (ms: number) => { femMs += ms }],
    [Analysis3D.prototype, 'calculateStress', (ms: number) => { stressMs += ms }],
    [Simp3D.prototype, 'update', (ms: number) => { ocMs += ms }],
  ] as const) {
    const target = object as unknown as Record<string, (...args: unknown[]) => unknown>
    const original = target[method]
    vi.spyOn(target, method).mockImplementation(function(this: unknown, ...args: unknown[]) {
      const start = performance.now()
      try { return original.apply(this, args) } finally { record(performance.now() - start) }
    })
  }
  const start = performance.now()
  let snapshot
  do {
    snapshot = solver.step()
    if (snapshot.iteration % 10 === 0 || snapshot.done || mode === 'sequence' && snapshot.iteration >= 90) {
      const grey = snapshot.density.filter(x => x > 0.05 && x < 0.95).length
      console.log(JSON.stringify({ iteration: snapshot.iteration, beta: snapshot.beta, change: snapshot.change,
        eta: solver instanceof Simp3D ? solver.continuationState(new Float64Array()).eta : undefined,
        compliance: snapshot.compliance, volume: snapshot.volFrac,
        grey: grey / snapshot.density.length, elapsedMs: performance.now() - start, femMs, ocMs, stressMs, engine: solver.engine }))
    }
  } while (!snapshot.done)
  solver.setBackend()
  vi.restoreAllMocks()
}, 900_000)

