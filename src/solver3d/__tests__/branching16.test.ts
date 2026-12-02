import { createHash } from 'node:crypto'
import { expect, it, vi } from 'vitest'
import { defaultParams3D, makePreset3D, presetSymmetry3D, presetVolumeFraction3D, resolvePresetGrid3D, skeletalParams3D } from '../presets3d'
import { LocalVolume3D } from '../localVolume3d'
import { Mma3D } from '../mma3d'
import { SequencedSimp3D } from '../sequencing3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { cellSize, elementCount, elementIndex, type SimpProblem3D, type Symmetry3D } from '../types3d'
import { loadWasmBackend3D } from '../wasmBackend'

function relativeError(actual: number, expected: number) {
  return Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-12)
}

it('matches direct enumeration and the weighted box adjoint with irregular passive masks', () => {
  const grid = { nelx: 5, nely: 4, nelz: 3, widthMm: 10, heightMm: 12, depthMm: 12 }
  const count = elementCount(grid)
  const solid = Uint8Array.from({ length: count }, (_, e) => Number(e % 7 === 0))
  const voidMask = Uint8Array.from({ length: count }, (_, e) => Number(e % 7 === 1))
  const density = Float64Array.from({ length: count }, (_, e) => solid[e] ? 1 : voidMask[e] ? 0 : 0.25 + 0.2 * Math.cos(e))
  const gradient = new Float64Array(count)
  const local = new LocalVolume3D(grid, 4.1, 0.45, 16, solid, voidMask)
  const { max, norm } = local.evaluate(density, gradient)
  const active = Array.from(density.keys()).filter(e => !solid[e] && !voidMask[e])
  const positions = (e: number) => [e % 5, Math.floor(e / 5) % 4, Math.floor(e / 20)]
  const averages = active.map(e => {
    const position = positions(e)
    const neighbors = active.filter(j => positions(j).every((x, d) => Math.abs(x - position[d]) <= [2, 1, 1][d]))
    return neighbors.reduce((sum, j) => sum + density[j], 0) / neighbors.length
  })
  expect(max).toBeCloseTo(Math.max(...averages), 13)
  expect(norm).toBeCloseTo((averages.reduce((sum, rho) => sum + rho ** 16, 0) / active.length) ** (1 / 16), 13)
  let worst = 0
  for (let e = 0; e < count; e++) {
    const rho = density[e], eps = 2e-6
    density[e] = rho + eps
    const plus = local.evaluate(density).value
    density[e] = rho - eps
    const minus = local.evaluate(density).value
    density[e] = rho
    worst = Math.max(worst, relativeError(gradient[e], (plus - minus) / (2 * eps)))
  }
  expect(worst).toBeLessThan(1e-6)
  if (process.env.W6_ACCURACY) console.log({ boxRelativeError: worst })
  const tiny = Float64Array.from(density, rho => 1e-250 * rho)
  expect(local.evaluate(tiny, gradient).norm / 1e-250).toBeCloseTo(norm, 13)
  expect(gradient.every(Number.isFinite)).toBe(true)
  const highPower = new LocalVolume3D(grid, 4.1, 0.45, 1e100, solid, voidMask)
  expect(highPower.evaluate(density, gradient).norm).toBeCloseTo(max, 13)
  expect(gradient.every(Number.isFinite)).toBe(true)
})

it('handles single-cell, empty, and p = 1 windows', () => {
  const grid = { nelx: 2, nely: 1, nelz: 1, widthMm: 2, heightMm: 1, depthMm: 1 }
  const solid = Uint8Array.of(1, 0), voidMask = Uint8Array.of(0, 0)
  const gradient = new Float64Array(2)
  const zero = Float64Array.of(1, 0)
  const a = new LocalVolume3D(grid, 0.1, 0.25, 1, solid, voidMask)
  expect(a.evaluate(zero, gradient)).toEqual({ value: -0.25, max: 0, norm: 0 })
  expect(gradient).toEqual(Float64Array.of(0, 1))
  expect(a.evaluate(Float64Array.of(1, 0.5), gradient).value).toBe(0.25)
  const b = new LocalVolume3D(grid, 3, 0.25, 16, solid, Uint8Array.of(0, 1))
  expect(b.evaluate(zero, gradient)).toEqual({ value: -0.25, max: 0, norm: 0 })
  expect(gradient).toEqual(Float64Array.of(0, 0))
})

function branchingProblem(symmetry: Symmetry3D, tet = false): SimpProblem3D {
  const grid = { nelx: 8, nely: 4, nelz: 4, widthMm: 40, heightMm: 20, depthMm: 20 }
  const solid = new Uint8Array(elementCount(grid)), voidMask = new Uint8Array(solid.length)
  solid[elementIndex(grid, 1, 1, 0)] = 1
  voidMask[elementIndex(grid, 4, 1, 0)] = 1
  const params = { ...defaultParams3D, symmetry, heaviside: true, betaMax: 32, changeTol: 0, maxIter: 25,
    continuation: 'adaptive' as const, branching: { radiusMm: 6, alphaMax: 0.5 } }
  const preset = makePreset3D('cantilever3d', grid, params)
  return { ...preset, elementType: tet ? 'tet4' : 'hex8', passive: { solid, void: voidMask }, loadCases: [
    ...preset.loadCases, { id: 'weight', forces: [], loads: [{ id: 'self-weight', kind: 'gravity', acceleration: [0, -49.05, 0] }] },
  ] }
}

it.each([false, true])('matches the orbit-summed filter and projection adjoint (Tet4 = %s)', tet => {
  const problem = branchingProblem('xz', tet)
  const { representatives, brickMasks, solid, voidMask } = validateProblem3D(problem)
  const initial = new Simp3D(problem)
  const previous = initial.continuationState()
  for (let e = 0; e < previous.design.length; e++) previous.design[e] = 0.46 + 0.13 * Math.cos(representatives[e])
  const solver = new Simp3D(problem, { ...previous, beta: 16 })
  const design = solver.designDensity
  const physical = new Float64Array(design.length)
  const local = new LocalVolume3D(problem.grid, 6, 0.5, 16, brickMasks.solid, brickMasks.void, tet)
  const gradient = new Float64Array(design.length)
  const update = vi.spyOn(Mma3D.prototype, 'update').mockImplementation((_d, candidate, _objective, _first, second) => {
    gradient.set(second!.gradient)
    candidate.set(design)
  })
  try { solver.step() } finally { update.mockRestore() }
  const evalLocal = () => {
    solver['density'](design, physical)
    return local.evaluate(physical).value
  }
  const eps = 2e-6
  let worst = 0
  for (let rep = 0; rep < design.length; rep++) {
    if (rep !== representatives[rep] || solid[rep] || voidMask[rep]) continue
    const x = design[rep]
    for (let e = 0; e < design.length; e++) if (representatives[e] === rep) design[e] = x + eps
    const plus = evalLocal()
    for (let e = 0; e < design.length; e++) if (representatives[e] === rep) design[e] = x - eps
    const minus = evalLocal()
    for (let e = 0; e < design.length; e++) if (representatives[e] === rep) design[e] = x
    worst = Math.max(worst, relativeError(gradient[rep], (plus - minus) / (2 * eps)))
  }
  expect(worst).toBeGreaterThan(0)
  expect(worst).toBeLessThan(1e-5)
  if (process.env.W6_ACCURACY) console.log({ tet, chainRelativeError: worst })
})

it('solves two binding constraints and a single binding constraint independently of objective scale', () => {
  const optimize = (scale: number, two: boolean) => {
    const mma = new Mma3D(Int32Array.of(0, 1, 2))
    const x = Float64Array.of(0.4, 0.4, 0.1)
    const candidate = new Float64Array(3)
    const objective = Float64Array.of(-3 * scale, -2 * scale, 0.1 * scale)
    const global = Float64Array.of(1, 1, 1), local = Float64Array.of(1, 0, 0)
    for (let i = 0; i < 30; i++) {
      mma.update(x, candidate, objective, { value: x[0] + x[1] + x[2] - 0.9, gradient: global, scale: 0.9 },
        two ? { value: x[0] - 0.3, gradient: local, scale: 0.3 } : undefined, 0.15)
      expect(candidate.every((v, e) => v >= 0 && v <= 1 && Math.abs(v - x[e]) <= 0.15 + 1e-14)).toBe(true)
      mma.accept()
      x.set(candidate)
    }
    return x
  }
  const two = optimize(1, true)
  expect(two[0]).toBeCloseTo(0.3, 6)
  expect(two[1]).toBeCloseTo(0.6, 6)
  expect(two[2]).toBe(0)
  for (const scale of [1e-200, 1e200]) expect(optimize(scale, true)).toEqual(two)
  expect(optimize(1, false)[0]).toBeCloseTo(0.9, 6)
})

it.each(['xz', 'z'] as const)('is deterministic with exact %s symmetry, masks and gravity at beta 32', symmetry => {
  const problem = branchingProblem(symmetry)
  const setup = validateProblem3D(problem)
  const seed = new Simp3D(problem).continuationState()
  const state = { ...seed, beta: 32 }
  const first = new Simp3D(problem, state), second = new Simp3D(problem, state)
  const { radiusMm, alphaMax } = problem.params.branching!
  const local = new LocalVolume3D(problem.grid, radiusMm, alphaMax, 16, setup.brickMasks.solid, setup.brickMasks.void)
  for (let i = 0; i < 10; i++) {
    const frame = first.step()
    expect(frame).toEqual(second.step())
    expect(frame.density.every((rho, e) => Number.isFinite(rho) && rho === frame.density[setup.representatives[e]] &&
      (!setup.solid[e] || rho === 1) && (!setup.voidMask[e] || rho === 0))).toBe(true)
    expect(frame.beta).toBe(32)
    expect(Number.isFinite(frame.compliance)).toBe(true)
    if (i > 0) {
      expect(frame.volFrac).toBeLessThanOrEqual(problem.params.volFrac + 1e-8)
      expect(local.evaluate(frame.density).value).toBeLessThanOrEqual(1e-8)
    }
  }
})

it('recovers a violated local constraint without forcing equality at the global volume cap', () => {
  const problem = branchingProblem('xz')
  const radiusMm = 1, alphaMax = 0.30
  problem.params.branching = { radiusMm, alphaMax }
  const { brickMasks } = validateProblem3D(problem)
  const local = new LocalVolume3D(problem.grid, radiusMm, alphaMax, 16, brickMasks.solid, brickMasks.void)
  const solver = new Simp3D(problem)
  expect(local.evaluate(solver.initialDensity()).value).toBeGreaterThan(0.06)
  let frame
  do { frame = solver.step() } while (!frame.done)
  expect(local.evaluate(frame.density).norm).toBeCloseTo(alphaMax, 4)
  expect(frame.volFrac).toBeLessThan(problem.params.volFrac - 0.05)
})

it('starts a new MMA history on grid transfer and rejects adaptive Tet4', () => {
  const problem = branchingProblem('z', true)
  problem.params.sequencing = { coarseGrid: [4, 2, 2], iterations: 3 }
  const first = new SequencedSimp3D(problem), second = new SequencedSimp3D(problem)
  for (let i = 1; i <= 5; i++) {
    const frame = first.step()
    expect(frame).toEqual(second.step())
    expect(frame.iteration).toBe(i)
    expect(frame.stage).toBe(i <= 3 ? 'coarse' : 'fine')
    expect(frame.density).toHaveLength(i <= 3 ? 80 : 640)
  }
  expect(() => new Simp3D({ ...problem, elementType: 'adaptiveTet4' })).toThrow('settings3dError')
})

it.runIf(!!process.env.W6_DRONE)('profiles the Balanced drone frame', async () => {
  const name = 'droneFrame'
  const { grid } = resolvePresetGrid3D(name, 1)
  const params = { ...defaultParams3D, ...skeletalParams3D, volFrac: presetVolumeFraction3D(name),
    symmetry: presetSymmetry3D(name), liteFrames: true }
  const radiusMm = 3 * params.rmin * Math.min(...cellSize(grid))
  const branching = process.env.W6_DRONE === 'oc' ? undefined : { radiusMm, alphaMax: 0.55 }
  const problem = makePreset3D(name, grid, { ...params, branching })
  const backend = await loadWasmBackend3D()
  if (!backend) throw new Error('WASM unavailable')
  const { brickMasks } = validateProblem3D(problem)
  const local = new LocalVolume3D(grid, radiusMm, 0.55, 16, brickMasks.solid, brickMasks.void)
  const solver = new Simp3D(problem, undefined, undefined, backend)
  let femMs = 0, wallMs = 0
  const solve = Analysis3D.prototype.solve
  const fem = vi.spyOn(Analysis3D.prototype, 'solve').mockImplementation(function(this: Analysis3D, ...args) {
    const start = performance.now()
    try { return solve.apply(this, args) } finally { femMs += performance.now() - start }
  })
  const hash = createHash('sha256')
  try {
    let frame
    do {
      const start = performance.now()
      frame = solver.step()
      wallMs += performance.now() - start
      hash.update(new Uint8Array(frame.density.buffer, frame.density.byteOffset, frame.density.byteLength))
      hash.update(new Uint8Array(Float64Array.of(frame.compliance, frame.volFrac, frame.change).buffer))
      if (frame.iteration % 10 === 0 || frame.done) {
        console.log(JSON.stringify({ iteration: frame.iteration, beta: frame.beta, compliance: frame.compliance,
          volume: frame.volFrac, change: frame.change, nonFemMs: wallMs - femMs, ...local.evaluate(frame.density) }))
      }
    } while (!frame.done)
    const mask = Uint8Array.from(frame.density, x => Number(x >= 0.5))
    const packed = new Uint8Array(Math.ceil(mask.length / 8))
    mask.forEach((value, e) => { packed[e >> 3] |= value << (e & 7) })
    console.log(JSON.stringify({ grid, radiusMm, trace: hash.digest('hex'), mask: Buffer.from(packed).toString('base64') }))
    expect(solver.engine).toBe('wasm')
  } finally {
    solver.setBackend()
    fem.mockRestore()
  }
}, 900_000)
