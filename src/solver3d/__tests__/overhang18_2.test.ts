import { expect, it } from 'vitest'
import { overhangStatus3D } from '../overhang3d'
import { defaultParams3D, makePreset3D, skeletalParams3D } from '../presets3d'
import { SequencedSimp3D } from '../sequencing3d'
import { continueSimp3D, Simp3D } from '../simp3d'
import { elementCount, elementIndex, type SimpParams3D, type Snapshot3D } from '../types3d'
import { verifyDesign3D } from '../verify3d'
import { loadWasmBackend3D } from '../wasmBackend'

const gridAt = (nelx: number, nely: number, nelz: number) => ({
  nelx, nely, nelz, widthMm: 5 * nelx, heightMm: 5 * nely, depthMm: 5 * nelz,
})
const tiny = (params: Partial<SimpParams3D> = {}) => makePreset3D('cantilever3d', gridAt(8, 4, 4), {
  ...defaultParams3D, heaviside: true, overhang: '+Y', maxIter: 12, changeTol: 0, ...params,
})
const maxDiff = (a: Float64Array, b: Float64Array) => a.reduce((max, value, e) => Math.max(max, Math.abs(value - b[e])), 0)

it.each([
  ['cantilever3d', gridAt(24, 12, 8), '+Y', 90],
  ['lBracket3d', gridAt(16, 10, 5), '+X', 65],
] as const)('measures printability and compliance on %s (%j, %s)', async (preset, grid, direction, maxIter) => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const target = 0.4
  const run = (overhang?: typeof direction) => {
    const start = performance.now()
    const problem = makePreset3D(preset, grid, {
      ...defaultParams3D, overhang, heaviside: true, volFrac: target, maxIter, changeTol: 0, liteFrames: true,
    })
    const solver = new Simp3D(problem, undefined, undefined, backend)
    let frame: Snapshot3D
    do { frame = solver.step() } while (!frame.done)
    const status = overhangStatus3D(grid, frame.density, direction, 0.5, solver.passiveMasks)
    solver.setBackend()
    return { frame, status, maxVolume: solver.volumeRange[1], elapsedMs: Math.round(performance.now() - start) }
  }
  const baseline = run(), printed = run(direction)
  const measured = ({ frame, status, elapsedMs, maxVolume }: ReturnType<typeof run>) => ({
    violationPct: status.violationPct, compliance: frame.compliance, finalVolume: frame.volFrac,
    iterations: frame.iteration, elapsedMs, maxVolume,
  })
  console.info('overhang benchmark', preset, direction, JSON.stringify({
    baseline: measured(baseline), filtered: measured(printed), complianceRatio: printed.frame.compliance / baseline.frame.compliance,
  }))
  expect(printed.frame.overhang).toEqual(printed.status)
  expect(printed.frame.compliance).toBeGreaterThan(0)
  expect(Number.isFinite(printed.frame.compliance)).toBe(true)
  expect(printed.status.violationPct).toBeLessThan(2)
  expect(printed.status.violationPct).toBeLessThanOrEqual(baseline.status.violationPct)
  expect(Math.abs(printed.frame.volFrac - Math.min(target, printed.maxVolume))).toBeLessThanOrEqual(0.01)
}, 30_000)

it('retains the build direction, re-derived masks and telemetry across coarse-to-fine sequencing', () => {
  const base = tiny({ sequencing: { coarseGrid: [4, 2, 2], iterations: 3 }, liteFrames: true, volFrac: 0.55 })
  const { grid } = base
  const solid = new Uint8Array(elementCount(grid)), voidMask = solid.slice()
  for (let z = 0; z < grid.nelz; z++) for (let x = 0; x < 2; x++) for (let y = 0; y < 2; y++) {
    solid[elementIndex(grid, x, y, z)] = 1
    voidMask[elementIndex(grid, x + 4, y, z)] = 1
  }
  const solver = new SequencedSimp3D({ ...base, passive: { solid, void: voidMask } })
  for (const stage of ['coarse', 'coarse', 'coarse', 'fine', 'fine']) {
    const frame = solver.step()
    expect(frame).toMatchObject({ stage, overhang: { direction: '+Y' } })
    expect(solver.activeProblem.params.overhang).toBe('+Y')
    const passive = solver.activeProblem.passive!
    expect(passive.void?.some(Boolean) && passive.solid?.some(Boolean)).toBe(true)
    expect(frame.density.every((rho, e) => passive.void?.[e] ? rho === 0 : !passive.solid?.[e] || rho === 1)).toBe(true)
    const display = solver.displayFrame()
    if (!frame.vonMises.length) expect(display?.overhang).toEqual(frame.overhang)
  }
  expect(solver.continuationState()).toBeDefined()
})

it('reports the maximum printable volume and saturates OC without Heaviside', () => {
  const base = tiny({ heaviside: false })
  const { grid } = base
  const voidMask = new Uint8Array(elementCount(grid))
  for (let x = 1; x < grid.nelx; x++) for (let z = 0; z < grid.nelz; z++) {
    voidMask[elementIndex(grid, x, 0, z)] = 1
  }
  const allowed = 1 - voidMask.reduce((sum, bit) => sum + bit, 0) / voidMask.length
  const target = 0.78
  const problem = { ...base, params: { ...base.params, volFrac: target }, passive: { void: voidMask } }
  const solver = new Simp3D(problem)
  const expected = solver.volumeAt(Float64Array.from(voidMask, bit => 1 - bit), { gradient: false }).value / voidMask.length
  expect(solver.volumeRange[1]).toBe(expected)
  expect(solver.volumeRange[1]).toBeLessThan(target)
  expect(target).toBeLessThanOrEqual(allowed)
  expect(solver.step().volFrac).toBe(expected)
  expect(solver.step().volFrac).toBe(expected)
  expect(() => new Simp3D({ ...problem, params: { ...problem.params, overhang: '+Y', volFrac: 0.95 } })).toThrow('volume3dError')
})

it('continues the current printed design with and without stress and exercises both MMA paths', () => {
  const solver = new Simp3D(tiny({ branching: { radiusMm: 10, alphaMax: 0.7 }, volFrac: 0.38 }))
  for (let i = 0; i < 3; i++) {
    const frame = solver.step()
    expect(frame.overhang?.direction).toBe('+Y')
    expect(Number.isFinite(frame.compliance)).toBe(true)
    expect(frame.volFrac).toBeLessThanOrEqual(0.380001)
  }
  const before = solver.step(false, true)
  const stressed = continueSimp3D(solver, { stressConstraint: { maxStressMPa: 50 } })
  const status = stressed.step(false, true)
  expect(status.overhang).toEqual(before.overhang)
  expect(maxDiff(status.density, before.density)).toBeLessThanOrEqual(1e-12)
  for (let i = 0; i < 3; i++) {
    const frame = stressed.step()
    expect(frame.stressConstraint?.active).toBe(true)
    expect(frame.overhang?.direction).toBe('+Y')
    expect(Number.isFinite(frame.compliance)).toBe(true)
    expect(frame.volFrac).toBeLessThanOrEqual(0.380001)
  }
  const plain = continueSimp3D(stressed)
  const last = stressed.step(false, true), resumed = plain.step(false, true)
  expect(resumed.overhang).toEqual(last.overhang)
  expect(resumed.stressConstraint).toBeUndefined()
  expect(maxDiff(resumed.density, last.density)).toBeLessThanOrEqual(1e-12)
})

it('uses the exact nonlinear volume correction at high adaptive beta', () => {
  const problem = tiny({ ...skeletalParams3D, maxIter: 40, volFrac: 0.42 })
  const seed = new Simp3D(problem)
  const stage = new Simp3D(problem, { ...seed.continuationState(), iteration: 21, beta: 16, stageIterations: 25 })
  for (let i = 0; i < 5; i++) {
    const frame = stage.step()
    expect(frame.beta).toBe(32)
    expect(frame.overhang?.direction).toBe('+Y')
    expect(Number.isFinite(frame.compliance) && frame.density.every(Number.isFinite)).toBe(true)
    expect(Math.abs(frame.volFrac - 0.42)).toBeLessThan(5e-7)
  }
})

it('measures printability on the verified binary design', () => {
  const problem = tiny({ volFrac: 1 })
  const solver = new Simp3D(problem)
  const result = verifyDesign3D(problem, solver.initialDensity(), 0.55)
  expect(result.density.every(rho => rho === 0 || rho === 1)).toBe(true)
  expect(result.overhang).toEqual(overhangStatus3D(problem.grid, result.density, '+Y', 0.5, solver.passiveMasks))
  expect(result.overhang?.solidAbovePlate).toBeGreaterThan(0)
})
