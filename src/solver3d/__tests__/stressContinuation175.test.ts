import { expect, it } from 'vitest'
import { materials } from '../../solver/presets'
import { defaultParams3D } from '../presets3d'
import { SequencedSimp3D } from '../sequencing3d'
import { continueSimp3D, defaultContinuationIterations3D, Simp3D } from '../simp3d'
import { elementCount, elementIndex, nodeIndex3D, ProblemError3D, type Force3D, type SimpParams3D, type SimpProblem3D,
  type Snapshot3D, type Support3D } from '../types3d'
import { verifyDesign3D } from '../verify3d'
import { loadWasmBackend3D } from '../wasmBackend'

/** Classic L-bracket (same as the Phase 17 benchmark): clamped top of the vertical arm, tip load on a solid pad. */
function lBracket(params: Partial<SimpParams3D> = {}): SimpProblem3D {
  const n = 20, arm = 8, depth = 2
  const grid = { nelx: n, nely: n, nelz: depth, widthMm: 60, heightMm: 60, depthMm: 6 }
  const voidMask = new Uint8Array(elementCount(grid)), solid = new Uint8Array(voidMask.length)
  for (let z = 0; z < depth; z++) {
    for (let y = arm; y < n; y++) for (let x = arm; x < n; x++) voidMask[elementIndex(grid, x, y, z)] = 1
    for (let y = arm - 3; y < arm; y++) for (let x = n - 2; x < n; x++) solid[elementIndex(grid, x, y, z)] = 1
  }
  const supports: Support3D[] = []
  const forces: Force3D[] = []
  for (let z = 0; z <= depth; z++) {
    for (let x = 0; x <= arm; x++) supports.push({ node: nodeIndex3D(grid, x, n, z), fixX: true, fixY: true, fixZ: true })
    for (let y = arm - 2; y <= arm; y++) forces.push({ node: nodeIndex3D(grid, n, y, z), fx: 0, fy: -300 / 9, fz: 0 })
  }
  return { grid, material: materials.steel, supports, loadCases: [{ id: 'tip', forces }], passive: { void: voidMask, solid },
    params: { ...defaultParams3D, rmin: 1.5, volFrac: 0.25, maxIter: 100, changeTol: 0, heaviside: true, betaMax: 8,
      moveLimit: 0.05, preserveBoundaryMaterial: false, ...params } }
}

function finish(step: () => Snapshot3D) {
  let frame: Snapshot3D
  do { frame = step() } while (!frame.done)
  return frame
}

const maxDifference = (a: Float64Array, b: Float64Array) => a.reduce((worst, value, i) => Math.max(worst, Math.abs(value - b[i])), 0)

it('continues a finished compliance L-bracket in place with a stress limit and lowers its peak stress', async () => {
  const backend = await loadWasmBackend3D()
  const compliance = new Simp3D(lBracket(), undefined, undefined, backend)
  const final = finish(() => compliance.step())
  expect(final).toMatchObject({ iteration: 100, done: true })
  // Measure the compliance design's interior relaxed peak through a no-op continuation (limit far above it).
  const probe = continueSimp3D(compliance, { stressConstraint: { maxStressMPa: 1e6 } }, backend)
  const measured = probe.step(false, true)
  probe.setBackend()
  const peak = measured.stressConstraint!.peakMPa
  expect(peak).toBeGreaterThan(0)

  const limit = 0.75 * peak
  const continued = continueSimp3D(compliance, { stressConstraint: { maxStressMPa: limit } }, backend)
  compliance.setBackend()
  // No restart: same iteration, same design, budget extended by the default +80, constraint in force at once.
  expect(continued.problem.params).toMatchObject({ maxIter: 100 + defaultContinuationIterations3D,
    stressConstraint: { maxStressMPa: limit, warmupIterations: 0 } })
  expect(continued.stressActivation).toBe(99)
  const status = continued.step(false, true)
  expect(status).toMatchObject({ iteration: 100, done: false, converged: false,
    stressConstraint: { active: true, satisfied: false, limitMPa: limit } })
  expect(Math.abs(status.stressConstraint!.peakMPa / peak - 1)).toBeLessThan(1e-3)
  // The current design is the last analyzed one plus its final, move-limited (and nearly converged) update.
  expect(maxDifference(status.density, final.density)).toBeLessThan(0.02)

  const first = continued.step()
  expect(first.iteration).toBe(101)
  expect(first.stressConstraint).toMatchObject({ active: true })
  // The first stress step moves within the trust region of the shaped design, far from a uniform restart.
  expect(maxDifference(first.density, final.density)).toBeLessThan(0.5)
  const done = finish(() => continued.step())
  expect(done.iteration).toBe(180)
  expect(done.stressConstraint).toMatchObject({ active: true, satisfied: true })
  expect(done.stressConstraint!.peakMPa).toBeLessThan(0.8 * peak)
  expect(Math.abs(done.volFrac - 0.25)).toBeLessThan(1e-3)
  expect(done.compliance).toBeLessThan(1.1 * final.compliance)
  const before = verifyDesign3D(compliance.problem, final.density, 0.5, backend)
  const after = verifyDesign3D(continued.problem, done.density, 0.5, backend)
  expect(after.maxVonMises).toBeLessThan(0.85 * before.maxVonMises)
  continued.setBackend()
}, 300_000)

it('keeps the budget of a paused run, drops a removed limit and rejects an invalid continuation', () => {
  const problem = lBracket({ maxIter: 30, heaviside: false, stressConstraint: { maxStressMPa: 50 } })
  const solver = new Simp3D(problem)
  for (let i = 0; i < 3; i++) solver.step()
  // Paused well before the budget: maxIter stays unless the extra iterations reach past it.
  expect(continueSimp3D(solver, { stressConstraint: { maxStressMPa: 40 }, extraIterations: 10 }).problem.params.maxIter).toBe(30)
  expect(continueSimp3D(solver, { stressConstraint: { maxStressMPa: 40 }, extraIterations: 40 }).problem.params.maxIter).toBe(43)
  const plain = continueSimp3D(solver, {})
  expect(plain.problem.params.stressConstraint).toBeUndefined()
  expect(plain.stressActivation).toBeUndefined()
  expect(plain.step(false, true)).toMatchObject({ iteration: 3, done: false })
  for (const extraIterations of [0, -1, 1.5, Number.NaN]) {
    expect(() => continueSimp3D(solver, { extraIterations })).toThrow(ProblemError3D)
  }
})

it('continues a sequenced run only on its fine stage and keeps the fine-grid history', () => {
  const problem = lBracket({ maxIter: 24, heaviside: false, sequencing: { coarseGrid: [10, 10, 2], iterations: 8 } })
  const sequenced = new SequencedSimp3D(problem)
  for (let i = 0; i < 4; i++) sequenced.step()
  expect(sequenced.currentStage).toBe('coarse')
  expect(sequenced.continuationState()).toBeUndefined()
  // Coarse stage: no continuation, the caller restarts instead.
  expect(sequenced.continueWith({ stressConstraint: { maxStressMPa: 10 } })).toBeUndefined()
  const final = finish(() => sequenced.step())
  expect(final).toMatchObject({ iteration: 24, stage: 'fine', done: true })
  expect(sequenced.continuationState()!.iteration).toBe(24)

  const measured = sequenced.continueWith({ stressConstraint: { maxStressMPa: 1e6 }, extraIterations: 1 })!
  const peak = measured.stressConstraint!.peakMPa
  const status = sequenced.continueWith({ stressConstraint: { maxStressMPa: 0.8 * peak }, extraIterations: 30 })!
  expect(status).toMatchObject({ iteration: 24, stage: 'fine', grid: problem.grid, done: false,
    stressConstraint: { active: true, satisfied: false } })
  // The status frame shows the current design: the last analyzed one plus its final move-limited update.
  expect(maxDifference(status.density, final.density)).toBeLessThanOrEqual(problem.params.moveLimit + 1e-9)
  expect(sequenced.problem.params).toMatchObject({ maxIter: 54, stressConstraint: { maxStressMPa: 0.8 * peak } })
  const done = finish(() => sequenced.step())
  expect(done).toMatchObject({ iteration: 54, stage: 'fine', done: true, stressConstraint: { active: true } })
  expect(done.stressConstraint!.peakMPa).toBeLessThan(peak)
}, 120_000)
