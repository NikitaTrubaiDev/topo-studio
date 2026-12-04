import { brickMasks3D, remapBoundary3D } from './design3d'
import { tetVolumeFraction } from './elementT4'
import { continueSimp3D, Simp3D, validateProblem3D, type Continuation3D } from './simp3d'
import { elementCount, elementIndex, ProblemError3D, type Grid3D, type SimpProblem3D } from './types3d'
import type { WasmBackend3D } from './wasmBackend'

function axisSamples(source: number, destination: number) {
  return Array.from({ length: destination }, (_, i) => {
    const position = Math.min(source - 1, Math.max(0, (i + 0.5) * source / destination - 0.5))
    const lo = Math.floor(position)
    return { lo, hi: Math.min(lo + 1, source - 1), t: position - lo }
  })
}

export function prolongDesign3D(coarse: Grid3D, fine: Grid3D, design: ArrayLike<number>) {
  const xs = axisSamples(coarse.nelx, fine.nelx)
  const ys = axisSamples(coarse.nely, fine.nely)
  const zs = axisSamples(coarse.nelz, fine.nelz)
  const output = new Float64Array(elementCount(fine))
  const sample = (x: number, y: number, z: number) => design[elementIndex(coarse, x, y, z)]
  const lerp = (a: number, b: number, t: number) => a + t * (b - a)
  let e = 0
  for (const z of zs) for (const y of ys) for (const x of xs) {
    const near = lerp(lerp(sample(x.lo, y.lo, z.lo), sample(x.hi, y.lo, z.lo), x.t),
      lerp(sample(x.lo, y.hi, z.lo), sample(x.hi, y.hi, z.lo), x.t), y.t)
    const far = lerp(lerp(sample(x.lo, y.lo, z.hi), sample(x.hi, y.lo, z.hi), x.t),
      lerp(sample(x.lo, y.hi, z.hi), sample(x.hi, y.hi, z.hi), x.t), y.t)
    output[e++] = lerp(near, far, z.t)
  }
  return output
}

/** The 2:1 coarse-stage problem of a sequenced run: fine masks prolonged onto the coarse grid and the boundary remapped. */
export function coarseProblem3D(fine: SimpProblem3D) {
  const sequence = fine.params.sequencing
  if (!sequence || sequence.coarseGrid.length !== 3) throw new ProblemError3D('settings3dError')
  const { coarseGrid, iterations } = sequence
  const [nelx, nely, nelz] = coarseGrid
  const grid = { ...fine.grid, nelx, nely, nelz }
  if (!Number.isSafeInteger(iterations) || iterations < 1 || iterations >= fine.params.maxIter ||
    !coarseGrid.every((n, d) => Number.isSafeInteger(n) && n > 0 && n <= [fine.grid.nelx, fine.grid.nely, fine.grid.nelz][d]) ||
    elementCount(grid) === elementCount(fine.grid) || fine.elementType === 'adaptiveTet4') {
    throw new ProblemError3D('settings3dError')
  }
  const original = brickMasks3D(fine)
  const solidFraction = prolongDesign3D(fine.grid, grid, original.solid)
  const voidFraction = prolongDesign3D(fine.grid, grid, original.voidMask)
  const voidMask = Uint8Array.from(voidFraction, fraction => Number(fraction > 0.5))
  const solid = Uint8Array.from(solidFraction, (fraction, e) => Number(fraction >= 0.5 && !voidMask[e]))
  const stressConstraint = fine.params.stressConstraint && {
    warmupIterations: Math.floor(fine.params.maxIter / 2), ...fine.params.stressConstraint,
  }
  const params = { ...fine.params, sequencing: undefined, maxIter: iterations, changeTol: 0, stressConstraint }
  const passive = { solid, void: voidMask }
  const effective = brickMasks3D({ grid, params, passive })
  return { ...fine, ...remapBoundary3D(fine, fine.grid, grid, effective.voidMask), grid, params, passive }
}

/** Optimize a structured coarse grid first and continue with the same iteration budget on the fine grid. */
export class SequencedSimp3D {
  private solver: Simp3D
  private backend?: WasmBackend3D
  private stage: 'coarse' | 'fine' = 'coarse'
  private coarseIterations = 0
  /** Fine problem; a continuation replaces its parameters. */
  problem: SimpProblem3D

  /** `coarseSolver`: a prepared coarse-stage solver of `problem`, whose fine problem the caller validated (see `createSequencedSimp3D`). */
  constructor(problem: SimpProblem3D, backend?: WasmBackend3D, coarseSolver?: Simp3D) {
    this.problem = problem
    this.backend = backend
    if (coarseSolver) this.solver = coarseSolver
    else {
      const coarse = coarseProblem3D(problem)
      validateProblem3D(problem)
      this.solver = new Simp3D(coarse, undefined, undefined, backend)
    }
  }

  get engine() { return this.solver.engine }
  get currentStage() { return this.stage }
  get activeProblem() { return this.solver.problem }

  setBackend(backend?: WasmBackend3D) {
    this.backend = backend
    this.solver.setBackend(backend)
  }

  private toFineGrid() {
    const { grid: coarse, elementType } = this.solver.problem
    const { grid: fine } = this.problem
    const coarseDesign = this.solver.designDensity
    const tet = elementType === 'tet4'
    const bricks = tet ? Float64Array.from({ length: elementCount(coarse) }, (_, e) => {
      let value = 0
      for (let t = 0; t < 5; t++) value += tetVolumeFraction(t) * coarseDesign[5 * e + t]
      return value
    }) : coarseDesign
    const brickDesign = prolongDesign3D(coarse, fine, bricks)
    const design = tet ? Float64Array.from({ length: 5 * brickDesign.length }, (_, e) => brickDesign[Math.floor(e / 5)]) : brickDesign
    const next = new Simp3D(this.problem, this.solver.continuationState(design, false))
    this.solver.setBackend()
    next.setBackend(this.backend)
    this.solver = next
    this.stage = 'fine'
  }

  step(display = false) {
    if (this.stage === 'coarse' && this.coarseIterations >= this.problem.params.sequencing!.iterations) this.toFineGrid()
    const snapshot = this.solver.step(true, display)
    if (this.stage === 'coarse') this.coarseIterations++
    return { ...snapshot, stage: this.stage, grid: this.solver.problem.grid, done: this.stage === 'fine' && snapshot.done }
  }

  displayFrame() {
    const snapshot = this.solver.displayFrame()
    return snapshot && { ...snapshot, stage: this.stage, grid: this.solver.problem.grid, done: this.stage === 'fine' && snapshot.done }
  }

  /** Continuation state of the fine stage. A coarse-stage run has none: restart it instead. */
  continuationState() {
    return this.stage === 'fine' ? this.solver.continuationState() : undefined
  }

  /**
   * Continue the fine stage in place with a new stress limit (see `continueSimp3D`) and return a
   * status frame of the current design under the new settings. Returns undefined on the coarse
   * stage, where the caller falls back to a restart. On failure the current run is unchanged.
   */
  continueWith(options: Continuation3D) {
    if (this.stage !== 'fine') return undefined
    const next = continueSimp3D(this.solver, options, this.backend)
    let snapshot
    try {
      snapshot = next.step(false, true)
    } catch (error) {
      next.setBackend()
      throw error
    }
    this.solver.setBackend()
    this.solver = next
    this.problem = next.problem
    return { ...snapshot, stage: this.stage, grid: next.problem.grid, done: false }
  }
}

/**
 * Solver for a sequenced problem. When the 2:1 remapped coarse stage loses an attachment, region, support or load
 * that the fine problem keeps (for example a resized preset on an even grid), the run starts directly on the fine
 * grid without sequencing instead of failing. The coarse stage is validated first, so the sequenced path costs the
 * same as before. `fine` is an already-built solver of the same problem without `sequencing` (the worker's preview
 * solver); the fallback reuses it and the sequenced path skips validating the fine problem again.
 */
export function createSequencedSimp3D(problem: SimpProblem3D, backend?: WasmBackend3D, fine?: Simp3D): SequencedSimp3D | Simp3D {
  const coarse = coarseProblem3D(problem)
  let coarseSolver: Simp3D
  try {
    coarseSolver = new Simp3D(coarse, undefined, undefined, backend)
  } catch (error) {
    if (!(error instanceof ProblemError3D)) throw error
    if (fine) {
      fine.setBackend(backend)
      return fine
    }
    // The fine solver reports the fine problem's own error when it is invalid as well.
    return new Simp3D({ ...problem, params: { ...problem.params, sequencing: undefined } }, undefined, undefined, backend)
  }
  try {
    // A prepared fine solver already validated the fine problem.
    if (!fine) validateProblem3D(problem)
  } catch (error) {
    coarseSolver.setBackend()
    throw error
  }
  return new SequencedSimp3D(problem, backend, coarseSolver)
}
