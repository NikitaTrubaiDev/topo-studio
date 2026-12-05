import { Analysis3D, Simp3D } from '../src/solver3d/simp3d'
import { SequencedSimp3D } from '../src/solver3d/sequencing3d'
import { DensityFilter3D } from '../src/solver3d/filter3d'
import { WasmBackend3D, WasmSolver3D } from '../src/solver3d/wasmBackend'
import { ParallelSession3D } from '../src/solver3d/parallel3d'

export interface WasmSolverStats {
  mgLevels: number
  bytes: number
  coarsestDofs: number
  galerkin: boolean
  count: number
}

export interface IterationTiming {
  iteration: number
  stage: 'coarse' | 'fine'
  grid: [number, number, number]
  totalMs: number
  stageTransitionMs: number
  analysisInitMs: number
  prepareMs: number
  solveMs: number
  solvePerCaseMs: number[]
  pcgItersPerCase: number[]
  residualsPerCase: number[]
  /** Concurrent runs in this step (0: sequential). */
  parallelRuns?: number
  sensitivityMs: number
  filterMs: number
  filterForwardMs: number
  filterTransposeMs: number
  filterCalls: number
  densityProjMs: number
  updateMs: number
  stressMs: number
  calculateStressMs: number
  stressSummaryMs: number
  stressCopyMs: number
  otherMs: number
  fullFrame: boolean
  compliance: number
  volFrac: number
  change: number
  beta: number
  done: boolean
  converged: boolean
}

interface ActiveStepAccumulator {
  stageTransitionMs: number
  analysisCreateMs: number
  wasmStructuredBuildMs: number
  prepareMs: number
  solveMs: number
  solvePerCaseMs: number[]
  pcgItersPerCase: number[]
  residualsPerCase: number[]
  analyzeJsOverheadMs: number
  sensPullbackJsMs: number
  filterMs: number
  filterForwardMs: number
  filterTransposeMs: number
  filterCalls: number
  densityProjMs: number
  betaMatchMs: number
  updateMs: number
  calculateStressMs: number
  stressSummaryMs: number
  withStressTotalMs: number
  inTransition: boolean
  inUpdate: boolean
  inMatchVolume: boolean
  inSensitivities: boolean
  inAnalysisSolve: boolean
  /** Inside ParallelSession3D.complete: caller-thread solves are part of the concurrent run. */
  inParallel: boolean
  parallelRuns: number
  lastSensTotalMs: number
}

function emptyAcc(): ActiveStepAccumulator {
  return {
    stageTransitionMs: 0,
    analysisCreateMs: 0,
    wasmStructuredBuildMs: 0,
    prepareMs: 0,
    solveMs: 0,
    solvePerCaseMs: [],
    pcgItersPerCase: [],
    residualsPerCase: [],
    analyzeJsOverheadMs: 0,
    sensPullbackJsMs: 0,
    filterMs: 0,
    filterForwardMs: 0,
    filterTransposeMs: 0,
    filterCalls: 0,
    densityProjMs: 0,
    betaMatchMs: 0,
    updateMs: 0,
    calculateStressMs: 0,
    stressSummaryMs: 0,
    withStressTotalMs: 0,
    inTransition: false,
    inUpdate: false,
    inMatchVolume: false,
    inSensitivities: false,
    inAnalysisSolve: false,
    inParallel: false,
    parallelRuns: 0,
    lastSensTotalMs: 0,
  }
}

let active: ActiveStepAccumulator | null = null
let installed = false
let latestWasmSolver: WasmSolver3D | undefined
let latestWasmStats: WasmSolverStats | undefined
let allStageWasmStats: Record<string, WasmSolverStats> = {}

export function resetWasmTracker() {
  latestWasmSolver = undefined
  latestWasmStats = undefined
  allStageWasmStats = {}
}

export function getLatestWasmStats(): WasmSolverStats | undefined {
  if (latestWasmSolver) {
    try {
      const s = latestWasmSolver.stats
      if (s.bytes > 0) {
        latestWasmStats = { ...s, count: latestWasmSolver.count }
      }
    } catch {
      // Solver may have been disposed
    }
  }
  return latestWasmStats
}

export function getStageWasmStats(): Record<string, WasmSolverStats> {
  return { ...allStageWasmStats }
}

/**
 * Install non-invasive prototype wrappers to time every phase of Simp3D / SequencedSimp3D
 * without modifying any product source file.
 */
export function installInstrumentation() {
  if (installed) return
  installed = true

  const origStructured = WasmBackend3D.prototype.structured
  WasmBackend3D.prototype.structured = function (grid, fixed, elementType, matrices, nu, passiveVoid) {
    const t0 = performance.now()
    const solver = origStructured.call(this, grid, fixed, elementType, matrices, nu, passiveVoid)
    const dt = performance.now() - t0
    latestWasmSolver = solver
    const st = { ...solver.stats, count: solver.count }
    latestWasmStats = st
    const key = `${grid.nelx}x${grid.nely}x${grid.nelz}`
    allStageWasmStats[key] = st
    if (active && !active.inTransition) {
      active.wasmStructuredBuildMs += dt
    }
    return solver
  }

  const origPrepare = WasmSolver3D.prototype.prepare
  WasmSolver3D.prototype.prepare = function (density, material, penal) {
    const t0 = performance.now()
    const res = origPrepare.call(this, density, material, penal)
    const dt = performance.now() - t0
    if (active && !active.inTransition) {
      active.prepareMs += dt
    }
    return res
  }

  const origWasmSolve = WasmSolver3D.prototype.solve
  WasmSolver3D.prototype.solve = function (force, displacements, tolerance, limit) {
    const t0 = performance.now()
    const res = origWasmSolve.call(this, force, displacements, tolerance, limit)
    const dt = performance.now() - t0
    if (active && !active.inTransition && !active.inParallel) {
      active.solveMs += dt
      active.solvePerCaseMs.push(dt)
      active.pcgItersPerCase.push(res.iterations)
      active.residualsPerCase.push(res.relativeResidual)
    }
    return res
  }

  // Phase 18.6b: a concurrent run counts as solve time from the caller's claims to the last helper.
  // Per-case PCG data comes from the reduction, which reads every solved job once.
  const origComplete = ParallelSession3D.prototype.complete
  ParallelSession3D.prototype.complete = function (solver, tolerance) {
    if (!active || active.inTransition) return origComplete.call(this, solver, tolerance)
    active.inParallel = true
    const t0 = performance.now()
    try {
      return origComplete.call(this, solver, tolerance)
    } finally {
      active.inParallel = false
      active.solveMs += performance.now() - t0
      active.parallelRuns++
    }
  }
  const origResult = ParallelSession3D.prototype.result
  ParallelSession3D.prototype.result = function (job) {
    const res = origResult.call(this, job)
    if (active && !active.inTransition) {
      active.pcgItersPerCase.push(res.iterations)
      active.residualsPerCase.push(res.relativeResidual)
    }
    return res
  }

  const origFilterApply = DensityFilter3D.prototype.apply
  DensityFilter3D.prototype.apply = function (input, output) {
    const t0 = performance.now()
    const res = origFilterApply.call(this, input, output)
    const dt = performance.now() - t0
    if (active && !active.inTransition) {
      active.filterMs += dt
      active.filterForwardMs += dt
      active.filterCalls++
    }
    return res
  }

  const origFilterTranspose = DensityFilter3D.prototype.transpose
  DensityFilter3D.prototype.transpose = function (input, output) {
    const t0 = performance.now()
    const res = origFilterTranspose.call(this, input, output)
    const dt = performance.now() - t0
    if (active && !active.inTransition) {
      active.filterMs += dt
      active.filterTransposeMs += dt
      active.filterCalls++
    }
    return res
  }

  const origAnalysisSolve = Analysis3D.prototype.solve
  Analysis3D.prototype.solve = function (density, penal, tolerance, display) {
    if (!active || active.inTransition) {
      return origAnalysisSolve.call(this, density, penal, tolerance, display)
    }
    const buildBefore = active.wasmStructuredBuildMs
    const prepBefore = active.prepareMs
    const solveBefore = active.solveMs
    const stressBefore = active.calculateStressMs
    active.inAnalysisSolve = true
    const t0 = performance.now()
    try {
      return origAnalysisSolve.call(this, density, penal, tolerance, display)
    } finally {
      const dt = performance.now() - t0
      active.inAnalysisSolve = false
      const childMs =
        (active.wasmStructuredBuildMs - buildBefore) +
        (active.prepareMs - prepBefore) +
        (active.solveMs - solveBefore) +
        (active.calculateStressMs - stressBefore)
      active.analyzeJsOverheadMs += Math.max(0, dt - childMs)
    }
  }

  const origCalculateStress = Analysis3D.prototype.calculateStress
  Analysis3D.prototype.calculateStress = function () {
    const t0 = performance.now()
    const res = origCalculateStress.call(this)
    const dt = performance.now() - t0
    if (active && !active.inTransition) {
      active.calculateStressMs += dt
    }
    return res
  }

  const origStressSummary = Analysis3D.prototype.stressSummary
  Analysis3D.prototype.stressSummary = function (density, voidMask) {
    const t0 = performance.now()
    const res = origStressSummary.call(this, density, voidMask)
    const dt = performance.now() - t0
    if (active && !active.inTransition) {
      active.stressSummaryMs += dt
    }
    return res
  }

  // Private methods on Simp3D.prototype and SequencedSimp3D.prototype
  const simpProto = Simp3D.prototype as unknown as Record<string, (...args: unknown[]) => unknown>
  const seqProto = SequencedSimp3D.prototype as unknown as Record<string, (...args: unknown[]) => unknown>

  const origToFineGrid = seqProto.toFineGrid
  seqProto.toFineGrid = function (...args: unknown[]) {
    if (!active) return origToFineGrid.apply(this, args)
    active.inTransition = true
    const t0 = performance.now()
    try {
      return origToFineGrid.apply(this, args)
    } finally {
      active.stageTransitionMs += performance.now() - t0
      active.inTransition = false
    }
  }

  const origCreateAnalysis = simpProto.createAnalysis
  simpProto.createAnalysis = function (...args: unknown[]) {
    const t0 = performance.now()
    const res = origCreateAnalysis.apply(this, args)
    const dt = performance.now() - t0
    if (active && !active.inTransition) {
      active.analysisCreateMs += dt
    }
    return res
  }

  const origDensity = simpProto.density
  simpProto.density = function (...args: unknown[]) {
    if (!active || active.inTransition || active.inUpdate || active.inMatchVolume) {
      return origDensity.apply(this, args)
    }
    const filterBefore = active.filterMs
    const t0 = performance.now()
    try {
      return origDensity.apply(this, args)
    } finally {
      const dt = performance.now() - t0
      const filterDelta = active.filterMs - filterBefore
      active.densityProjMs += Math.max(0, dt - filterDelta)
    }
  }

  const origMatchVolume = simpProto.matchVolume
  simpProto.matchVolume = function (...args: unknown[]) {
    if (!active || active.inTransition) {
      return origMatchVolume.apply(this, args)
    }
    const filterBefore = active.filterMs
    active.inMatchVolume = true
    const t0 = performance.now()
    try {
      return origMatchVolume.apply(this, args)
    } finally {
      const dt = performance.now() - t0
      active.inMatchVolume = false
      const filterDelta = active.filterMs - filterBefore
      active.betaMatchMs += Math.max(0, dt - filterDelta)
    }
  }

  const origSensitivities = simpProto.sensitivities
  simpProto.sensitivities = function (...args: unknown[]) {
    if (!active || active.inTransition) {
      return origSensitivities.apply(this, args)
    }
    const filterBefore = active.filterMs
    active.inSensitivities = true
    const t0 = performance.now()
    try {
      return origSensitivities.apply(this, args)
    } finally {
      const dt = performance.now() - t0
      active.inSensitivities = false
      active.lastSensTotalMs += dt
      const filterDelta = active.filterMs - filterBefore
      active.sensPullbackJsMs += Math.max(0, dt - filterDelta)
    }
  }

  const origUpdate = simpProto.update
  simpProto.update = function (...args: unknown[]) {
    if (!active || active.inTransition) {
      return origUpdate.apply(this, args)
    }
    const filterBefore = active.filterMs
    const sensJsBefore = active.sensPullbackJsMs
    active.inUpdate = true
    const t0 = performance.now()
    try {
      return origUpdate.apply(this, args)
    } finally {
      const dt = performance.now() - t0
      active.inUpdate = false
      const filterDelta = active.filterMs - filterBefore
      const sensJsDelta = active.sensPullbackJsMs - sensJsBefore
      active.updateMs += Math.max(0, dt - filterDelta - sensJsDelta)
    }
  }

  const origWithStress = simpProto.withStress
  simpProto.withStress = function (...args: unknown[]) {
    if (!active || active.inTransition) {
      return origWithStress.apply(this, args)
    }
    const t0 = performance.now()
    try {
      return origWithStress.apply(this, args)
    } finally {
      active.withStressTotalMs += performance.now() - t0
    }
  }
}

export function timedStep(
  solver: Simp3D | SequencedSimp3D,
  display = false,
): { snapshot: ReturnType<SequencedSimp3D['step']> | ReturnType<Simp3D['step']>; timing: IterationTiming } {
  const acc = emptyAcc()
  active = acc
  const t0 = performance.now()
  let snapshot: ReturnType<SequencedSimp3D['step']> | ReturnType<Simp3D['step']>
  try {
    snapshot = solver instanceof SequencedSimp3D ? solver.step(display) : solver.step(true, display)
  } finally {
    active = null
  }
  const totalMs = performance.now() - t0
  const gridObj = 'grid' in snapshot && snapshot.grid ? snapshot.grid : solver.problem.grid
  const stage: 'coarse' | 'fine' = 'stage' in snapshot && snapshot.stage ? snapshot.stage : 'fine'

  const analysisInitMs = acc.analysisCreateMs + acc.wasmStructuredBuildMs
  const sensitivityMs = acc.analyzeJsOverheadMs + acc.sensPullbackJsMs
  const densityProjMs = acc.densityProjMs + acc.betaMatchMs
  const stressCopyMs = Math.max(0, acc.withStressTotalMs - acc.stressSummaryMs)
  const stressMs = acc.calculateStressMs + acc.withStressTotalMs
  const accounted =
    acc.stageTransitionMs +
    analysisInitMs +
    acc.prepareMs +
    acc.solveMs +
    sensitivityMs +
    acc.filterMs +
    densityProjMs +
    acc.updateMs +
    stressMs
  const otherMs = Math.max(0, totalMs - accounted)

  const timing: IterationTiming = {
    iteration: snapshot.iteration,
    stage,
    grid: [gridObj.nelx, gridObj.nely, gridObj.nelz],
    totalMs,
    stageTransitionMs: acc.stageTransitionMs,
    analysisInitMs,
    prepareMs: acc.prepareMs,
    solveMs: acc.solveMs,
    solvePerCaseMs: acc.solvePerCaseMs,
    pcgItersPerCase: acc.pcgItersPerCase,
    residualsPerCase: acc.residualsPerCase,
    parallelRuns: acc.parallelRuns,
    sensitivityMs,
    filterMs: acc.filterMs,
    filterForwardMs: acc.filterForwardMs,
    filterTransposeMs: acc.filterTransposeMs,
    filterCalls: acc.filterCalls,
    densityProjMs,
    updateMs: acc.updateMs,
    stressMs,
    calculateStressMs: acc.calculateStressMs,
    stressSummaryMs: acc.stressSummaryMs,
    stressCopyMs,
    otherMs,
    fullFrame: snapshot.vonMises.length > 0,
    compliance: snapshot.compliance,
    volFrac: snapshot.volFrac,
    change: snapshot.change,
    beta: snapshot.beta ?? 0,
    done: snapshot.done,
    converged: !!snapshot.converged,
  }
  return { snapshot, timing }
}
