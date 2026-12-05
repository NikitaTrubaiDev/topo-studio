import { buildScenarioProblem, SCENARIOS, type ScenarioSpec } from './scenarios'
import {
  getLatestWasmStats,
  getStageWasmStats,
  installInstrumentation,
  resetWasmTracker,
  timedStep,
  type IterationTiming,
  type WasmSolverStats,
} from './instrument'
import { Simp3D, type Analysis3D } from '../src/solver3d/simp3d'
import { prolongDesign3D, SequencedSimp3D } from '../src/solver3d/sequencing3d'
import { loadWasmBackend3D } from '../src/solver3d/wasmBackend'
import { defaultMirrorLoadCases3D, enableParallelSolves3D } from '../src/solver3d/parallel3d'
import {
  createImplicitFieldBuilder,
  implicitFieldFactor,
  skeletalImplicitThreshold,
  type ImplicitFieldInput,
} from '../src/solver3d/implicitSdf'
import { elementCount, type SimpProblem3D } from '../src/solver3d/types3d'

export interface StressOverlayTiming {
  activeStage: 'coarse' | 'fine'
  activeGrid: [number, number, number]
  fineGrid: [number, number, number]
  calculateStressMs: number
  stressSummaryMs: number
  solverStressTotalMs: number
  implicitColdNoStressPreviewMs: number
  implicitWarmWithStressPreviewMs: number
  implicitPreviewDims: [number, number, number]
  implicitPreviewFactor: number
  implicitWarmWithStressFinalMs?: number
  implicitFinalDims?: [number, number, number]
  implicitFinalFactor?: number
  /** True when the UI drops stress during coarse sequencing (Workbench3D.tsx:688). */
  uiDiscardsCoarseStress: boolean
}

export interface MemoryStats {
  baselineRssBytes: number
  peakRssBytes: number
  peakRssDeltaBytes: number
  peakRssAfterStressOverlayBytes: number
  peakHeapUsedBytes: number
  peakHeapTotalBytes: number
  peakExternalBytes: number
  peakArrayBuffersBytes: number
  wasmLinearMemoryBytes: number
  wasmSolverOwnedBytes: number
  stageWasmStats: Record<string, WasmSolverStats>
}

export interface SetupTimings {
  wasmInitMs: number
  presetBuildMs: number
  solverConstructMs: number
  firstStepAnalysisInitMs: number
  fineStageTransitionMs?: number
  fineStageAnalysisInitMs?: number
  /** One-time worker preview() fine-grid Simp3D build cost when passive.solid is present. */
  browserPreviewFineBuildMs?: number
}

export interface SingleRunResult {
  scenarioId: string
  runIndex: number
  cpuLoadPctStart: number
  timestampIso: string
  engine: 'wasm' | 'js'
  /** Solver threads available to the run (1 = sequential baseline path). */
  solverThreads?: number
  loadCaseCount: number
  fineGrid: [number, number, number]
  fineElements: number
  coarseGrid?: [number, number, number]
  coarseElements?: number
  rmin: number
  volFracTarget: number
  symmetry: string
  setup: SetupTimings
  iterations: IterationTiming[]
  totalStepsCompleted: number
  wallTotalMs: number
  wallCutoffHit: boolean
  finalCompliance: number
  finalVolFrac: number
  finalChange: number
  finalMaxVonMises: number
  finalP95VonMises: number
  converged: boolean
  done: boolean
  memory: MemoryStats
  stressOverlay: StressOverlayTiming
}

function sampleMemory(peak: MemoryStats, wasmMemory?: WebAssembly.Memory) {
  const m = process.memoryUsage()
  if (m.rss > peak.peakRssBytes) peak.peakRssBytes = m.rss
  if (m.heapUsed > peak.peakHeapUsedBytes) peak.peakHeapUsedBytes = m.heapUsed
  if (m.heapTotal > peak.peakHeapTotalBytes) peak.peakHeapTotalBytes = m.heapTotal
  if (m.external > peak.peakExternalBytes) peak.peakExternalBytes = m.external
  if (m.arrayBuffers > peak.peakArrayBuffersBytes) peak.peakArrayBuffersBytes = m.arrayBuffers
  if (wasmMemory) {
    const bytes = wasmMemory.buffer.byteLength
    if (bytes > peak.wasmLinearMemoryBytes) peak.wasmLinearMemoryBytes = bytes
  }
  const st = getLatestWasmStats()
  if (st && st.bytes > peak.wasmSolverOwnedBytes) {
    peak.wasmSolverOwnedBytes = st.bytes
  }
}

function measureStressOverlay(
  problem: SimpProblem3D,
  solver: Simp3D | SequencedSimp3D,
  lastSnapshot: ReturnType<SequencedSimp3D['step']> | ReturnType<Simp3D['step']>,
): StressOverlayTiming {
  const activeSimp: Simp3D =
    solver instanceof SequencedSimp3D
      ? (solver as unknown as { solver: Simp3D }).solver
      : solver
  const activeGridObj = activeSimp.problem.grid
  const fineGridObj = problem.grid
  const activeStage: 'coarse' | 'fine' =
    solver instanceof SequencedSimp3D ? solver.currentStage : 'fine'
  const analysis = (activeSimp as unknown as { analysis?: Analysis3D }).analysis
  const physical = (activeSimp as unknown as { physical: Float64Array }).physical
  const voidMask = (activeSimp as unknown as { setup: { voidMask: Uint8Array } }).setup.voidMask

  if (!analysis) {
    throw new Error('Analysis3D missing when measuring stress overlay')
  }

  // Time solver stress calculation + summary directly on active stage displacements
  const tStress0 = performance.now()
  analysis.calculateStress()
  const calculateStressMs = performance.now() - tStress0

  const tSum0 = performance.now()
  const summary = analysis.stressSummary(physical, voidMask)
  const stressSummaryMs = performance.now() - tSum0

  // Prepare fine-grid density & stress for the implicit SDF builder (surface3dWorker path)
  const sameGrid =
    activeGridObj.nelx === fineGridObj.nelx &&
    activeGridObj.nely === fineGridObj.nely &&
    activeGridObj.nelz === fineGridObj.nelz

  const fineDensity = sameGrid
    ? lastSnapshot.density
    : prolongDesign3D(activeGridObj, fineGridObj, lastSnapshot.density)
  const fineStress = sameGrid
    ? analysis.vonMises
    : prolongDesign3D(activeGridObj, fineGridObj, analysis.vonMises)
  const stressReference = summary.p95VonMises || summary.maxVonMises

  const builder = createImplicitFieldBuilder()
  const baseInput: ImplicitFieldInput = {
    density: fineDensity,
    grid: fineGridObj,
    elementType: 'hex8',
    passive: problem.passive,
    threshold: skeletalImplicitThreshold,
    analyticalFeatures: problem.analyticalFeatures,
    skeletalIteration: lastSnapshot.iteration,
  }

  // Cold build without stress (warms boss/void mask SDF cache like titanium finish)
  const tCold0 = performance.now()
  const coldField = builder(baseInput)
  const implicitColdNoStressPreviewMs = performance.now() - tCold0

  // Warm rebuild with stress overlay enabled (preview quality, 2x)
  const withStressInput: ImplicitFieldInput = {
    ...baseInput,
    stress: fineStress,
    stressReference,
    quality: 'preview',
  }
  const tWarm0 = performance.now()
  const warmField = builder(withStressInput)
  const implicitWarmWithStressPreviewMs = performance.now() - tWarm0

  const bricks: [number, number, number] = [fineGridObj.nelx, fineGridObj.nely, fineGridObj.nelz]
  const previewFactor = implicitFieldFactor(bricks, 'preview')
  const finalFactor = implicitFieldFactor(bricks, 'final')

  let implicitWarmWithStressFinalMs: number | undefined
  let implicitFinalDims: [number, number, number] | undefined
  if (finalFactor > previewFactor) {
    const tFinal0 = performance.now()
    const finalField = builder({ ...withStressInput, quality: 'final' })
    implicitWarmWithStressFinalMs = performance.now() - tFinal0
    implicitFinalDims = finalField.dimensions
  }

  void coldField
  return {
    activeStage,
    activeGrid: [activeGridObj.nelx, activeGridObj.nely, activeGridObj.nelz],
    fineGrid: bricks,
    calculateStressMs,
    stressSummaryMs,
    solverStressTotalMs: calculateStressMs + stressSummaryMs,
    implicitColdNoStressPreviewMs,
    implicitWarmWithStressPreviewMs,
    implicitPreviewDims: warmField.dimensions,
    implicitPreviewFactor: previewFactor,
    implicitWarmWithStressFinalMs,
    implicitFinalDims,
    implicitFinalFactor: finalFactor > previewFactor ? finalFactor : undefined,
    uiDiscardsCoarseStress: !sameGrid,
  }
}

export async function runSingleScenario(
  scenarioId: string,
  runIndex: number,
  cpuLoadPctStart: number,
  threadsArg: string = 'auto',
  dedupArg?: string,
): Promise<SingleRunResult> {
  const spec = SCENARIOS.find(s => s.id === scenarioId)
  if (!spec) throw new Error(`Unknown scenario: ${scenarioId}`)

  installInstrumentation()
  resetWasmTracker()

  const baselineRssBytes = process.memoryUsage().rss
  const peak: MemoryStats = {
    baselineRssBytes,
    peakRssBytes: baselineRssBytes,
    peakRssDeltaBytes: 0,
    peakRssAfterStressOverlayBytes: baselineRssBytes,
    peakHeapUsedBytes: 0,
    peakHeapTotalBytes: 0,
    peakExternalBytes: 0,
    peakArrayBuffersBytes: 0,
    wasmLinearMemoryBytes: 0,
    wasmSolverOwnedBytes: 0,
    stageWasmStats: {},
  }

  // 1. WASM init
  const tWasm0 = performance.now()
  const backend = await loadWasmBackend3D('wasm')
  const wasmInitMs = performance.now() - tWasm0
  if (!backend) throw new Error('Failed to load WASM SIMD backend')
  // Phase 18.6b: concurrent load cases on helper threads ('1' keeps the sequential baseline path).
  const requestedThreads = threadsArg === 'auto' ? undefined : Number(threadsArg)
  if (requestedThreads !== undefined && !(Number.isInteger(requestedThreads) && requestedThreads >= 1)) {
    throw new Error(`Invalid --threads value: ${threadsArg}`)
  }
  const pool = requestedThreads === 1 ? undefined
    : await enableParallelSolves3D(backend, requestedThreads ? { threads: requestedThreads } : {})
  const solverThreads = 1 + (pool?.size ?? 0)
  if (dedupArg !== undefined && dedupArg !== 'on' && dedupArg !== 'off') throw new Error(`Invalid --dedup value: ${dedupArg}`)
  backend.mirrorLoadCases = dedupArg === undefined ? defaultMirrorLoadCases3D : dedupArg === 'on'
  sampleMemory(peak, backend.abi.memory)

  // 2. Preset build (voxelization / analytical hardware / masks / loads)
  const tPreset0 = performance.now()
  const problem = buildScenarioProblem(spec)
  const presetBuildMs = performance.now() - tPreset0
  sampleMemory(peak, backend.abi.memory)

  // 3. Solver construct (exact worker ensureSolver() path)
  const tConstruct0 = performance.now()
  const solver: Simp3D | SequencedSimp3D = problem.params.sequencing
    ? new SequencedSimp3D(problem, backend)
    : new Simp3D(problem, undefined, undefined, backend)
  const solverConstructMs = performance.now() - tConstruct0
  sampleMemory(peak, backend.abi.memory)

  const iterations: IterationTiming[] = []
  let lastSnapshot: ReturnType<SequencedSimp3D['step']> | ReturnType<Simp3D['step']> | undefined
  let wallCutoffHit = false
  const tLoop0 = performance.now()
  let firstStepAnalysisInitMs = 0
  let fineStageTransitionMs: number | undefined
  let fineStageAnalysisInitMs: number | undefined

  for (let s = 0; s < spec.maxSteps; s++) {
    const { snapshot, timing } = timedStep(solver, false)
    if (solver.engine !== 'wasm') {
      throw new Error(`Solver fell back to JS engine on iteration ${timing.iteration}!`)
    }
    iterations.push(timing)
    lastSnapshot = snapshot
    sampleMemory(peak, backend.abi.memory)

    if (s === 0) {
      firstStepAnalysisInitMs = timing.analysisInitMs
    }
    if (timing.stageTransitionMs > 0) {
      fineStageTransitionMs = timing.stageTransitionMs
      fineStageAnalysisInitMs = timing.analysisInitMs
    }

    if (spec.maxSteps > 25 && (timing.iteration <= 3 || timing.iteration % 10 === 0 || timing.stageTransitionMs > 0 || snapshot.done)) {
      const elapsedS = ((performance.now() - tLoop0) / 1000).toFixed(1)
      process.stderr.write(
        `  [${spec.id}] iter ${timing.iteration} (${timing.stage} ${timing.grid.join('x')}): ` +
          `${timing.totalMs.toFixed(0)} ms (solve ${timing.solveMs.toFixed(0)} ms, prep ${timing.prepareMs.toFixed(0)} ms, ` +
          `filt ${timing.filterMs.toFixed(0)} ms, stress ${timing.stressMs.toFixed(0)} ms, pcg=[${timing.pcgItersPerCase.join(',')}]) ` +
          `change=${timing.change.toFixed(4)} beta=${timing.beta} elapsed=${elapsedS}s\n`,
      )
    }

    if (snapshot.done) break
    if (spec.maxWallMs && performance.now() - tLoop0 >= spec.maxWallMs) {
      wallCutoffHit = true
      break
    }
  }

  const wallTotalMs = performance.now() - tLoop0
  if (!lastSnapshot) throw new Error('No iterations executed')

  // Finalize solver-only peak RSS delta before running stress overlay SDF build
  peak.peakRssDeltaBytes = Math.max(0, peak.peakRssBytes - peak.baselineRssBytes)
  peak.stageWasmStats = getStageWasmStats()

  // Measure stress overlay (calculateStress + stressSummary + implicit SDF rebuild)
  const stressOverlay = measureStressOverlay(problem, solver, lastSnapshot)
  peak.peakRssAfterStressOverlayBytes = Math.max(peak.peakRssBytes, process.memoryUsage().rss)

  // Extract final stress metrics (ensure we have actual values even if last iter was lite)
  const finalMaxVonMises = lastSnapshot.vonMises.length ? lastSnapshot.maxVonMises : 0
  const finalP95VonMises = lastSnapshot.vonMises.length ? lastSnapshot.p95VonMises : 0

  // Dispose WASM backend cleanly
  solver.setBackend()

  // Measure browser preview() fine-grid Simp3D build cost separately (after peak memory sampling)
  let browserPreviewFineBuildMs: number | undefined
  if (problem.params.sequencing && problem.passive?.solid?.some(Boolean)) {
    const tPrev0 = performance.now()
    const finePreview = new Simp3D(problem)
    finePreview.initialDensity()
    browserPreviewFineBuildMs = performance.now() - tPrev0
  }

  return {
    scenarioId: spec.id,
    runIndex,
    cpuLoadPctStart,
    timestampIso: new Date().toISOString(),
    engine: 'wasm',
    solverThreads,
    loadCaseCount: problem.loadCases.length,
    fineGrid: [spec.grid.nelx, spec.grid.nely, spec.grid.nelz],
    fineElements: elementCount(spec.grid),
    coarseGrid: spec.sequencing?.coarseGrid,
    coarseElements: spec.sequencing
      ? spec.sequencing.coarseGrid[0] * spec.sequencing.coarseGrid[1] * spec.sequencing.coarseGrid[2]
      : undefined,
    rmin: problem.params.rmin,
    volFracTarget: problem.params.volFrac,
    symmetry: problem.params.symmetry ?? 'none',
    setup: {
      wasmInitMs,
      presetBuildMs,
      solverConstructMs,
      firstStepAnalysisInitMs,
      ...(fineStageTransitionMs !== undefined && { fineStageTransitionMs }),
      ...(fineStageAnalysisInitMs !== undefined && { fineStageAnalysisInitMs }),
      ...(browserPreviewFineBuildMs !== undefined && { browserPreviewFineBuildMs }),
    },
    iterations,
    totalStepsCompleted: iterations.length,
    wallTotalMs,
    wallCutoffHit,
    finalCompliance: lastSnapshot.compliance,
    finalVolFrac: lastSnapshot.volFrac,
    finalChange: lastSnapshot.change,
    finalMaxVonMises,
    finalP95VonMises,
    converged: !!lastSnapshot.converged,
    done: lastSnapshot.done,
    memory: peak,
    stressOverlay,
  }
}
