import { execFileSync } from 'node:child_process'
import { defaultMirrorLoadCases3D } from '../src/solver3d/parallel3d'
import { mkdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { SCENARIOS, type ScenarioSpec } from './scenarios'
import type { SingleRunResult } from './workerSingleRun'
import type { IterationTiming } from './instrument'

interface CpuHygieneCheck {
  loadPct: number
  otherVitestPids: number[]
  ok: boolean
}

function checkCpuHygiene(): CpuHygieneCheck {
  if (process.platform !== 'win32') {
    const load = (os.loadavg()[0] / Math.max(1, os.cpus().length)) * 100
    return { loadPct: Math.round(load), otherVitestPids: [], ok: load < 20 }
  }
  const script = [
    '$load = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average',
    '$vitest = @(Get-CimInstance Win32_Process -Filter "Name=\'node.exe\'" | Where-Object { $_.CommandLine -match \'vitest\' } | Select-Object -ExpandProperty ProcessId)',
    '[pscustomobject]@{ load = [int]$load; vitest = $vitest } | ConvertTo-Json -Compress',
  ].join('; ')
  const raw = execFileSync('powershell.exe', ['-NoProfile', '-Command', script], {
    encoding: 'utf8',
    timeout: 15_000,
  }).trim()
  const parsed = JSON.parse(raw) as { load: number; vitest: number | number[] | null }
  const pids = Array.isArray(parsed.vitest)
    ? parsed.vitest
    : typeof parsed.vitest === 'number'
      ? [parsed.vitest]
      : []
  const otherVitestPids = pids.filter(pid => pid !== process.pid && pid !== process.ppid)
  const loadPct = Number.isFinite(parsed.load) ? parsed.load : 0
  return { loadPct, otherVitestPids, ok: loadPct < 20 && otherVitestPids.length === 0 }
}

function sleepSync(ms: number) {
  const sab = new SharedArrayBuffer(4)
  const arr = new Int32Array(sab)
  Atomics.wait(arr, 0, 0, ms)
}

async function waitForCpuHygiene(maxWaitMs = 30 * 60 * 1000): Promise<number> {
  const start = Date.now()
  while (true) {
    const check = checkCpuHygiene()
    if (check.ok) return check.loadPct
    const waited = Date.now() - start
    if (waited >= maxWaitMs) {
      throw new Error(
        `CPU hygiene check failed after ${Math.round(waited / 1000)}s: load=${check.loadPct}%, vitestPids=${JSON.stringify(check.otherVitestPids)}`,
      )
    }
    console.error(
      `[hygiene] Busy (CPU=${check.loadPct}%, otherVitest=${JSON.stringify(check.otherVitestPids)}). Waiting 60s...`,
    )
    sleepSync(60_000)
  }
}

function median(values: number[]): number {
  if (!values.length) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

function mean(values: number[]): number {
  if (!values.length) return 0
  return values.reduce((a, b) => a + b, 0) / values.length
}

interface StageSummary {
  stage: 'coarse' | 'fine' | 'all'
  grid: [number, number, number]
  count: number
  wallSumMs: number
  steadyCount: number
  steadyMedianIterMs: number
  steadyMeanIterMs: number
  allMedianIterMs: number
  liteMedianIterMs: number
  fullFrameMedianIterMs: number
  phaseTotalsMs: {
    prepare: number
    solve: number
    sensitivity: number
    filter: number
    filterForward: number
    filterTranspose: number
    densityProj: number
    update: number
    stress: number
    calculateStress: number
    stressSummary: number
    initAndTransition: number
    other: number
  }
  phaseSharePct: {
    prepare: number
    solve: number
    sensitivity: number
    filter: number
    update: number
    stress: number
    other: number
  }
  pcgItersPerSolve: {
    min: number
    median: number
    mean: number
    max: number
    totalSolves: number
  }
  solveMsPerCaseMedian: number
}

function summarizeIterations(iters: IterationTiming[], stage: 'coarse' | 'fine' | 'all'): StageSummary {
  const filtered = stage === 'all' ? iters : iters.filter(it => it.stage === stage)
  const grid: [number, number, number] = filtered[0]?.grid ?? [0, 0, 0]
  // Steady-state iterations exclude one-time analysisInit / stageTransition overhead
  const steady = filtered.filter(it => it.analysisInitMs === 0 && it.stageTransitionMs === 0)
  const base = steady.length > 0 ? steady : filtered
  const lite = base.filter(it => !it.fullFrame)
  const full = base.filter(it => it.fullFrame)

  const sum = (fn: (it: IterationTiming) => number) => filtered.reduce((acc, it) => acc + fn(it), 0)
  const steadySum = (fn: (it: IterationTiming) => number) => base.reduce((acc, it) => acc + fn(it), 0)

  const wallSumMs = sum(it => it.totalMs)
  const phaseTotalsMs = {
    prepare: sum(it => it.prepareMs),
    solve: sum(it => it.solveMs),
    sensitivity: sum(it => it.sensitivityMs),
    filter: sum(it => it.filterMs),
    filterForward: sum(it => it.filterForwardMs),
    filterTranspose: sum(it => it.filterTransposeMs),
    densityProj: sum(it => it.densityProjMs),
    update: sum(it => it.updateMs),
    stress: sum(it => it.stressMs),
    calculateStress: sum(it => it.calculateStressMs),
    stressSummary: sum(it => it.stressSummaryMs),
    initAndTransition: sum(it => it.analysisInitMs + it.stageTransitionMs),
    other: sum(it => it.otherMs),
  }

  // Compute steady-state percentage shares (excluding one-time init/transition)
  const denom = Math.max(1e-9, steadySum(it => it.totalMs))
  const sPrep = steadySum(it => it.prepareMs)
  const sSolve = steadySum(it => it.solveMs)
  const sSens = steadySum(it => it.sensitivityMs)
  const sFilt = steadySum(it => it.filterMs)
  const sUpd = steadySum(it => it.updateMs + it.densityProjMs)
  const sStress = steadySum(it => it.stressMs)
  const sOther = steadySum(it => it.otherMs)

  const allPcg = filtered.flatMap(it => it.pcgItersPerCase)
  const allSolvePerCase = filtered.flatMap(it => it.solvePerCaseMs)

  return {
    stage,
    grid,
    count: filtered.length,
    wallSumMs,
    steadyCount: steady.length,
    steadyMedianIterMs: median(base.map(it => it.totalMs)),
    steadyMeanIterMs: mean(base.map(it => it.totalMs)),
    allMedianIterMs: median(filtered.map(it => it.totalMs)),
    liteMedianIterMs: median(lite.map(it => it.totalMs)),
    fullFrameMedianIterMs: median(full.map(it => it.totalMs)),
    phaseTotalsMs,
    phaseSharePct: {
      prepare: (100 * sPrep) / denom,
      solve: (100 * sSolve) / denom,
      sensitivity: (100 * sSens) / denom,
      filter: (100 * sFilt) / denom,
      update: (100 * sUpd) / denom,
      stress: (100 * sStress) / denom,
      other: (100 * sOther) / denom,
    },
    pcgItersPerSolve: {
      min: allPcg.length ? Math.min(...allPcg) : 0,
      median: median(allPcg),
      mean: mean(allPcg),
      max: allPcg.length ? Math.max(...allPcg) : 0,
      totalSolves: allPcg.length,
    },
    solveMsPerCaseMedian: median(allSolvePerCase),
  }
}

interface EtaPoint {
  iteration: number
  stage: 'coarse' | 'fine'
  iterMs: number
  emaMs: number
  fineRatio: number
  estimatedEtaMs: number
  actualRemainingMs: number
  ratioEstToActual: number
}

function analyzeEta(run: SingleRunResult, maxIter = 140, coarseBudget = 40): {
  coarseToFineActualRatio: number
  fineRatioAssumedByUi: number
  totalSolveWallMs: number
  totalIterations: number
  converged: boolean
  samples: EtaPoint[]
} {
  const fineElems = run.fineElements
  const coarseElems = run.coarseElements ?? fineElems
  const fineRatioAssumedByUi = fineElems / Math.max(1, coarseElems)

  const cum: number[] = []
  let acc = 0
  for (const it of run.iterations) {
    acc += it.totalMs
    cum.push(acc)
  }
  const totalSolveWallMs = acc

  let ema: number | undefined
  const allPoints: EtaPoint[] = []
  for (let idx = 0; idx < run.iterations.length; idx++) {
    const it = run.iterations[idx]
    ema = ema === undefined ? it.totalMs : 0.7 * ema + 0.3 * it.totalMs
    const stageElems = it.grid[0] * it.grid[1] * it.grid[2]
    const fineRatio = fineElems / Math.max(1, stageElems)
    let estimatedEtaMs: number
    if (it.stage === 'coarse') {
      const coarseLeft = Math.max(0, coarseBudget - it.iteration)
      estimatedEtaMs = (coarseLeft + Math.max(0, maxIter - Math.max(it.iteration, coarseBudget)) * fineRatio) * ema
    } else {
      estimatedEtaMs = Math.max(0, maxIter - it.iteration) * ema
    }
    const actualRemainingMs = Math.max(0, totalSolveWallMs - cum[idx])
    allPoints.push({
      iteration: it.iteration,
      stage: it.stage,
      iterMs: it.totalMs,
      emaMs: ema,
      fineRatio,
      estimatedEtaMs,
      actualRemainingMs,
      ratioEstToActual: actualRemainingMs > 1 ? estimatedEtaMs / actualRemainingMs : 1,
    })
  }

  const coarseSteady = run.iterations.filter(it => it.stage === 'coarse' && it.analysisInitMs === 0)
  const fineSteady = run.iterations.filter(it => it.stage === 'fine' && it.analysisInitMs === 0 && it.stageTransitionMs === 0)
  const coarseMean = mean(coarseSteady.map(it => it.totalMs))
  const fineMean = mean(fineSteady.map(it => it.totalMs))
  const coarseToFineActualRatio = coarseMean > 0 ? fineMean / coarseMean : 0

  const interesting = new Set([1, 2, 5, 10, 15, 20, 30, 39, 40, 41, 42, 45, 50, 60, 80, 100, 120, run.iterations.length])
  const samples = allPoints.filter(p => interesting.has(p.iteration))

  return {
    coarseToFineActualRatio,
    fineRatioAssumedByUi,
    totalSolveWallMs,
    totalIterations: run.iterations.length,
    converged: run.converged,
    samples,
  }
}

interface ScenarioAggregate {
  spec: ScenarioSpec
  runs: SingleRunResult[]
  medianSummary: {
    cpuLoadPctStarts: number[]
    setupTotalMs: number
    setup: {
      wasmInitMs: number
      presetBuildMs: number
      solverConstructMs: number
      firstStepAnalysisInitMs: number
      fineStageTransitionMs?: number
      fineStageAnalysisInitMs?: number
      browserPreviewFineBuildMs?: number
    }
    wallTotalMs: number
    overall: StageSummary
    coarse?: StageSummary
    fine?: StageSummary
    memory: {
      baselineRssMB: number
      peakRssMB: number
      peakRssDeltaMB: number
      peakRssAfterStressOverlayMB: number
      peakHeapUsedMB: number
      wasmLinearMemoryMB: number
      wasmSolverOwnedMB: number
      stageWasmStats: SingleRunResult['memory']['stageWasmStats']
    }
    stressOverlay: {
      activeStage: 'coarse' | 'fine'
      activeGrid: [number, number, number]
      fineGrid: [number, number, number]
      calculateStressMs: number
      stressSummaryMs: number
      solverStressTotalMs: number
      implicitColdNoStressPreviewMs: number
      implicitWarmWithStressPreviewMs: number
      implicitPreviewDims: [number, number, number]
      implicitWarmWithStressFinalMs?: number
      implicitFinalDims?: [number, number, number]
      uiDiscardsCoarseStress: boolean
    }
    finalCompliance: number
    finalVolFrac: number
    finalChange: number
    converged: boolean
    done: boolean
    etaAnalysis?: ReturnType<typeof analyzeEta>
  }
}

function aggregateScenario(spec: ScenarioSpec, runs: SingleRunResult[]): ScenarioAggregate {
  const summariesAll = runs.map(r => summarizeIterations(r.iterations, 'all'))
  const hasCoarse = runs[0].iterations.some(it => it.stage === 'coarse')
  const hasFine = runs[0].iterations.some(it => it.stage === 'fine')

  const mergeStage = (stage: 'all' | 'coarse' | 'fine'): StageSummary => {
    const list = runs.map(r => summarizeIterations(r.iterations, stage))
    const first = list[0]
    return {
      stage,
      grid: first.grid,
      count: first.count,
      wallSumMs: median(list.map(s => s.wallSumMs)),
      steadyCount: first.steadyCount,
      steadyMedianIterMs: median(list.map(s => s.steadyMedianIterMs)),
      steadyMeanIterMs: median(list.map(s => s.steadyMeanIterMs)),
      allMedianIterMs: median(list.map(s => s.allMedianIterMs)),
      liteMedianIterMs: median(list.map(s => s.liteMedianIterMs)),
      fullFrameMedianIterMs: median(list.map(s => s.fullFrameMedianIterMs)),
      phaseTotalsMs: {
        prepare: median(list.map(s => s.phaseTotalsMs.prepare)),
        solve: median(list.map(s => s.phaseTotalsMs.solve)),
        sensitivity: median(list.map(s => s.phaseTotalsMs.sensitivity)),
        filter: median(list.map(s => s.phaseTotalsMs.filter)),
        filterForward: median(list.map(s => s.phaseTotalsMs.filterForward)),
        filterTranspose: median(list.map(s => s.phaseTotalsMs.filterTranspose)),
        densityProj: median(list.map(s => s.phaseTotalsMs.densityProj)),
        update: median(list.map(s => s.phaseTotalsMs.update)),
        stress: median(list.map(s => s.phaseTotalsMs.stress)),
        calculateStress: median(list.map(s => s.phaseTotalsMs.calculateStress)),
        stressSummary: median(list.map(s => s.phaseTotalsMs.stressSummary)),
        initAndTransition: median(list.map(s => s.phaseTotalsMs.initAndTransition)),
        other: median(list.map(s => s.phaseTotalsMs.other)),
      },
      phaseSharePct: {
        prepare: median(list.map(s => s.phaseSharePct.prepare)),
        solve: median(list.map(s => s.phaseSharePct.solve)),
        sensitivity: median(list.map(s => s.phaseSharePct.sensitivity)),
        filter: median(list.map(s => s.phaseSharePct.filter)),
        update: median(list.map(s => s.phaseSharePct.update)),
        stress: median(list.map(s => s.phaseSharePct.stress)),
        other: median(list.map(s => s.phaseSharePct.other)),
      },
      pcgItersPerSolve: first.pcgItersPerSolve,
      solveMsPerCaseMedian: median(list.map(s => s.solveMsPerCaseMedian)),
    }
  }

  const setup = {
    wasmInitMs: median(runs.map(r => r.setup.wasmInitMs)),
    presetBuildMs: median(runs.map(r => r.setup.presetBuildMs)),
    solverConstructMs: median(runs.map(r => r.setup.solverConstructMs)),
    firstStepAnalysisInitMs: median(runs.map(r => r.setup.firstStepAnalysisInitMs)),
    ...(runs[0].setup.fineStageTransitionMs !== undefined && {
      fineStageTransitionMs: median(runs.map(r => r.setup.fineStageTransitionMs ?? 0)),
    }),
    ...(runs[0].setup.fineStageAnalysisInitMs !== undefined && {
      fineStageAnalysisInitMs: median(runs.map(r => r.setup.fineStageAnalysisInitMs ?? 0)),
    }),
    ...(runs[0].setup.browserPreviewFineBuildMs !== undefined && {
      browserPreviewFineBuildMs: median(runs.map(r => r.setup.browserPreviewFineBuildMs ?? 0)),
    }),
  }

  const MiB = 1024 * 1024
  const ref = runs[0]
  void summariesAll
  return {
    spec,
    runs,
    medianSummary: {
      cpuLoadPctStarts: runs.map(r => r.cpuLoadPctStart),
      setupTotalMs: setup.wasmInitMs + setup.presetBuildMs + setup.solverConstructMs + setup.firstStepAnalysisInitMs,
      setup,
      wallTotalMs: median(runs.map(r => r.wallTotalMs)),
      overall: mergeStage('all'),
      ...(hasCoarse && { coarse: mergeStage('coarse') }),
      ...(hasFine && { fine: mergeStage('fine') }),
      memory: {
        baselineRssMB: median(runs.map(r => r.memory.baselineRssBytes)) / MiB,
        peakRssMB: median(runs.map(r => r.memory.peakRssBytes)) / MiB,
        peakRssDeltaMB: median(runs.map(r => r.memory.peakRssDeltaBytes)) / MiB,
        peakRssAfterStressOverlayMB: median(runs.map(r => r.memory.peakRssAfterStressOverlayBytes)) / MiB,
        peakHeapUsedMB: median(runs.map(r => r.memory.peakHeapUsedBytes)) / MiB,
        wasmLinearMemoryMB: median(runs.map(r => r.memory.wasmLinearMemoryBytes)) / MiB,
        wasmSolverOwnedMB: median(runs.map(r => r.memory.wasmSolverOwnedBytes)) / MiB,
        stageWasmStats: ref.memory.stageWasmStats,
      },
      stressOverlay: {
        activeStage: ref.stressOverlay.activeStage,
        activeGrid: ref.stressOverlay.activeGrid,
        fineGrid: ref.stressOverlay.fineGrid,
        calculateStressMs: median(runs.map(r => r.stressOverlay.calculateStressMs)),
        stressSummaryMs: median(runs.map(r => r.stressOverlay.stressSummaryMs)),
        solverStressTotalMs: median(runs.map(r => r.stressOverlay.solverStressTotalMs)),
        implicitColdNoStressPreviewMs: median(runs.map(r => r.stressOverlay.implicitColdNoStressPreviewMs)),
        implicitWarmWithStressPreviewMs: median(runs.map(r => r.stressOverlay.implicitWarmWithStressPreviewMs)),
        implicitPreviewDims: ref.stressOverlay.implicitPreviewDims,
        ...(ref.stressOverlay.implicitWarmWithStressFinalMs !== undefined && {
          implicitWarmWithStressFinalMs: median(runs.map(r => r.stressOverlay.implicitWarmWithStressFinalMs ?? 0)),
          implicitFinalDims: ref.stressOverlay.implicitFinalDims,
        }),
        uiDiscardsCoarseStress: ref.stressOverlay.uiDiscardsCoarseStress,
      },
      finalCompliance: ref.finalCompliance,
      finalVolFrac: ref.finalVolFrac,
      finalChange: ref.finalChange,
      converged: ref.converged,
      done: ref.done,
      ...(spec.id === 'droneFrame_studio_full' && { etaAnalysis: analyzeEta(ref, 140, 40) }),
    },
  }
}

function fmt(n: number | undefined, d = 1): string {
  return n === undefined || !Number.isFinite(n) ? '—' : n.toFixed(d)
}

function fmtDur(ms: number): string {
  const s = ms / 1000
  if (s < 60) return `${s.toFixed(1)}s`
  const m = Math.floor(s / 60)
  const rem = s % 60
  return `${m}m ${rem.toFixed(0).padStart(2, '0')}s`
}

type RunMeta = { host: string; cpu: string; cores: number; nodeVersion: string; gitHead: string; generatedAt: string
  threads?: string; dedup?: string; solverThreads?: Record<string, number> }
type SavedResults = { meta: RunMeta; scenarios: Record<string, ScenarioAggregate> }

function renderComparison(lines: string[], name: string, before: SavedResults, aggregates: ScenarioAggregate[]) {
  lines.push(`## 0. Before / After (\`${name}\` → this run)`)
  lines.push('')
  lines.push(`Before: \`${before.meta.gitHead}\` (${before.meta.generatedAt}), engine ${before.meta.threads ?? '1 thread'}` +
    `${before.meta.dedup ? `, dedup ${before.meta.dedup}` : ''}.`)
  lines.push('')
  lines.push('| Scenario | Threads | Median Iter before (ms) | after (ms) | Speedup | Loop wall before | after | Speedup | Peak RSS before (MB) | after (MB) | Compliance before | after | Rel. Δ | VolFrac before / after | Steps before / after |')
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
  const row = (label: string, a: ScenarioAggregate, b: ScenarioAggregate, sa: StageSummary, sb: StageSummary | undefined, full: boolean) => {
    const mb = b.medianSummary, ma = a.medianSummary
    const rel = (ma.finalCompliance - mb.finalCompliance) / mb.finalCompliance
    const threads = a.runs[0].solverThreads ?? 1
    lines.push(`| ${label} | ${threads} | ${fmt(sb?.steadyMedianIterMs, 1)} | ${fmt(sa.steadyMedianIterMs, 1)} | ` +
      `${sb ? fmt(sb.steadyMedianIterMs / sa.steadyMedianIterMs, 2) + '×' : '—'} | ` +
      (full ? `${fmtDur(mb.wallTotalMs)} | ${fmtDur(ma.wallTotalMs)} | ${fmt(mb.wallTotalMs / ma.wallTotalMs, 2)}× | ` : '| | | ') +
      `${fmt(mb.memory.peakRssMB, 0)} | ${fmt(ma.memory.peakRssMB, 0)} | ` +
      (full ? `${mb.finalCompliance.toExponential(6)} | ${ma.finalCompliance.toExponential(6)} | ${rel.toExponential(2)} | ` +
        `${fmt(mb.finalVolFrac * 100, 3)}% / ${fmt(ma.finalVolFrac * 100, 3)}% | ${b.runs[0].totalStepsCompleted} / ${a.runs[0].totalStepsCompleted} |`
        : '| | | | |'))
  }
  for (const a of aggregates) {
    const b = before.scenarios[a.spec.id]
    if (!b) continue
    const ma = a.medianSummary, mb = b.medianSummary
    if (ma.coarse && ma.fine && mb.coarse && mb.fine) {
      row(`${a.spec.id} [coarse]`, a, b, ma.coarse, mb.coarse, false)
      row(`${a.spec.id} [fine]`, a, b, ma.fine, mb.fine, false)
    }
    row(a.spec.id, a, b, ma.overall, mb.overall, true)
  }
  lines.push('')
  lines.push('"Median Iter" is the steady-state median per scenario (whole run). Speedups are before / after. ' +
    'Compliance and VolFrac are the final states of the run (20 iterations, or full convergence).')
  lines.push('')
}

function renderMarkdown(
  meta: RunMeta,
  aggregates: ScenarioAggregate[],
  compare?: { name: string; results: SavedResults },
): string {
  const lines: string[] = []
  lines.push('# TopoStudio 3D Solver Performance')
  lines.push('')
  lines.push(`- **Generated:** ${meta.generatedAt}`)
  lines.push(`- **Git HEAD:** \`${meta.gitHead}\``)
  lines.push(`- **CPU:** ${meta.cpu} (${meta.cores} logical threads)`)
  lines.push(`- **Node:** ${meta.nodeVersion}`)
  const threads = aggregates.map(a => `${a.spec.id}=${a.runs[0].solverThreads ?? 1}`).join(', ')
  lines.push(`- **Engine:** WASM SIMD128, exact 3D Implicit (Skeletal Bionic) worker path; threads \`${meta.threads ?? 'auto'}\` ` +
    `(solver threads available: ${threads}); mirrored load cases \`${meta.dedup ?? 'off'}\``)
  lines.push(`- **Rerun command:** \`node perf/run.mjs --threads=${meta.threads ?? 'auto'} --dedup=${meta.dedup ?? 'off'}\``)
  lines.push('')
  if (compare) renderComparison(lines, compare.name, compare.results, aggregates)

  lines.push('## 1. Scenario Summary (Medians across runs)')
  lines.push('')
  lines.push(
    '| Scenario | Active Grid (Elems) | LCs | Runs (CPU%) | Setup (ms) | Median Iter (ms) | Mean Iter (ms) | Prep % | Solve % | Sens % | Filter % | Update % | Stress % | Other % | PCG iters (med / max) | Peak RSS / WASM (MB) |',
  )
  lines.push(
    '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|',
  )

  const addRow = (name: string, agg: ScenarioAggregate, stage: StageSummary, setupMs: number) => {
    const p = stage.phaseSharePct
    const pcg = stage.pcgItersPerSolve
    const m = agg.medianSummary.memory
    const elems = stage.grid[0] * stage.grid[1] * stage.grid[2]
    const lc = agg.runs[0].loadCaseCount
    const cpus = agg.medianSummary.cpuLoadPctStarts.map(c => `${c}%`).join(',')
    lines.push(
      `| ${name} | ${stage.grid.join('×')} (${elems.toLocaleString('en-US')}) | ${lc} | ${agg.runs.length} (${cpus}) | ` +
        `${fmt(setupMs, 0)} | ${fmt(stage.steadyMedianIterMs, 1)} | ${fmt(stage.steadyMeanIterMs, 1)} | ` +
        `${fmt(p.prepare, 1)}% | ${fmt(p.solve, 1)}% | ${fmt(p.sensitivity, 1)}% | ${fmt(p.filter, 1)}% | ` +
        `${fmt(p.update, 1)}% | ${fmt(p.stress, 1)}% | ${fmt(p.other, 1)}% | ` +
        `${fmt(pcg.median, 1)} / ${pcg.max} | ${fmt(m.peakRssMB, 0)} (Δ${fmt(m.peakRssDeltaMB, 0)}) / ${fmt(m.wasmLinearMemoryMB, 0)} |`,
    )
  }

  for (const agg of aggregates) {
    const ms = agg.medianSummary
    if (agg.spec.id === 'droneFrame_studio_full' && ms.coarse && ms.fine) {
      addRow(`${agg.spec.id} [coarse 1..${ms.coarse.count}]`, agg, ms.coarse, ms.setupTotalMs)
      addRow(
        `${agg.spec.id} [fine ${ms.coarse.count + 1}..${ms.overall.count}]`,
        agg,
        ms.fine,
        (ms.setup.fineStageTransitionMs ?? 0) + (ms.setup.fineStageAnalysisInitMs ?? 0),
      )
    } else {
      addRow(agg.spec.id, agg, ms.overall, ms.setupTotalMs)
    }
  }
  lines.push('')

  lines.push('## 2. Setup Breakdown & Multigrid Hierarchy')
  lines.push('')
  lines.push(
    '| Scenario | WASM init (ms) | Preset/Voxel (ms) | Solver ctor (ms) | 1st-step MG build (ms) | Fine Transition + MG (ms) | Browser Preview Fine Simp3D (ms) | MG Levels / Coarsest DOFs / Galerkin |',
  )
  lines.push('|---|---:|---:|---:|---:|---:|---:|---|')
  for (const agg of aggregates) {
    const s = agg.medianSummary.setup
    const fineTrans =
      s.fineStageTransitionMs !== undefined
        ? `${fmt(s.fineStageTransitionMs, 0)} + ${fmt(s.fineStageAnalysisInitMs, 0)}`
        : '—'
    const mgDesc = Object.entries(agg.medianSummary.memory.stageWasmStats)
      .map(([g, st]) => `${g}: L=${st.mgLevels}, coarseDOF=${st.coarsestDofs}, gal=${st.galerkin}`)
      .join('; ')
    lines.push(
      `| ${agg.spec.id} | ${fmt(s.wasmInitMs, 1)} | ${fmt(s.presetBuildMs, 1)} | ${fmt(s.solverConstructMs, 1)} | ` +
        `${fmt(s.firstStepAnalysisInitMs, 1)} | ${fineTrans} | ${fmt(s.browserPreviewFineBuildMs, 1)} | ${mgDesc} |`,
    )
  }
  lines.push('')

  lines.push('## 3. Stress-Overlay Timings')
  lines.push('')
  lines.push(
    '| Scenario | Active Grid | `calculateStress` (ms) | `stressSummary` (ms) | Solver Stress Total (ms) | Implicit SDF Cold (ms) | Implicit SDF Warm +Stress 2× (ms) | Implicit SDF Final +Stress (ms) | UI Drops Coarse Stress? |',
  )
  lines.push('|---|---|---:|---:|---:|---:|---:|---:|---|')
  for (const agg of aggregates) {
    const st = agg.medianSummary.stressOverlay
    const finalCol =
      st.implicitWarmWithStressFinalMs !== undefined
        ? `${fmt(st.implicitWarmWithStressFinalMs, 1)} (${st.implicitFinalDims?.join('×')})`
        : '— (stays 2×)'
    lines.push(
      `| ${agg.spec.id} | ${st.activeGrid.join('×')} (${st.activeStage}) | ${fmt(st.calculateStressMs, 1)} | ` +
        `${fmt(st.stressSummaryMs, 1)} | ${fmt(st.solverStressTotalMs, 1)} | ${fmt(st.implicitColdNoStressPreviewMs, 1)} | ` +
        `${fmt(st.implicitWarmWithStressPreviewMs, 1)} (${st.implicitPreviewDims.join('×')}) | ${finalCol} | ` +
        `${st.uiDiscardsCoarseStress ? 'YES' : 'no'} |`,
    )
  }
  lines.push('')

  const fullAgg = aggregates.find(a => a.spec.id === 'droneFrame_studio_full')
  if (fullAgg?.medianSummary.etaAnalysis) {
    const eta = fullAgg.medianSummary.etaAnalysis
    lines.push('## 4. Drone Studio Full-Convergence Run & ETA Accuracy')
    lines.push('')
    lines.push(`- **Completed iterations:** ${eta.totalIterations} (converged: ${eta.converged})`)
    lines.push(`- **Total solve wall time:** ${fmtDur(eta.totalSolveWallMs)} (${fmt(eta.totalSolveWallMs, 0)} ms)`)
    lines.push(
      `- **Final compliance / volFrac / change:** ${fullAgg.medianSummary.finalCompliance.toExponential(4)} / ` +
        `${fmt(fullAgg.medianSummary.finalVolFrac * 100, 2)}% / ${fmt(fullAgg.medianSummary.finalChange, 5)}`,
    )
    lines.push(
      `- **Actual Fine/Coarse mean iteration time ratio:** **${fmt(eta.coarseToFineActualRatio, 2)}×** ` +
        `(UI \`estimateEtaMs\` assumes \`fineRatio = ${fmt(eta.fineRatioAssumedByUi, 2)}×\`)`,
    )
    lines.push('')
    lines.push('| Iter | Stage | Iter Time (ms) | EMA (ms) | UI `estimateEtaMs` | Actual Remaining | Est / Actual |')
    lines.push('|---:|---|---:|---:|---:|---:|---:|')
    for (const pt of eta.samples) {
      lines.push(
        `| ${pt.iteration} | ${pt.stage} | ${fmt(pt.iterMs, 0)} | ${fmt(pt.emaMs, 0)} | ` +
          `${fmtDur(pt.estimatedEtaMs)} | ${fmtDur(pt.actualRemainingMs)} | ${fmt(pt.ratioEstToActual, 2)}× |`,
      )
    }
    lines.push('')
  }

  lines.push('## 5. Final State per Scenario')
  lines.push('')
  lines.push('| Scenario | Steps | Total Loop Wall | Compliance | VolFrac | Change | Done / Converged |')
  lines.push('|---|---:|---:|---:|---:|---:|---|')
  for (const agg of aggregates) {
    const m = agg.medianSummary
    lines.push(
      `| ${agg.spec.id} | ${agg.runs[0].totalStepsCompleted} | ${fmtDur(m.wallTotalMs)} | ` +
        `${m.finalCompliance.toExponential(4)} | ${fmt(m.finalVolFrac * 100, 2)}% | ${fmt(m.finalChange, 5)} | ` +
        `${m.done} / ${m.converged} |`,
    )
  }
  lines.push('')

  return lines.join('\n')
}

export async function runBenchmarkSuite(options: {
  scenarioFilter?: string[]
  runsOverride?: number
  skipFull?: boolean
  /** 'auto' (default) or a solver thread count; '1' is the sequential path. */
  threads?: string
  /** Mirrored load-case dedup: 'on' or 'off' (default: the product default). */
  dedup?: string
  /** Output file stem under perf/results (default 'latest'). */
  name?: string
  /** Stem of earlier results for a before/after table (default 'baseline' when present). */
  compare?: string
}) {
  const threads = options.threads ?? 'auto'
  const dedup = options.dedup ?? (defaultMirrorLoadCases3D ? 'on' : 'off')
  const name = options.name ?? 'latest'
  if (!/^[\w.-]+$/.test(name)) throw new Error(`Invalid --name: ${name}`)
  const repoRoot = process.cwd()
  const resultsDir = path.join(repoRoot, 'perf', 'results')
  mkdirSync(resultsDir, { recursive: true })

  const selected = SCENARIOS.filter(s => {
    if (options.skipFull && s.id === 'droneFrame_studio_full') return false
    if (options.scenarioFilter?.length) return options.scenarioFilter.includes(s.id)
    return true
  })

  if (!selected.length) {
    throw new Error(`No scenarios matched filter: ${JSON.stringify(options.scenarioFilter)}`)
  }

  let gitHead = 'unknown'
  try {
    gitHead = execFileSync('git', ['rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).trim()
  } catch {
    // ignore
  }

  const aggregates: ScenarioAggregate[] = []
  const runScript = path.join(repoRoot, 'perf', 'run.mjs')

  for (const spec of selected) {
    const runCount = options.runsOverride ?? spec.runs
    const runs: SingleRunResult[] = []
    console.log(`\n=== Scenario: ${spec.id} (${spec.label}) [${runCount} run(s)] ===`)
    for (let r = 0; r < runCount; r++) {
      const cpuLoad = await waitForCpuHygiene()
      console.log(`  Run ${r + 1}/${runCount} starting (CPU load: ${cpuLoad}%)...`)
      const tmpOut = path.join(resultsDir, `.tmp_${spec.id}_run${r}.json`)
      try {
        execFileSync(
          process.execPath,
          [
            runScript,
            '--single',
            spec.id,
            '--run-index',
            String(r),
            '--cpu-load',
            String(cpuLoad),
            '--out',
            tmpOut,
            `--threads=${threads}`,
            `--dedup=${dedup}`,
          ],
          { stdio: 'inherit', cwd: repoRoot },
        )
        const data = JSON.parse(readFileSync(tmpOut, 'utf8')) as SingleRunResult
        runs.push(data)
        const summ = summarizeIterations(data.iterations, 'all')
        console.log(
          `  Run ${r + 1}/${runCount} done: total=${fmtDur(data.wallTotalMs)}, ` +
            `steadyMed=${fmt(summ.steadyMedianIterMs, 1)} ms, ` +
            `pcgMed=${fmt(summ.pcgItersPerSolve.median, 1)}, ` +
            `peakRSS=${fmt(data.memory.peakRssBytes / (1024 * 1024), 0)} MB, ` +
            `wasmMem=${fmt(data.memory.wasmLinearMemoryBytes / (1024 * 1024), 0)} MB`,
        )
      } finally {
        try {
          unlinkSync(tmpOut)
        } catch {
          // ignore
        }
      }
    }
    aggregates.push(aggregateScenario(spec, runs))
  }

  const meta = {
    host: os.hostname(),
    cpu: os.cpus()[0]?.model ?? 'unknown',
    cores: os.cpus().length,
    nodeVersion: process.version,
    gitHead,
    generatedAt: new Date().toISOString(),
    threads,
    dedup,
  }

  const jsonPath = path.join(resultsDir, `${name}.json`)
  const mdPath = path.join(resultsDir, `${name}.md`)
  const payload = {
    meta,
    scenarios: Object.fromEntries(aggregates.map(a => [a.spec.id, a])),
  }
  const compareName = options.compare ?? 'baseline'
  let compare: { name: string; results: SavedResults } | undefined
  try {
    if (compareName !== name) compare = { name: compareName, results: JSON.parse(readFileSync(path.join(resultsDir, `${compareName}.json`), 'utf8')) }
  } catch {
    if (options.compare) throw new Error(`Cannot read perf/results/${compareName}.json`)
  }

  writeFileSync(jsonPath, JSON.stringify(payload, null, 2), 'utf8')
  writeFileSync(mdPath, renderMarkdown(meta, aggregates, compare), 'utf8')
  console.log(`\nWrote ${jsonPath}`)
  console.log(`Wrote ${mdPath}`)
}
