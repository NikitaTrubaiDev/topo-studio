/// <reference lib="webworker" />

import { generateAdaptiveMesh3D, transferAdaptiveDensity3D } from '../solver3d/adaptiveMesh3d'
import { preflightAdaptiveSolver3D } from '../solver3d/unstructuredTet4'
import { continueSimp3D, Simp3D, validateProblem3D } from '../solver3d/simp3d'
import { createSequencedSimp3D, SequencedSimp3D } from '../solver3d/sequencing3d'
import { initialLevelSet3D, LevelSet3D, levelSetRampIterations3D, type LevelSetSettings3D } from '../solver3d/levelSet3d'
import { boundaryMaterialTargets3D, effectiveBrickMasks3D } from '../solver3d/loads3d'
import { overhangStatus3D } from '../solver3d/overhang3d'
import { elementCount, ProblemError3D, type SimpProblem3D } from '../solver3d/types3d'
import { loadWasmBackend3D, type SolverEngine3D, type WasmBackend3D } from '../solver3d/wasmBackend'
import { verifyDesign3D } from '../solver3d/verify3d'
import { defaultMirrorLoadCases3D, enableParallelSolves3D } from '../solver3d/parallel3d'
import type { Preview3D, TimedSnapshot3D, WorkerCommand3D, WorkerEvent3D } from './protocol3d'

const scope = self as unknown as DedicatedWorkerGlobalScope
let problem: SimpProblem3D | undefined
let solver: Simp3D | SequencedSimp3D | LevelSet3D | undefined
/** Fine-grid solver a sequenced preview built; Start reuses it when the coarse stage falls back. */
let previewFine: Simp3D | undefined
let timer: ReturnType<typeof setTimeout> | undefined
let running = false
let finished = false
let engineRequest = 0
let backend: WasmBackend3D | undefined
let previewNeedsProjection = false
let levelSetSettings: LevelSetSettings3D | undefined
let latest: Pick<TimedSnapshot3D, 'density' | 'vonMises' | 'iteration'> | undefined
let verificationDensity: Float64Array | undefined
let displayRun = false

function send(event: WorkerEvent3D, transfer: Transferable[] = []) {
  scope.postMessage(event, transfer)
}

function stop() {
  clearTimeout(timer)
  timer = undefined
  running = false
}

function reset() {
  stop()
  engineRequest++
  const previous = solver
  backend = undefined
  previewNeedsProjection = false
  levelSetSettings = undefined
  solver = undefined
  previewFine = undefined
  problem = undefined
  finished = false
  latest = undefined
  verificationDensity = undefined
  displayRun = false
  previous?.setBackend()
}

async function selectEngine(engine: SolverEngine3D) {
  const request = ++engineRequest
  const next = engine === 'wasm' && !previewNeedsProjection ? backend ?? await loadWasmBackend3D() : undefined
  if (request !== engineRequest) return
  if (next && next !== backend) {
    next.mirrorLoadCases = defaultMirrorLoadCases3D
    // Helper threads attach in the background; until then (or without cross-origin isolation) solves stay sequential.
    if (typeof WorkerGlobalScope !== 'undefined') void enableParallelSolves3D(next)
  }
  backend = next
  solver?.setBackend(backend)
  send({ type: 'engine', engine: solver?.engine ?? (backend ? 'wasm' : 'js') })
}

function reportEngineFallback(next: NonNullable<typeof solver>) {
  if (backend && next.engine === 'js') {
    backend = undefined
    next.setBackend()
    send({ type: 'engine', engine: 'js' })
  }
}

function report(error: unknown, recoverable = false, requestId?: number) {
  if (!recoverable) reset()
  const recovery = { ...(recoverable && { recoverable }), ...(requestId !== undefined && { requestId }) }
  if (error instanceof ProblemError3D) {
    const { code, relativeResidual } = error
    send({ type: 'error', issue: code, ...recovery, ...(relativeResidual !== undefined && { relativeResidual }) })
  } else send({ type: 'error', issue: 'workerError', ...recovery })
}

function levelSetProblem(next: SimpProblem3D) {
  const { overhang: _overhang, ...params } = next.params
  return { ...next, params }
}

function preview(requestId: number, next: SimpProblem3D, engine?: SolverEngine3D, levelSet?: LevelSetSettings3D) {
  reset()
  levelSetSettings = levelSet
  if (levelSet) next = levelSetProblem(next)
  problem = next
  const { grid, params, passive, elementType = 'hex8' } = next
  let event: Preview3D
  try {
    if (levelSet) {
      const organic = new LevelSet3D(next, levelSet)
      solver = organic
      event = { type: 'preview', requestId, phi: organic.initialPhi(), density: organic.initialDensity(), passive: organic.passiveMasks }
    } else if (elementType === 'adaptiveTet4') {
      if (params.sequencing || params.overhang !== undefined) throw new ProblemError3D('settings3dError')
      const mesh = generateAdaptiveMesh3D(next)
      problem = { ...next, mesh }
      try {
        solver = new Simp3D(problem)
        event = { type: 'preview', requestId, mesh, density: solver.initialDensity(), passive: solver.passiveMasks }
      } catch (error) {
        const masks = effectiveBrickMasks3D(next)
        const density = Float64Array.from(mesh.bricks, e => masks.voidMask[e] ? 0 : masks.solid[e] ? 1 : params.volFrac)
        event = { type: 'preview', requestId, mesh, density, passive: { solid: masks.solid, void: masks.voidMask },
          issue: error instanceof ProblemError3D ? error.code : 'workerError' }
      }
    } else if (params.overhang !== undefined || passive?.solid?.some(Boolean) || boundaryMaterialTargets3D(next).length) {
      const fine = new Simp3D(params.sequencing ? { ...next, params: { ...params, sequencing: undefined } } : next)
      if (params.sequencing) previewFine = fine
      else solver = fine
      const density = fine.initialDensity()
      event = { type: 'preview', requestId, density, passive: fine.passiveMasks,
        ...(params.overhang && { overhang: overhangStatus3D(grid, density, params.overhang, 0.5, fine.passiveMasks) }) }
    } else {
      // With zero prescribed solids, the exact initial field is constant on all allowed elements.
      const setup = validateProblem3D(next)
      previewNeedsProjection = setup.directions.size > 0
      const value = params.volFrac * elementCount(grid) / setup.allowed
      event = { type: 'preview', requestId, density: Float64Array.from(setup.voidMask, mask => mask ? 0 : value), passive: setup.brickMasks }
    }
  } catch (error) {
    reset()
    const issue = error instanceof ProblemError3D ? error.code : 'workerError'
    const masks = issue === 'volume3dError' ? effectiveBrickMasks3D(next) : undefined
    const fallbackPassive = masks ? { solid: masks.solid, void: masks.voidMask } : passive
    const perBrick = elementType === 'tet4' ? 5 : 1
    const density = Float64Array.from({ length: elementCount(grid, elementType) }, (_, e) => {
      const brick = Math.floor(e / perBrick)
      return fallbackPassive?.void?.[brick] ? 0 : fallbackPassive?.solid?.[brick] ? 1 : params.volFrac
    })
    const phi = levelSet && initialLevelSet3D(grid, fallbackPassive)
    event = { type: 'preview', requestId, density: phi ? phi.map(value => Number(value > 0)) : density,
      ...(phi && { phi }), passive: fallbackPassive, issue }
  }
  send(event, [event.density.buffer, ...(event.phi ? [event.phi.buffer] : [])])
  if (engine) void selectEngine(engine)
}

function capture(requestId: number) {
  if (solver instanceof LevelSet3D) {
    send({ type: 'captured', requestId, solver: { kind: 'levelSet', ...solver.resumeState() } })
    return
  }
  const state = solver?.continuationState()
  send({ type: 'captured', requestId, solver: state && solver
    ? { kind: 'simp', ...state, maxIter: solver.problem.params.maxIter } : undefined })
}

function restore({ requestId, frame, solver: saved, mesh, runStress, phi }: Extract<WorkerCommand3D, { type: 'restore' }>) {
  stop()
  if (!problem) throw new ProblemError3D('settings3dError')
  const target = mesh ? { ...problem, mesh } : problem
  const elements = target.mesh?.stats.elements ?? elementCount(target.grid, target.elementType)
  if (frame.density.length !== elements || (frame.vonMises.length !== 0 && frame.vonMises.length !== elements) ||
    (saved?.kind === 'simp' && saved.design.length !== elements)) throw new ProblemError3D('settings3dError')

  let next: Simp3D | LevelSet3D
  if (levelSetSettings) {
    const resume = saved?.kind === 'levelSet' ? saved : phi && { phi, iteration: frame.iteration }
    if (!resume || saved?.kind === 'simp') throw new ProblemError3D('settings3dError')
    next = new LevelSet3D(target, levelSetSettings, backend, resume)
  } else {
    if (saved?.kind === 'levelSet') throw new ProblemError3D('settings3dError')
    const params = { ...target.params, sequencing: undefined, maxIter: Math.max(target.params.maxIter, saved?.maxIter ?? 0) }
    if (runStress) params.stressConstraint = runStress.maxStressMPa === undefined ? undefined
      : { ...params.stressConstraint, maxStressMPa: runStress.maxStressMPa }
    next = new Simp3D({ ...target, params }, saved ? { ...saved, preserveDesign: true }
      : { design: frame.density, iteration: frame.iteration }, undefined, backend)
  }

  solver?.setBackend()
  solver = next
  previewFine = undefined
  problem = next.problem
  verificationDensity = frame.density.slice()
  latest = target.mesh ? { iteration: frame.iteration, density: verificationDensity, vonMises: frame.vonMises.slice() } : undefined
  finished = frame.done
  reportEngineFallback(next)
  send({ type: 'restored', requestId, engine: next.engine })
}

function ensureSolver() {
  if (!solver && problem) {
    // A coarse stage that cannot carry the fine boundary falls back to a plain fine-grid run.
    solver = problem.params.sequencing ? createSequencedSimp3D(problem, backend, previewFine)
      : new Simp3D(problem, undefined, undefined, backend)
    previewFine = undefined
    problem = solver.problem
  }
  return solver
}

function snapshotBuffers(snapshot: TimedSnapshot3D) {
  return [snapshot.density.buffer, snapshot.vonMises.buffer, ...snapshot.displacements.map(u => u.buffer),
    ...(snapshot.phi ? [snapshot.phi.buffer] : [])]
}

function refine(threshold?: number) {
  const previous = solver?.problem.mesh
  if (!previous || !(solver instanceof Simp3D)) return
  stop()
  displayLatest()
  if (!latest) return
  // Settings-only capture fallback can leave a valid adaptive display without stress.
  if (!latest.vonMises.length) latest = solver.step(false, true)
  const mesh = generateAdaptiveMesh3D(solver.problem, { mesh: previous, density: latest.density, vonMises: latest.vonMises, threshold })
  if (mesh === previous) {
    send({ type: finished ? 'done' : 'paused' })
    return
  }
  const start = performance.now()
  const plan = preflightAdaptiveSolver3D(solver.problem, mesh, solver.adaptiveBytes)
  const design = transferAdaptiveDensity3D(mesh, previous, solver.designDensity)
  const next = new Simp3D({ ...solver.problem, mesh }, solver.continuationState(design, false), plan)
  let snapshot: TimedSnapshot3D
  try {
    next.setBackend(backend)
    snapshot = { ...next.step(false), done: latest.iteration >= next.problem.params.maxIter, iterMs: performance.now() - start }
  } catch (error) {
    next.setBackend()
    throw error
  }
  solver.setBackend()
  solver = next
  problem = next.problem
  latest = { iteration: snapshot.iteration, density: snapshot.density.slice(), vonMises: snapshot.vonMises.slice() }
  verificationDensity = latest.density
  finished = snapshot.done
  reportEngineFallback(next)
  send({ type: 'refined', mesh, snapshot }, snapshotBuffers(snapshot))
}

/** Continue the current SIMP run in place (stress continuation). The previous run stays intact on failure. */
function continueRun(command: Extract<WorkerCommand3D, { type: 'continue' }>) {
  if (running || !solver || solver instanceof LevelSet3D) throw new ProblemError3D('settings3dError')
  const options = { stressConstraint: command.stressConstraint, extraIterations: command.extraIterations }
  const start = performance.now()
  let next: Simp3D | SequencedSimp3D, snapshot
  if (solver instanceof SequencedSimp3D) {
    snapshot = solver.continueWith(options)
    if (!snapshot) throw new ProblemError3D('settings3dError')
    next = solver
  } else {
    const fresh = continueSimp3D(solver, options, backend)
    try {
      snapshot = fresh.step(false, true)
    } catch (error) {
      fresh.setBackend()
      throw error
    }
    solver.setBackend()
    next = solver = fresh
  }
  problem = next.problem
  finished = false
  latest = undefined
  reportEngineFallback(next)
  // The status frame alone answers: a 'paused' event would race a 'start' the UI sends right behind 'continue'.
  publishFrame({ ...snapshot, done: false, iterMs: performance.now() - start })
}

function publishFrame(snapshot: TimedSnapshot3D) {
  verificationDensity = snapshot.density.slice()
  if (solver?.problem.mesh && snapshot.vonMises.length) {
    latest = { iteration: snapshot.iteration, density: verificationDensity, vonMises: snapshot.vonMises.slice() }
  }
  send({ type: 'frame', snapshot }, snapshotBuffers(snapshot))
}

function displayLatest() {
  if (solver instanceof LevelSet3D) return
  const start = performance.now()
  const snapshot = solver?.displayFrame()
  if (snapshot) publishFrame({ ...snapshot, iterMs: performance.now() - start })
}

function iterate() {
  timer = undefined
  if (!solver || finished) return
  try {
    const start = performance.now()
    const display = !running || displayRun
    const next = solver instanceof Simp3D ? solver.step(true, display)
      : solver instanceof SequencedSimp3D ? solver.step(display) : solver.step()
    const snapshot: TimedSnapshot3D = { ...next, iterMs: performance.now() - start }
    reportEngineFallback(solver)
    finished = snapshot.done
    publishFrame(snapshot)
    if (finished) stop()
    else if (running) {
      const ramping = snapshot.phi && snapshot.iteration < levelSetRampIterations3D
      timer = setTimeout(iterate, ramping ? Math.max(0, 100 - snapshot.iterMs) : 0)
    }
    else send({ type: 'paused' })
  } catch (error) {
    report(error)
  }
}

scope.onmessage = ({ data }: MessageEvent<WorkerCommand3D>) => {
  try {
    switch (data.type) {
      case 'preview':
        preview(data.requestId, data.problem, data.engine, data.levelSet)
        break
      case 'engine':
        void selectEngine(data.engine)
        break
      case 'init':
        reset()
        levelSetSettings = data.levelSet
        problem = data.levelSet ? levelSetProblem(data.problem) : data.problem
        if (data.levelSet) solver = new LevelSet3D(problem, data.levelSet)
        else ensureSolver()
        break
      case 'capture':
        capture(data.requestId)
        break
      case 'restore':
        restore(data)
        break
      case 'start':
        if (data.display !== undefined) displayRun = data.display
        if (data.display) displayLatest()
        if (!running && !finished && ensureSolver()) {
          running = true
          timer = setTimeout(iterate, 0)
        }
        break
      case 'pause':
        stop()
        displayLatest()
        if (!finished) send({ type: 'paused' })
        break
      case 'step':
        if (finished) send({ type: 'done' })
        else if (running && data.display) displayLatest()
        else if (!running) {
          if (ensureSolver()) iterate()
          else send({ type: 'paused' })
        }
        break
      case 'refine':
        refine(data.threshold)
        break
      case 'verify': {
        if (!solver || !verificationDensity) throw new ProblemError3D('settings3dError')
        const active = solver instanceof SequencedSimp3D ? solver.activeProblem : solver.problem
        const result = verifyDesign3D(active, verificationDensity, data.threshold, backend)
        send({ type: 'verified', requestId: data.requestId, result }, [result.density.buffer, result.vonMises.buffer])
        break
      }
      case 'continue':
        continueRun(data)
        break
      case 'reset':
        reset()
        break
    }
  } catch (error) {
    const scoped = data.type === 'verify' || data.type === 'restore' || data.type === 'capture'
    report(error, scoped || data.type === 'refine' || data.type === 'continue', scoped ? data.requestId : undefined)
    if ((data.type === 'refine' || data.type === 'continue') && finished) send({ type: 'done' })
  }
}
