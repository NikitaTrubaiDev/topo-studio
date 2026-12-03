// @vitest-environment happy-dom

import { readdirSync, readFileSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import type { TimedSnapshot3D, WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import { LanguageContext } from '../../i18n'
import { dictionaries, languages, type Language, type Message } from '../../i18n/dictionaries'
import { elementCount, type StressConstraintStatus3D } from '../../solver3d/types3d'
import type { VerificationResult3D } from '../../solver3d/verify3d'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import Workbench3D from '../Workbench3D'

vi.mock('../Viewport3D', async importOriginal => ({
  ...await importOriginal<typeof import('../Viewport3D')>(),
  Viewport3D: () => null,
}))

class ManualWorker {
  static instances: ManualWorker[] = []
  onmessage?: (event: { data: WorkerEvent3D }) => void
  postMessage = vi.fn<(command: WorkerCommand3D) => void>()
  terminate = vi.fn()
  constructor() { ManualWorker.instances.push(this) }
}

let mount: HTMLDivElement
let root: ReturnType<typeof createRoot>

beforeEach(() => {
  ManualWorker.instances = []
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('Worker', ManualWorker)
  mount = document.body.appendChild(document.createElement('div'))
  root = createRoot(mount)
})

afterEach(() => {
  act(() => root.unmount())
  mount.remove()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

const render = (Workbench: typeof Workbench3D, language: Language = 'en') => act(() => root.render(
  <LanguageContext.Provider value={language}><Workbench active header={transport => transport} /></LanguageContext.Provider>))
const button = (label: string, scope: ParentNode = mount) =>
  Array.from(scope.querySelectorAll('button')).find(item => item.textContent?.includes(label))!
const receive = (worker: ManualWorker, data: WorkerEvent3D) => act(() => worker.onmessage?.({ data }))
const statusText = () => mount.querySelector('.status')?.textContent
const stressStatus = () => mount.querySelector<HTMLElement>('.stress-status-3d')
const toggle = (id = 'stress-limit-3d') => {
  acknowledgePreview3D(solverWorkers().at(-1)!)
  act(() => mount.querySelector<HTMLInputElement>(`#${id}-toggle`)!.click())
}
const continueButton = (id = 'stress-limit-3d') => mount.querySelector<HTMLButtonElement>(`#${id}-continue`)
const commands = (worker: ManualWorker) => worker.postMessage.mock.calls.map(([command]) => command)

// Surface workers share the Worker stub: a solver worker is one whose first command is a preview.
const solverWorkers = () => ManualWorker.instances.filter(worker => worker.postMessage.mock.calls[0]?.[0].type === 'preview')

function previewCommand(worker = solverWorkers().at(-1)!) {
  const command = latestPreviewCommand3D(worker)
  if (!command) throw new Error('Expected preview command')
  return command
}

function prepareSolver() {
  const worker = solverWorkers().at(-1)!
  const { requestId, problem } = previewCommand(worker)
  const count = elementCount(problem.grid)
  receive(worker, { type: 'preview', requestId, density: new Float64Array(count).fill(0.4) })
  receive(worker, { type: 'engine', engine: 'wasm' })
  return { worker, count, problem }
}

function snapshot(count: number, iteration: number, extra: Partial<TimedSnapshot3D> = {}, lite = false): TimedSnapshot3D {
  return {
    iteration, density: new Float64Array(count).fill(0.4), vonMises: lite ? new Float64Array(0) : new Float64Array(count).fill(1),
    displacements: [], compliance: 12, volFrac: 0.4, change: 0.01, maxVonMises: lite ? 0 : 120, p95VonMises: lite ? 0 : 80,
    done: false, iterMs: 5,
    metrics: { mass: 4, initialMass: 10, saved: 60, maxDeflection: 0.2,
      ...(!lite && { safetyFactor: 2.96, p95SafetyFactor: 4.4, interiorMaxVonMises: 90, interiorSafetyFactor: 3.94 }) },
    ...extra,
  }
}

const status = (fields: Partial<StressConstraintStatus3D>): StressConstraintStatus3D => ({
  active: true, coverage: 24, peakMPa: 250, pNormMPa: 200, limitMPa: 237, satisfied: false, ...fields,
})

it('shows the live stress-limit phase and the relaxed peak against σ_allow, kept across lite frames', () => {
  render(Workbench3D)
  toggle()
  const { worker, count } = prepareSolver()
  vi.useFakeTimers()
  act(() => button('Play').click())
  expect(stressStatus()).toBeNull()
  receive(worker, { type: 'frame', snapshot: snapshot(count, 3, { stressConstraint: status({ active: false, peakMPa: 312.4 }) }) })
  act(() => vi.advanceTimersByTime(66))
  expect(stressStatus()?.dataset.stressStatus).toBe('warmup')
  expect(stressStatus()?.textContent).toContain('Compliance warm-up')
  expect(stressStatus()?.textContent).toContain('Interior relaxed peak · 312.4 / σallow 237 MPa')
  // Lite frames defer the measurement: keep the last status instead of blanking it.
  receive(worker, { type: 'frame', snapshot: snapshot(count, 4, {}, true) })
  act(() => vi.advanceTimersByTime(66))
  expect(stressStatus()?.dataset.stressStatus).toBe('warmup')

  receive(worker, { type: 'frame', snapshot: snapshot(count, 60, { stressConstraint: status({ peakMPa: 260, subproblemConverged: false }) }) })
  act(() => vi.advanceTimersByTime(66))
  expect(stressStatus()?.classList.contains('notMet')).toBe(true)
  expect(stressStatus()?.textContent).toContain('Stress limit not yet met')
  expect(stressStatus()?.textContent).toContain('260 / σallow 237 MPa')
  expect(stressStatus()?.textContent).toContain('MMA dual subproblem did not converge')
  receive(worker, { type: 'frame', snapshot: snapshot(count, 61, { stressConstraint: status({ peakMPa: 260, subproblemConverged: true }) }) })
  act(() => vi.advanceTimersByTime(66))
  expect(stressStatus()?.textContent).not.toContain('MMA dual')

  receive(worker, { type: 'frame', snapshot: snapshot(count, 80, { stressConstraint: status({ peakMPa: 236.2, satisfied: true }) }) })
  act(() => vi.advanceTimersByTime(66))
  expect(stressStatus()?.classList.contains('satisfied')).toBe(true)
  expect(stressStatus()?.textContent).toContain('Stress limit satisfied')
  expect(stressStatus()?.textContent).toContain('236.2 / σallow 237 MPa')

  receive(worker, { type: 'frame', snapshot: snapshot(count, 81, { stressConstraint: status({ active: false, coverage: 0, peakMPa: 0 }) }) })
  act(() => vi.advanceTimersByTime(66))
  expect(stressStatus()?.dataset.stressStatus).toBe('unavailable')
  expect(stressStatus()?.textContent).toContain('Stress limit unavailable (coarse grid)')
  expect(stressStatus()?.querySelector('.stress-status-peak-3d')).toBeNull()
})

it('labels a budget-exhausted run "Iteration limit reached" and only a converged run "Converged"', () => {
  render(Workbench3D)
  toggle()
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 100, { done: true, converged: false,
    stressConstraint: status({ peakMPa: 320 }) }) })
  expect(statusText()).toContain('Iteration limit reached')
  expect(statusText()).not.toContain('Converged')
  expect(mount.querySelector('.status')?.classList.contains('status-budget')).toBe(true)
  expect(stressStatus()?.textContent).toContain('Stress limit not yet met')
  act(() => button('Reset').click())
  const next = prepareSolver()
  act(() => button('Play').click())
  receive(next.worker, { type: 'frame', snapshot: snapshot(next.count, 42, { done: true, converged: true,
    stressConstraint: status({ peakMPa: 230, satisfied: true }) }) })
  expect(statusText()).toContain('Converged')
  expect(mount.querySelector('.status')?.classList.contains('status-budget')).toBe(false)
})

it('suggests Heaviside when the FEM stress limit runs without projection', () => {
  render(Workbench3D)
  const hint = () => mount.querySelector('.stress-heaviside-hint-3d')
  expect(hint()).toBeNull()
  toggle()
  expect(hint()?.textContent).toBe(dictionaries.en.stressHeavisideHint3d)
  const heaviside = Array.from(mount.querySelectorAll('label')).find(label => label.textContent === dictionaries.en.heaviside)!
  acknowledgePreview3D(solverWorkers().at(-1)!)
  act(() => heaviside.querySelector('input')!.click())
  expect(previewCommand().problem.params.heaviside).toBe(true)
  expect(hint()).toBeNull()
  // Skeletal runs always project.
  act(() => root.unmount())
  root = createRoot(mount)
  render(ImplicitWorkbench3D)
  toggle('implicit-stress-limit-3d')
  expect(hint()).toBeNull()
})

it('continues a finished compliance design in place with the stress limit instead of restarting it', () => {
  render(Workbench3D)
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 100, { done: true, converged: false }) })
  expect(statusText()).toContain('Iteration limit reached')
  const workers = solverWorkers().length
  toggle()
  // No restart: same worker, same frame, the problem keeps the run's settings until the user chooses.
  expect(solverWorkers()).toHaveLength(workers)
  expect(statusText()).toContain('Iteration limit reached')
  expect(mount.querySelector('.stress-continue-3d')?.textContent).toContain(dictionaries.en.stressPending3d)
  expect(continueButton()?.textContent).toBe('Continue with stress limit')
  expect(continueButton()?.disabled).toBe(false)
  // σ_allow is not shown before the solver runs with it.
  expect(mount.querySelector('.interior-stress')?.textContent).not.toContain('σ')

  act(() => continueButton()!.click())
  expect(commands(worker).slice(-2)).toEqual([
    { type: 'continue', stressConstraint: { maxStressMPa: 237 }, extraIterations: 80 }, { type: 'start' }])
  expect(statusText()).toContain('Running')
  expect(continueButton()).toBeNull()
  // The worker answers 'continue' with a status frame only, then runs: the run stays "Running".
  receive(worker, { type: 'frame', snapshot: snapshot(count, 100, { stressConstraint: status({ peakMPa: 300 }) }) })
  vi.useFakeTimers()
  receive(worker, { type: 'frame', snapshot: snapshot(count, 101, { stressConstraint: status({ peakMPa: 280 }) }) })
  act(() => vi.advanceTimersByTime(66))
  expect(statusText()).toContain('Running')
  expect(solverWorkers()).toHaveLength(workers)
  expect(stressStatus()?.textContent).toContain('280 / σallow 237 MPa')
  expect(mount.querySelector('.interior-stress')?.textContent).toContain('σallow 237 MPa')
  act(() => button('Pause').click())
  receive(worker, { type: 'paused' })

  // A new value on the paused continuation is offered again; Step continues and steps it.
  const field = mount.querySelector<HTMLInputElement>('#stress-limit-3d-mpa')!
  act(() => { field.focus(); field.value = '200'; field.blur() })
  expect(solverWorkers()).toHaveLength(workers)
  expect(continueButton()).not.toBeNull()
  act(() => button('Step').click())
  expect(commands(worker).slice(-2)).toEqual([
    { type: 'continue', stressConstraint: { maxStressMPa: 200 }, extraIterations: 80 }, { type: 'step' }])
  receive(worker, { type: 'frame', snapshot: snapshot(count, 102, { stressConstraint: status({ peakMPa: 270, limitMPa: 200 }) }) })
  receive(worker, { type: 'paused' })
  expect(continueButton()).toBeNull()
  // Switching the limit off offers to continue as a compliance run.
  toggle()
  expect(continueButton()?.textContent).toBe('Continue without stress limit')
  act(() => continueButton()!.click())
  expect(commands(worker).slice(-2)).toEqual([{ type: 'continue', extraIterations: 80 }, { type: 'start' }])
  receive(worker, { type: 'frame', snapshot: snapshot(count, 103) })
  act(() => button('Pause').click())
  receive(worker, { type: 'paused' })
  // Re-enabling the limit on the paused compliance continuation is offered again.
  toggle()
  expect(continueButton()?.textContent).toBe('Continue with stress limit')

  // Reset still restarts from scratch with the selected limit and its built-in warm-up.
  act(() => button('Reset').click())
  expect(solverWorkers()).toHaveLength(workers)
  expect(previewCommand().problem.params.stressConstraint).toEqual({ maxStressMPa: 200 })
  expect(continueButton()).toBeNull()
})

it('resumes without a continuation when the limit returns to the paused run and restarts while running', () => {
  render(Workbench3D)
  toggle()
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 5, { stressConstraint: status({ active: false }) }) })
  act(() => button('Pause').click())
  receive(worker, { type: 'paused' })
  const workers = solverWorkers().length
  toggle()
  expect(continueButton()?.textContent).toBe('Continue without stress limit')
  toggle()
  expect(continueButton()).toBeNull()
  act(() => button('Play').click())
  expect(commands(worker).at(-1)).toEqual({ type: 'start' })
  expect(commands(worker).some(command => command.type === 'continue')).toBe(false)
  expect(solverWorkers()).toHaveLength(workers)
  // While running there is nothing to hold: a change restarts as before.
  toggle()
  expect(solverWorkers().length).toBeGreaterThan(workers)
  expect(previewCommand().problem.params.stressConstraint).toBeUndefined()
  expect(statusText()).not.toContain('Running')
})

it('falls back to a restart on the coarse sequencing stage of a skeletal run', () => {
  render(ImplicitWorkbench3D)
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 4, { stage: 'coarse' }) })
  act(() => button('Pause').click())
  receive(worker, { type: 'paused' })
  const workers = solverWorkers().length
  toggle('implicit-stress-limit-3d')
  expect(continueButton('implicit-stress-limit-3d')).toBeNull()
  expect(solverWorkers()).toHaveLength(workers)
  expect(previewCommand().problem.params.stressConstraint).toEqual({ maxStressMPa: 237 })

  // On the fine stage the skeletal sidebar offers the continuation and shows the live status.
  const next = prepareSolver()
  act(() => button('Play').click())
  receive(next.worker, { type: 'frame', snapshot: snapshot(next.count, 30, { stage: 'fine', done: true, converged: false,
    stressConstraint: status({ peakMPa: 255 }) }) })
  const sidebar = mount.querySelector('.implicit-engineering-3d')!
  expect(sidebar.querySelector('.stress-status-3d')?.textContent).toContain('Stress limit not yet met')
  expect(sidebar.querySelector('.status')?.textContent).toContain('Iteration limit reached')
  act(() => mount.querySelector<HTMLInputElement>('#implicit-stress-limit-3d-mpa')!.focus())
  const field = mount.querySelector<HTMLInputElement>('#implicit-stress-limit-3d-mpa')!
  act(() => { field.value = '200'; field.blur() })
  expect(continueButton('implicit-stress-limit-3d')?.textContent).toBe('Continue with stress limit')
  act(() => continueButton('implicit-stress-limit-3d')!.click())
  expect(commands(next.worker).slice(-2)).toEqual([
    { type: 'continue', stressConstraint: { maxStressMPa: 200 }, extraIterations: 80 }, { type: 'start' }])
})

const verifiedResult = (): VerificationResult3D => ({
  density: Float64Array.of(1), vonMises: Float64Array.of(183.4), disconnectedRemoved: 0, unstableRemoved: 0,
  compliance: 10, maxDeflection: 0.21, relativeResidual: 9.8e-7, iterations: 152,
  maxVonMises: 183.4, p95VonMises: 100, interiorMaxVonMises: 120.5, peakNearBoundary: false,
  safetyFactor: 1.936, p95SafetyFactor: 3.55, interiorSafetyFactor: 2.946, engine: 'wasm', solidFraction: 0.412, mass: 64.31,
})

it.each(languages)('names the Re-FEA level "SDF iso-level" in Skeletal and "Density threshold" in FEM (%s)', language => {
  const messages = dictionaries[language]
  for (const [Workbench, label] of [[ImplicitWorkbench3D, messages.sdfIsoLevel3d], [Workbench3D, messages.threshold]] as const) {
    render(Workbench, language)
    const { worker, count } = prepareSolver()
    act(() => mount.querySelector<HTMLButtonElement>('button.play')!.click())
    receive(worker, { type: 'frame', snapshot: snapshot(count, 1, { done: true }) })
    act(() => mount.querySelector<HTMLButtonElement>('.verify-button-3d')!.click())
    const verify = commands(worker).at(-1)!
    if (verify.type !== 'verify') throw new Error('Expected verify command')
    expect(mount.querySelector('.verification-3d [role="status"]')?.textContent).toContain(`${label} ${language === 'en' ? '0.50' : '0,50'}`)
    receive(worker, { type: 'verified', requestId: verify.requestId, result: verifiedResult() })
    expect(mount.querySelector('.verification-3d dl')?.textContent).toContain(`${label} ${language === 'en' ? '0.50' : '0,50'}`)
    act(() => root.unmount())
    root = createRoot(mount)
  }
  expect(messages.sdfIsoLevel3d).toBe({ en: 'SDF iso-level', de: 'SDF-Isoniveau', ru: 'Уровень изоповерхности SDF' }[language])
})

const phase175Keys = ['stressUnavailable3d', 'stressWarmup3d', 'stressSatisfied3d', 'stressNotMet3d', 'stressRelaxedPeak3d',
  'hint3dStressStatus', 'stressDualWarning3d', 'stressHeavisideHint3d', 'budgetReached3d', 'converged3d', 'stressPending3d',
  'continueStress3d', 'continueNoStress3d', 'hint3dContinueStress', 'sdfIsoLevel3d'] as const satisfies readonly Message[]

function sourceText(directory: string): string {
  return readdirSync(directory).map(name => {
    const path = join(directory, name)
    if (statSync(path).isDirectory()) return name === '__tests__' ? '' : sourceText(path)
    return /\.tsx?$/.test(name) && name !== 'dictionaries.ts' ? readFileSync(path, 'utf8') : ''
  }).join('\n')
}

it('translates every key in EN, DE and RU, uses every Phase 17.5 key and drops the dead export key', () => {
  const keys = Object.keys(dictionaries.en).sort()
  for (const language of languages) {
    expect(Object.keys(dictionaries[language]).sort(), language).toEqual(keys)
    for (const key of keys as Message[]) {
      expect(dictionaries[language][key].trim().length, `${language}.${key}`).toBeGreaterThan(0)
      for (const token of dictionaries.en[key].match(/\{\w+\}/g) ?? []) expect(dictionaries[language][key], `${language}.${key}`).toContain(token)
    }
    for (const key of phase175Keys) {
      if (language !== 'en') expect(dictionaries[language][key], key).not.toBe(dictionaries.en[key])
      if (key.startsWith('hint')) expect(dictionaries[language][key].length, key).toBeGreaterThan(60)
    }
  }
  const source = sourceText(join(process.cwd(), 'src'))
  for (const key of phase175Keys) expect(source, key).toMatch(new RegExp(`['"]${key}['"]`))
  expect('computingImplicitExport3d' in dictionaries.en).toBe(false)
  expect(source).not.toContain('computingImplicitExport3d')
  // The stress-limit tooltip no longer claims that every change restarts the run.
  expect(dictionaries.en.hint3dStressLimit).toContain('continue in place')
})
