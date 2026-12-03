// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import type { ImplicitExportRequest3D, ImplicitFieldRequest3D, ImplicitWorkerEvent3D, SurfaceEvent3D, TimedSnapshot3D, WorkerCommand3D,
  WorkerEvent3D } from '../../workers/protocol3d'
import { LanguageContext } from '../../i18n'
import { dictionaries, languages, type Language, type Message } from '../../i18n/dictionaries'
import { makePreset } from '../../solver/presets'
import { Simp2D } from '../../solver/simp2d'
import { elementCount } from '../../solver3d/types3d'
import type { VerificationResult3D } from '../../solver3d/verify3d'
import * as downloads from '../ExportDialog'
import { Engineering } from '../Engineering'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import Workbench3D, { defaultStressLimit3D } from '../Workbench3D'

vi.mock('../Viewport3D', async importOriginal => ({
  ...await importOriginal<typeof import('../Viewport3D')>(),
  Viewport3D: () => null,
}))

class ManualWorker {
  static instances: ManualWorker[] = []
  onmessage?: (event: { data: WorkerEvent3D | SurfaceEvent3D | ImplicitWorkerEvent3D }) => void
  postMessage = vi.fn<(command: WorkerCommand3D | ImplicitFieldRequest3D | ImplicitExportRequest3D) => void>()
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
const dialogButton = (label: string) => button(label, mount.querySelector('dialog')!)
const receive = (worker: ManualWorker, data: WorkerEvent3D | ImplicitWorkerEvent3D) => act(() => worker.onmessage?.({ data }))

function select(id: string, value: string) {
  settlePreview()
  const element = mount.querySelector<HTMLSelectElement>(id)!
  act(() => {
    element.value = value
    element.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

const solverWorker = () => ManualWorker.instances.filter(candidate => latestPreviewCommand3D(candidate)).at(-1)!
const settlePreview = () => acknowledgePreview3D(solverWorker())

function previewCommand(worker = solverWorker()) {
  const command = latestPreviewCommand3D(worker)
  if (!command) throw new Error('Expected preview command')
  return command
}

/** Answer the latest solver preview and report the engine, so the run can start. */
function prepareSolver() {
  const worker = solverWorker()
  const { requestId, problem } = previewCommand(worker)
  const count = elementCount(problem.grid)
  receive(worker, { type: 'preview', requestId, density: new Float64Array(count).fill(0.4) })
  receive(worker, { type: 'engine', engine: 'wasm' })
  return { worker, count, problem }
}

function snapshot(count: number, iteration: number, done: boolean, lite = false): TimedSnapshot3D {
  return {
    iteration, density: new Float64Array(count).fill(0.4), vonMises: lite ? new Float64Array(0) : new Float64Array(count).fill(1),
    displacements: [], compliance: 12, volFrac: 0.4, change: 0.01, maxVonMises: lite ? 0 : 120, p95VonMises: lite ? 0 : 80, done, iterMs: 5,
    metrics: { mass: 4, initialMass: 10, saved: 60, maxDeflection: 0.2,
      ...(!lite && { safetyFactor: 2.96, p95SafetyFactor: 4.4, interiorMaxVonMises: 90, interiorSafetyFactor: 3.94, peakNearBoundary: true }) },
  }
}

const verifiedResult = (): VerificationResult3D => ({
  density: Float64Array.of(1), vonMises: Float64Array.of(183.4), disconnectedRemoved: 2, unstableRemoved: 1,
  compliance: 10, maxDeflection: 0.21, relativeResidual: 9.8e-7, iterations: 152,
  maxVonMises: 183.4, p95VonMises: 100, interiorMaxVonMises: 120.5, peakNearBoundary: true,
  safetyFactor: 1.936, p95SafetyFactor: 3.55, interiorSafetyFactor: 2.946, engine: 'wasm', solidFraction: 0.412, mass: 64.31,
})

const verifyButton = () => mount.querySelector<HTMLButtonElement>('.verify-button-3d')!
const card = () => mount.querySelector<HTMLElement>('.verification-3d')
const lastVerify = (worker: ManualWorker) => {
  const command = worker.postMessage.mock.calls.at(-1)![0]
  if (!('type' in command) || command.type !== 'verify') throw new Error('Expected verify command')
  return command
}

it('verifies the completed FEM part, shows the binary metrics and routes a verify error away from the SIMP run', () => {
  vi.useFakeTimers()
  render(Workbench3D)
  const { worker, count } = prepareSolver()
  expect(card()).toBeNull()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 1, false) })
  act(() => vi.advanceTimersByTime(66))
  expect(verifyButton().disabled).toBe(true)
  // Live interior metrics and the boundary notice on the FEM engineering card.
  const engineering = mount.querySelector('.engineering')!
  expect(engineering.textContent).toContain('Interior safety factor · 3.94 (90 MPa)')
  expect(engineering.textContent).toContain('Peak at load/support')
  receive(worker, { type: 'frame', snapshot: snapshot(count, 2, true) })
  expect(mount.querySelector('.status')?.textContent).toContain('Complete')
  expect(card()?.textContent).toContain('Thresholds the design at 0.50')
  expect(verifyButton().disabled).toBe(false)

  act(() => verifyButton().click())
  const first = lastVerify(worker)
  expect(first).toEqual({ type: 'verify', requestId: first.requestId, threshold: 0.5 })
  expect(verifyButton().disabled).toBe(true)
  expect(verifyButton().textContent).toBe('Verifying…')
  receive(worker, { type: 'verified', requestId: first.requestId, result: verifiedResult() })
  const text = card()!.textContent!
  for (const value of ['Verified peak von Mises', '183.4 MPa', 'Peak safety factor · 1.936', 'Interior von Mises', '120.5 MPa',
    'Interior safety factor · 2.946', 'Peak at load/support', '0.21 mm', '41.2%', 'Design · 40.0%', '64.31 g', '9.8E-7',
    '152 iterations', 'WASM SIMD', '3 elements', '2 floating · 1 unstable']) expect(text).toContain(value)

  // A2 review F2: a recoverable verification error carries its requestId and must not touch the SIMP run.
  act(() => verifyButton().click())
  const second = lastVerify(worker)
  expect(second.requestId).toBeGreaterThan(first.requestId)
  receive(worker, { type: 'error', issue: 'settings3dError', recoverable: true, requestId: first.requestId })
  expect(verifyButton().textContent).toBe('Verifying…')
  receive(worker, { type: 'error', issue: 'attachment3dError', recoverable: true, requestId: second.requestId })
  const alerts = mount.querySelectorAll('[role="alert"]')
  expect(alerts).toHaveLength(1)
  expect(alerts[0].classList.contains('verify-error-3d')).toBe(true)
  expect(alerts[0].textContent).toContain(`Verification failed: ${dictionaries.en.attachment3dError}`)
  expect(mount.querySelector('.status')?.textContent).toContain('Complete')
  expect(verifyButton().disabled).toBe(false)
  expect(worker.terminate).not.toHaveBeenCalled()
  // A run-level error without a requestId still reaches the main banner.
  receive(worker, { type: 'error', issue: 'solve3dError', recoverable: true })
  expect(mount.querySelector('.status')?.textContent).toContain('Paused')
})

it('clears the verified part when the run steps on and when the run is reset', () => {
  vi.useFakeTimers()
  render(Workbench3D)
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 1, false) })
  act(() => button('Pause').click())
  expect(worker.postMessage).toHaveBeenLastCalledWith({ type: 'pause' })
  receive(worker, { type: 'paused' })
  act(() => verifyButton().click())
  const { requestId } = lastVerify(worker)
  // Play stays locked while the worker verifies.
  expect(button('Play').disabled).toBe(true)
  receive(worker, { type: 'verified', requestId, result: verifiedResult() })
  expect(card()?.textContent).toContain('183.4 MPa')
  expect(button('Play').disabled).toBe(false)
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 2, false) })
  act(() => vi.advanceTimersByTime(66))
  expect(card()?.textContent).not.toContain('183.4 MPa')
  expect(card()?.querySelector('dl')).toBeNull()
  // A late reply for the superseded request is ignored.
  receive(worker, { type: 'verified', requestId, result: verifiedResult() })
  expect(card()?.textContent).not.toContain('183.4 MPa')
  act(() => button('Pause').click())
  receive(worker, { type: 'paused' })
  act(() => verifyButton().click())
  receive(worker, { type: 'verified', requestId: lastVerify(worker).requestId, result: verifiedResult() })
  expect(card()?.textContent).toContain('183.4 MPa')
  act(() => button('Reset').click())
  expect(card()).toBeNull()
})

it.each([
  ['Skeletal Bionic (SIMP → SDF)', 0.5], ['Liquid Level-Set', 0.5], ['TPMS Lattice', 0.35],
] as const)('verifies the implicit %s part at the threshold of the shown surface', (style, threshold) => {
  render(ImplicitWorkbench3D)
  if (!style.startsWith('Skeletal')) {
    settlePreview()
    act(() => button(style).click())
  }
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 1, true) })
  act(() => verifyButton().click())
  expect(lastVerify(worker).threshold).toBe(threshold)
})

it('keeps interior metrics from the last full frame on lite skeletal frames in the implicit sidebar', () => {
  vi.useFakeTimers()
  render(ImplicitWorkbench3D)
  const { worker, count } = prepareSolver()
  act(() => button('Play').click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 5, false) })
  receive(worker, { type: 'frame', snapshot: snapshot(count, 6, false, true) })
  act(() => vi.advanceTimersByTime(66))
  const sidebar = mount.querySelector('.implicit-engineering-3d')!
  expect(sidebar.textContent).toContain('Interior safety factor')
  expect(sidebar.textContent).toContain('3.94')
  expect(sidebar.querySelector('.peak-boundary-badge')?.textContent).toBe('Peak at load/support')
})

it('wires the FEM stress limit through params.stressConstraint, following the material until edited', () => {
  render(Workbench3D)
  const toggle = () => mount.querySelector<HTMLInputElement>('#stress-limit-3d-toggle')!
  const value = () => mount.querySelector<HTMLInputElement>('#stress-limit-3d-mpa')
  const constraint = () => previewCommand().problem.params.stressConstraint
  expect(constraint()).toBeUndefined()
  expect(value()).toBeNull()
  settlePreview()
  act(() => toggle().click())
  expect(defaultStressLimit3D(355)).toBe(237)
  expect(constraint()).toEqual({ maxStressMPa: 237 })
  expect(value()?.value).toBe('237')
  expect(mount.querySelector('#stress-limit-3d-ratio')?.textContent).toBe('= yield ÷ 1.50')
  expect(value()?.getAttribute('aria-describedby')).toBe('stress-limit-3d-ratio')
  select('#material-3d', 'titanium')
  expect(constraint()).toEqual({ maxStressMPa: 587 })
  const commit = (text: string) => {
    settlePreview()
    act(() => {
      const field = value()!
      field.focus()
      field.value = text
      field.blur()
    })
  }
  commit('300')
  expect(constraint()).toEqual({ maxStressMPa: 300 })
  select('#material-3d', 'aluminum')
  expect(constraint()).toEqual({ maxStressMPa: 300 })
  const workers = ManualWorker.instances.length
  commit('-5')
  expect(value()?.value).toBe('300')
  expect(ManualWorker.instances).toHaveLength(workers)
  // The constraint is also accepted on Adaptive Tet4 (unlike bone branching).
  select('#element-type-3d', 'adaptiveTet4')
  expect(toggle().disabled).toBe(false)
  expect(constraint()).toEqual({ maxStressMPa: 300 })
  settlePreview()
  act(() => toggle().click())
  expect(constraint()).toBeUndefined()
})

it('arms the stress limit only on skeletal runs and clears it on a switch to Liquid or TPMS', () => {
  render(ImplicitWorkbench3D)
  const toggle = () => mount.querySelector<HTMLInputElement>('#implicit-stress-limit-3d-toggle')
  const params = () => previewCommand().problem.params
  settlePreview()
  act(() => toggle()!.click())
  expect(params().stressConstraint).toEqual({ maxStressMPa: 237 })
  expect(params()).toMatchObject({ heaviside: true, liteFrames: true })
  for (const style of ['Liquid Level-Set', 'TPMS Lattice'] as const) {
    settlePreview()
    act(() => button(style).click())
    expect(toggle(), style).toBeNull()
    expect(params().stressConstraint, style).toBeUndefined()
  }
  settlePreview()
  act(() => button('Skeletal Bionic (SIMP → SDF)').click())
  expect(toggle()?.checked).toBe(false)
  expect(params().stressConstraint).toBeUndefined()
})

it.each(languages)('labels the stress limit and the Re-FEA verification in %s', language => {
  const messages = dictionaries[language]
  render(Workbench3D, language)
  expect(mount.querySelector('.stress-limit-3d label')?.textContent).toBe(messages.stressLimit3d)
  settlePreview()
  act(() => mount.querySelector<HTMLInputElement>('#stress-limit-3d-toggle')!.click())
  expect(mount.querySelector('label[for="stress-limit-3d-mpa"]')?.textContent).toBe(messages.stressLimitValue3d)
  const { worker, count } = prepareSolver()
  act(() => mount.querySelector<HTMLButtonElement>('button.play')!.click())
  receive(worker, { type: 'frame', snapshot: snapshot(count, 1, true) })
  expect(verifyButton().textContent).toBe(messages.verifyButton3d)
  expect(card()?.querySelector('h2')?.textContent).toBe(messages.verifyTitle3d)
  expect(mount.querySelector('.engineering')?.textContent).toContain(messages.peakNearBoundary)
  // The live card names the allowable stress next to the interior value.
  expect(mount.querySelector('.interior-stress')?.textContent).toContain('237')

  act(() => root.unmount())
  root = createRoot(mount)
  render(ImplicitWorkbench3D, language)
  expect(mount.querySelector('.stress-limit-3d label')?.textContent).toBe(messages.stressLimit3d)
})

it('serializes only the clicked implicit format and caches each one until the resolution or dialog changes', () => {
  vi.useFakeTimers()
  const download = vi.spyOn(downloads, 'download').mockImplementation(() => {})
  render(ImplicitWorkbench3D)
  settlePreview()
  act(() => button('TPMS Lattice').click())
  prepareSolver()
  const packer = ManualWorker.instances.filter(worker => worker.postMessage.mock.calls.some(([command]) => command.type === 'implicit-field')).at(-1)!
  const field = { size: [120, 60, 40], dimensions: [1, 1, 1], rgba: Float32Array.of(0.6, 0.5, 100, -100), hasSolid: true,
    stressReference: 10, slopes: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]] } as unknown as Extract<ImplicitWorkerEvent3D, { type: 'implicit-field' }>['field']
  receive(packer, { type: 'implicit-field', field })
  act(() => vi.advanceTimersByTime(250))
  expect(packer.postMessage).toHaveBeenLastCalledWith(expect.objectContaining({
    type: 'implicit-field', input: expect.objectContaining({ skeletalIteration: undefined }),
  }))
  receive(packer, { type: 'implicit-field', field })
  const workers = ManualWorker.instances.length
  act(() => mount.querySelector<HTMLButtonElement>('.export-trigger')!.click())
  expect(ManualWorker.instances).toHaveLength(workers)
  const summary = () => mount.querySelector('dialog .contour-summary')?.textContent
  expect(summary()).toBe(dictionaries.en.implicitExportSingle3d)

  const files = { stl: new ArrayBuffer(84), obj: new TextEncoder().encode('# OBJ').buffer, threeMf: new ArrayBuffer(22) }
  const job = () => {
    const worker = ManualWorker.instances.at(-1)!
    const request = worker.postMessage.mock.calls[0][0] as ImplicitExportRequest3D
    if (request.type !== 'implicit-export') throw new Error('Expected implicit export')
    return { worker, request }
  }
  const answer = (worker: ManualWorker, format: keyof typeof files, valid = { stl: true, obj: true }) => receive(worker, {
    type: 'implicit-export', result: { triangles: 4, vertices: 4, valid, stl: undefined, obj: undefined, threeMf: undefined,
      [format]: valid[format === 'stl' ? 'stl' : 'obj'] ? files[format] : undefined },
  })

  act(() => dialogButton('.STL').click())
  const stl = job()
  expect(stl.request).toMatchObject({ type: 'implicit-export', resolution: 96, formats: ['stl'] })
  expect(summary()).toBe('Preparing .STL: extracting and validating the implicit surface…')
  for (const label of ['.STL', '.OBJ', '.3MF']) expect(dialogButton(label).disabled).toBe(true)
  answer(stl.worker, 'stl')
  expect(download).toHaveBeenLastCalledWith(files.stl, 'stl', 'model/stl', 'topostudio-implicit')
  expect(summary()).toContain('4')

  act(() => dialogButton('.OBJ').click())
  const obj = job()
  expect(obj.worker).not.toBe(stl.worker)
  expect(obj.request.type === 'implicit-export' && obj.request.formats).toEqual(['obj'])
  answer(obj.worker, 'obj')
  expect(download).toHaveBeenLastCalledWith(files.obj, 'obj', 'model/obj', 'topostudio-implicit')

  // Cached formats download again without a new job.
  const cachedWorkers = ManualWorker.instances.length
  act(() => dialogButton('.STL').click())
  act(() => dialogButton('.OBJ').click())
  expect(ManualWorker.instances).toHaveLength(cachedWorkers)
  expect(download).toHaveBeenCalledTimes(4)

  act(() => dialogButton('.3MF').click())
  const threeMf = job()
  expect(threeMf.request.type === 'implicit-export' && threeMf.request.formats).toEqual(['threeMf'])
  answer(threeMf.worker, 'threeMf')
  expect(download).toHaveBeenLastCalledWith(files.threeMf, '3mf', 'model/3mf', 'topostudio-implicit')

  // A new resolution drops the cache.
  select('#implicit-export-resolution-3d', '128')
  expect(summary()).toBe(dictionaries.en.implicitExportSingle3d)
  act(() => dialogButton('.STL').click())
  const fine = job()
  expect(fine.request).toMatchObject({ resolution: 128, formats: ['stl'] })
  // An invalid OBJ precision builds no file: OBJ and 3MF lock, STL stays available.
  answer(fine.worker, 'stl', { stl: true, obj: false })
  expect(dialogButton('.OBJ').disabled).toBe(true)
  expect(dialogButton('.3MF').disabled).toBe(true)
  expect(dialogButton('.STL').disabled).toBe(false)
  expect(mount.querySelector('dialog [role="alert"]')?.textContent).toBe(dictionaries.en.implicitMeshError3d)

  // Closing the dialog drops the cache as well.
  act(() => { mount.querySelector('dialog')!.dispatchEvent(new Event('close')) })
  expect(mount.querySelector('dialog')).toBeNull()
  act(() => mount.querySelector<HTMLButtonElement>('.export-trigger')!.click())
  const reopened = ManualWorker.instances.length
  act(() => dialogButton('.STL').click())
  expect(ManualWorker.instances).toHaveLength(reopened + 1)
  expect(job().request).toMatchObject({ resolution: 128, formats: ['stl'] })
})

it('shows the 2D interior safety factor and the boundary-peak notice when the solver reports them', () => {
  const problem = makePreset('cantilever', { nelx: 12, nely: 4 })
  const step = new Simp2D(problem).step()
  const frame = { ...step, metrics: { interiorMaxVonMises: 142, interiorSafetyFactor: 2.5, peakNearBoundary: true } }
  const html = renderToStaticMarkup(<Engineering problem={problem} density={frame.density} frame={frame} />)
  expect(html).toContain('Interior safety factor · <b class="safe">2.5</b>')
  expect(html).toContain('Peak at load/support')
  const plain = renderToStaticMarkup(<Engineering problem={problem} density={step.density} frame={{ ...step, metrics: undefined }} />)
  expect(plain).not.toContain('Interior safety factor')
  for (const language of languages) {
    const localized = renderToStaticMarkup(<LanguageContext.Provider value={language}>
      <Engineering problem={problem} density={frame.density} frame={frame} />
    </LanguageContext.Provider>)
    expect(localized).toContain(dictionaries[language].interiorSafety)
    expect(localized).toContain(dictionaries[language].peakNearBoundary)
  }
})

const phase17Keys = ['interiorSafety', 'interiorStress', 'tipInteriorSafety', 'peakNearBoundary', 'tipPeakNearBoundary',
  'verifyTitle3d', 'verifyButton3d', 'verifying3d', 'hint3dVerify', 'verifyIdle3d', 'verifyFailed3d', 'verifiedPeak3d',
  'hint3dVerifiedPeak', 'solidFraction3d', 'hint3dSolidFraction', 'verifyDesign3d', 'hint3dVerifiedMass', 'verifyResidual3d',
  'hint3dVerifyResidual', 'verifyIterations3d', 'prunedFragments3d', 'hint3dPrunedFragments', 'prunedDetail3d', 'stressLimit3d',
  'hint3dStressLimit', 'stressLimitValue3d', 'hint3dStressLimitValue', 'stressLimitRatio3d', 'implicitExportSingle3d',
  'implicitExportPreparing3d', 'implicitExportWaiting3d'] as const satisfies readonly Message[]

it.each(languages)('translates every Phase 17 key in %s with tooltips and placeholders intact', language => {
  const messages = dictionaries[language]
  expect(Object.keys(messages).sort()).toEqual(Object.keys(dictionaries.en).sort())
  for (const key of phase17Keys) {
    expect(messages[key].trim().length, key).toBeGreaterThan(0)
    if (language !== 'en' && key !== 'verifyDesign3d') expect(messages[key], key).not.toBe(dictionaries.en[key])
    if (key.startsWith('hint') || key.startsWith('tip')) expect(messages[key].length, key).toBeGreaterThan(60)
    for (const token of dictionaries.en[key].match(/\{\w+\}/g) ?? []) expect(messages[key], key).toContain(token)
  }
})
