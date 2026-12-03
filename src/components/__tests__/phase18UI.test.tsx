// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import { LanguageContext } from '../../i18n'
import { dictionaries, languages, type Language, type Message } from '../../i18n/dictionaries'
import { shellInfillDefaults, shellInfillLimits, skeletalImplicitThreshold } from '../../solver3d/implicitSdf'
import { elementCount } from '../../solver3d/types3d'
import type { TimedSnapshot3D, WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import { useImplicitField3D } from '../implicitWorker3D'
import type { Viewport3D } from '../Viewport3D'

const viewport = vi.hoisted(() => vi.fn<(props: Parameters<typeof Viewport3D>[0]) => null>(() => null))
vi.mock('../Viewport3D', async original => ({
  ...await original<typeof import('../Viewport3D')>(),
  Viewport3D: viewport,
}))
vi.mock('../implicitWorker3D', async original => ({
  ...await original<typeof import('../implicitWorker3D')>(),
  useImplicitField3D: vi.fn(() => ({ current: false, failed: false, pending: false, final: false })),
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
  vi.clearAllMocks()
  ManualWorker.instances = []
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('Worker', ManualWorker)
  mount = document.body.appendChild(document.createElement('div'))
  root = createRoot(mount)
})

afterEach(() => {
  act(() => root.unmount())
  mount.remove()
  vi.unstubAllGlobals()
})

const render = (language: Language = 'en') => act(() => root.render(
  <LanguageContext.Provider value={language}>
    <ImplicitWorkbench3D active header={transport => transport} />
  </LanguageContext.Provider>))
const control = <T extends HTMLElement>(selector: string) => mount.querySelector<T>(selector)!
const click = (selector: string) => act(() => control(selector).click())
const style = (label: string) => act(() => [...mount.querySelectorAll<HTMLButtonElement>('.implicit-style-3d button')]
  .find(button => button.textContent === label)!.click())
const settings = () => viewport.mock.lastCall![0].implicit!.settings
const fieldInput = () => vi.mocked(useImplicitField3D).mock.lastCall?.[0]
const receive = (worker: ManualWorker, data: WorkerEvent3D) => act(() => worker.onmessage?.({ data }))

function choose(selector: string, value: string) {
  const select = control<HTMLSelectElement>(selector)
  act(() => {
    select.value = value
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

function slide(selector: string, value: string) {
  const slider = control<HTMLInputElement>(selector)
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(slider, value)
    slider.dispatchEvent(new Event('input', { bubbles: true }))
  })
}

it('keeps the converged topology, stress and solver across both style switches', () => {
  render()
  acknowledgePreview3D(ManualWorker.instances.at(-1)!)
  click('#implicit-bone-branching-3d-toggle')
  acknowledgePreview3D(ManualWorker.instances.at(-1)!)
  click('#implicit-stress-limit-3d-toggle')
  const worker = ManualWorker.instances.at(-1)!
  const command = latestPreviewCommand3D(worker)
  if (!command) throw Error('Expected the solver preview')
  const count = elementCount(command.problem.grid)
  const density = new Float64Array(count).fill(0.6)
  const vonMises = new Float64Array(count).fill(80)
  receive(worker, { type: 'preview', requestId: command.requestId, density })
  receive(worker, { type: 'engine', engine: 'wasm' })
  click('button.play')
  const snapshot: TimedSnapshot3D = {
    density, vonMises, displacements: [], iteration: 42, stage: 'fine', iterMs: 5, compliance: 25,
    volFrac: 0.6, change: 0.002, maxVonMises: 120, p95VonMises: 80, done: true, converged: true,
    metrics: { mass: 6, initialMass: 10, saved: 40, maxDeflection: 0.2 },
  }
  receive(worker, { type: 'frame', snapshot })
  const input = fieldInput()
  expect(input?.density).toBe(density)
  expect(input?.stress).toBe(vonMises)
  expect(input?.stressReference).toBe(80)
  const workerCount = ManualWorker.instances.length
  const commandCount = worker.postMessage.mock.calls.length
  for (const [label, expected] of [[dictionaries.en.shellInfill3d, 'shellInfill'], [dictionaries.en.skeletalBionic3d, 'skeletalBionic']]) {
    style(label)
    expect(settings().style).toBe(expected)
    expect(control('.implicit-engineering-3d .status').textContent).toContain('Converged')
    expect(fieldInput()).toBe(input)
    expect(viewport.mock.lastCall![0].frame).toBe(snapshot)
    expect(ManualWorker.instances).toHaveLength(workerCount)
    expect(worker.postMessage).toHaveBeenCalledTimes(commandCount)
    expect(worker.terminate).not.toHaveBeenCalled()
    expect(control<HTMLInputElement>('#implicit-bone-branching-3d-toggle').checked).toBe(true)
    expect(control<HTMLInputElement>('#implicit-stress-limit-3d-toggle').checked).toBe(true)
  }
  style('Shell + TPMS')
  click('.verify-button-3d')
  expect(worker.postMessage).toHaveBeenLastCalledWith({
    type: 'verify', requestId: expect.any(Number), threshold: skeletalImplicitThreshold,
  })
  expect(control('#shell-infill-note-3d').textContent).toContain('Re-FEA Verify')
})

it('changes and remembers shell, lattice, cell, grading and density independently of the solved field', () => {
  render()
  style('Shell + TPMS')
  expect(settings()).toMatchObject(shellInfillDefaults)
  expect(control<HTMLInputElement>('#shell-infill-shellThicknessMm-3d').min).toBe(String(shellInfillLimits.skinMm[0]))
  slide('#shell-infill-shellThicknessMm-3d', '0.8')
  choose('#shell-infill-lattice-3d', 'diamond')
  slide('#shell-infill-cellSizeMm-3d', '14')
  choose('#shell-infill-grading-3d', 'uniform')
  slide('#shell-infill-density-3d', '47')
  slide('#implicit-blendMm-3d', '1.2')
  const expected = { shellThicknessMm: 0.8, lattice: 'diamond', cellSizeMm: 14, driver: 'uniform', infillDensity: 0.47, blendMm: 1.2 }
  expect(settings()).toMatchObject(expected)
  expect(control('.shell-infill-walls-3d').textContent).toMatch(/([\d.]+)–\1 mm/)
  style(dictionaries.en.skeletalBionic3d)
  expect(mount.querySelector('.shell-infill-3d')).toBeNull()
  style('Shell + TPMS')
  expect(settings()).toMatchObject(expected)
})

it('toggles a half section and uses half height to expose the Aerospace bracket ribs', () => {
  render()
  style('Shell + TPMS')
  const button = control('.section-cutaway-3d')
  for (const [pressed, sections] of [['true', [1, 1, 0.5]], ['false', [1, 1, 1]]] as const) {
    act(() => button.click())
    expect(button.getAttribute('aria-pressed')).toBe(pressed)
    expect(viewport.mock.lastCall![0].implicit?.sections).toEqual(sections)
  }
  choose('#implicit-preset-3d', 'aeroBracket')
  act(() => button.click())
  expect(button.getAttribute('aria-pressed')).toBe('true')
  expect(viewport.mock.lastCall![0].implicit?.sections).toEqual([1, 0.5, 1])
})

const labels = ['shellInfill3d', 'shellInfillControls3d', 'shellThickness3d', 'infillGrading3d',
  'infillStressDriven3d', 'infillDensity3d', 'sectionCutaway3d', 'shellInfillNote3d'] as const
const phase18Keys = [...labels, 'hint3dShellInfill', 'hint3dShellThickness', 'hint3dInfillGrading',
  'hint3dInfillDensity', 'infillWalls3d', 'hint3dInfillWalls', 'hint3dSectionCutaway',
  'hint3dShellInfillMass', 'shellInfillBudget3dError'] as const satisfies readonly Message[]

it.each(languages)('localizes the Shell + TPMS controls and messages in %s', language => {
  const messages = dictionaries[language]
  render(language)
  style(messages.shellInfill3d)
  for (const key of labels.filter(key => key !== 'shellInfillNote3d')) expect(mount.textContent).toContain(messages[key])
  for (const key of phase18Keys) {
    expect(messages[key].trim(), key).not.toBe('')
    if (language !== 'en') expect(messages[key], key).not.toBe(dictionaries.en[key])
    expect(messages[key].match(/\{\w+\}/g)?.sort(), key).toEqual(dictionaries.en[key].match(/\{\w+\}/g)?.sort())
  }
})
