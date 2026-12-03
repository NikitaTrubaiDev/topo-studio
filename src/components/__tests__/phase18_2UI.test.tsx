// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import { LanguageContext } from '../../i18n'
import { dictionaries, languages, type Language, type Message } from '../../i18n/dictionaries'
import type { OverhangStatus3D } from '../../solver3d/overhang3d'
import { buildDirections3D, elementCount } from '../../solver3d/types3d'
import type { WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import Workbench3D from '../Workbench3D'

vi.mock('../Viewport3D', async original => ({
  ...await original<typeof import('../Viewport3D')>(),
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
  vi.unstubAllGlobals()
})

const render = (Workbench: typeof Workbench3D, language: Language = 'en') => act(() => root.render(
  <LanguageContext.Provider value={language}><Workbench active header={transport => transport} /></LanguageContext.Provider>))
const query = <T extends HTMLElement>(selector: string) => mount.querySelector<T>(selector)!
const click = (selector: string) => {
  acknowledgePreview3D(latestPreview().worker)
  act(() => query(selector).click())
}
const receive = (worker: ManualWorker, data: WorkerEvent3D) => act(() => worker.onmessage?.({ data }))
const option = (select: string, value: string) => query<HTMLOptionElement>(`${select} option[value="${value}"]`)

function choose(selector: string, value: string) {
  acknowledgePreview3D(latestPreview().worker)
  const select = query<HTMLSelectElement>(selector)
  act(() => {
    select.value = value
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

function latestPreview() {
  const worker = ManualWorker.instances.filter(candidate => candidate.postMessage.mock.calls[0]?.[0].type === 'preview').at(-1)!
  const preview = latestPreviewCommand3D(worker)
  if (!preview) throw Error('Expected the solver preview')
  return { worker, preview }
}

it('toggles the FEM filter, chooses a compatible axis and restarts the solver on direction change', () => {
  render(Workbench3D)
  const checkbox = query<HTMLInputElement>('#overhang-3d-toggle')
  expect(checkbox.labels![0].textContent).toContain(dictionaries.en.overhang3d)
  expect(checkbox.checked).toBe(false)
  click('#overhang-3d-toggle')
  expect(query<HTMLSelectElement>('#overhang-3d-direction').value).toBe('+Y')
  expect(option('#symmetry-3d', 'y').disabled).toBe(true)
  click('#overhang-3d-toggle')
  choose('#symmetry-3d', 'y')
  click('#overhang-3d-toggle')
  const select = query<HTMLSelectElement>('#overhang-3d-direction')
  expect(Array.from(select.options, item => item.value)).toEqual([...buildDirections3D])
  expect(select.value).toBe('+X')
  expect(option('#overhang-3d-direction', '+Y').disabled).toBe(true)
  expect(option('#overhang-3d-direction', '-Y').disabled).toBe(true)
  expect(option('#symmetry-3d', 'x').disabled).toBe(true)
  const first = latestPreview()
  expect(first.preview.problem.params.overhang).toBe('+X')
  choose('#overhang-3d-direction', '-Z')
  expect(latestPreview().worker).toBe(first.worker)
  expect(latestPreview().preview.requestId).toBeGreaterThan(first.preview.requestId)
  expect(latestPreview().preview.problem.params.overhang).toBe('-Z')
  expect(query('.build-chip-3d').textContent).toBe('Build -Z')
})

it.each(languages)('explains a preset symmetry conflict and lets the user recover in %s', language => {
  render(Workbench3D, language)
  const toggle = '#overhang-3d-toggle'
  const direction = '#overhang-3d-direction'
  const checkbox = query<HTMLInputElement>(toggle)
  click(toggle)
  choose(direction, '+X')
  expect(latestPreview().preview.problem.params.overhang).toBe('+X')

  choose('#preset-3d', 'droneFrame')
  const { preview } = latestPreview()
  expect(preview.problem.params.symmetry).toBe('xzDiag')
  expect(preview.problem.params.overhang).toBeUndefined()
  expect(checkbox.checked).toBe(false)
  expect(query('#overhang-3d-hint').textContent).toBe(dictionaries[language].hint3dOverhangConflict.replace('{direction}', '+X'))
  expect(query<HTMLSelectElement>(direction).value).toBe('+X')
  expect(option(direction, '+X').disabled).toBe(true)
  expect(option(direction, '+Y').disabled).toBe(false)

  choose(direction, '+Y')
  expect(checkbox.checked).toBe(true)
  expect(mount.querySelector('#overhang-3d-hint')).toBeNull()
  expect(latestPreview().preview.problem.params.overhang).toBe('+Y')
})

it.each(['tet4', 'adaptiveTet4'])('shows the localized unavailable hint on %s', elementType => {
  render(Workbench3D, 'de')
  click('#overhang-3d-toggle')
  choose('#element-type-3d', elementType)
  const checkbox = query<HTMLInputElement>('#overhang-3d-toggle')
  expect(checkbox.disabled).toBe(true)
  expect(checkbox.checked).toBe(false)
  expect(query('#overhang-3d-hint').textContent).toBe(dictionaries.de.hint3dOverhangUnavailable)
  expect(latestPreview().preview.problem.params.overhang).toBeUndefined()
})

it('shows live unsupported cells, effective angles and the verified printability', () => {
  render(Workbench3D)
  click('#overhang-3d-toggle')
  const { worker, preview } = latestPreview()
  const density = new Float64Array(elementCount(preview.problem.grid)).fill(0.6)
  const overhang: OverhangStatus3D = {
    direction: '+Y', solidAbovePlate: 250, unsupported: 1, passiveUnsupported: 2, violationPct: 0.4, anglesDeg: [45, 50.2],
  }
  receive(worker, { type: 'preview', requestId: preview.requestId, density })
  receive(worker, { type: 'engine', engine: 'js' })
  click('button.play')
  const snapshot = {
    density, vonMises: density, displacements: [], iteration: 10, iterMs: 42, compliance: 5, volFrac: 0.4,
    change: 0, maxVonMises: 20, p95VonMises: 10, done: true, metrics: { mass: 2, initialMass: 5, saved: 60, maxDeflection: 1 },
  }
  receive(worker, { type: 'frame', snapshot: { ...snapshot, overhang: { ...overhang, violationPct: 4 } } })
  expect(query('.overhang-readout-3d.warn').textContent).toContain('4.0 %')
  receive(worker, { type: 'frame', snapshot: { ...snapshot, overhang } })
  expect(query('.overhang-readout-3d.ok').textContent).toContain('Unsupported overhangs: 0.4 %')
  expect(query('.overhang-3d').textContent).toContain('Unsupported prescribed solid cells: 2')
  expect(query('.overhang-3d').textContent).toContain('45.0° / 50.2°')
  expect(query('.engineering').textContent).toContain('Printability (build +Y)0.4 %')
  click('.verify-button-3d')
  const verify = worker.postMessage.mock.lastCall![0]
  if (verify.type !== 'verify') throw Error('Expected a verification request')
  receive(worker, { type: 'verified', requestId: verify.requestId, result: {
    density, vonMises: density, maxVonMises: 20, p95VonMises: 16, interiorMaxVonMises: 16, peakNearBoundary: true,
    safetyFactor: undefined, p95SafetyFactor: undefined, interiorSafetyFactor: undefined,
    maxDeflection: 1, compliance: 2, relativeResidual: 1e-8, iterations: 60, engine: 'js', solidFraction: 0.4, mass: 2,
    disconnectedRemoved: 0, unstableRemoved: 0, overhang: { ...overhang, violationPct: 2.8 },
  } })
  const verified = [...mount.querySelectorAll('.verification-3d dt')].find(label => label.textContent?.includes('Printability (build +Y)'))
  expect(verified?.nextElementSibling?.textContent).toBe('2.8 %')
})

it('shares the filter between both skeletal styles and disarms it when switching to Liquid', () => {
  render(ImplicitWorkbench3D, 'ru')
  const toggle = '#implicit-overhang-3d-toggle'
  const selectStyle = (label: Message) => {
    acknowledgePreview3D(latestPreview().worker)
    act(() => Array.from(mount.querySelectorAll<HTMLButtonElement>('.implicit-style-3d button'))
      .find(button => button.textContent === dictionaries.ru[label])!.click())
  }
  expect(query<HTMLInputElement>(toggle).disabled).toBe(false)
  click(toggle)
  const direction = query<HTMLSelectElement>('#implicit-overhang-3d-direction')
  expect(direction.value).toBe('+Y')
  expect(direction.labels?.[0]?.htmlFor).toBe('implicit-overhang-3d-direction')
  expect(latestPreview().preview.problem.params.overhang).toBe('+Y')
  selectStyle('shellInfill3d')
  expect(query<HTMLInputElement>(toggle).checked).toBe(true)
  selectStyle('organicBionic3d')
  expect(query<HTMLInputElement>(toggle).disabled).toBe(true)
  expect(query('#implicit-overhang-3d-hint').textContent).toBe(dictionaries.ru.hint3dOverhangUnavailable)
  expect(latestPreview().preview.problem.params.overhang).toBeUndefined()
  selectStyle('skeletalBionic3d')
  expect(query<HTMLInputElement>(toggle).checked).toBe(false)
})

it('provides all DfAM messages and their interpolation tokens in EN, DE and RU', () => {
  const keys = ['overhang3d', 'buildDirection3d', 'buildUp3d', 'buildDown3d', 'buildPosX3d', 'buildNegX3d', 'buildPosZ3d',
    'buildNegZ3d', 'unsupportedOverhangs3d', 'unsupportedPassive3d', 'overhangAngles3d', 'printability3d', 'buildCue3d',
    'hint3dOverhang', 'hint3dOverhangUnavailable', 'hint3dOverhangSymmetry', 'hint3dOverhangConflict', 'hint3dBuildDirection',
    'hint3dOverhangReadout'] as const
  for (const language of languages) for (const key of keys) {
    expect(dictionaries[language][key]).toBeTruthy()
    expect(dictionaries[language][key].match(/\{\w+\}/g)).toEqual(dictionaries.en[key].match(/\{\w+\}/g))
  }
})
