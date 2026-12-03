// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import type { ImplicitFieldRequest3D, ImplicitWorkerEvent3D, SurfaceEvent3D, WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import { dictionaries, languages, type Message } from '../../i18n/dictionaries'
import { cellSize, elementCount, type Grid3D } from '../../solver3d/types3d'
import { validateProblem3D } from '../../solver3d/simp3d'
import { presets3D, presetLoadCaseCount3D, presetStudioGrid3D, resolutions3D, skeletalMinFilterMm3D, studioTier3D } from '../../solver3d/presets3d'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import Workbench3D, { branchingAlphaMax3D, estimateEtaMs, formatEta3D, prolongDisplayDensity3D, studioMemoryGate3D } from '../Workbench3D'
import * as implicitWorker from '../implicitWorker3D'

vi.mock('../Viewport3D', async importOriginal => ({
  ...await importOriginal<typeof import('../Viewport3D')>(),
  Viewport3D: ({ renderQuality }: { renderQuality?: string }) => <i data-testid="viewport" data-render-quality={renderQuality} />,
}))
vi.mock('../implicitWorker3D', async importOriginal => {
  const actual = await importOriginal<typeof import('../implicitWorker3D')>()
  return { ...actual, useImplicitField3D: vi.fn(actual.useImplicitField3D) }
})

class ManualWorker {
  static instances: ManualWorker[] = []
  onmessage?: (event: { data: WorkerEvent3D | SurfaceEvent3D | ImplicitWorkerEvent3D }) => void
  postMessage = vi.fn<(command: WorkerCommand3D | ImplicitFieldRequest3D) => void>()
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
  Reflect.deleteProperty(navigator, 'deviceMemory')
})

const mountImplicit = () => act(() => root.render(<ImplicitWorkbench3D active header={transport => transport} />))
const mountFem = () => act(() => root.render(<Workbench3D active header={transport => transport} />))

function select(id: string, value: string) {
  settlePreview()
  const element = mount.querySelector<HTMLSelectElement>(id)!
  act(() => {
    element.value = value
    element.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

function slide(id: string, value: string) {
  settlePreview()
  const slider = mount.querySelector<HTMLInputElement>(id)!
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(slider, value)
    slider.dispatchEvent(new Event('input', { bubbles: true }))
  })
}

const button = (label: string) => Array.from(mount.querySelectorAll('button')).find(item => item.textContent?.includes(label))!
const previewCommand = () => {
  const worker = ManualWorker.instances.filter(candidate => latestPreviewCommand3D(candidate)).at(-1)!
  const command = latestPreviewCommand3D(worker)
  if (!command) throw new Error('Expected preview command')
  return command
}
function settlePreview() {
  const worker = ManualWorker.instances.filter(candidate => latestPreviewCommand3D(candidate)).at(-1)
  if (worker) acknowledgePreview3D(worker)
}
const setDeviceMemory = (value: number) => Object.defineProperty(navigator, 'deviceMemory', { value, configurable: true })

it('maps the branching strength to alphaMax 0.75 .. 0.45 and estimates ETA from the iteration time', () => {
  expect(branchingAlphaMax3D(0)).toBeCloseTo(0.75, 12)
  expect(branchingAlphaMax3D(1)).toBeCloseTo(0.45, 12)
  expect(branchingAlphaMax3D(7)).toBeCloseTo(0.45, 12)
  expect(estimateEtaMs({ iteration: 10, maxIter: 110, iterMs: 50 })).toBe(5000)
  expect(estimateEtaMs({ iteration: 10, maxIter: 110 })).toBeUndefined()
  // Coarse stage: the remaining coarse iterations plus the fine ones, scaled by the element-count ratio.
  expect(estimateEtaMs({ iteration: 10, maxIter: 100, iterMs: 10, stage: 'coarse', sequencing: { iterations: 40 }, fineRatio: 8 }))
    .toBe((30 + 60 * 8) * 10)
  expect(formatEta3D(65_000)).toBe('1:05')
  expect(formatEta3D(3_725_000)).toBe('1:02:05')
})

it('gates the Studio tier at 35 % of the device memory with a 4 GB fallback', () => {
  const grid = presetStudioGrid3D('boltBracket3d')
  expect(studioMemoryGate3D(grid, 'hex8').ramGb).toBe(4)
  setDeviceMemory(8)
  const roomy = studioMemoryGate3D(grid, 'hex8')
  expect(roomy).toMatchObject({ ramGb: 8, allowed: true })
  expect(roomy.budgetMb).toBeCloseTo(8 * 1024 * 0.35, 6)
  expect(studioMemoryGate3D(grid, 'hex8', 0.25).allowed).toBe(false)
})

it('prolongs a coarse sequencing density to the fine grid without overshoot', () => {
  const coarse = { nelx: 2, nely: 2, nelz: 2, widthMm: 4, heightMm: 4, depthMm: 4 } as Grid3D
  const fine = { ...coarse, nelx: 4, nely: 4, nelz: 4 } as Grid3D
  const output = prolongDisplayDensity3D(coarse, fine, new Float64Array(8).fill(0.4))
  expect(output).toHaveLength(64)
  expect(Math.min(...output)).toBeCloseTo(0.4, 12)
  expect(Math.max(...output)).toBeCloseTo(0.4, 12)
  const ramp = prolongDisplayDensity3D(coarse, fine, Float64Array.of(0, 1, 0, 1, 0, 1, 0, 1))
  expect(Math.min(...ramp)).toBeGreaterThanOrEqual(0)
  expect(Math.max(...ramp)).toBeLessThanOrEqual(1)
})

it('offers all five finishes, the render quality and the Studio tier, and forwards the render quality to the viewport', () => {
  setDeviceMemory(16)
  mountImplicit()
  const finish = mount.querySelector<HTMLSelectElement>('#implicit-finish-3d')!
  expect(Array.from(finish.options, option => option.value)).toEqual(['titanium', 'blastedTitanium', 'aluminum', 'bone', 'stress'])
  expect(Array.from(finish.options, option => option.text)).toEqual(
    ['Machined Titanium', 'Bead-blasted Titanium', 'Polished Aluminum', 'Organic Bone', 'Stress Map'])
  const quality = mount.querySelector<HTMLSelectElement>('#implicit-render-quality-3d')!
  expect(Array.from(quality.options, option => option.value)).toEqual(['auto', 'draft', 'studio'])
  expect(mount.querySelector('[data-testid="viewport"]')?.getAttribute('data-render-quality')).toBe('auto')
  select('#implicit-render-quality-3d', 'studio')
  expect(mount.querySelector('[data-testid="viewport"]')?.getAttribute('data-render-quality')).toBe('studio')
  const tiers = mount.querySelector<HTMLSelectElement>('#implicit-quality-3d')!
  expect(tiers.options).toHaveLength(5)
  expect(tiers.options[4].text).toMatch(/^Studio /)
  expect(tiers.options[4].disabled).toBe(false)
})

it('requests the Studio grid with grid sequencing when memory allows and disables it otherwise', () => {
  setDeviceMemory(16)
  mountImplicit()
  select('#implicit-quality-3d', '4')
  const { problem } = previewCommand()
  const studio = presetStudioGrid3D('boltBracket3d')
  expect(problem.grid).toMatchObject({ nelx: studio.nelx, nely: studio.nely, nelz: studio.nelz })
  expect(elementCount(problem.grid)).toBeGreaterThanOrEqual(200_000)
  expect(problem.params.sequencing).toEqual({ coarseGrid: [studio.nelx / 2, studio.nely / 2, studio.nelz / 2], iterations: 40 })
  expect(mount.querySelector('#implicit-studio-note-3d')?.textContent).toContain('Studio · about')
  expect(problem.params.rmin * Math.min(...cellSize(problem.grid))).toBeGreaterThanOrEqual(skeletalMinFilterMm3D - 1e-9)

  act(() => root.unmount())
  root = createRoot(mount)
  setDeviceMemory(0.5)
  mountImplicit()
  const option = mount.querySelector<HTMLSelectElement>('#implicit-quality-3d')!.options[4]
  expect(option.disabled).toBe(true)
  expect(mount.querySelector('#implicit-studio-note-3d')?.textContent).toContain('Studio is unavailable')
})

it('shows strut fineness in mm and warns below the printable minimum', () => {
  mountImplicit()
  select('#implicit-quality-3d', '2')
  expect(mount.querySelector('#implicit-strut-warning-3d')).toBeNull()
  slide('#implicit-filter-radius-3d', '1.05')
  const warning = mount.querySelector('#implicit-strut-warning-3d')
  expect(warning?.textContent).toContain('Below the printable minimum (2.4 mm)')
  expect(mount.querySelector('.implicit-controls-3d')?.textContent).toMatch(/\d(\.\d+)? mm/)
  slide('#implicit-filter-radius-3d', '2')
  expect(mount.querySelector('#implicit-strut-warning-3d')).toBeNull()
})

it('adds opt-in bone branching with radius 3 rmin and alphaMax from the strength slider', () => {
  mountImplicit()
  expect(previewCommand().problem.params.branching).toBeUndefined()
  settlePreview()
  act(() => mount.querySelector<HTMLInputElement>('#implicit-bone-branching-3d-toggle')!.click())
  const { problem } = previewCommand()
  expect(problem.params.branching?.alphaMax).toBeCloseTo(0.6, 12)
  expect(problem.params.branching?.radiusMm).toBeCloseTo(3 * problem.params.rmin * Math.min(...cellSize(problem.grid)), 9)
  slide('#implicit-bone-branching-3d-strength', '1')
  expect(previewCommand().problem.params.branching?.alphaMax).toBeCloseTo(0.45, 12)
  settlePreview()
  act(() => mount.querySelector<HTMLInputElement>('#implicit-bone-branching-3d-toggle')!.click())
  expect(previewCommand().problem.params.branching).toBeUndefined()
})

it('disables bone branching with an explanation on Adaptive Tet4', () => {
  mountFem()
  const toggle = () => mount.querySelector<HTMLInputElement>('#bone-branching-3d-toggle')!
  expect(toggle().disabled).toBe(false)
  select('#element-type-3d', 'tet4')
  expect(toggle().disabled).toBe(false)
  select('#element-type-3d', 'adaptiveTet4')
  expect(toggle().disabled).toBe(true)
  expect(toggle().checked).toBe(false)
})

it('continues after the preset load cases instead of duplicating case-4 on the seven-case Drone frame', () => {
  mountFem()
  select('#preset-3d', 'droneFrame')
  expect(presetLoadCaseCount3D('droneFrame')).toBe(7)
  const ids = () => previewCommand().problem.loadCases.map(item => item.id)
  expect(ids()).toHaveLength(7)
  settlePreview()
  act(() => button('Add case').click())
  const after = ids()
  expect(after).toHaveLength(8)
  expect(new Set(after).size).toBe(8)
  expect(after.at(-1)).toBe('case-8')
})

it('settles the implicit field on pause or completion', () => {
  const field = vi.mocked(implicitWorker.useImplicitField3D)
  mountImplicit()
  const worker = ManualWorker.instances.at(-1)!
  const { requestId, problem } = previewCommand()
  act(() => worker.onmessage?.({ data: { type: 'preview', requestId, density: new Float64Array(elementCount(problem.grid)).fill(0.3) } }))
  act(() => worker.onmessage?.({ data: { type: 'engine', engine: 'wasm' } }))
  const settled = () => field.mock.calls.at(-1)?.[1]
  expect(settled()).toBe(false)
  act(() => button('Play').click())
  expect(worker.postMessage).toHaveBeenLastCalledWith({ type: 'start' })
  act(() => worker.onmessage?.({ data: { type: 'paused' } }))
  expect(settled()).toBe(true)
  act(() => button('Play').click())
  expect(settled()).toBe(false)
  act(() => worker.onmessage?.({ data: { type: 'done' } }))
  expect(settled()).toBe(true)
})

it('keeps the stress map on full display frames and shows the compact perf HUD for lite coarse frames', () => {
  vi.useFakeTimers()
  mountImplicit()
  const worker = ManualWorker.instances.at(-1)!
  const { requestId, problem } = previewCommand()
  const fine = problem.grid
  act(() => worker.onmessage?.({ data: { type: 'preview', requestId, density: new Float64Array(elementCount(fine)).fill(0.3) } }))
  act(() => worker.onmessage?.({ data: { type: 'engine', engine: 'wasm' } }))
  select('#implicit-finish-3d', 'stress')
  act(() => button('Play').click())
  expect(worker.postMessage).toHaveBeenLastCalledWith({ type: 'start', display: true })
  select('#implicit-finish-3d', 'bone')
  expect(worker.postMessage).toHaveBeenLastCalledWith({ type: 'start', display: false })

  const coarse = { ...fine, nelx: fine.nelx / 2, nely: fine.nely / 2, nelz: fine.nelz / 2 }
  act(() => worker.onmessage?.({ data: { type: 'frame', snapshot: {
    iteration: 7, density: new Float64Array(elementCount(coarse)).fill(0.35), vonMises: new Float64Array(0), displacements: [],
    compliance: 3, volFrac: 0.35, change: 0.02, maxVonMises: 0, p95VonMises: 0, done: false, iterMs: 42, stage: 'coarse', grid: coarse,
    metrics: { mass: 1, initialMass: 2, saved: 50, maxDeflection: 0 },
  } } }))
  act(() => vi.advanceTimersByTime(66))
  const hud = mount.querySelector('.perf-hud-3d')!
  expect(hud.textContent).toContain('42 ms')
  expect(hud.textContent).toContain('coarse')
  expect(hud.textContent).toMatch(/Kernel≈\d+ MB/)
  expect(hud.textContent).toContain('ETA≤')
  expect(hud.getAttribute('aria-label')).toBe('Solver performance')
})

it.each(languages)('translates every Phase 16 key with a distinct %s tooltip', language => {
  const messages = dictionaries[language]
  const keys = ['implicitStudio3d', 'studioNote3d', 'studioBlocked3d', 'blastedTitanium3d', 'aluminum3d', 'renderQuality3d',
    'renderQualityAuto3d', 'renderQualityDraft3d', 'renderQualityStudio3d', 'hint3dRenderQuality', 'boneBranching3d',
    'boneBranchingStrength3d', 'hint3dBoneBranching', 'hint3dBoneBranchingAdaptive', 'hint3dBoneBranchingStrength',
    'strutBelowPrintable3d', 'hint3dStrutPrintable', 'perfHud3d', 'hint3dPerfHud', 'perfIterMs3d', 'perfKernel3d', 'perfStage3d',
    'perfStageCoarse3d', 'perfStageFine3d', 'perfEta3d', 'perfFinalField3d', 'MB'] satisfies Message[]
  expect(Object.keys(messages).sort()).toEqual(Object.keys(dictionaries.en).sort())
  for (const key of keys) {
    expect(messages[key].trim().length).toBeGreaterThan(0)
    if (language !== 'en' && !['MB', 'implicitStudio3d', 'renderQualityStudio3d', 'perfIterMs3d', 'perfKernel3d'].includes(key)) {
      expect(messages[key]).not.toBe(dictionaries.en[key])
    }
  }
  for (const key of keys.filter(key => key.startsWith('hint'))) expect(messages[key].length).toBeGreaterThan(60)
  for (const key of ['studioNote3d', 'studioBlocked3d'] as const) for (const token of ['{need}', '{budget}']) expect(messages[key]).toContain(token)
  expect(messages.studioBlocked3d).toContain('{ram}')
  expect(messages.strutBelowPrintable3d).toContain('{min}')
})

it('imports CAD at the Ultra grid instead of an undefined tier while Studio is selected', () => {
  setDeviceMemory(16)
  mountImplicit()
  select('#implicit-quality-3d', String(studioTier3D))
  expect(mount.querySelector<HTMLSelectElement>('#implicit-quality-3d')!.value).toBe(String(studioTier3D))
  const input = mount.querySelector<HTMLInputElement>('input[type="file"]')!
  const file = new File(['solid x\nendsolid x'], 'part.stl')
  Object.defineProperty(input, 'files', { value: [file], configurable: true })
  const before = ManualWorker.instances.length
  act(() => { input.dispatchEvent(new Event('change', { bubbles: true })) })
  const importer = ManualWorker.instances.slice(before).at(-1)!
  const request = importer.postMessage.mock.calls[0][0] as unknown as { tier: unknown, adaptive: boolean }
  expect(request.adaptive).toBe(false)
  expect(request.tier).toBeDefined()
  expect(request.tier).toBe(resolutions3D[resolutions3D.length - 1])
  expect(mount.querySelector('[role="alert"]')).toBeNull()
})

it('steps a selected Studio tier down to Ultra when a preset change pushes it over the memory budget', () => {
  const need = (preset: typeof presets3D[number]) => studioMemoryGate3D(presetStudioGrid3D(preset), 'hex8', 4).needMb
  const sorted = [...presets3D].sort((a, b) => need(a) - need(b))
  const small = sorted[0], large = sorted.at(-1)!
  expect(need(small)).toBeLessThan(need(large))
  // Budget (35 % of the RAM) lies between the two presets' estimates.
  setDeviceMemory((need(small) + need(large)) / 2 / 1024 / 0.35)
  mountImplicit()
  select('#implicit-preset-3d', small)
  select('#implicit-quality-3d', String(studioTier3D))
  const tier = () => mount.querySelector<HTMLSelectElement>('#implicit-quality-3d')!
  expect(tier().value).toBe(String(studioTier3D))
  expect(tier().options[studioTier3D].disabled).toBe(false)
  select('#implicit-preset-3d', large)
  expect(tier().options[studioTier3D].disabled).toBe(true)
  expect(tier().value).toBe(String(studioTier3D - 1))
  expect(mount.querySelector('#implicit-studio-note-3d')?.textContent).toContain('Studio is unavailable')
})

const staleSkeletalFields = ['betaMax', 'continuation', 'penalStart', 'solveTolerance', 'liteFrames', 'sequencing', 'branching'] as const

it.each([['Ultra', '3'], ['Studio', '4']])(
  'switches Skeletal, Liquid and TPMS on the %s drone frame without stale skeletal params or a stuck error', (_, quality) => {
    setDeviceMemory(16)
    mountImplicit()
    select('#implicit-preset-3d', 'droneFrame')
    select('#implicit-quality-3d', quality)
    const style = (key: 'skeletalBionic3d' | 'organicBionic3d' | 'tpmsLattice3d') => {
      settlePreview()
      act(() => button(dictionaries.en[key]).click())
    }
    expect(previewCommand().problem.params.symmetry).toBe('xzDiag')
    const branching = () => mount.querySelector<HTMLInputElement>('#implicit-bone-branching-3d-toggle')!
    const alert = () => mount.querySelector('[role="alert"]')

    // Bone branching and grid sequencing both live on the skeletal run.
    settlePreview()
    act(() => branching().click())
    const skeletal = previewCommand().problem.params
    expect(skeletal).toMatchObject({ betaMax: 32, continuation: 'adaptive', penalStart: 1.5, solveTolerance: 'adaptive', liteFrames: true })
    expect(skeletal.branching).toBeDefined()
    expect(skeletal.sequencing).toBeDefined()
    expect(() => validateProblem3D(previewCommand().problem)).not.toThrow()

    settlePreview()
    // A worker error on the skeletal run must not survive a style switch.
    act(() => ManualWorker.instances.filter(candidate => latestPreviewCommand3D(candidate)).at(-1)!.onmessage?.({ data: { type: 'error', issue: 'settings3dError' } }))
    expect(alert()).not.toBeNull()

    for (const next of ['organicBionic3d', 'tpmsLattice3d', 'skeletalBionic3d', 'tpmsLattice3d', 'organicBionic3d'] as const) {
      style(next)
      const { problem } = previewCommand()
      expect(alert(), next).toBeNull()
      expect(() => validateProblem3D(problem), next).not.toThrow()
      expect(problem.params.symmetry, next).toBe('xzDiag')
      if (next === 'skeletalBionic3d') {
        expect(problem.params).toMatchObject({ betaMax: 32, penalStart: 1.5, heaviside: true })
        expect(problem.params.branching).toBeUndefined()
        expect(branching().checked).toBe(false)
      } else {
        for (const field of staleSkeletalFields) expect(problem.params[field], `${next} ${field}`).toBeUndefined()
        expect(problem.params).toMatchObject({ heaviside: false, volFrac: 0.26, rmin: 1.8, penal: 3 })
      }
    }
    expect(alert()).toBeNull()
  }, 60_000)
