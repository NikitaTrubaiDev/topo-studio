// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { acknowledgePreview3D, latestPreviewCommand3D } from './solverPreviewHarness3d'
import App, { type WorkbenchProps } from '../../App'
import { LanguageContext } from '../../i18n'
import { dictionaries, languages, type Language } from '../../i18n/dictionaries'
import type { StoredSession3D } from '../../project/autosave3d'
import { parseProject3D, serializeProject3D, type Project3D } from '../../project/project3d'
import { fixtureRun, projectFixture } from '../../project/__tests__/fixtures3d'
import { defaultImplicitSettings, shellInfillDefaults } from '../../solver3d/implicitSdf'
import { resolvePresetGrid3D, studioTier3D } from '../../solver3d/presets3d'
import type { WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import Workbench3D from '../Workbench3D'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'

const mocks = vi.hoisted(() => ({
  download: vi.fn(), capture: vi.fn<() => string | undefined>(), generate: vi.fn(),
  viewport: vi.fn(), read: vi.fn<() => Promise<StoredSession3D | undefined>>(), clear: vi.fn(),
}))
vi.mock('../ExportDialog', async original => ({
  ...await original<typeof import('../ExportDialog')>(),
  download: mocks.download,
}))
vi.mock('../Viewport3D', async original => {
  const { useImperativeHandle } = await import('react')
  return {
    ...await original<typeof import('../Viewport3D')>(),
    Viewport3D: (props: Parameters<typeof import('../Viewport3D')['Viewport3D']>[0]) => {
      mocks.viewport(props)
      useImperativeHandle(props.captureRef, () => ({ capture: mocks.capture }), [])
      return null
    },
  }
})
vi.mock('../../export/report3d', async () => ({
  buildReportData3D: (await import('../../export/reportData3d')).buildReportData3D,
  generateReport3D: mocks.generate,
  captureReportImage3D: async (capture: () => string | undefined) => capture(),
  afterPaint3D: async () => {},
}))
vi.mock('../../project/autosave3d', () => ({
  openAutosave3D: () => ({ read: mocks.read, clear: mocks.clear, write: async () => 'saved' }),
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
  mocks.read.mockResolvedValue(undefined)
  mocks.clear.mockResolvedValue(undefined)
  mocks.capture.mockReturnValue('data:image/png;base64,PNG')
  mocks.generate.mockResolvedValue(undefined)
  ManualWorker.instances = []
  localStorage.clear()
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

function render(options: Partial<WorkbenchProps> = {}, language: Language = 'en', implicit = false) {
  const Pane = implicit ? ImplicitWorkbench3D : Workbench3D
  act(() => root.render(<LanguageContext.Provider value={language}>
    <Pane active header={transport => transport} {...options} />
  </LanguageContext.Provider>))
}
const get = <T extends HTMLElement = HTMLElement>(selector: string) => mount.querySelector<T>(selector)!
const click = (selector: string) => act(() => get(selector).click())
const receive = (worker: ManualWorker, data: WorkerEvent3D) => act(() => worker.onmessage?.({ data }))

function latest(expectRestore = false) {
  const worker = ManualWorker.instances.filter(w => w.postMessage.mock.calls[0]?.[0].type === 'preview').at(-1)!
  const posted = () => worker.postMessage.mock.calls.map(([command]) => command)
  const sincePreview = () => posted().slice(posted().lastIndexOf(latestPreviewCommand3D(worker)!))
  if (expectRestore && sincePreview()[1]?.type !== 'restore') acknowledgePreview3D(worker)
  const commands = sincePreview()
  const preview = latestPreviewCommand3D(worker)
  if (!preview) throw Error('Expected preview')
  const restore = commands[1]
  return { worker, preview, restore, commands }
}

function ready() {
  const { worker, preview, restore } = latest(true)
  if (restore.type !== 'restore') throw Error('Expected restore')
  receive(worker, { type: 'preview', requestId: preview.requestId, density: restore.frame.density })
  receive(worker, { type: 'restored', requestId: restore.requestId, engine: 'js' })
  return worker
}

async function file(contents: string) {
  const input = get<HTMLInputElement>('.project-file-3d')
  Object.defineProperty(input, 'files', { configurable: true, value: [{ text: async () => contents }] })
  await act(async () => { input.dispatchEvent(new Event('change', { bubbles: true })) })
}

function implicitFixture(): Project3D {
  return { ...projectFixture(), mode: 'implicit3d',
    implicit: { settings: { ...defaultImplicitSettings, ...shellInfillDefaults, style: 'shellInfill' },
      latticeMemory: {}, surfaceTension: 0.24, color: 'aluminum', exportResolution: 64 } }
}

it('restores the display immediately and saves a validated project after capturing the optimizer', async () => {
  render()
  const project = projectFixture()
  project.params.volFrac = 0.33
  await file(serializeProject3D(project))
  expect(latest(true).commands.map(command => command.type)).toEqual(['preview', 'restore'])
  expect(get<HTMLInputElement>('#volFrac-3d').value).toBe('0.33')
  expect(get('.telemetry').textContent).toContain('423')
  expect(get<HTMLButtonElement>('.verify-button-3d').disabled).toBe(true)
  expect(get<HTMLButtonElement>('.project-button-3d').disabled).toBe(true)
  const worker = ready()
  expect(get('.verification-3d').textContent).toContain(dictionaries.en.verifiedPeak3d)
  expect(get<HTMLButtonElement>('.verify-button-3d').disabled).toBe(false)
  click('.project-button-3d')
  const capture = worker.postMessage.mock.lastCall![0]
  if (capture.type !== 'capture') throw new Error('Expected capture')
  await act(async () => worker.onmessage?.({ data: { type: 'captured', requestId: capture.requestId } }))
  expect(mocks.download).toHaveBeenCalledOnce()
  const [json, extension, mime] = mocks.download.mock.lastCall!
  expect(extension).toBe('topostudio.json')
  expect(mime).toBe('application/json')
  const saved = parseProject3D(json)
  expect(saved.solved?.frame.density).toEqual(project.solved?.frame.density)
  expect(saved.solved?.verification).toEqual(project.solved?.verification)
  expect(saved.params.volFrac).toBe(0.33)
  expect(saved.model.kind === 'preset' ? saved.model.grid : undefined).toEqual({ nelx: 32, nely: 16, nelz: 16 })
})

it('restores a legacy v1 resized preset project on its original grid and persists v2 with that grid on save', async () => {
  render()
  const legacy = projectFixture()
  legacy.schemaVersion = 1
  legacy.model = { kind: 'preset', preset: 'cantilever3d', size: { widthMm: 120, heightMm: 60, depthMm: 120 } }
  legacy.solved = fixtureRun(32 * 16 * 16)
  await file(serializeProject3D(legacy))
  const { preview, restore } = latest(true)
  expect(preview.problem.grid).toEqual({ widthMm: 120, heightMm: 60, depthMm: 120, nelx: 32, nely: 16, nelz: 16 })
  expect(restore.type === 'restore' ? restore.frame.density.length : 0).toBe(8192)
  const worker = ready()
  click('.project-button-3d')
  const capture = worker.postMessage.mock.lastCall![0]
  if (capture.type !== 'capture') throw new Error('Expected capture')
  await act(async () => worker.onmessage?.({ data: { type: 'captured', requestId: capture.requestId } }))
  const saved = parseProject3D(mocks.download.mock.lastCall![0])
  expect(saved.schemaVersion).toBe(2)
  expect(saved.model).toEqual({ kind: 'preset', preset: 'cantilever3d', size: { widthMm: 120, heightMm: 60, depthMm: 120 },
    grid: { nelx: 32, nely: 16, nelz: 16 } })
})

it('rejects an unsolved preset save with oversized grid counts without crashing the workbench', async () => {
  render()
  const before = latest().worker
  const oversized = projectFixture()
  oversized.solved = undefined
  oversized.model = { kind: 'preset', preset: 'cantilever3d', size: { widthMm: 120, heightMm: 60, depthMm: 40 },
    grid: { nelx: 2 ** 48, nely: 1, nelz: 1 } }
  await file(serializeProject3D(oversized))
  expect(get('[role=alert]').textContent).toContain(dictionaries.en.projectErrorDimensions3d.replace('{field}', 'model.grid'))
  expect(latest().worker).toBe(before)
})

it('resizes aeroBracket at Studio tier in ImplicitWorkbench3D and keeps quality labels synchronized', () => {
  Object.defineProperty(navigator, 'deviceMemory', { configurable: true, value: 16 })
  try {
    render({}, 'en', true)
    const settle = () => acknowledgePreview3D(latest().worker)
    const choose = (selector: string, value: string) => {
      settle()
      const element = get<HTMLSelectElement>(selector)
      act(() => {
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!.call(element, value)
        element.dispatchEvent(new Event('change', { bubbles: true }))
      })
    }
    const setLength = (selector: string, value: string) => {
      settle()
      const input = get<HTMLInputElement>(selector)
      act(() => {
        input.focus()
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(input, value)
        input.dispatchEvent(new Event('input', { bubbles: true }))
        input.blur()
      })
    }
    choose('#implicit-preset-3d', 'aeroBracket')
    choose('#implicit-quality-3d', '4')
    const quality = get<HTMLSelectElement>('#implicit-quality-3d')
    expect(quality.value).toBe('4')
    setLength('#widthMm-implicit-3d', '100')
    setLength('#heightMm-implicit-3d', '100')
    setLength('#depthMm-implicit-3d', '1')
    settle()
    const expected = resolvePresetGrid3D('aeroBracket', studioTier3D, false, { widthMm: 100, heightMm: 100, depthMm: 1 }).grid
    const { preview } = latest()
    expect(preview.problem.grid).toEqual(expected)
    expect(quality.options[studioTier3D].textContent).toContain([expected.nelx, expected.nely, expected.nelz].join('×'))
  } finally {
    Reflect.deleteProperty(navigator, 'deviceMemory')
  }
})

it('keeps restored complete transport controls disabled and continues stress on the same worker', () => {
  const project = projectFixture()
  project.solved!.state = 'complete'
  project.solved!.frame.done = true
  project.solved!.runStressMPa = 30
  project.controls.stressLimit = { enabled: true, manualMPa: 30 }
  render({ projectRequest: { id: 1, project } })
  const worker = ready()
  const transport = [...mount.querySelectorAll<HTMLButtonElement>('.transport button')]
  expect(get<HTMLButtonElement>('button.play').disabled).toBe(true)
  expect(transport.find(button => button.textContent?.endsWith(dictionaries.en.step))?.disabled).toBe(true)
  expect(transport.find(button => button.textContent?.endsWith(dictionaries.en.reset))?.disabled).toBe(false)
  expect(get<HTMLButtonElement>('.verify-button-3d').disabled).toBe(false)
  expect(mount.querySelector('#stress-limit-3d-continue')).toBeNull()
  const limit = get<HTMLInputElement>('#stress-limit-3d-mpa')
  act(() => {
    limit.focus()
    limit.value = '25'
    limit.blur()
  })
  expect(get<HTMLButtonElement>('#stress-limit-3d-continue').disabled).toBe(false)
  click('#stress-limit-3d-continue')
  expect(latest().worker).toBe(worker)
  expect(latest().commands.map(command => command.type)).toEqual(['preview', 'restore', 'continue', 'start'])
  expect(latest().commands[2]).toMatchObject({ stressConstraint: { maxStressMPa: 25 } })
})

it('plays a restored paused checkpoint on the existing worker', () => {
  render({ projectRequest: { id: 1, project: projectFixture() } })
  const worker = ready()
  expect(get<HTMLButtonElement>('button.play').disabled).toBe(false)
  click('button.play')
  expect(latest().worker).toBe(worker)
  expect(latest().commands.map(command => command.type)).toEqual(['preview', 'restore', 'start'])
})

it.each(languages)('localizes a malformed-load alert and preserves settings in %s', async language => {
  render({}, language)
  const before = latest().worker
  const value = get<HTMLInputElement>('#volFrac-3d').value
  await file('{')
  expect(get('[role=alert]').textContent).toContain(dictionaries[language].projectErrorJson3d)
  expect(latest().worker).toBe(before)
  expect(get<HTMLInputElement>('#volFrac-3d').value).toBe(value)
})

it('routes a cross-mode file without restarting the current worker', async () => {
  const openProject = vi.fn()
  render({ openProject })
  const before = latest().worker
  const project = implicitFixture()
  await file(serializeProject3D(project))
  expect(openProject).toHaveBeenCalledWith(project)
  expect(latest().worker).toBe(before)
})

it.each([false, true])('restores finish, sections and view after a report (capture throws=%s)', async fail => {
  const project = implicitFixture()
  project.view.mode = 'density'
  render({ projectRequest: { id: 1, project } }, 'en', true)
  ready()
  const prior = mocks.viewport.mock.lastCall![0]
  let finish!: () => void
  mocks.generate.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
  if (fail) mocks.capture.mockReturnValueOnce('primary').mockImplementationOnce(() => { throw new Error('Capture failed') })
  else mocks.capture.mockReturnValueOnce('primary').mockReturnValueOnce('secondary')
  const report = '.project-button-3d[aria-busy]'
  expect(get<HTMLButtonElement>(report).disabled).toBe(false)
  await act(async () => { get(report).click(); await vi.dynamicImportSettled() })
  const calls = mocks.viewport.mock.calls.map(([props]) => props)
  expect(calls.some(props => props.implicit?.sections[2] === 0.5)).toBe(true)
  const next = mocks.viewport.mock.lastCall![0]
  expect(next.implicit.color).toBe(prior.implicit.color)
  expect(next.implicit.sections).toEqual(prior.implicit.sections)
  expect(next.mode).toBe(prior.mode)
  if (fail) expect(get('[role=alert]').textContent).toContain(dictionaries.en.reportFailed3d)
  else {
    expect(get(report).getAttribute('aria-busy')).toBe('true')
    expect(mocks.generate.mock.lastCall?.[1]).toEqual({ primary: 'primary', secondary: 'secondary' })
    expect(mocks.generate.mock.lastCall?.[0].header.title).toBe(dictionaries.en.cantilever3d)
    await act(async () => finish())
    expect(get(report).getAttribute('aria-busy')).toBe('false')
    expect(mount.textContent).toContain(dictionaries.en.reportSaved3d)
  }
})

it.each(['restore', 'dismiss'] as const)('shows the startup banner and can %s a draft', async action => {
  const project = implicitFixture()
  mocks.read.mockResolvedValue({ project, savedAt: project.savedAt, title: project.title, mode: project.mode })
  await act(async () => root.render(<App />))
  await act(async () => { await vi.dynamicImportSettled() })
  expect(get('.recovery-banner-3d').textContent).toContain(dictionaries.en.restoreSession3d)
  await act(async () => { get(`.recovery-banner-3d button:nth-of-type(${action === 'restore' ? 1 : 2})`).click() })
  await act(async () => { await vi.dynamicImportSettled() })
  expect(mount.querySelector('.recovery-banner-3d')).toBeNull()
  if (action === 'restore') {
    expect(get('#tab-implicit').getAttribute('aria-selected')).toBe('true')
    expect(latest(true).commands.map(command => command.type)).toEqual(['preview', 'restore'])
    expect(get<HTMLInputElement>('#implicit-finish-3d').value).toBe('aluminum')
    expect(mocks.clear).not.toHaveBeenCalled()
  } else expect(mocks.clear).toHaveBeenCalledOnce()
})
