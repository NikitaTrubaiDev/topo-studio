// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { BufferGeometry } from 'three'
import { materials } from '../../solver/presets'
import { defaultImplicitSettings } from '../../solver3d/implicitSdf'
import { defaultParams3D, makePreset3D, presetGrid3D, resolutions3D } from '../../solver3d/presets3d'
import { draftPixelBudget3D, studioIdleMs3D, studioPixelBudget3D, Viewport3D, viewportPixelRatio3D } from '../Viewport3D'

const disposeRenderer = vi.hoisted(() => vi.fn())
const rendererCalls = vi.hoisted(() => ({ ratios: [] as number[], renders: 0 }))

vi.mock('three', async importOriginal => ({
  ...await importOriginal<typeof import('three')>(),
  WebGLRenderer: class {
    dispose = disposeRenderer
    ratio = 1
    getPixelRatio() { return this.ratio }
    setPixelRatio(ratio: number) { this.ratio = ratio; rendererCalls.ratios.push(ratio) }
    setSize() {}
    render() { rendererCalls.renders++ }
  },
}))

it('refits the implicit preset view in place and keeps one renderer through scene disposal', () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  const getContext = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({} as WebGL2RenderingContext)
  const disposeGeometry = vi.spyOn(BufferGeometry.prototype, 'dispose')
  const mount = document.body.appendChild(document.createElement('div'))
  const root = createRoot(mount)
  const grid = presetGrid3D(resolutions3D[0])
  const problem = makePreset3D('archBridge3d', grid, defaultParams3D, materials.steel)
  const resized = { ...problem, grid: { ...grid, widthMm: grid.widthMm + 10 } }
  const sections = [0.6, 1, 1]
  const show = (active: boolean, next = problem, mountingFace = false) => act(() => root.render(<Viewport3D active={active} problem={next}
    density={undefined} mode="auto" setMode={() => {}} view="implicit" surface={undefined} frame={undefined}
    implicit={{ settings: defaultImplicitSettings, color: 'titanium', failed: false, pending: false, sections, showEditor: false, mountingFace }}
    threshold={0.35} setThreshold={() => {}} editor={{ tool: 'orbit', setTool() {}, force: { fx: 0, fy: 0, fz: 0 },
      caseId: problem.loadCases[0].id, place() {}, remove() {} }} />))

  try {
    show(false)
    expect(getContext).not.toHaveBeenCalled()
    show(true)
    const canvas = mount.querySelector('canvas')
    const priorDisposals = disposeGeometry.mock.calls.length
    show(true, problem, true)
    expect(disposeGeometry).toHaveBeenCalledTimes(priorDisposals)
    show(false)
    expect(disposeGeometry.mock.calls.length).toBeGreaterThan(priorDisposals)
    show(true)
    show(true, resized)
    expect(mount.querySelector('canvas')).toBe(canvas)
    expect(getContext).toHaveBeenCalledTimes(1)
    expect(disposeRenderer).not.toHaveBeenCalled()
  } finally {
    act(() => root.unmount())
    mount.remove()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  }
  expect(disposeRenderer).toHaveBeenCalledOnce()
})

it('budgets implicit pixels: full studio frames at rest, 0.35 MP drafts while the camera moves', () => {
  expect(viewportPixelRatio3D(1920, 1080, 2, true, 'studio') ** 2 * 1920 * 1080).toBeCloseTo(studioPixelBudget3D, -1)
  expect(viewportPixelRatio3D(1920, 1080, 2, true, 'draft') ** 2 * 1920 * 1080).toBeCloseTo(draftPixelBudget3D, -1)
  expect(viewportPixelRatio3D(400, 300, 3, true, 'studio')).toBe(2)
  expect(viewportPixelRatio3D(1920, 1080, 1.5, false, 'draft')).toBe(1.5)

  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('devicePixelRatio', 2)
  const frames: FrameRequestCallback[] = []
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => frames.push(callback))
  vi.stubGlobal('cancelAnimationFrame', () => {})
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({} as WebGL2RenderingContext)
  vi.spyOn(HTMLCanvasElement.prototype, 'clientWidth', 'get').mockReturnValue(1000)
  vi.spyOn(HTMLCanvasElement.prototype, 'clientHeight', 'get').mockReturnValue(700)
  const flush = () => { for (const frame of frames.splice(0)) frame(0) }
  const studio = viewportPixelRatio3D(1000, 700, 2, true, 'studio'), draft = viewportPixelRatio3D(1000, 700, 2, true, 'draft')
  const mount = document.body.appendChild(document.createElement('div'))
  const root = createRoot(mount)
  const grid = presetGrid3D(resolutions3D[0])
  const problem = makePreset3D('archBridge3d', grid, defaultParams3D, materials.steel)
  const show = (renderQuality?: 'auto' | 'draft' | 'studio') => act(() => root.render(<Viewport3D active problem={problem}
    density={undefined} mode="auto" setMode={() => {}} view="implicit" surface={undefined} frame={undefined} renderQuality={renderQuality}
    implicit={{ settings: defaultImplicitSettings, color: 'blastedTitanium', failed: false, pending: false, sections: [1, 1, 1], showEditor: false }}
    threshold={0.35} setThreshold={() => {}} editor={{ tool: 'orbit', setTool() {}, force: { fx: 0, fy: 0, fz: 0 },
      caseId: problem.loadCases[0].id, place() {}, remove() {} }} />))
  try {
    show()
    flush()
    const canvas = mount.querySelector('canvas')!
    expect(canvas.dataset.renderQuality).toBe('studio')
    expect(rendererCalls.ratios.at(-1)).toBeCloseTo(studio, 12)
    const renders = rendererCalls.renders
    // Orbit: draft frames until the camera rests for 150 ms.
    canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: 30 }))
    flush()
    expect(canvas.dataset.renderQuality).toBe('draft')
    expect(rendererCalls.ratios.at(-1)).toBeCloseTo(draft, 12)
    expect(1000 * 700 * draft ** 2).toBeLessThanOrEqual(draftPixelBudget3D + 1e-6)
    vi.advanceTimersByTime(studioIdleMs3D - 1)
    expect(frames).toHaveLength(0)
    vi.advanceTimersByTime(1)
    expect(frames).toHaveLength(1)
    flush()
    expect(canvas.dataset.renderQuality).toBe('studio')
    expect(rendererCalls.ratios.at(-1)).toBeCloseTo(studio, 12)
    expect(rendererCalls.renders).toBe(renders + 2)
    // Idle viewports schedule nothing.
    vi.advanceTimersByTime(10_000)
    expect(frames).toHaveLength(0)
    // A fixed quality overrides the automatic switch.
    show('draft')
    flush()
    expect(canvas.dataset.renderQuality).toBe('draft')
    show('studio')
    canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: 30 }))
    flush()
    expect(canvas.dataset.renderQuality).toBe('studio')
  } finally {
    act(() => root.unmount())
    mount.remove()
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  }
})
