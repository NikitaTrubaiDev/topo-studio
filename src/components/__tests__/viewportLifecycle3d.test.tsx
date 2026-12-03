// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { BufferGeometry, Vector3, type PerspectiveCamera, type Scene } from 'three'
import { materials } from '../../solver/presets'
import { defaultImplicitSettings } from '../../solver3d/implicitSdf'
import { defaultParams3D, makePreset3D, presetGrid3D, resolutions3D } from '../../solver3d/presets3d'
import { SurfacePicking3D } from '../../solver3d/surfacePicking3d'
import { nodeIndex3D } from '../../solver3d/types3d'
import { createGpuTimer, draftPixelBudget3D, studioIdleMs3D, studioPixelBudget3D, Viewport3D, viewportPixelRatio3D } from '../Viewport3D'

const disposeRenderer = vi.hoisted(() => vi.fn())
const rendererCalls = vi.hoisted(() => ({ ratios: [] as number[], renders: 0, camera: undefined as PerspectiveCamera | undefined }))

vi.mock('three', async importOriginal => ({
  ...await importOriginal<typeof import('three')>(),
  WebGLRenderer: class {
    dispose = disposeRenderer
    ratio = 1
    getPixelRatio() { return this.ratio }
    setPixelRatio(ratio: number) { this.ratio = ratio; rendererCalls.ratios.push(ratio) }
    setSize() {}
    render(_scene: Scene, camera: PerspectiveCamera) { rendererCalls.renders++; rendererCalls.camera = camera }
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

it('sweeps the stock between continuous eraser hits and starts fresh after a miss or canvas exit', () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  const frames: FrameRequestCallback[] = []
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => frames.push(callback))
  vi.stubGlobal('cancelAnimationFrame', () => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({} as WebGL2RenderingContext)
  const size = 600
  vi.spyOn(HTMLCanvasElement.prototype, 'clientWidth', 'get').mockReturnValue(size)
  vi.spyOn(HTMLCanvasElement.prototype, 'clientHeight', 'get').mockReturnValue(size)
  vi.spyOn(HTMLCanvasElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, size, size))
  const mount = document.body.appendChild(document.createElement('div'))
  const root = createRoot(mount)
  const grid = { ...presetGrid3D([12, 6, 4]), widthMm: 120, heightMm: 60, depthMm: 40 }
  const nodes = [3, 6, 9].map(x => nodeIndex3D(grid, x, 3, 2))
  const preset = makePreset3D('cantilever3d', grid)
  const problem = { ...preset, supports: nodes.map(node => ({ ...preset.supports[0], node })), loadCases: [{ id: 'case-1', forces: [] }] }
  const stock = new SurfacePicking3D({
    vertices: Float64Array.of(10, 15, 20, 110, 15, 20, 110, 45, 20, 10, 45, 20),
    triangles: Uint32Array.of(0, 1, 2, 0, 2, 3),
  }, grid)
  const apply = vi.fn()
  try {
    act(() => root.render(<Viewport3D active problem={problem} density={undefined} mode="auto" setMode={() => {}} view="cad"
      threshold={0.35} setThreshold={() => {}} editor={{ tool: 'erase', setTool() {}, force: { fx: 0, fy: 0, fz: 0 }, caseId: 'case-1',
        regions: { selection: 'point', select() {}, getPicker: () => stock, radiusMm: 1, gravity: false, place() {}, remove() {},
          erase: { radiusMm: 1, minMm: 0.5, maxMm: 10, setRadiusMm() {}, target: 'supports', setTarget() {}, apply } } }} />))
    act(() => [...mount.querySelectorAll('button')].find(button => button.textContent === 'Front')!.click())
    frames.splice(0).forEach(frame => frame(0))
    const camera = rendererCalls.camera!
    camera.updateMatrixWorld()
    const screen = (x: number, y: number) => {
      const projected = new Vector3(x, y, 20).project(camera)
      return { clientX: (projected.x + 1) * size / 2, clientY: (1 - projected.y) * size / 2 }
    }
    const canvas = mount.querySelector('canvas')!
    const left = screen(30, 30)
    const right = screen(90, 30)
    const send = (type: string, position: ReturnType<typeof screen>) => canvas.dispatchEvent(new PointerEvent(type, {
      ...position, pointerId: 1, pointerType: 'mouse', button: 0, buttons: type === 'pointerup' ? 0 : 1,
    }))
    const stroke = (interruption?: () => void) => {
      apply.mockClear()
      act(() => {
        send('pointerdown', left)
        interruption?.()
        send('pointermove', right)
        send('pointerup', right)
      })
      expect(apply).toHaveBeenCalledOnce()
    }
    const entries = nodes.map(node => ({ kind: 'nodalSupport', node }))
    for (const interrupt of [
      () => send('pointermove', screen(60, 5)),
      () => send('pointermove', { clientX: -10, clientY: left.clientY }),
      () => send('pointerleave', { clientX: -10, clientY: left.clientY }),
    ]) {
      stroke(interrupt)
      expect(apply).toHaveBeenCalledWith([entries[0], entries[2]])
    }
    stroke()
    expect(apply).toHaveBeenCalledWith(entries)
  } finally {
    act(() => root.unmount())
    mount.remove()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  }
})

function fakeTimerContext(state: { lost: boolean, available: boolean | null, disjoint: boolean | null }) {
  const extension = { TIME_ELAPSED_EXT: 1, GPU_DISJOINT_EXT: 2 }
  const gl = {
    QUERY_RESULT_AVAILABLE: 10, QUERY_RESULT: 11,
    getExtension: () => extension,
    isContextLost: () => state.lost,
    createQuery: () => ({}),
    beginQuery() {}, endQuery() {},
    deleteQuery: vi.fn(),
    getQueryParameter: (_query: unknown, name: number) => name === 10 ? state.available : 5e6,
    getParameter: () => state.disjoint,
  }
  return gl
}

it('stops polling the GPU timer on context loss and caps pending polls so idle viewports never spin RAF', () => {
  const frames: FrameRequestCallback[] = []
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => frames.push(callback))
  vi.stubGlobal('cancelAnimationFrame', () => {})
  try {
    // Context lost after the query was issued: no further frames, query released.
    const state = { lost: false, available: false as boolean | null, disjoint: false as boolean | null }
    const gl = fakeTimerContext(state)
    const timer = createGpuTimer({ getContext: () => gl as unknown as WebGL2RenderingContext })
    const done = vi.fn()
    timer.measure(() => {}, done)
    expect(frames).toHaveLength(1)
    state.lost = true
    state.available = null
    state.disjoint = null
    frames.splice(0).forEach(frame => frame(0))
    expect(frames).toHaveLength(0)
    expect(gl.deleteQuery).toHaveBeenCalledOnce()
    expect(done).not.toHaveBeenCalled()

    // Null query answers without an explicit loss flag also abort.
    const nullState = { lost: false, available: null as boolean | null, disjoint: null as boolean | null }
    const nullGl = fakeTimerContext(nullState)
    const nullTimer = createGpuTimer({ getContext: () => nullGl as unknown as WebGL2RenderingContext })
    nullTimer.measure(() => {}, done)
    frames.splice(0).forEach(frame => frame(0))
    expect(frames).toHaveLength(0)
    expect(nullGl.deleteQuery).toHaveBeenCalledOnce()

    // A result that never becomes available is abandoned after 30 polls.
    const slowState = { lost: false, available: false as boolean | null, disjoint: false as boolean | null }
    const slowGl = fakeTimerContext(slowState)
    const slow = createGpuTimer({ getContext: () => slowGl as unknown as WebGL2RenderingContext })
    slow.measure(() => {}, done)
    let polls = 0
    while (frames.length && polls < 200) { frames.splice(0).forEach(frame => frame(0)); polls++ }
    expect(polls).toBe(30)
    expect(frames).toHaveLength(0)
    expect(slowGl.deleteQuery).toHaveBeenCalledOnce()
    expect(done).not.toHaveBeenCalled()

    // A normal result is still reported, and dispose releases a pending query.
    const okState = { lost: false, available: true as boolean | null, disjoint: false as boolean | null }
    const okGl = fakeTimerContext(okState)
    const ok = createGpuTimer({ getContext: () => okGl as unknown as WebGL2RenderingContext })
    ok.measure(() => {}, done)
    frames.splice(0).forEach(frame => frame(0))
    expect(done).toHaveBeenCalledWith(5)
    okState.available = false
    ok.measure(() => {}, done)
    ok.dispose()
    expect(okGl.deleteQuery).toHaveBeenCalledTimes(2)
  } finally {
    vi.unstubAllGlobals()
  }
})
