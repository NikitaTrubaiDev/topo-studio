// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import { BufferGeometry } from 'three'
import { materials } from '../../solver/presets'
import { defaultImplicitSettings } from '../../solver3d/implicitSdf'
import { defaultParams3D, makePreset3D, presetGrid3D, resolutions3D } from '../../solver3d/presets3d'
import { Viewport3D } from '../Viewport3D'

const disposeRenderer = vi.hoisted(() => vi.fn())

vi.mock('three', async importOriginal => ({
  ...await importOriginal<typeof import('three')>(),
  WebGLRenderer: class {
    dispose = disposeRenderer
    getPixelRatio() { return 1 }
    setPixelRatio() {}
    setSize() {}
    render() {}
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
