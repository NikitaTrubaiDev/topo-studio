// @vitest-environment happy-dom

import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { LanguageContext, LengthUnitContext } from '../../i18n'
import { dictionaries, languages } from '../../i18n/dictionaries'
import { marchingCubes } from '../../solver3d/marchingCubes'
import { makePreset3D, presetGrid3D } from '../../solver3d/presets3d'
import { Simp3D, validateProblem3D } from '../../solver3d/simp3d'
import { ProblemError3D } from '../../solver3d/types3d'
import type { Preview3D, WorkerCommand3D } from '../../workers/protocol3d'
import { Tooltip } from '../Tooltip'
import { SectionPlanes3D, surfaceMesh } from '../Viewport3D'
import ImplicitWorkbench3D from '../ImplicitWorkbench3D'
import Workbench3D from '../Workbench3D'

let mount: HTMLDivElement
let root: Root

beforeEach(() => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('Worker', class {
    onmessage?: (event: { data: Preview3D }) => void
    postMessage(command: WorkerCommand3D) {
      if (command.type !== 'preview') return
      const data: Preview3D = { type: 'preview', requestId: command.requestId, density: new Float64Array() }
      try {
        validateProblem3D(command.problem)
      } catch (error) {
        data.issue = error instanceof ProblemError3D ? error.code : 'workerError'
      }
      this.onmessage?.({ data })
    }
    terminate() {}
  })
  mount = document.body.appendChild(document.createElement('div'))
  root = createRoot(mount)
})

afterEach(() => {
  act(() => root.unmount())
  mount.remove()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function choose(select: HTMLSelectElement, value: string) {
  act(() => {
    select.value = value
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
}

it.each(languages)('disables incompatible L-bracket symmetry, resets YZ, and explains the restriction in %s', language => {
  act(() => root.render(<LanguageContext.Provider value={language}>
    <Workbench3D active={false} header={transport => transport} />
  </LanguageContext.Provider>))
  const preset = mount.querySelector<HTMLSelectElement>('#preset-3d')!
  const symmetry = mount.querySelector<HTMLSelectElement>('#symmetry-3d')!
  choose(symmetry, 'yz')
  expect(symmetry.value).toBe('yz')
  choose(preset, 'lBracket3d')
  expect(symmetry.value).toBe('none')
  expect(Array.from(symmetry.options).filter(option => option.disabled).map(option => option.value)).toEqual(['x', 'y', 'xz', 'yz', 'xyz', 'xzDiag'])
  const note = document.getElementById(symmetry.getAttribute('aria-describedby')!)
  expect(note?.textContent).toBe(dictionaries[language].lBracketSymmetry3d)
  expect(mount.querySelector('.engineering small:last-child')?.textContent).toBe(dictionaries[language].simpSafetyEstimate3d)
  choose(preset, 'cantilever3d')
  // The 8-way diagonal symmetry needs a square X-Z footprint; the 120 x 40 mm cantilever has none.
  expect(Array.from(symmetry.options).filter(option => option.disabled).map(option => option.value)).toEqual(['xzDiag'])
  choose(symmetry, 'z')
  choose(preset, 'lBracket3d')
  expect(symmetry.value).toBe('z')
})

it('shows the physical filter radius and adapts stretched cells before running', () => {
  act(() => root.render(<Workbench3D active={false} header={transport => transport} />))
  const width = mount.querySelector<HTMLInputElement>('#widthMm-3d')!
  const play = mount.querySelector<HTMLButtonElement>('button.play')!
  const step = Array.from(mount.querySelectorAll<HTMLButtonElement>('.transport button')).find(button => button.textContent?.includes('Step'))!
  expect(mount.querySelector('#rmin-3d')?.getAttribute('aria-valuetext')).toBe('4.5 mm')
  expect(document.getElementById(width.getAttribute('aria-describedby')!)?.textContent).toContain('4:1')
  expect(play.disabled || step.disabled).toBe(false)
  act(() => {
    width.value = '10000'
    width.dispatchEvent(new FocusEvent('focusout', { bubbles: true }))
  })
  expect(mount.querySelector('[role="alert"]')).toBeNull()
  expect(mount.querySelector('#widthMm-3d')).toHaveProperty('value', '10000')
  expect(mount.querySelector('#aspect-ratio-3d')?.textContent).toContain('Proportional grid')
  expect(play.disabled || step.disabled).toBe(false)
})

it('keeps a section at the same percentage when the displayed unit changes', () => {
  const grid = { ...presetGrid3D([24, 12, 8]), widthMm: 300.000000000001 }
  for (const [unit, text] of [['mm', '225 mm'], ['cm', '22.5 cm'], ['m', '0.225 m']] as const) {
    act(() => root.render(<LengthUnitContext.Provider value={unit}>
      <SectionPlanes3D sections={[0.75, 1, 1]} setSections={() => {}} grid={grid} />
    </LengthUnitContext.Provider>))
    const slider = mount.querySelector('input')!
    expect(slider.valueAsNumber).toBe(75)
    expect(slider.getAttribute('aria-valuetext')).toBe(text)
  }
})

it('portals tooltips into the nearest open dialog or the body', () => {
  vi.useFakeTimers()
  act(() => root.render(<>
    <dialog open><dialog open id="inner">
      <Tooltip message="hint3dThreshold" info="Threshold"><label>Threshold</label></Tooltip>
    </dialog></dialog>
    <dialog><Tooltip message="hint3dDimensions" info="Dimensions"><span>Dimensions</span></Tooltip></dialog>
  </>))
  function show(id: string) {
    const button = mount.querySelector<HTMLButtonElement>(`button[aria-label="Help for ${id}"]`)!
    act(() => { button.click(); vi.runAllTimers() })
    return document.getElementById(button.getAttribute('aria-describedby')!)!
  }
  expect(show('Threshold').parentElement).toBe(document.getElementById('inner'))
  expect(show('Dimensions').parentElement).toBe(document.body)
})

it('renders finite clamped colors with non-finite stress, density, or scale inputs', () => {
  const grid = presetGrid3D([4, 2, 2])
  const problem = makePreset3D('cantilever3d', grid)
  const frame = { ...new Simp3D(problem).step(), iterMs: 1 }
  const surface = marchingCubes(new Float64Array(frame.density.length).fill(1), grid)
  frame.vonMises.fill(3)
  frame.vonMises[0] = NaN
  frame.vonMises[1] = Infinity
  frame.vonMises[2] = -10
  frame.density[3] = Infinity
  frame.p95VonMises = NaN
  frame.maxVonMises = Infinity
  const mesh = surfaceMesh(problem, surface, [], frame)
  const colors = mesh.geometry.getAttribute('color').array
  expect(colors.length).toBe(surface.vertices.length)
  expect(colors.every(value => Number.isFinite(value) && value >= 0 && value <= 1)).toBe(true)
  expect(new Set(colors).size).toBeGreaterThan(3)
  mesh.geometry.dispose()
  mesh.material.dispose()
})

it.each(languages)('shows the three element modes, the high resolution, and mesh controls in %s', language => {
  act(() => root.render(<LanguageContext.Provider value={language}>
    <Workbench3D active={false} header={transport => transport} />
  </LanguageContext.Provider>))
  const dictionary = dictionaries[language]
  const type = mount.querySelector<HTMLSelectElement>('#element-type-3d')!
  const resolution = mount.querySelector<HTMLSelectElement>('#resolution-3d')!
  expect(Array.from(type.options, option => option.textContent)).toEqual([dictionary.hex8Elements3d, dictionary.tet4Elements3d, dictionary.adaptiveTet4Elements3d])
  expect(Array.from(resolution.options, option => option.textContent?.endsWith('64 × 32 × 24'))).toContain(true)
  choose(resolution, '2')
  const count = () => mount.querySelector('.telemetry dd')?.textContent?.replace(/[^\d]/g, '')
  expect(count()).toBe('49152')
  choose(type, 'tet4')
  expect(count()).toBe('245760')
  const labels = Array.from(mount.querySelectorAll('label, button'), element => element.textContent)
  expect(labels).toContain(dictionary.meshWireframe3d)
  expect(labels).toContain(dictionary.femMesh3d)
  expect(labels).toContain(dictionary.removedGhost3d)
  expect(labels).not.toContain(dictionary.implicitView3d)
  for (const key of ['hint3dElementType', 'hint3dMeshWireframe', 'hint3dMeshThreshold', 'hint3dFemMesh', 'hint3dElementCount'] as const) {
    expect(dictionary[key].length).toBeGreaterThan(20)
    if (language !== 'en') expect(dictionary[key]).not.toBe(dictionaries.en[key])
  }
})

it('names the English Hex8 option Bricks for rectangular cells', () => {
  expect(dictionaries.en.hex8Elements3d).toBe('Hex8 (Bricks)')
})

it('shows section planes and keeps boundary placement visible without exposing FEM views in the implicit tab', () => {
  act(() => root.render(<ImplicitWorkbench3D active={false} header={transport => transport} />))
  function labels() { return Array.from(mount.querySelectorAll('label, button'), node => node.textContent) }
  expect(labels()).not.toContain(dictionaries.en.meshWireframe3d)
  expect(labels()).not.toContain(dictionaries.en.removedGhost3d)
  expect(labels()).not.toContain(dictionaries.en.femMesh3d)
  expect(labels()).toContain(dictionaries.en.boundaryAddLoad3d)
  expect(mount.querySelectorAll('.section-planes-3d input')).toHaveLength(3)
  expect(mount.querySelector('.boundary-editor-3d h2')?.textContent).toBe(dictionaries.en.boundaryStudio3d)
  const loadTool = Array.from(mount.querySelectorAll<HTMLButtonElement>('.boundary-tools-3d button'))
    .find(button => button.textContent === dictionaries.en.boundaryAddLoad3d)!
  act(() => loadTool.click())
  expect(labels()).toContain(dictionaries.en.boundaryBore3d)
  expect(mount.querySelector('.load-list-3d li')).not.toBeNull()
})
