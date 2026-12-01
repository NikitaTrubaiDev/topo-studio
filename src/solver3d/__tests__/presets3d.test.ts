import { expect, it } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import { generateAdaptiveMesh3D } from '../adaptiveMesh3d'
import { rigidRank3D } from '../design3d'
import { prepareImplicitExport } from '../implicitExport'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings } from '../implicitSdf'
import { parseStl3D } from '../import3d'
import { LevelSet3D, levelSetRampIterations3D } from '../levelSet3d'
import {
  adaptiveResolutions3D, defaultParams3D, isEngineeringPreset3D, makePreset3D,
  presets3D, presetVolumeFraction3D, resolutions3D, resolvePresetGrid3D, type Preset3D,
} from '../presets3d'
import { Simp3D, validateProblem3D } from '../simp3d'
import { signedTriangleVolume6, type Surface3D } from '../surface3d'
import { isWatertight } from '../surfaceValidation3d'
import { cellSize, type SimpProblem3D, type Snapshot3D, type Vector3D } from '../types3d'
import { preflightAdaptiveSolver3D } from '../unstructuredTet4'
import { prepareMesh3D } from '../voxelize3d'
import { loadWasmBackend3D } from '../wasmBackend'

const implicitParams = (preset: Preset3D) => ({
  ...defaultParams3D, volFrac: presetVolumeFraction3D(preset, true),
  symmetry: isEngineeringPreset3D(preset) || preset === 'lBracket3d' ? 'none' as const : 'z' as const,
})

const organic = { ...defaultImplicitSettings, style: 'organicBionic' as const }
const engineeringPresets = presets3D.filter(isEngineeringPreset3D)

it.each([
  ['droneFrame', [220, 28, 220]],
  ['suspensionUpright', [110, 150, 44]],
  ['aeroBracket', [140, 84, 92]],
] as const)('%s uses its natural physical dimensions in both grid families', (preset, dimensions) => {
  for (const adaptive of [false, true]) {
    const { grid } = resolvePresetGrid3D(preset, 0, adaptive)
    expect([grid.widthMm, grid.heightMm, grid.depthMm]).toEqual(dimensions)
  }
})

it.each([
  ['droneFrame', [[0, 100, 0], [0, 100, 0]]],
  ['suspensionUpright', [[0, 1800, 1200], [-1500, 0, 0]]],
  ['aeroBracket', [[0, 3200, 1500], [0, 0, -1800]]],
] as const)('%s transmits the design loads in both cases', (preset, resultants) => {
  const { grid } = resolvePresetGrid3D(preset, 0)
  const problem = makePreset3D(preset, grid)
  const { forces } = validateProblem3D(problem)
  for (const [c, rhs] of forces.entries()) {
    const net = [0, 0, 0]
    for (let i = 0; i < rhs.length; i++) net[i % 3] += rhs[i]
    net.forEach((value, axis) => expect(value).toBeCloseTo(resultants[c][axis], 8))
  }
  const moments = problem.loadCases.flatMap(loadCase => (loadCase.loads ?? [])
    .filter(load => load.kind === 'torque').map(load => load.momentNm))
  expect(moments).toEqual({ droneFrame: [0.32, -0.32, -0.32, 0.32], suspensionUpright: [180], aeroBracket: [80] }[preset])
})

it.each(presets3D)('%s validates with feasible defaults at every quality and element type', preset => {
  for (const elementType of ['hex8', 'tet4', 'adaptiveTet4'] as const) {
    const adaptive = elementType === 'adaptiveTet4'
    const tiers = adaptive ? adaptiveResolutions3D : resolutions3D
    for (let tier = 0; tier < tiers.length; tier++) {
      const { grid, impossible } = resolvePresetGrid3D(preset, tier, adaptive)
      const context = `${elementType} quality ${tier}`
      expect(impossible, context).toBe(false)
      const pitch = cellSize(grid)
      expect(Math.max(...pitch) / Math.min(...pitch), context).toBeLessThanOrEqual(4)
      const base = makePreset3D(preset, grid, undefined, undefined, elementType)
      const mesh = adaptive ? generateAdaptiveMesh3D(base) : undefined
      if (mesh) preflightAdaptiveSolver3D(base, mesh)
      const problems: SimpProblem3D[] = [{ ...base, mesh }]
      if (elementType === 'hex8') problems.push(makePreset3D(preset, grid, implicitParams(preset)))
      for (const problem of problems) {
        const setup = validateProblem3D(problem)
        const { solid, void: cut } = setup.brickMasks
        const fraction = (mask: Uint8Array) => mask.reduce((sum, bit) => sum + bit, 0) / mask.length
        expect(problem.params.volFrac, context).toBeGreaterThan(fraction(solid))
        expect(problem.params.volFrac, context).toBeLessThan(1 - fraction(cut))
        expect(setup.forces, context).toHaveLength(isEngineeringPreset3D(preset) ? 2 : 1)
        if (!adaptive) expect(rigidRank3D(grid, setup.supports), context).toBe(6)
      }
    }
  }
}, 60_000)

function expectFinite(frame: Snapshot3D, { solid, void: cut }: { solid: Uint8Array; void: Uint8Array }) {
  expect(frame.compliance).toBeGreaterThan(0)
  expect(Number.isFinite(frame.compliance)).toBe(true)
  expect(frame.density.every((rho, e) => Number.isFinite(rho) && rho >= 0 && rho <= 1
    && (!solid[e] || rho === 1) && (!cut[e] || rho === 0))).toBe(true)
  expect(frame.vonMises.every(Number.isFinite)).toBe(true)
  expect(frame.displacements.every(values => values.every(Number.isFinite))).toBe(true)
}

it.each(presets3D)('%s sculpts stable solutions and retains the passive masks', async preset => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const grid = resolvePresetGrid3D(preset, 0).grid
  const fem = makePreset3D(preset, grid)
  const simp = new Simp3D(fem, undefined, undefined, backend)
  try {
    const { brickMasks } = validateProblem3D(fem)
    const start = simp.step()
    let frame = start
    for (let i = 0; i < 5; i++) {
      frame = simp.step()
      expectFinite(frame, brickMasks)
    }
    expect(simp.engine).toBe('wasm')
    expect(frame.compliance).toBeLessThan(start.compliance)
    expect(frame.volFrac).toBeCloseTo(fem.params.volFrac, 4)
  } finally {
    simp.setBackend()
  }

  const problem = makePreset3D(preset, grid, implicitParams(preset))
  const levelSet = new LevelSet3D(problem, undefined, backend)
  try {
    const { solid, void: cut } = levelSet.passiveMasks
    let rampCompliance = Infinity
    let frame = levelSet.step()
    while (!frame.done && frame.iteration < levelSetRampIterations3D + 4) {
      const previous = frame
      frame = levelSet.step()
      expectFinite(frame, levelSet.passiveMasks)
      expect(frame.volFrac).toBeLessThanOrEqual(previous.volFrac + 1e-8)
      expect(frame.phi.every((phi, e) => phi >= -1 && phi <= 1
        && (!solid[e] || phi === 1) && (!cut[e] || phi === -1))).toBe(true)
      if (frame.targetVolFrac <= problem.params.volFrac + 1e-8 && rampCompliance === Infinity) rampCompliance = frame.compliance
    }
    expect(levelSet.engine).toBe('wasm')
    expect(frame.iteration).toBeGreaterThanOrEqual(levelSetRampIterations3D)
    expect(frame.volFrac).toBeCloseTo(problem.params.volFrac, 8)
    expect(Number.isFinite(rampCompliance)).toBe(true)
    expect(frame.compliance).toBeLessThanOrEqual(1.002 * rampCompliance)
  } finally {
    levelSet.setBackend()
  }
}, 90_000)

it.each(engineeringPresets)('%s solves in conforming and adaptive Tet4 on WASM SIMD', async preset => {
  const backend = await loadWasmBackend3D()
  for (const elementType of ['tet4', 'adaptiveTet4'] as const) {
    const grid = resolvePresetGrid3D(preset, 0, elementType === 'adaptiveTet4').grid
    const problem = makePreset3D(preset, grid, undefined, undefined, elementType)
    const solver = new Simp3D(problem, undefined, undefined, backend)
    try {
      const setup = validateProblem3D(solver.problem)
      const first = solver.step()
      const next = solver.step()
      expect(solver.engine).toBe('wasm')
      expect(next.compliance).toBeLessThan(first.compliance)
      expectFinite(next, { solid: setup.solid, void: setup.voidMask })
      expect(next.volFrac).toBeCloseTo(problem.params.volFrac, 4)
    } finally {
      solver.setBackend()
    }
  }
}, 90_000)

const openBores: Partial<Record<Preset3D, readonly { axis: 0 | 1 | 2; center: Vector3D }[]>> = {
  droneFrame: [[32, 32], [32, 188], [188, 32], [188, 188], [110, 110]].map(([x, z]) => ({
    axis: 1, center: [x, 14, z],
  })),
  suspensionUpright: [[55, 75], [55, 132], [55, 18], [94, 75]].map(([x, y]) => ({ axis: 2, center: [x, y, 22] })),
  aeroBracket: [
    { axis: 1, center: [19, 0, 17] }, { axis: 1, center: [19, 0, 75] },
    { axis: 1, center: [121, 0, 17] }, { axis: 1, center: [121, 0, 75] },
    { axis: 0, center: [70, 64, 46] },
  ],
}

function expectPositiveVolume({ vertices, triangles }: Surface3D) {
  let volume6 = 0
  for (let i = 0; i < triangles.length; i += 3) {
    volume6 += signedTriangleVolume6(vertices, triangles[i], triangles[i + 1], triangles[i + 2], 0)
  }
  expect(volume6).toBeGreaterThan(0)
}

function read3mfMesh(bytes: ArrayBuffer): Surface3D {
  const view = new DataView(bytes)
  const decode = (offset: number, size: number) => new TextDecoder().decode(new Uint8Array(bytes, offset, size))
  for (let offset = 0; offset + 30 <= bytes.byteLength && view.getUint32(offset, true) === 0x04034b50;) {
    const size = view.getUint32(offset + 18, true)
    const nameSize = view.getUint16(offset + 26, true)
    const payload = offset + 30 + nameSize + view.getUint16(offset + 28, true)
    if (decode(offset + 30, nameSize) === '3D/3dmodel.model') {
      expect(view.getUint16(offset + 8, true)).toBe(0)
      const xml = decode(payload, size)
      return {
        vertices: Float64Array.from(Array.from(xml.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"/g))
          .flatMap(match => match.slice(1).map(Number))),
        triangles: Uint32Array.from(Array.from(xml.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"/g))
          .flatMap(match => match.slice(1).map(Number))),
      }
    }
    offset = payload + size
  }
  throw new Error('Missing 3MF model entry')
}

it.each(engineeringPresets)('%s keeps its bores open in Organic and TPMS', async preset => {
  const backend = await loadWasmBackend3D()
  const grid = resolvePresetGrid3D(preset, 0).grid
  const problem = makePreset3D(preset, grid, implicitParams(preset))
  const solver = new LevelSet3D(problem, undefined, backend)
  try {
    let frame = solver.step()
    while (frame.iteration < levelSetRampIterations3D && !frame.done) frame = solver.step()
    const input = { ...problem, elementType: 'hex8' as const, density: frame.density, passive: solver.passiveMasks, threshold: 0.5 }
    const field = buildImplicitField({ ...input, phi: frame.phi })
    const lattice = buildImplicitField(input)
    for (const evaluate of [createImplicitEvaluator(field, organic),
      createImplicitEvaluator(lattice, { ...defaultImplicitSettings, style: 'tpmsLattice' })]) {
      for (const { axis, center } of openBores[preset]!) {
        const span = [grid.widthMm, grid.heightMm, grid.depthMm][axis]
        for (const offset of [0, 0.15, 0.5, 0.85, 1]) {
          const point: [number, number, number] = [...center]
          point[axis] = span * offset
          expect(evaluate(...point), point.join(', ')).toBeGreaterThan(0)
        }
      }
    }
    if (preset === 'suspensionUpright') return
    const result = prepareImplicitExport(field, organic, 96)
    expect(result.valid).toEqual({ stl: true, obj: true })
    const stl = prepareMesh3D(parseStl3D(result.stl!))
    const threeMf = read3mfMesh(result.threeMf!)
    expect(new DataView(result.stl!).getUint32(80, true)).toBe(result.triangles)
    expect(stl.triangles.length / 3).toBe(result.triangles)
    expect(threeMf.triangles.length / 3).toBe(result.triangles)
    expect(isWatertight(stl, true)).toBe(true)
    expect(isWatertight(threeMf)).toBe(true)
    expectPositiveVolume(stl)
    expectPositiveVolume(threeMf)
  } finally {
    solver.setBackend()
  }
}, 90_000)

it('provides a name and a description for all seven presets in EN, DE, and RU', () => {
  for (const language of languages) {
    expect(Object.keys(dictionaries[language])).toEqual(Object.keys(dictionaries.en))
    for (const preset of presets3D) {
      expect(dictionaries[language][preset]).not.toBe('')
      expect(dictionaries[language][`${preset}Detail`]).not.toBe('')
    }
  }
})
