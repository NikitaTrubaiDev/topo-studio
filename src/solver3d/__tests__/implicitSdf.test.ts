import { describe, expect, it } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import { isWatertight } from '../export3d'
import { extractImplicitSurface, prepareImplicitExport, prepareImplicitSurface } from '../implicitExport'
import {
  buildImplicitField, createImplicitEvaluator, createImplicitFieldBuilder, defaultImplicitSettings, defaultImplicitThreshold, estimateImplicitFill, evaluateImplicitSdf,
  sampleImplicitField, sdBox, sdCylinder, smax, smin, tpmsTypes, tpmsValueGradient, type ImplicitField, type ImplicitSettings, type Point3, type TpmsType,
} from '../implicitSdf'
import { makePreset3D, presetGrid3D, resolvePresetGrid3D, type Preset3D } from '../presets3d'
import { Simp3D } from '../simp3d'
import { elementCount, elementIndex, type Grid3D } from '../types3d'

const grid: Grid3D = { nelx: 8, nely: 8, nelz: 8, widthMm: 48, heightMm: 48, depthMm: 48 }
const count = grid.nelx * grid.nely * grid.nelz
const uniformDensity = new Float64Array(count).fill(0.6)
const build = (density = uniformDensity, stress?: Float64Array) =>
  buildImplicitField({ grid, elementType: 'hex8', density, stress, stressReference: 10, threshold: 0.5 })
const carved: ImplicitSettings = { ...defaultImplicitSettings, composition: 'carvedLattice' }
const skeletal = { ...defaultImplicitSettings, style: 'skeletalBionic' as const }

it.each(['x', 'y', 'z'] as const)('evaluates a capped cylinder along %s in physical coordinates', axis => {
  const center: Point3 = [13, 19, 23]
  const a = 'xyz'.indexOf(axis), u = (a + 1) % 3, v = (a + 2) % 3
  for (let i = 0; i < 32; i++) {
    const theta = i * 2 * Math.PI / 32
    const point: Point3 = [...center]
    point[u] += 5 * Math.cos(theta)
    point[v] += 5 * Math.sin(theta)
    expect(sdCylinder(...point, center, axis, 5, 8)).toBeCloseTo(0, 12)
    point[a] += 11
    point[u] += 4 * Math.cos(theta)
    point[v] += 4 * Math.sin(theta)
    expect(sdCylinder(...point, center, axis, 5, 8)).toBeCloseTo(5, 12)
  }
  expect(sdCylinder(...center, center, axis, 5, 8)).toBe(-5)
})

it('evaluates a translated box face and outside corner exactly', () => {
  const min: Point3 = [2, 4, 6], max: Point3 = [12, 14, 16]
  expect(sdBox(7, 9, 11, max, min)).toBe(-5)
  expect(sdBox(2, 10, 11, max, min)).toBe(0)
  expect(sdBox(-1, 18, 11, max, min)).toBe(5)
})

it.each(['boltBracket3d', 'droneFrame', 'aeroBracket', 'suspensionUpright'] as const)(
  'retains the exact %s bore radius at every quality tier', preset => {
    for (let tier = 0; tier < 4; tier++) {
      const { grid } = resolvePresetGrid3D(preset, tier)
      const { analyticalFeatures, passive } = makePreset3D(preset, grid)
      const density = new Float64Array(elementCount(grid))
      const field = buildImplicitField({ grid, passive, analyticalFeatures, density, elementType: 'hex8',
        skeletalIteration: 0, threshold: 0.5 })
      const evaluate = createImplicitEvaluator(field, skeletal)
      let checkedBores = 0
      for (const bore of analyticalFeatures ?? []) {
        if (bore.kind !== 'cylinder' || bore.role !== 'void') continue
        const a = 'xyz'.indexOf(bore.axis), u = (a + 1) % 3, v = (a + 2) % 3
        const boss = analyticalFeatures?.find(feature => feature.role === 'solid' && feature.kind === 'cylinder' &&
          feature.axis === bore.axis && feature.center[u] === bore.center[u] && feature.center[v] === bore.center[v] &&
          Math.abs(feature.center[a] - bore.center[a]) < bore.halfLength)
        if (!boss || boss.kind !== 'cylinder') continue
        checkedBores++
        const point: Point3 = [...boss.center]
        for (let ray = 0; ray < 24; ray++) {
          const theta = 2 * Math.PI * ray / 24
          for (const delta of [-0.01, 0, 0.01]) {
            point[u] = bore.center[u] + (bore.radius + delta) * Math.cos(theta)
            point[v] = bore.center[v] + (bore.radius + delta) * Math.sin(theta)
            expect(evaluate(...point)).toBeCloseTo(-delta, 8)
          }
        }
      }
      expect(checkedBores).toBe(preset === 'aeroBracket' ? 5 : preset === 'suspensionUpright' ? 6 : 4)
    }
  }, 30_000)

const formulas: Record<TpmsType, (x: number, y: number, z: number) => number> = {
  gyroid: (x, y, z) => Math.sin(x) * Math.cos(y) + Math.sin(y) * Math.cos(z) + Math.sin(z) * Math.cos(x),
  schwarzP: (x, y, z) => Math.cos(x) + Math.cos(y) + Math.cos(z),
  diamond: (x, y, z) => Math.sin(x) * Math.sin(y) * Math.sin(z) + Math.sin(x) * Math.cos(y) * Math.cos(z)
    + Math.cos(x) * Math.sin(y) * Math.cos(z) + Math.cos(x) * Math.cos(y) * Math.sin(z),
  lidinoid: (x, y, z) => 0.5 * (Math.sin(2 * x) * Math.cos(y) * Math.sin(z) + Math.sin(2 * y) * Math.cos(z) * Math.sin(x)
      + Math.sin(2 * z) * Math.cos(x) * Math.sin(y))
    - 0.5 * (Math.cos(2 * x) * Math.cos(2 * y) + Math.cos(2 * y) * Math.cos(2 * z) + Math.cos(2 * z) * Math.cos(2 * x)) + 0.15,
}

describe('implicit SDF kernel', () => {
  it('returns exact box distances in mm with the negative-inside convention', () => {
    expect(sdBox(2, 2, 2, [10, 8, 6])).toBe(-2)
    expect(sdBox(10, 2, 3, [10, 8, 6])).toBe(0)
    expect(sdBox(13, -4, 3, [10, 8, 6])).toBe(5)
  })

  it('smoothly blends min and max within the polynomial support radius', () => {
    expect(smin(1, 3, 2)).toBe(1)
    expect(smin(1, 1, 2)).toBe(0.5)
    expect(smax(1, 1, 2)).toBe(1.5)
    expect(smin(-3, 2, 0)).toBe(-3)
    const h = 1e-5
    for (const a of [-1, 0, 0.4, 1, 1.6, 2, 4]) {
      const v = smin(a, 1, 1)
      expect(v).toBeLessThanOrEqual(Math.min(a, 1))
      expect(v).toBeGreaterThanOrEqual(Math.min(a, 1) - 0.25)
      expect((smin(a + h, 1, 1) - v) / h).toBeCloseTo((v - smin(a - h, 1, 1)) / h, 4)
    }
  })

  it.each(tpmsTypes)('matches the %s formula and analytical gradient across phases', type => {
    const found = new Float64Array(4)
    for (const phase of [[0, 0, 0], [0.37, -0.82, 1.91], [4.1, 6.3, 2.7]] as Point3[]) {
      tpmsValueGradient(type, ...phase, found)
      expect(found[0]).toBeCloseTo(formulas[type](...phase), 12)
      for (let axis = 0; axis < 3; axis++) {
        const left = [...phase] as Point3, right = [...phase] as Point3
        left[axis] -= 1e-5
        right[axis] += 1e-5
        expect(found[axis + 1]).toBeCloseTo((formulas[type](...right) - formulas[type](...left)) / 2e-5, 8)
      }
    }
  })

  it.each(tpmsTypes)('normalizes the %s sheet to physical wall thickness near its zero set', lattice => {
    const wall = 0.4
    const settings = { ...defaultImplicitSettings, lattice, minWallMm: wall, maxWallMm: wall }
    const phase = lattice === 'schwarzP' ? Math.PI / 2 : 2 * Math.PI
    const root: Point3 = [phase, phase, phase]
    if (lattice === 'lidinoid') root[0] += Math.acos(-0.35) / 2
    const raw = new Float64Array(4)
    tpmsValueGradient(lattice, ...root, raw)
    const norm = Math.hypot(raw[1], raw[2], raw[3])
    const wave = 2 * Math.PI / settings.cellSizeMm
    const evaluate = createImplicitEvaluator(build(), settings)
    const alongNormal = (d: number) => root.map((v, i) => v / wave + d * raw[i + 1] / norm) as Point3
    expect(evaluate(...alongNormal(0))).toBeCloseTo(-wall / 2, 10)
    for (const sign of [-1, 1]) {
      expect(evaluate(...alongNormal(sign * wall * 0.475))).toBeLessThan(0)
      expect(evaluate(...alongNormal(sign * wall * 0.525))).toBeGreaterThan(0)
    }
  })

  it('grades wall thickness by density and stress and samples continuously across voxel centers', () => {
    const density = Float64Array.from(uniformDensity, (_, i) => i % grid.nelx < 4 ? 0 : 1)
    const stress = Float64Array.from(density, value => value * 10)
    const field = build(density, stress)
    expect(Array.from(sampleImplicitField(field, 24, 24, 24)).slice(0, 2)).toEqual([0.5, 0.5])
    const low = build(new Float64Array(count), new Float64Array(count))
    const high = build(new Float64Array(count).fill(1), new Float64Array(count).fill(10))
    for (const driver of ['density', 'stress', 'uniform'] as const) {
      const settings = { ...defaultImplicitSettings, driver }
      const x = 24.4, y = 24, z = 24
      const delta = evaluateImplicitSdf(low, settings, x, y, z) - evaluateImplicitSdf(high, settings, x, y, z)
      expect(delta).toBeCloseTo(driver === 'uniform' ? 0 : (settings.maxWallMm - settings.minWallMm) / 2, 10)
    }
    expect(estimateImplicitFill(high, defaultImplicitSettings)).toBeGreaterThan(estimateImplicitFill(low, defaultImplicitSettings))
  })

  it('keeps bosses solid and bolt holes open through shell and hybrid skin composition', () => {
    const solid = new Uint8Array(count), cut = new Uint8Array(count)
    for (let x = 0; x < 3; x++) {
      solid[elementIndex(grid, x, 1, 1)] = 1
      cut[elementIndex(grid, x, 1, 2)] = 1
    }
    const field = buildImplicitField({ grid, elementType: 'hex8', density: uniformDensity, threshold: 0.5, passive: { solid, void: cut } })
    for (const composition of ['gradedLattice', 'hybridCore', 'carvedLattice'] as const) {
      const evaluate = createImplicitEvaluator(field, { ...defaultImplicitSettings, composition, shellThicknessMm: 3 })
      expect(evaluate(1, 9, 9)).toBeLessThan(0)
      expect(evaluate(1, 9, 15)).toBeGreaterThan(0)
      expect(evaluate(0, 9, 15)).toBeGreaterThan(0)
      expect(evaluate(0, 9, 9)).toBe(0)
    }
  })

  it('carves the open sheets to the density isosurface and adds a rim only at positive thickness', () => {
    const density = Float64Array.from(uniformDensity, (_, i) => i % grid.nelx < 4 ? 0.2 : 0.8)
    const field = build(density)
    const open = createImplicitEvaluator(field, carved)
    expect(open(12, 12, 12)).toBeGreaterThan(0) // a gyroid sheet outside the envelope
    expect(open(36, 12, 12)).toBeLessThan(0) // a gyroid sheet inside the envelope
    expect(open(27, 3, 3)).toBeGreaterThan(0) // air inside the envelope
    expect(open(24.5, 3, 3)).toBeGreaterThan(0) // air just inside the open silhouette
    const rim = createImplicitEvaluator(field, { ...carved, shellThicknessMm: 2 })
    expect(rim(24.5, 3, 3)).toBeLessThan(0)
    expect(rim(23.5, 3, 3)).toBeGreaterThan(0)
    const points = [Float64Array.of(12, 24.5, 36), Float64Array.of(5, 12), Float64Array.of(5, 12)]
    const sampled = open.grid(points)
    for (let x = 0; x < 3; x++) for (let y = 0; y < 2; y++) for (let z = 0; z < 2; z++) {
      expect(sampled(x, y, z)).toBeCloseTo(open(points[0][x], points[1][y], points[2][z]), 12)
    }
  })

  it('preserves passive solids and bores and grades open carved sheets by density and stress', () => {
    const solid = new Uint8Array(count), cut = new Uint8Array(count)
    solid[elementIndex(grid, 0, 0, 0)] = 1
    cut[elementIndex(grid, 0, 0, 1)] = 1
    const passiveField = buildImplicitField({ grid, elementType: 'hex8', density: new Float64Array(count).fill(0.2),
      threshold: 0.8, passive: { solid, void: cut } })
    const open = createImplicitEvaluator(passiveField, carved)
    expect(sampleImplicitField(passiveField, 5, 3, 3)[3]).toBeGreaterThan(0)
    expect(open(5, 3, 3)).toBeLessThan(0)
    expect(open(3, 3, 9)).toBeGreaterThan(0)
    const density = Float64Array.from(uniformDensity, (_, i) => i % grid.nelx < 4 ? 0.625 : 1)
    const field = build(density, Float64Array.from(density, value => value === 1 ? 10 : 0))
    for (const driver of ['density', 'stress', 'uniform'] as const) {
      const evaluate = createImplicitEvaluator(field, { ...carved, driver })
      const delta = evaluate(12.4, 24, 24) - evaluate(36.4, 24, 24)
      const gradeDelta = driver === 'stress' ? 1 : driver === 'density' ? 0.375 : 0
      expect(delta).toBeCloseTo(gradeDelta * (carved.maxWallMm - carved.minWallMm) / 2, 10)
    }
  })

  it('uses the density envelope for hybrid cores and encloses graded cores only when requested', () => {
    const density = Float64Array.from(uniformDensity, (_, i) => i % grid.nelx < 4 ? 0.2 : 0.8)
    const field = build(density)
    const hybrid = createImplicitEvaluator(field, { ...defaultImplicitSettings, composition: 'hybridCore' })
    expect(hybrid(23, 24, 24)).toBeGreaterThan(0)
    expect(hybrid(24, 24, 24)).toBeCloseTo(0, 2)
    expect(hybrid(25, 24, 24)).toBeLessThan(0)
    const open = createImplicitEvaluator(field, defaultImplicitSettings)
    const enclosed = createImplicitEvaluator(field, { ...defaultImplicitSettings, shellThicknessMm: 2 })
    expect(open(0.5, 5, 5)).toBeGreaterThan(0)
    expect(enclosed(0.5, 5, 5)).toBeLessThan(0)
    const fullHybrid = createImplicitEvaluator(build(), { ...defaultImplicitSettings, composition: 'hybridCore' })
    expect(fullHybrid(0.5, 5, 5)).toBeLessThan(0)
  })

  it('samples texel centers exactly and bounds slopes between centers in millimetres', () => {
    const density = Float64Array.from(uniformDensity, (_, i) => i % 8 / 8)
    const field = build(density)
    for (let x = 0; x < 8; x++) {
      expect(sampleImplicitField(field, (x + 0.5) * 6, 3, 3)[0]).toBe(x / 8)
    }
    expect(sampleImplicitField(field, 6, 3, 3)[0]).toBe(1 / 16)
    expect(sampleImplicitField(field, -1, 3, 3)[0]).toBe(0)
    expect(sampleImplicitField(field, 49, 3, 3)[0]).toBe(7 / 8)
    expect(field.slopes[0]).toEqual([1 / 48, 0, 0])
  })

  it('reuses passive transforms safely after transfer and invalidates changed masks', () => {
    const pack = createImplicitFieldBuilder()
    const base = { grid, elementType: 'hex8', density: uniformDensity, threshold: 0.5 } as const
    const solid = new Uint8Array(count), cut = new Uint8Array(count)
    solid[1] = cut[2] = 1
    const initial = pack({ ...base, passive: { solid, void: cut } })
    const transferred = structuredClone(initial, { transfer: [initial.rgba.buffer, initial.voidSdf!.buffer] })
    expect(pack({ ...base, passive: { solid: solid.slice(), void: cut.slice() } })).toEqual(transferred)
    const next = cut.slice()
    next[1] = 1
    const changed = { ...base, passive: { solid, void: next } }
    expect(pack(changed)).toEqual(buildImplicitField(changed))
    expect(pack(changed).hasSolid).toBe(false)
  })

  it.each(['hex8', 'tet4', 'adaptiveTet4'] as const)('packs an actual %s solve at its appropriate field resolution', elementType => {
    const problem = makePreset3D('cantilever3d', presetGrid3D([6, 4, 4]), undefined, undefined, elementType)
    const solver = new Simp3D(problem)
    const frame = solver.step()
    const field = buildImplicitField({ grid: problem.grid, elementType, mesh: solver.problem.mesh, density: frame.density,
      stress: frame.vonMises, stressReference: frame.p95VonMises, threshold: 0.5, passive: solver.passiveMasks })
    expect(field.dimensions).toEqual(solver.problem.mesh?.dimensions ?? [6, 4, 4])
    expect(field.rgba.length).toBe(4 * field.dimensions.reduce((a, b) => a * b, 1))
    expect(field.rgba.every(Number.isFinite)).toBe(true)
    const densities = field.rgba.filter((_, i) => i % 4 === 0), stresses = field.rgba.filter((_, i) => i % 4 === 1)
    expect(densities.every(value => value >= 0 && value <= 1)).toBe(true)
    expect(stresses.every(value => value >= 0 && value <= 1)).toBe(true)
    expect(stresses.some(value => value > 0)).toBe(true)
    const cellVolume = field.size.reduce((a, b) => a * b, 1) / densities.length
    const packedVolume = densities.reduce((sum, value) => sum + value * cellVolume, 0)
    expect(packedVolume / field.size.reduce((a, b) => a * b, 1)).toBeCloseTo(frame.volFrac, 3)
  })
})

function inspectTriangles(faces: Iterable<[string, string, string]>) {
  const edges = new Map<string, number>(), unique = new Set<string>()
  let total = 0
  for (const face of faces) {
    total++
    unique.add([...face].sort().join('|'))
    for (let i = 0; i < 3; i++) {
      const edge = [face[i], face[(i + 1) % 3]].sort().join('|')
      edges.set(edge, (edges.get(edge) ?? 0) + 1)
    }
  }
  expect(unique.size).toBe(total)
  expect(Array.from(edges.values()).every(count => count === 2)).toBe(true)
}

it('exports a graded gyroid bolt bracket as watertight binary STL and ASCII OBJ in mm', () => {
  const problem = makePreset3D('boltBracket3d', presetGrid3D([24, 12, 8]))
  const solver = new Simp3D(problem)
  const frame = solver.step()
  const field = buildImplicitField({ grid: problem.grid, elementType: 'hex8', density: frame.density, stress: frame.vonMises,
    passive: solver.passiveMasks, threshold: 0.5 })
  const settings: ImplicitSettings = { ...defaultImplicitSettings, minWallMm: 2.2, maxWallMm: 3.8 }
  const result = prepareImplicitExport(field, settings, 64)
  expect(result.valid).toEqual({ stl: true, obj: true })
  const stl = new DataView(result.stl!)
  expect(stl.byteLength).toBe(84 + 50 * result.triangles)
  expect(stl.getUint32(80, true)).toBe(result.triangles)
  const triangles: [string, string, string][] = []
  let volume = 0
  for (let i = 0; i < result.triangles; i++) {
    const base = 84 + 50 * i + 12
    function point(at: number): Point3 {
      return [0, 4, 8].map(axis => stl.getFloat32(base + at * 12 + axis, true)) as Point3
    }
    const [a, b, c] = [point(0), point(1), point(2)]
    triangles.push([a.join(','), b.join(','), c.join(',')])
    volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2])
      + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6
  }
  expect(volume).toBeGreaterThan(0)
  expect(volume).toBeLessThan(field.size.reduce((a, b) => a * b, 1))
  inspectTriangles(triangles)
  const lines = new TextDecoder().decode(result.obj).trim().split('\n')
  const vertices = lines.filter(line => line.startsWith('v ')).map(line => line.slice(2).split(' ').map(Number))
  expect(vertices.length).toBe(result.vertices)
  for (let axis = 0; axis < 3; axis++) {
    expect(vertices.reduce((min, point) => Math.min(min, point[axis]), Infinity)).toBe(0)
    expect(vertices.reduce((max, point) => Math.max(max, point[axis]), 0)).toBe(field.size[axis])
  }
  inspectTriangles(lines.filter(line => line.startsWith('f ')).map(line =>
    line.slice(2).split(' ').map(token => token.split('//')[0]) as [string, string, string]))
}, 30000)

it('extracts a closed software section at the selected plane without changing full export dimensions', () => {
  const field = buildImplicitField({ grid, elementType: 'hex8', density: uniformDensity, threshold: 0.5,
    passive: { solid: new Uint8Array(count).fill(1) } })
  const section = extractImplicitSurface(field, defaultImplicitSettings, 64, [21.6, 17.55, 30.2])
  const full = extractImplicitSurface(field, defaultImplicitSettings, 64)
  const max = (vertices: Float64Array, axis: number) =>
    vertices.reduce((prior, value, i) => i % 3 === axis ? Math.max(prior, value) : prior, 0)
  expect([0, 1, 2].map(axis => max(section.vertices, axis))).toEqual([21.6, 17.55, 30.2])
  expect(isWatertight(section, true)).toBe(true)
  expect([0, 1, 2].map(axis => max(full.vertices, axis))).toEqual(field.size)
  expect(extractImplicitSurface(field, defaultImplicitSettings, 64, [0, 30, 30]).triangles).toHaveLength(0)
})

it('exports the 128-sample graded Lidinoid bracket within the existing triangle budget', () => {
  const problem = makePreset3D('boltBracket3d', presetGrid3D([24, 12, 8]))
  const solver = new Simp3D(problem)
  const frame = solver.step()
  const field = buildImplicitField({ grid: problem.grid, elementType: 'hex8', density: frame.density,
    passive: solver.passiveMasks, threshold: 0.5 })
  const exported = prepareImplicitExport(field,
    { ...defaultImplicitSettings, lattice: 'lidinoid', minWallMm: 2.2, maxWallMm: 3.8 }, 128)
  expect(exported.triangles).toBeLessThan(600_000)
  expect(exported.valid).toEqual({ stl: true, obj: true })
}, 30000)

it.each(['archBridge3d', 'boltBracket3d'] as const)('exports an open carved %s as closed STL and OBJ', preset => {
  const problem = makePreset3D(preset, presetGrid3D([24, 12, 8]))
  const solver = new Simp3D(problem)
  const initial = solver.initialDensity()
  let frame = solver.step()
  for (let i = 0; i < 5; i++) frame = solver.step()
  const input = { grid: problem.grid, elementType: 'hex8', passive: solver.passiveMasks, threshold: defaultImplicitThreshold } as const
  const field = buildImplicitField({ ...input, density: frame.density })
  expect(estimateImplicitFill(field, carved)).toBeLessThan(estimateImplicitFill(buildImplicitField({ ...input, density: initial }), carved))
  const result = prepareImplicitExport(field, carved, 96)
  expect(result.valid).toEqual({ stl: true, obj: true })
  expect(result.triangles).toBeGreaterThan(0)
  const stl = new DataView(result.stl!)
  expect(stl.getUint32(80, true)).toBe(result.triangles)
  function* stlFaces(): Iterable<[string, string, string]> {
    for (let i = 0; i < result.triangles; i++) {
      const base = 96 + 50 * i
      const point = (vertex: number) => [0, 4, 8].map(axis => stl.getFloat32(base + 12 * vertex + axis, true)).join(',')
      yield [point(0), point(1), point(2)]
    }
  }
  inspectTriangles(stlFaces())
  const obj = new TextDecoder().decode(result.obj)
  inspectTriangles(obj.split('\n').filter(line => line.startsWith('f ')).map(line =>
    line.slice(2).split(' ').map(token => token.split('//')[0]) as [string, string, string]))
}, 30000)

it('includes every Phase 9 control, status and engineering tooltip in EN, DE and RU', () => {
  const labels = [
    'implicitView3d', 'implicitControls3d', 'implicitType3d', 'gyroid3d', 'schwarzP3d', 'diamond3d', 'lidinoid3d',
    'implicitComposition3d', 'gradedLattice3d', 'hybridCore3d', 'implicitDriver3d', 'implicitDensity3d', 'implicitStress3d', 'uniform3d',
    'implicitCell3d', 'implicitMinWall3d', 'implicitMaxWall3d', 'implicitShell3d', 'implicitBlend3d', 'implicitColor3d',
    'titanium3d', 'stressMap3d', 'implicitFill3d', 'exportSource3d', 'implicitExport3d', 'implicitExportResolution3d',
    'computingImplicitPreview3d', 'computingImplicitExport3d', 'implicitBudget3dError', 'implicitMeshError3d', 'implicitPreviewError3d',
    'hint3dImplicitView', 'hint3dImplicitType', 'hint3dImplicitComposition', 'hint3dImplicitDriver', 'hint3dImplicitCell',
    'hint3dImplicitMinWall', 'hint3dImplicitMaxWall', 'hint3dImplicitShell', 'hint3dImplicitBlend', 'hint3dImplicitColor',
    'hint3dImplicitFill', 'hint3dImplicitThreshold', 'hint3dExportSource', 'hint3dImplicitResolution',
  ] as const
  for (const language of languages) {
    for (const label of labels) expect(dictionaries[language][label].trim(), `${language} ${label}`).not.toBe('')
  }
})

it('includes Phase 10 tabs, compositions, controls and tooltips in EN, DE and RU', () => {
  const labels = [
    'appImplicit3d', 'workbenchMode', 'waitingForWorkbench', 'tab2d', 'tabFem3d', 'tabImplicit3d',
    'hint3dMode2d', 'hint3dMode3d', 'hint3dModeImplicit',
    'implicitShape3d', 'hint3dImplicitPreset', 'implicitQuality3d', 'hint3dImplicitQuality',
    'implicitFast3d', 'implicitBalanced3d', 'implicitHigh3d', 'implicitTargetVolume3d',
    'carvedLattice3d', 'gradedLattice3d', 'hybridCore3d', 'hint3dImplicitComposition',
    'implicitThreshold3d', 'hint3dImplicitThreshold', 'implicitBoundaries3d', 'hint3dImplicitBoundaries',
    'implicitEngineeringNote3d', 'hint3dImplicitMass', 'implicitExportButton3d', 'hint3dImplicitExport', 'hint3dImplicitPlay',
  ] as const
  for (const language of languages) {
    for (const label of labels) expect(dictionaries[language][label].trim(), `${language} ${label}`).not.toBe('')
  }
  expect(languages.map(language => dictionaries[language].tabImplicit3d))
    .toEqual(['3D Implicit (SDF)', '3D Implizit (SDF)', '3D Неявная (SDF)'])
})

// Phase 16 export matrix (with implicitFairing16.test.ts): each style exports watertight at 128 and 192 voxels.
function exportMatrix16(preset: Preset3D) {
  const skeletalStyle: ImplicitSettings = { ...defaultImplicitSettings, style: 'skeletalBionic' }
  const { grid: presetGrid } = resolvePresetGrid3D(preset, 0)
  const problem = makePreset3D(preset, presetGrid)
  const solver = new Simp3D(problem)
  const masks = solver.passiveMasks
  const { nelx, nely } = presetGrid
  const density = Float64Array.from(solver.initialDensity(), (value, i) => {
    const x = i % nelx, y = Math.floor(i / nelx) % nely, z = Math.floor(i / (nelx * nely))
    const pattern = 0.5 + 0.5 * Math.sin(0.55 * x + 0.2) * Math.cos(0.5 * z + 0.1) + 0.25 * Math.sin(0.8 * y)
    return masks?.void?.[i] ? 0 : masks?.solid?.[i] ? 1 : Math.min(1, Math.max(0, 0.5 * value + 0.5 * pattern))
  })
  const base = { grid: presetGrid, elementType: 'hex8', density, passive: masks, analyticalFeatures: problem.analyticalFeatures } as const
  const longest = Math.max(presetGrid.widthMm, presetGrid.heightMm, presetGrid.depthMm)
  const fields: [ImplicitSettings, ImplicitField][] = [
    [skeletalStyle, buildImplicitField({ ...base, threshold: 0.5, skeletalIteration: 40 })],
    [{ ...defaultImplicitSettings, style: 'organicBionic' }, buildImplicitField({ ...base, threshold: 0.5,
      phi: Float64Array.from(density, value => Math.max(-1, Math.min(1, 2 * (value - 0.5)))) })],
    [{ ...defaultImplicitSettings, composition: 'carvedLattice', cellSizeMm: Math.max(40, longest / 4) },
      buildImplicitField({ ...base, threshold: 0.35 })],
  ]
  let projected = 0
  for (const [settings, field] of fields) for (const resolution of [128, 192] as const) {
    const result = prepareImplicitSurface(field, settings, resolution)
    expect(result.valid, `${settings.style ?? 'tpms'} ${resolution}`).toEqual({ stl: true, obj: true })
    expect(result.surface.triangles.length).toBeGreaterThan(0)
    expect(isWatertight(result.surface, true)).toBe(true)
    projected += Number(result.projected)
  }
  expect(projected).toBeGreaterThanOrEqual(4)
}

it('exports aeroBracket watertight for skeletal, liquid and TPMS fields at 128 and 192', () => exportMatrix16('aeroBracket'), 180_000)
