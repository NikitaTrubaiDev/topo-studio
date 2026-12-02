import { beforeAll, describe, expect, it } from 'vitest'
import { isWatertight } from '../export3d'
import { prepareImplicitExport, prepareImplicitSurface } from '../implicitExport'
import {
  analyticalFeatureDistance, buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, estimateImplicitFill,
  sampleImplicitField, sdBox, shellInfillDefaults, shellInfillGrading, shellInfillWalls, tpmsFractionForHalfWall,
  tpmsHalfWallForFraction, tpmsTypes, usesSkeletalSolver, type ImplicitField, type ImplicitSettings, type Point3,
} from '../implicitSdf'
import { defaultParams3D, makePreset3D, presetSymmetry3D, presetVolumeFraction3D, resolvePresetGrid3D, skeletalFilterRadius3D,
  skeletalParams3D, type Preset3D } from '../presets3d'
import { Simp3D } from '../simp3d'
import { elementCount, type Grid3D } from '../types3d'
import { loadWasmBackend3D, type WasmBackend3D } from '../wasmBackend'

let backend: WasmBackend3D | undefined
beforeAll(async () => { backend = await loadWasmBackend3D() })

const infill: ImplicitSettings = { ...defaultImplicitSettings, ...shellInfillDefaults, style: 'shellInfill' }

/** Low-discrepancy points in a box. */
function* points(min: Point3, max: Point3, count: number) {
  const fract = (value: number) => value - Math.floor(value)
  for (let i = 1; i <= count; i++) {
    yield [min[0] + (max[0] - min[0]) * fract(0.5 + i * 0.8191725133961645), min[1] + (max[1] - min[1]) * fract(0.5 + i * 0.6710436067037893),
      min[2] + (max[2] - min[2]) * fract(0.5 + i * 0.5497004779019703)] as Point3
  }
}

/** Fully solid skeletal field: the bionic body fills the box, so the skin follows the box faces. */
function solidBlock(grid: Grid3D, stress?: (x: number) => number) {
  const count = elementCount(grid)
  const density = new Float64Array(count).fill(1)
  return buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 40,
    stress: stress && Float64Array.from({ length: count }, (_, i) => stress((i % grid.nelx + 0.5) * grid.widthMm / grid.nelx)),
    stressReference: stress && 100 })
}

const solved = new Map<string, ReturnType<typeof runSkeletal>>()
/** A real skeletal SIMP solve on the SIMD kernel, as the implicit workbench runs it (cached per preset and length). */
function solveSkeletal(preset: Preset3D, iterations: number) {
  const key = `${preset} ${iterations}`
  if (!solved.has(key)) solved.set(key, runSkeletal(preset, iterations))
  return solved.get(key)!
}
function runSkeletal(preset: Preset3D, iterations: number) {
  const { grid } = resolvePresetGrid3D(preset, 0)
  const params = { ...defaultParams3D, ...skeletalParams3D, volFrac: presetVolumeFraction3D(preset, true),
    symmetry: presetSymmetry3D(preset, true), rmin: skeletalFilterRadius3D(grid), maxIter: iterations }
  const problem = makePreset3D(preset, grid, params)
  const solver = new Simp3D(problem)
  solver.setBackend(backend)
  let frame = solver.step(true, true)
  for (let i = 1; i < iterations; i++) frame = solver.step(true, i === iterations - 1)
  const field = buildImplicitField({ grid, elementType: 'hex8', density: frame.density, passive: solver.passiveMasks,
    analyticalFeatures: problem.analyticalFeatures, threshold: 0.5, skeletalIteration: frame.iteration,
    stress: frame.vonMises, stressReference: frame.p95VonMises || frame.maxVonMises })
  return { grid, problem, frame, field }
}

describe('Shell + TPMS settings', () => {
  it('shares the skeletal solver and calibrates the sheet to the requested solid fraction', () => {
    expect(usesSkeletalSolver('skeletalBionic')).toBe(true)
    expect(usesSkeletalSolver('shellInfill')).toBe(true)
    expect(usesSkeletalSolver('organicBionic')).toBe(false)
    expect(usesSkeletalSolver('tpmsLattice')).toBe(false)
    for (const type of tpmsTypes) for (const fraction of [0.1, 0.3, 0.6]) {
      expect(tpmsFractionForHalfWall(type, tpmsHalfWallForFraction(type, fraction)), `${type} ${fraction}`).toBeCloseTo(fraction, 3)
    }
    const walls = shellInfillWalls(infill)
    expect(walls).toMatchObject({ skinMm: 2.2, graded: true, baseFraction: 0.3 })
    // Gyroid, 10 mm cells: 18 % in unloaded zones, 60 % at the reference stress.
    expect(walls.minWallMm).toBeCloseTo(2 * 10 * tpmsHalfWallForFraction('gyroid', 0.18), 10)
    expect(walls.maxWallMm).toBeCloseTo(2 * 10 * tpmsHalfWallForFraction('gyroid', 0.6), 10)
    const uniform = shellInfillWalls({ ...infill, driver: 'uniform' })
    expect(uniform.graded).toBe(false)
    expect(uniform.minWallMm).toBe(uniform.maxWallMm)
    // Clamped: the skin and the core never vanish, the pores never close.
    const extreme = shellInfillWalls({ ...infill, shellThicknessMm: 0, infillDensity: 5, cellSizeMm: 6 })
    expect(extreme.skinMm).toBe(0.8)
    expect(extreme.baseFraction).toBe(0.65)
    expect(extreme.maxWallMm).toBeCloseTo(2 * 6 * tpmsHalfWallForFraction('gyroid', shellInfillGrading.ceiling), 10)
    expect(shellInfillWalls({ ...infill, lattice: 'lidinoid', infillDensity: 0 }).minWallMm).toBe(shellInfillGrading.minWallMm)
  })
})

describe('Shell + TPMS geometry', () => {
  const grid: Grid3D = { nelx: 12, nely: 6, nelz: 6, widthMm: 120, heightMm: 60, depthMm: 60 }

  it('keeps a solid skin of exactly the shell thickness and a porous core at the calibrated density', () => {
    const field = solidBlock(grid)
    for (const shellThicknessMm of [1.5, 2.2, 4]) {
      const settings = { ...infill, driver: 'uniform' as const, blendMm: 0, shellThicknessMm }
      const evaluate = createImplicitEvaluator(field, settings)
      const sample = new Float64Array(5)
      let skin = 0, core = 0, coreSolid = 0
      for (const point of points([0, 0, 0], field.size, 30000)) {
        sampleImplicitField(field, ...point, sample)
        const outer = Math.max(sample[3], sdBox(...point, field.size))
        const phi = evaluate(...point)
        if (outer > -shellThicknessMm + 1e-9) {
          expect(phi, `skin ${point}`).toBeLessThanOrEqual(0)
          skin++
        } else if (outer < -shellThicknessMm - 1) {
          core++
          coreSolid += Number(phi < 0)
        }
      }
      expect(skin).toBeGreaterThan(1000)
      expect(core).toBeGreaterThan(8000)
      // The 30 % baseline infill is the solid fraction of the core.
      expect(coreSolid / core, `core ${shellThicknessMm}`).toBeGreaterThan(0.27)
      expect(coreSolid / core, `core ${shellThicknessMm}`).toBeLessThan(0.33)
      // Inward along an axis the skin ends exactly at the shell thickness where the sheet is open.
      let checked = 0
      for (const [y, z] of [[30, 30], [27.5, 31.25], [33, 26], [24, 36], [31, 29]]) {
        if (!(evaluate(shellThicknessMm + 1e-6, y, z) > 0)) continue
        let inside = 0, outside = shellThicknessMm + 1e-6
        for (let step = 0; step < 60; step++) {
          const mid = (inside + outside) / 2
          if (evaluate(mid, y, z) < 0) inside = mid
          else outside = mid
        }
        expect(inside, `${y} ${z}`).toBeCloseTo(shellThicknessMm, 6)
        checked++
      }
      expect(checked).toBeGreaterThan(0)
    }
  })

  it('keeps the outer silhouette of the skeletal part exactly', () => {
    const { field } = solveSkeletal('cantilever3d', 40)
    const skeletal = createImplicitEvaluator(field, { ...infill, style: 'skeletalBionic' })
    const shell = createImplicitEvaluator(field, infill)
    let outside = 0, inside = 0
    for (const point of points([0, 0, 0], field.size, 20000)) {
      const solid = skeletal(...point)
      if (solid > 0) {
        expect(shell(...point)).toBeGreaterThan(0)
        outside++
      } else if (solid < -1e-9 && solid > -infill.shellThicknessMm + 1e-6) {
        // Within the skin of the solid design (no hardware or cut nearby in the cantilever).
        expect(shell(...point)).toBeLessThan(0)
        inside++
      }
    }
    expect(outside).toBeGreaterThan(1000)
    expect(inside).toBeGreaterThan(100)
    // Lighter than the solid skeletal part, heavier than nothing.
    const solidFill = estimateImplicitFill(field, { ...infill, style: 'skeletalBionic' }, 16384)
    const shellFill = estimateImplicitFill(field, infill, 16384)
    expect(shellFill).toBeLessThan(0.97 * solidFill)
    expect(shellFill).toBeGreaterThan(0.25 * solidFill)
  }, 60_000)

  it('thickens the lattice walls with the local von Mises stress', () => {
    // Low stress for x < 60 mm, the reference stress beyond. Probes 60 mm (6 cells) apart see the same lattice phase.
    const field = solidBlock(grid, x => x < 60 ? 0 : 100)
    const evaluate = createImplicitEvaluator(field, { ...infill, blendMm: 0 })
    const fraction = (x0: number) => {
      let solid = 0, total = 0
      for (const point of points([x0, 15, 15], [x0 + 20, 45, 45], 20000)) {
        total++
        solid += Number(evaluate(...point) < 0)
      }
      return solid / total
    }
    const low = fraction(20), high = fraction(80)
    const sample = new Float64Array(5)
    expect(sampleImplicitField(field, 30, 30, 30, sample)[1]).toBe(0)
    expect(sampleImplicitField(field, 90, 30, 30, sample)[1]).toBe(1)
    // 0.6x and 2x the 30 % baseline.
    expect(low).toBeGreaterThan(0.14)
    expect(low).toBeLessThan(0.22)
    expect(high).toBeGreaterThan(0.54)
    expect(high).toBeLessThan(0.66)
    expect(high).toBeGreaterThan(2.5 * low)
    // Uniform infill ignores the stress.
    const uniform = createImplicitEvaluator(field, { ...infill, driver: 'uniform', blendMm: 0 })
    let a = 0, b = 0
    for (const point of points([20, 15, 15], [40, 45, 45], 8000)) {
      a += Number(uniform(...point) < 0)
      b += Number(uniform(point[0] + 60, point[1], point[2]) < 0)
    }
    expect(a).toBe(b)
  })
})

describe('Shell + TPMS hardware', () => {
  it.each(['aeroBracket', 'boltBracket3d', 'droneFrame'] as const)('keeps %s bosses solid and bores at their nominal radius', preset => {
    const { grid } = resolvePresetGrid3D(preset, 0)
    const problem = makePreset3D(preset, grid)
    const solver = new Simp3D(problem)
    const density = solver.initialDensity().map(value => Math.min(1, value + 0.4))
    const field = buildImplicitField({ grid, elementType: 'hex8', density, passive: solver.passiveMasks,
      analyticalFeatures: problem.analyticalFeatures, threshold: 0.5, skeletalIteration: 40,
      stress: density.map((_, i) => i % 7), stressReference: 4 })
    const features = problem.analyticalFeatures ?? []
    for (const lattice of tpmsTypes) {
      const evaluate = createImplicitEvaluator(field, { ...infill, lattice })
      const sample = new Float64Array(5)
      let solid = 0
      for (const boss of features.filter(feature => feature.role === 'solid')) {
        const min: Point3 = boss.kind === 'box' ? [...boss.min] : [0, 1, 2].map(a => boss.center[a] - (a === 'xyz'.indexOf(boss.axis)
          ? boss.halfLength : boss.radius)) as Point3
        const max: Point3 = boss.kind === 'box' ? [...boss.max] : [0, 1, 2].map(a => boss.center[a] + (a === 'xyz'.indexOf(boss.axis)
          ? boss.halfLength : boss.radius)) as Point3
        for (const point of points(min, max, 400)) {
          if (analyticalFeatureDistance(boss, ...point) > -1e-3 || sdBox(...point, field.size) > -1e-3) continue
          if (features.some(cut => cut.role === 'void' && analyticalFeatureDistance(cut, ...point) < 1e-3)) continue
          if (field.voidSdf && sampleImplicitField(field, ...point, sample)[4] < 1e-3) continue
          // Never hollowed out by the lattice.
          expect(evaluate(...point), `${preset} ${lattice} ${point}`).toBeLessThan(0)
          solid++
        }
      }
      expect(solid).toBeGreaterThan(200)
      let bores = 0
      for (const bore of features) {
        if (bore.kind !== 'cylinder' || bore.role !== 'void') continue
        const a = 'xyz'.indexOf(bore.axis), u = (a + 1) % 3, v = (a + 2) % 3
        const boss = features.find(feature => feature.role === 'solid' && feature.kind === 'cylinder' && feature.axis === bore.axis &&
          feature.center[u] === bore.center[u] && feature.center[v] === bore.center[v] &&
          Math.abs(feature.center[a] - bore.center[a]) < bore.halfLength)
        if (!boss || boss.kind !== 'cylinder') continue
        const point: Point3 = [...boss.center]
        for (let ray = 0; ray < 24; ray++) {
          const theta = 2 * Math.PI * ray / 24
          for (const delta of [-0.02, 0, 0.02]) {
            point[u] = bore.center[u] + (bore.radius + delta) * Math.cos(theta)
            point[v] = bore.center[v] + (bore.radius + delta) * Math.sin(theta)
            if (sdBox(...point, field.size) > -0.1) continue
            expect(evaluate(...point), `${preset} bore ${ray} ${delta}`).toBeCloseTo(-delta, 8)
          }
        }
        bores++
      }
      expect(bores).toBeGreaterThan(0)
    }
  }, 60_000)
})

describe('Shell + TPMS certified march', () => {
  function checkSteps(field: ImplicitField, settings: ImplicitSettings, directions: Point3[], samples: number) {
    const evaluate = createImplicitEvaluator(field, settings)
    const state = { phi: 0, step: 0 }
    let checked = 0, total = 0
    for (const raw of directions) {
      const length = Math.hypot(...raw)
      const [dx, dy, dz] = raw.map(value => value / length)
      const march = evaluate.ray(dx, dy, dz)
      for (const [x, y, z] of points([0.01, 0.01, 0.01], field.size.map(mm => mm - 0.01) as Point3, samples)) {
        march(x, y, z, state)
        expect(Math.max(state.phi, sdBox(x, y, z, field.size))).toBeCloseTo(evaluate(x, y, z), 9)
        expect(state.step).toBeGreaterThanOrEqual(0)
        // Within the box, as the march interval clips it.
        let step = state.step
        for (const [p, d, size] of [[x, dx, field.size[0]], [y, dy, field.size[1]], [z, dz, field.size[2]]]) {
          if (d > 0) step = Math.min(step, (size - 1e-3 - p) / d)
          else if (d < 0) step = Math.min(step, (p - 1e-3) / -d)
        }
        if (!(step > 0)) continue
        total += step
        for (let sub = 1; sub <= 8; sub++) {
          const t = step * sub / 8
          const next = evaluate(x + t * dx, y + t * dy, z + t * dz)
          expect(next * Math.sign(state.phi), `${raw} ${[x, y, z]} ${t}`).toBeGreaterThanOrEqual(-1e-10)
        }
        checked++
      }
    }
    return { checked, mean: total / Math.max(1, checked) }
  }

  // Axis-aligned, oblique and grazing directions (nearly parallel to the box faces and the skin).
  const directions: Point3[] = [[1, 0.13, -0.17], [-0.2, 1, 0.4], [0.3, -0.25, -1], [1, 0.004, 0.002], [0.001, -1, 0.003], [-1, -1, 1]]

  it('never tunnels through the thin skin or the lattice walls on the solved aero bracket', () => {
    const { field } = solveSkeletal('aeroBracket', 40)
    expect(field.analyticalFeatures?.length).toBeGreaterThan(0)
    for (const lattice of tpmsTypes) {
      const settings: ImplicitSettings = { ...infill, lattice, shellThicknessMm: lattice === 'gyroid' ? 1.5 : 2.2 }
      const { checked, mean } = checkSteps(field, settings, directions, lattice === 'lidinoid' ? 250 : 500)
      expect(checked).toBeGreaterThan(lattice === 'lidinoid' ? 1000 : 2000)
      expect(mean, lattice).toBeGreaterThan(0)
    }
  }, 120_000)

  it('never tunnels with passive bosses, voxel cutouts, uniform infill and sharp junctions', () => {
    const grid: Grid3D = { nelx: 8, nely: 8, nelz: 8, widthMm: 64, heightMm: 64, depthMm: 64 }
    const count = elementCount(grid)
    const solid = new Uint8Array(count), cut = new Uint8Array(count)
    for (let i = 0; i < count; i++) {
      const x = i % 8, y = Math.floor(i / 8) % 8, z = Math.floor(i / 64)
      if (x < 2 && y > 2 && y < 5) solid[i] = 1
      if (z === 4 && y === 6) cut[i] = 1
    }
    const density = Float64Array.from({ length: count }, (_, i) => solid[i] ? 1 : cut[i] ? 0 : 0.5 + 0.5 * Math.sin(0.9 * i))
    const field = buildImplicitField({ grid, elementType: 'hex8', density, passive: { solid, void: cut }, threshold: 0.5,
      skeletalIteration: 30, stress: Float64Array.from(density, (value, i) => value * (i % 5)), stressReference: 3 })
    expect(field.hasSolid).toBe(true)
    expect(field.voidSdf).toBeDefined()
    for (const settings of [{ ...infill }, { ...infill, driver: 'uniform' as const, blendMm: 0 }, { ...infill, lattice: 'diamond' as const, cellSizeMm: 6 }]) {
      const { checked } = checkSteps(field, settings, directions, 400)
      expect(checked).toBeGreaterThan(2000)
    }
  }, 60_000)
})

describe('Shell + TPMS export', () => {
  it.each(['cantilever3d', 'aeroBracket'] as const)('exports the solved %s watertight at 128 and 192 voxels (STL, OBJ and 3MF)', preset => {
    const { field } = solveSkeletal(preset, 40)
    for (const resolution of [128, 192] as const) {
      const result = prepareImplicitSurface(field, infill, resolution)
      expect(result.valid, `${preset} ${resolution}`).toEqual({ stl: true, obj: true })
      expect(result.surface.triangles.length).toBeGreaterThan(10000)
      expect(result.surface.triangles.length / 3).toBeLessThan(2_000_000)
      expect(isWatertight(result.surface, true)).toBe(true)
      // Positive enclosed volume (outward orientation).
      const { vertices, triangles } = result.surface
      let volume = 0
      for (let t = 0; t < triangles.length; t += 3) {
        const [a, b, c] = [triangles[t], triangles[t + 1], triangles[t + 2]].map(v => 3 * v)
        volume += (vertices[a] * (vertices[b + 1] * vertices[c + 2] - vertices[b + 2] * vertices[c + 1])
          - vertices[a + 1] * (vertices[b] * vertices[c + 2] - vertices[b + 2] * vertices[c])
          + vertices[a + 2] * (vertices[b] * vertices[c + 1] - vertices[b + 1] * vertices[c])) / 6
      }
      const fill = estimateImplicitFill(field, infill, 16384)
      const box = field.size[0] * field.size[1] * field.size[2]
      expect(volume).toBeGreaterThan(0)
      expect(volume / box).toBeGreaterThan(0.6 * fill)
      expect(volume / box).toBeLessThan(1.4 * fill)
    }
    const formats = ['stl', 'obj', 'threeMf'] as const
    for (const format of formats) {
      const files = prepareImplicitExport(field, infill, 128, [format])
      expect(files.valid).toEqual({ stl: true, obj: true })
      expect(formats.filter(key => files[key] !== undefined)).toEqual([format])
      if (format === 'stl') expect(files.stl?.byteLength).toBe(84 + 50 * files.triangles)
      if (format === 'obj') expect(new TextDecoder().decode(files.obj)).toMatch(/\nf \d+\/\/\d+ \d+\/\/\d+ \d+\/\/\d+/)
      if (format === 'threeMf') expect(new Uint8Array(files.threeMf!.slice(0, 2))).toEqual(Uint8Array.of(0x50, 0x4b))
    }
  }, 180_000)

  it('keeps the bores of the shell export within 0.02 mm of nominal', () => {
    const { field, problem } = solveSkeletal('aeroBracket', 40)
    const { surface } = prepareImplicitSurface(field, infill, 128)
    const features = problem.analyticalFeatures ?? []
    const sample = new Float64Array(5)
    let onBore = 0
    for (let v = 0; v < surface.vertices.length; v += 3) {
      const point: Point3 = [surface.vertices[v], surface.vertices[v + 1], surface.vertices[v + 2]]
      // Rim vertices on the domain planes belong to the clipped faces; vertices where the bionic surface grazes a
      // bore belong to that surface. Every other vertex within 0.3 mm of a bore lies on its wall.
      if (point.some((value, axis) => value === 0 || value === field.size[axis])) continue
      if (Math.abs(sampleImplicitField(field, ...point, sample)[3]) < 0.5) continue
      for (const bore of features) {
        if (bore.kind !== 'cylinder' || bore.role !== 'void') continue
        const distance = analyticalFeatureDistance(bore, ...point)
        const a = 'xyz'.indexOf(bore.axis)
        if (Math.abs(distance) >= 0.3 || Math.abs(point[a] - bore.center[a]) > bore.halfLength - 1) continue
        if (features.some(other => other !== bore && Math.abs(analyticalFeatureDistance(other, ...point)) < 0.3)) continue
        expect(Math.abs(distance), `${point}`).toBeLessThanOrEqual(0.02)
        onBore++
      }
    }
    expect(onBore).toBeGreaterThan(100)
  }, 120_000)
})
