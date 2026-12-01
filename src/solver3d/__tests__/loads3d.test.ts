import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import type { ContourLoop, Point2 } from '../../solver/contour'
import { exportStl } from '../../solver/export'
import { fromMillimeters, lengthUnits } from '../../solver/lengthUnits'
import { materials } from '../../solver/presets'
import { generateAdaptiveMesh3D } from '../adaptiveMesh3d'
import { boundaryHistory3D, brickMasks3D, changeBoundary3D } from '../design3d'
import { h8Stiffness } from '../elementH8'
import { exportObj3D } from '../export3d'
import { parseObj3D, parseStep3D, parseStl3D } from '../import3d'
import { prepareImplicitExport } from '../implicitExport'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, organicBionicSdf } from '../implicitSdf'
import { LevelSet3D } from '../levelSet3d'
import { boundaryDomain3D, compileBoundaryRegions3D, compileSupportRegion3D, compileSurfaceLoad3D, coordinatesMm3D,
  effectiveBrickMasks3D, gravityIntegration3D, type RegionNode3D } from '../loads3d'
import { Pcg3D } from '../pcg3d'
import { boltBracketBores3D, defaultParams3D, makePreset3D, presetGrid3D, resolvePresetGrid3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { SurfacePicking3D, stockSurface3D, translatedSurface3D } from '../surfacePicking3d'
import { cellSize, elementCount, elementIndex, nodeCount, nodeIndex3D, nodePosition, type BoreTarget3D, type Force3D,
  type Grid3D, type KeepInRegion3D, type LoadRegion3D, type SimpProblem3D, type Vector3D } from '../types3d'
import { add3D, cross3D, dot3D, norm3D, scale3D, sub3D, unit3D, xyz3D } from '../vectors3d'
import { prepareMesh3D, voxelize3D } from '../voxelize3d'

const grid: Grid3D = { nelx: 6, nely: 4, nelz: 4, widthMm: 60, heightMm: 40, depthMm: 40 }
const zero: Vector3D = [0, 0, 0]
const blank = new Uint8Array(elementCount(grid))
const box = new SurfacePicking3D(stockSurface3D(grid, blank), grid)
const rightFace = box.faceNear([60, 20, 20])!
const leftFace = box.faceNear([0, 20, 20])!
const circular: BoreTarget3D = {
  kind: 'bore', center: [4, 20, 15], axis: [1, 0, 0], radiusMm: 7, lengthMm: 8, facets: new Float64Array(),
}
const ringNodes: RegionNode3D[] = Array.from({ length: 48 }, (_, node) => {
  const angle = 2 * Math.PI * node / 48
  return { node, position: [node % 3 + 3, 20 + 7 * Math.cos(angle), 15 + 7 * Math.sin(angle)], weight: 1 + .21 * Math.sin(angle) }
})

const vector = ({ fx, fy, fz }: Force3D): Vector3D => [fx, fy, fz]
const resultant = (forces: readonly Force3D[]) => forces.map(vector).reduce(add3D, zero)
function momentAt(forces: readonly Force3D[], nodes: readonly RegionNode3D[], center: Vector3D) {
  const positions = new Map(nodes.map(({ node, position }) => [node, position]))
  return forces.map(force => cross3D(sub3D(positions.get(force.node)!, center), vector(force))).reduce(add3D, zero)
}

function coordinateProblem(point = coordinatesMm3D([60, 20, 20], 0, 'mm', grid)): SimpProblem3D {
  return {
    grid, params: { ...defaultParams3D, volFrac: 0.6, maxIter: 3 }, material: materials.steel,
    supports: [], supportRegions: [{ id: 'clamp', kind: 'fixed', target: leftFace }],
    loadCases: [{ id: 'case-1', forces: [], loads: [{ id: 'force', kind: 'force', target: point, vector: [0, -100, 15] }] }],
  }
}

const endSkin = [...blank.keys()].filter(e => e % grid.nelx === grid.nelx - 1)
const clampSkin = [...blank.keys()].filter(e => e % grid.nelx === 0)
const faceForce: LoadRegion3D = { id: 'force', kind: 'force', target: rightFace, vector: [0, -100, 0] }
const facePressure: LoadRegion3D = { id: 'pressure', kind: 'pressure', target: rightFace, pressureMPa: 2.5 }

function faceLoadedCantilever(load: LoadRegion3D = faceForce): SimpProblem3D {
  return { ...coordinateProblem(), loadCases: [{ id: 'case-1', forces: [], loads: [load] }] }
}

describe('3D non-design material', () => {
  it.each([faceForce, facePressure])('keeps every element and facet beneath a face $kind solid through optimization', load => {
    const problem = faceLoadedCantilever(load)
    const simp = new Simp3D(problem), levelSet = new LevelSet3D(problem)
    const mask = Uint8Array.from(blank, (_, e) => Number(endSkin.includes(e) || clampSkin.includes(e)))
    expect(simp.passiveMasks.solid).toEqual(mask)
    expect(levelSet.passiveMasks.solid).toEqual(mask)
    const settings = { ...defaultImplicitSettings, style: 'organicBionic' as const, blendMm: 0 }
    let remaining = 1
    for (let iteration = 0; iteration < 8; iteration++) {
      const { density } = simp.step()
      const organic = levelSet.step()
      remaining = organic.volFrac
      expect(endSkin.every(e => density[e] >= .99 && organic.phi[e] > 0)).toBe(true)
      const field = buildImplicitField({ grid, elementType: 'hex8', phi: organic.phi, density: organic.density,
        passive: levelSet.passiveMasks, threshold: .5 })
      const material = organicBionicSdf(field, 0)
      const sdf = createImplicitEvaluator(field, settings)
      for (let i = 0; i < rightFace.facets.length; i += 9) {
        const [x, y, z] = scale3D(add3D(xyz3D(rightFace.facets, i),
          add3D(xyz3D(rightFace.facets, i + 3), xyz3D(rightFace.facets, i + 6))), 1 / 3)
        expect(material(x, y, z)).toBeLessThan(0)
        expect(sdf(x - 0.01, y, z)).toBeLessThan(0)
        expect(sdf(x, y, z)).toBeCloseTo(0, 10)
      }
    }
    expect(remaining).toBeLessThan(.95)
  })

  it.each(['tet4', 'adaptiveTet4'] as const)('keeps the same loaded and supported skin in %s', elementType => {
    const base = faceLoadedCantilever()
    const problem = { ...base, elementType, params: { ...base.params, rmin: 1 },
      adaptive: { maxLevel: 1 as const, refineLoads: false, refineFeatures: false } }
    const simp = new Simp3D(problem)
    const bricks = simp.problem.mesh?.bricks ?? Uint32Array.from({ length: elementCount(grid, 'tet4') }, (_, e) => Math.floor(e / 5))
    const frame = simp.step()
    expect(frame.density.every((density, e) => !endSkin.includes(bricks[e]) || density === 1)).toBe(true)
    expect(frame.density.some(value => value < .99)).toBe(true)
    expect(simp.volumeRange[0]).toBeGreaterThanOrEqual(1 / 3 - 1e-10)
  })

  it('keeps the full loaded cap in implicit previews and STL, OBJ and 3MF exports', () => {
    const levelSet = new LevelSet3D(faceLoadedCantilever())
    const frame = levelSet.step()
    const passive = levelSet.passiveMasks
    const organic = buildImplicitField({ grid, elementType: 'hex8', phi: frame.phi, density: frame.density, passive, threshold: .5 })
    const organicSettings = { ...defaultImplicitSettings, style: 'organicBionic' as const, blendMm: 0 }
    const exported = prepareImplicitExport(organic, organicSettings, 64)
    expect(exported.stl).toBeDefined()
    expect(exported.obj).toBeDefined()
    expect(exported.threeMf).toBeDefined()
    const { vertices, triangles } = parseStl3D(exported.stl!)
    let area = 0
    for (let i = 0; i < triangles.length; i += 3) {
      const [a, b, c] = [...triangles.subarray(i, i + 3)].map(vertex => xyz3D(vertices, 3 * vertex))
      if (a[0] === grid.widthMm && b[0] === a[0] && c[0] === a[0]) area += norm3D(cross3D(sub3D(b, a), sub3D(c, a))) / 2
    }
    expect(area).toBeGreaterThan(.94 * rightFace.areaMm2)

    const lattice = buildImplicitField({ grid, elementType: 'hex8', density: new Float64Array(blank.length), passive, threshold: .5 })
    const sdf = createImplicitEvaluator(lattice, { ...defaultImplicitSettings, style: 'tpmsLattice', blendMm: 0 })
    for (const e of endSkin) {
      const y = (Math.floor(e / grid.nelx) % grid.nely + .5) * 10, z = (Math.floor(e / (grid.nelx * grid.nely)) + .5) * 10
      expect(sdf(grid.widthMm - .01, y, z)).toBeLessThan(0)
    }
  })

  it('keeps the domain designable under gravity and releases a face when automatic preservation is off', () => {
    const gravity = faceLoadedCantilever({ id: 'g', kind: 'gravity', acceleration: [0, -9.81, 0] })
    expect(effectiveBrickMasks3D(gravity).solid).toEqual(Uint8Array.from(blank, (_, e) => Number(clampSkin.includes(e))))
    const nodal = makePreset3D('cantilever3d', grid)
    expect(new Simp3D({ ...nodal, loadCases: gravity.loadCases }).passiveMasks.solid).toEqual(blank)
    const loaded = faceLoadedCantilever()
    const disabled = { ...loaded, params: { ...loaded.params, preserveBoundaryMaterial: false } }
    const solver = new Simp3D(disabled)
    expect(solver.passiveMasks.solid).toEqual(blank)
    expect(new LevelSet3D(disabled).passiveMasks.solid).toEqual(blank)
    const { density } = solver.step(false)
    expect(endSkin.some(e => density[e] < .99)).toBe(true)
  })

  it('preserves partial face and coordinate patches across all load cases without marking neighbors behind the face', () => {
    const target = box.faceNear([60, 20, 20], 6)!
    const point = coordinatesMm3D([30, 20, 20], 1, 'mm', grid)
    const base = { ...makePreset3D('cantilever3d', grid), params: { ...defaultParams3D, preserveBoundaryMaterial: undefined } }
    const problem = { ...base, loadCases: [...base.loadCases,
      { id: 'patches', forces: [], loads: [{ ...faceForce, target }, { ...faceForce, id: 'point', target: point }] }] }
    const expected = blank.slice()
    for (const z of [1, 2]) for (const y of [1, 2]) for (const x of [2, 3, 5]) expected[elementIndex(grid, x, y, z)] = 1
    expect(effectiveBrickMasks3D(problem).solid).toEqual(expected)
  })

  it('respects cutouts and symmetric masks and reports the skin in the feasible volume range', () => {
    const problem = faceLoadedCantilever()
    const voidMask = blank.slice()
    voidMask[elementIndex(grid, 5, 0, 0)] = 1
    const feasible = { ...problem, passive: { void: voidMask }, params: { ...problem.params, rmin: 1, symmetry: 'z' as const } }
    const expected = [(endSkin.length + clampSkin.length - 2) / blank.length, (blank.length - 2) / blank.length]
    expect(new Simp3D(feasible).volumeRange).toEqual(expected)
    expect(new LevelSet3D(feasible).volumeRange).toEqual(expected)
    expect(new Simp3D({ ...feasible, params: { ...feasible.params, rmin: 1.8 } }).volumeRange[0]).toBeGreaterThan(expected[0])
    const tooLittle = { ...feasible, params: { ...feasible.params, volFrac: expected[0] - .01 } }
    expect(() => new Simp3D(tooLittle)).toThrow('volume3dError')
    expect(() => new LevelSet3D(tooLittle)).toThrow('volume3dError')
    expect(() => new Simp3D({ ...tooLittle, params: { ...tooLittle.params, preserveBoundaryMaterial: false } })).not.toThrow()
  })

  it('keeps manual faces with automatic preservation off and releases them on deletion, undo and redo', () => {
    const base = makePreset3D('cantilever3d', grid, { ...defaultParams3D, preserveBoundaryMaterial: false })
    const face: KeepInRegion3D = { id: 'end', number: 1, target: rightFace }
    const original = boundaryHistory3D(base)
    const added = changeBoundary3D(original, { ...base, keepInRegions: [face] })
    const removed = changeBoundary3D(added, { ...added.present, keepInRegions: [] })
    const undone = changeBoundary3D(removed, 'undo')
    const redone = changeBoundary3D(undone, 'redo')
    for (const history of [added, undone]) {
      const problem = { ...base, ...history.present }
      const simp = new Simp3D(problem).step()
      const organic = new LevelSet3D(problem).step()
      expect(endSkin.every(e => simp.density[e] === 1 && organic.phi[e] > 0)).toBe(true)
    }
    for (const history of [removed, redone, changeBoundary3D(added, 'undo')]) {
      expect(effectiveBrickMasks3D({ ...base, ...history.present }).solid).toEqual(blank)
    }
  })

  it('keeps only incident bore walls, protects the cutout and preserves an explicitly selected node', () => {
    const grid = presetGrid3D([12, 8, 8])
    const base = makePreset3D('boltBracket3d', grid)
    const voidMask = base.passive!.void!
    const picker = new SurfacePicking3D(stockSurface3D(grid, voidMask), grid, base.analyticalFeatures)
    const bore = boltBracketBores3D(grid)[0]
    const target = picker.boreNear([0, bore.y, bore.z])!
    const problem = { ...base, passive: { void: voidMask }, keepInRegions: [{ id: 'bore', number: 1, target }] }
    const { solid } = effectiveBrickMasks3D(problem)
    expect(solid.some(Boolean)).toBe(true)
    const bearing: LoadRegion3D = { id: 'bearing', kind: 'bearing', vector: [0, -42, 0], target }
    const automatic = { ...problem, keepInRegions: [], loadCases: [...problem.loadCases, { id: 'case-2', forces: [], loads: [bearing] }] }
    expect(effectiveBrickMasks3D(automatic).solid).toEqual(solid)
    const [hx, hy, hz] = cellSize(grid)
    const walls = [...solid.keys()].filter(e => solid[e])
    expect(walls.every(e => !voidMask[e] && e % grid.nelx * hx < bore.depth)).toBe(true)
    const simp = new Simp3D(problem).step(), organic = new LevelSet3D(problem).step()
    expect(walls.every(e => simp.density[e] === 1 && organic.phi[e] === 1)).toBe(true)
    expect(organic.phi.every((value, e) => !voidMask[e] || value < 0)).toBe(true)
    const node = { kind: 'point' as const, center: [grid.widthMm, hy * 4, hz * 4] as const }
    const withNode = effectiveBrickMasks3D({ ...problem, keepInRegions: [...problem.keepInRegions, { id: 'node', number: 2, target: node }] }).solid
    expect(withNode.reduce((sum, bit) => sum + bit, 0)).toBe(walls.length + 4)
  })
})

describe('3D region load statics', () => {
  it('creates a pure bore-axis torque with uneven nodal weights', () => {
    const force = compileSurfaceLoad3D({ id: 'torque', kind: 'torque', target: circular, axis: 'bore', momentNm: 25 }, ringNodes)
    expect(norm3D(resultant(force))).toBeLessThan(1e-9)
    expect(norm3D(sub3D(momentAt(force, ringNodes, circular.center), [25_000, 0, 0])) / 25_000).toBeLessThan(1e-6)
  })

  it('preserves a small bore moment and rejects a collapsed or incompatible couple', () => {
    const target = { ...circular, radiusMm: 1e-6 }
    const nodes = ringNodes.map(({ node, position, weight }) => ({
      node, position: add3D(target.center, scale3D(sub3D(position, circular.center), target.radiusMm / circular.radiusMm)),
      weight,
    }))
    const load = { id: 'torque', kind: 'torque', target, axis: 'bore', momentNm: -1 } as const
    const forces = compileSurfaceLoad3D(load, nodes)
    expect(resultant(forces)).toEqual(zero)
    expect(norm3D(sub3D(momentAt(forces, nodes, target.center), [-1000, 0, 0]))).toBeLessThan(1e-6)
    expect(() => compileSurfaceLoad3D(load, nodes.slice(0, 1))).toThrow('direction3dError')
    const collinear = nodes.map(({ node, weight }) => ({ node, weight, position: [node, 20, 15] as Vector3D }))
    expect(() => compileSurfaceLoad3D(load, collinear)).toThrow('direction3dError')
    const transverse = compileSurfaceLoad3D({ ...load, axis: 'y' }, collinear)
    expect(norm3D(sub3D(momentAt(transverse, collinear, target.center), [0, -1000, 0]))).toBeLessThan(1e-6)
  })

  it('creates a pure signed torque both normal and parallel to a rectangular face', () => {
    const nodes = boundaryDomain3D(coordinateProblem())(rightFace)
    for (const [axis, expected] of [['normal', [-30_000, 0, 0]], ['z', [0, 0, -30_000]]] as const) {
      const force = compileSurfaceLoad3D({ id: 'torque', kind: 'torque', target: rightFace, axis, momentNm: -30 }, nodes)
      expect(norm3D(resultant(force))).toBeLessThan(1e-9)
      expect(norm3D(sub3D(momentAt(force, nodes, rightFace.center), expected)) / 30_000).toBeLessThan(1e-6)
    }
  })

  it('lumps pressure to all face nodes and preserves inward, suction and force resultants', () => {
    const nodes = boundaryDomain3D(coordinateProblem())(rightFace)
    expect(nodes).toHaveLength(25)
    for (const p of [2.5, -2.5]) {
      const force = compileSurfaceLoad3D({ id: 'pressure', kind: 'pressure', target: rightFace, pressureMPa: p }, nodes)
      expect(resultant(force)).toEqual([-p * 1600, 0, 0])
      expect(force.every(f => Math.sign(f.fx) === -Math.sign(p) && f.fy === 0 && f.fz === 0)).toBe(true)
    }
    const force = compileSurfaceLoad3D({ id: 'force', kind: 'force', target: rightFace, vector: [11, -16, 23] }, nodes)
    expect(resultant(force)).toEqual([11, -16, 23])
  })

  it('loads the positive cosine half of the bore with the exact radial resultant', () => {
    const radial: Vector3D = [0, 150, -75]
    const forces = compileSurfaceLoad3D({ id: 'bearing', kind: 'bearing', target: circular, vector: radial }, ringNodes)
    expect(resultant(forces)).toEqual(radial)
    const byNode = new Map(forces.map(force => [force.node, force]))
    for (const node of ringNodes) {
      const delta = sub3D(node.position, circular.center)
      const cosine = dot3D(unit3D([0, delta[1], delta[2]]), unit3D(radial))
      expect(byNode.has(node.node)).toBe(cosine > 1e-12)
    }
    const first = byNode.get(1)!, second = byNode.get(3)!
    const share = (node: RegionNode3D) => {
      const [, y, z] = sub3D(node.position, circular.center)
      return node.weight * dot3D(unit3D([0, y, z]), unit3D(radial))
    }
    expect(first.fy / second.fy).toBeCloseTo(share(ringNodes[1]) / share(ringNodes[3]), 13)
  })

  it.each(['hex8', 'tet4', 'adaptiveTet4'] as const)('integrates active %s mass, excluding voids, with material density and current fill', elementType => {
    const voidBricks = blank.slice()
    voidBricks[elementIndex(grid, 3, 2, 2)] = 1
    const base = coordinateProblem()
    const problem: SimpProblem3D = { ...base, elementType, passive: { void: voidBricks }, material: materials.aluminum,
      loadCases: [{ id: 'weight', forces: [], loads: [{ id: 'g', kind: 'gravity', acceleration: [0, -9.81, 0] }] }] }
    const mesh = elementType === 'adaptiveTet4' ? generateAdaptiveMesh3D(problem) : undefined
    const nodes = mesh?.stats.nodes ?? nodeCount(grid)
    const voidMask = mesh ? Uint8Array.from(mesh.bricks, brick => voidBricks[brick])
      : Uint8Array.from({ length: elementCount(grid, elementType) }, (_, e) => voidBricks[elementType === 'tet4' ? Math.floor(e / 5) : e])
    const body = gravityIntegration3D(problem, voidMask, mesh)!
    const force = new Float64Array(3 * nodes)
    const filled = 0.63
    body.addForce(0, force, new Float64Array(voidMask.length).fill(filled))
    const kg = (elementCount(grid) - 1) * 1000e-9 * problem.material.densityKgM3 * filled
    expect(force.reduce((sum, value, d) => sum + (d % 3 === 1 ? value : 0), 0)).toBeCloseTo(-kg * 9.81, 11)
    expect(force.every((value, d) => d % 3 === 1 || value === 0)).toBe(true)
  })

  it('includes the density derivative of self-weight in compliance and keeps the SIMP update finite', () => {
    const base = coordinateProblem()
    const problem = { ...base, loadCases: [{ id: 'weight', forces: [], loads: [{ id: 'g', kind: 'gravity' as const, acceleration: [0, -49.05, 0] as const }] }] }
    const setup = validateProblem3D(problem)
    const solver = new Analysis3D(problem, setup.fixed, setup.forces, undefined, setup.directions, setup.gravity)
    const density = new Float64Array(elementCount(grid)).fill(.63)
    solver.solve(density, 3, 1e-9)
    const index = elementIndex(grid, 4, 1, 2), derivative = solver.gradient[index]
    const delta = 1e-4
    density[index] += delta
    const plus = solver.solve(density, 3, 1e-9).compliance
    density[index] -= 2 * delta
    const minus = solver.solve(density, 3, 1e-9).compliance
    expect(Math.abs((plus - minus) / (2 * delta) - derivative)).toBeLessThan(Math.abs(derivative) * 2e-6 + 1e-11)
    const frame = new Simp3D(problem).step()
    expect(frame.density.every(Number.isFinite)).toBe(true)
    expect(frame.volFrac).toBeCloseTo(problem.params.volFrac, 7)
    const levelSet = new LevelSet3D(problem)
    let levelSetFrame = levelSet.step()
    const initialVolume = levelSetFrame.volFrac
    for (let i = 0; i < 5; i++) levelSetFrame = levelSet.step()
    expect(levelSetFrame.volFrac).toBeLessThan(initialVolume)
    expect(levelSetFrame.compliance).toBeGreaterThan(0)
    expect(levelSetFrame.density.every(Number.isFinite)).toBe(true)
  })
})

describe('3D feature picking', () => {
  it('floods a full planar box face and respects a bracket recess', () => {
    expect(rightFace.areaMm2).toBe(1600)
    expect(norm3D(sub3D(rightFace.center, [60, 20, 20]))).toBeLessThan(1e-12)
    expect(rightFace.normal).toEqual([1, 0, 0])
    const problem = makePreset3D('lBracket3d', grid)
    const picker = new SurfacePicking3D(stockSurface3D(grid, brickMasks3D(problem).voidMask), grid)
    const top = picker.faceNear([15, 40, 20])!
    expect(top.areaMm2).toBe(800)
    expect(top.normal).toEqual([0, 1, 0])
    expect(picker.faceNear([55, 40, 20], 1)).toBeUndefined()
    const patch = box.faceNear([60, 20, 20], 6)!
    expect(patch.areaMm2).toBeCloseTo(32 * 36 * Math.sin(Math.PI / 32), 8)
  })

  it('preserves the NX STEP cube face ordinals through welding and picks a whole face', async () => {
    const require = createRequire(import.meta.url)
    const path = join(require.resolve('occt-import-js/package.json'), '..', 'test/testfiles/simple-basic-cube/cube.stp')
    const raw = await parseStep3D(Uint8Array.from(await readFile(path)).buffer)
    expect(new Set(raw.brepFaces).size).toBe(6)
    const mesh = prepareMesh3D(raw)
    expect(mesh.brepFaces).toEqual(raw.brepFaces)
    const stock = voxelize3D(mesh, [6, 6, 6])
    const picker = new SurfacePicking3D(translatedSurface3D(mesh, stock.origin), stock.grid)
    const face = picker.face(0)!
    expect(face.facets).toHaveLength(18)
    expect(face.areaMm2).toBeCloseTo(90_000, 8)
    expect(picker.face(1)).toBe(face)
  })

  it('transfers torque and bearing from a STEP flange bore to its voxelized walls', async () => {
    const require = createRequire(import.meta.url)
    const path = join(require.resolve('occt-import-js/package.json'), '..', 'test/testfiles/cax-if/io1-cm-214.stp')
    const mesh = prepareMesh3D(await parseStep3D(Uint8Array.from(await readFile(path)).buffer))
    const { grid, origin, passiveVoid } = voxelize3D(mesh, [24, 12, 8])
    const picker = new SurfacePicking3D(translatedSurface3D(mesh, origin), grid)
    const bore = picker.boreNear([15.5, 44, 44])!
    expect(bore.axis).toEqual([1, 0, 0])
    expect(bore.radiusMm).toBeCloseTo(18, 8)
    expect(picker.boreAlongRay([-10, 44, 44], [1, 0, 0], 20, () => true)).toBe(bore)
    expect(picker.faceNear([0, 44, 74])?.normal[0]).toBeCloseTo(-1, 8)

    const nodes = boundaryDomain3D({ grid, params: defaultParams3D, passive: { void: passiveVoid } })(bore)
    const torque = compileSurfaceLoad3D({ id: 'm', kind: 'torque', target: bore, axis: 'bore', momentNm: -7.5 }, nodes)
    expect(resultant(torque)).toEqual(zero)
    expect(norm3D(sub3D(momentAt(torque, nodes, bore.center), [-7500, 0, 0]))).toBeLessThan(1e-8)
    const bearing = compileSurfaceLoad3D({ id: 'f', kind: 'bearing', target: bore, vector: [0, -30, 40] }, nodes)
    expect(resultant(bearing)).toEqual([0, -30, 40])
  })

  it('distinguishes an open cylindrical STEP fillet from a bore', async () => {
    const require = createRequire(import.meta.url)
    const path = join(require.resolve('occt-import-js/package.json'), '..', 'test/testfiles/cax-if/s1_pe_214/tail_turbine_prt.stp')
    const mesh = prepareMesh3D(await parseStep3D(Uint8Array.from(await readFile(path)).buffer))
    const { grid, origin } = voxelize3D(mesh, [24, 12, 8])
    const picker = new SurfacePicking3D(translatedSurface3D(mesh, origin), grid)
    const bores = new Set(Array.from({ length: mesh.triangles.length / 3 }, (_, i) => picker.bore(i)).filter(bore => bore !== undefined))
    expect([...bores].every(bore => bore.center.every((value, i) =>
      value >= 0 && value <= [grid.widthMm, grid.heightMm, grid.depthMm][i]))).toBe(true)
  })

  it('distinguishes all four preset bores and allows picking through their openings', () => {
    const grid = presetGrid3D([36, 18, 12]), problem = makePreset3D('boltBracket3d', grid)
    const picker = new SurfacePicking3D(stockSurface3D(grid, brickMasks3D(problem).voidMask), grid, problem.analyticalFeatures)
    const targets = boltBracketBores3D(grid).map(bore => {
      const target = picker.boreNear([0, bore.y, bore.z])!
      expect(target.axis).toEqual([1, 0, 0])
      expect(target.center).toEqual([bore.depth / 2, bore.y, bore.z])
      expect(target.facets.length).toBeGreaterThan(18)
      expect(picker.boreAlongRay([-50, bore.y, bore.z], [1, 0, 0], 51, () => true)).toBe(target)
      expect(boundaryDomain3D(problem)(target).length).toBeGreaterThan(8)
      return target
    })
    expect(new Set(targets).size).toBe(4)
  })

  it('picks the Aerospace seating pad and its bore separately at each boss', () => {
    const { grid } = resolvePresetGrid3D('aeroBracket', 1)
    const problem = makePreset3D('aeroBracket', grid)
    const picker = new SurfacePicking3D(stockSurface3D(grid, brickMasks3D(problem).voidMask), grid, problem.analyticalFeatures)
    const resolve = boundaryDomain3D(problem)
    for (const x of [19, 121]) for (const z of [17, 75]) {
      const bore = picker.boreNear([x, 8, z])!
      expect(bore).toMatchObject({ center: [x, 8, z], axis: [0, 1, 0], radiusMm: 6.5, lengthMm: 16 })
      expect(picker.boreAlongRay([x, -10, z], [0, 1, 0], 26, () => true)).toBe(bore)
      expect(resolve(bore).length).toBeGreaterThan(0)
      const pad = picker.faceNear([x, 16, z + 10])!
      expect(pad.normal).toEqual([0, 1, 0])
      expect(resolve(pad).length).toBeGreaterThan(0)
    }
  })

  it.each(['STL', 'OBJ'])('fits the circular through-bore in a welded %s plate without group metadata', format => {
    const outer: Point2[] = [[0, 0], [60, 0], [60, 40], [0, 40]]
    const inner: Point2[] = Array.from({ length: 32 }, (_, i) => [30 + 8 * Math.cos(-i * Math.PI / 16),
      20 + 8 * Math.sin(-i * Math.PI / 16)])
    const profile: ContourLoop[] = [{ points: outer, hole: false, parent: -1 }, { points: inner, hole: true, parent: 0 }]
    const stl = parseStl3D(exportStl(profile, { nelx: 60, nely: 40, cellSizeMm: 1 }, 8).data)
    const model = prepareMesh3D(format === 'OBJ' ? parseObj3D(exportObj3D(prepareMesh3D(stl))) : stl)
    const stock = voxelize3D(model, [32, 24, 5])
    const picker = new SurfacePicking3D(translatedSurface3D(model, stock.origin), stock.grid)
    const bore = picker.boreNear([30, 20, 4])!
    expect(bore.axis).toEqual([0, 0, 1])
    expect(norm3D(sub3D(bore.center, [30, 20, 4]))).toBeLessThan(1e-5)
    expect(bore.radiusMm).toBeCloseTo(8, 4)
    expect(picker.boreAlongRay([30, 20, 100], [0, 0, -1], 100, () => true)).toBe(bore)
    const wall = Array.from({ length: model.triangles.length / 3 }, (_, i) => i).find(i => picker.bore(i) === bore)!
    expect(picker.face(wall)).toBeUndefined()
    expect(picker.faceNear([30, 20, 8])).toBeUndefined()
    expect(picker.faceNear([16, 20, 8])?.normal).toEqual([0, 0, 1])
    const problem = { ...coordinateProblem(), grid: stock.grid, passive: { void: stock.passiveVoid } }
    const nodes = boundaryDomain3D(problem)(bore)
    expect(nodes.length).toBeGreaterThan(20)
    expect(() => boundaryDomain3D({ ...problem, passive: undefined })(bore)).toThrow('attachment3dError')
    const bearing = compileSurfaceLoad3D({ id: 'bearing', kind: 'bearing', target: bore, vector: [42, 0, 0] }, nodes)
    expect(resultant(bearing)).toEqual([42, 0, 0])
  })
})

describe('3D coordinate features and restraints', () => {
  it('returns a finite zero equilibrium when a force is entirely restrained', () => {
    const normal = [0.6, 0.8, 0] as const
    const pcg = new Pcg3D(grid, h8Stiffness(1, .3, 10, 10, 10), new Uint8Array(3 * nodeCount(grid)),
      { directions: new Map([[0, [normal]]]) })
    const force = new Float64Array(3 * nodeCount(grid))
    force.set([3, 4, 0])
    const displacement = force.slice()
    expect(pcg.solve(force, displacement)).toEqual({ converged: true, iterations: 0, relativeResidual: 0 })
    expect(displacement.every(value => value === 0)).toBe(true)
  })

  it.each(lengthUnits)('keeps exact physical coordinates in %s and solves SIMP and Level-Set', unit => {
    const coords = xyz3D([60, 20, 20].map(v => fromMillimeters(v, unit)))
    const target = coordinatesMm3D(coords, fromMillimeters(7, unit), unit, grid)
    expect(target.center).toEqual([60, 20, 20])
    expect(target.radiusMm).toBeCloseTo(7, 12)
    const clamp = coordinatesMm3D(zero, fromMillimeters(17, unit), unit, grid)
    const problem = { ...coordinateProblem(target), supportRegions: [{ id: 'clamp', kind: 'fixed' as const, target: clamp }] }
    const { supports, cases } = compileBoundaryRegions3D(problem)
    expect(supports.some(s => s.node === 0 && s.fixX && s.fixY && s.fixZ)).toBe(true)
    expect(cases[0]).toEqual([{ node: nodeIndex3D(grid, 6, 2, 2), fx: 0, fy: -100, fz: 15 }])
    const simp = new Simp3D(problem).step()
    const organic = new LevelSet3D(problem).step()
    expect(simp.compliance).toBeGreaterThan(0)
    expect(organic.compliance).toBeGreaterThan(0)
    expect(organic.displacements[0][3 * cases[0][0].node + 1]).toBeLessThan(0)
  })

  it('accepts a dimension endpoint after unit conversion and rejects a point beyond it', () => {
    const decimalGrid = { ...grid, widthMm: 1.89, heightMm: 3.97 }
    for (const unit of lengthUnits) {
      const boxCorner: Vector3D = [decimalGrid.widthMm, decimalGrid.heightMm, decimalGrid.depthMm]
      const displayCorner = xyz3D(boxCorner.map(value => fromMillimeters(value, unit)))
      expect(coordinatesMm3D(displayCorner, 0, unit, decimalGrid).center).toEqual(boxCorner)
    }
    expect(() => coordinatesMm3D([.18901, 0, 0], 0, 'cm', decimalGrid)).toThrow('coordinate3dError')
  })

  it.each(['tet4', 'adaptiveTet4'] as const)('solves region supports and loads on the %s solver mesh', elementType => {
    const problem = { ...coordinateProblem(), elementType }
    const solver = new Simp3D(problem)
    const frame = solver.step()
    expect(Number.isFinite(frame.compliance) && frame.compliance > 0).toBe(true)
    const mesh = solver.problem.mesh
    const load = compileBoundaryRegions3D(solver.problem, mesh).cases[0][0]
    const position = mesh ? xyz3D(mesh.positions, 3 * load.node) : nodePosition(grid, load.node)
    expect(position).toEqual([60, 20, 20])
  })

  it('keeps an oblique roller projected exactly onto the tangent plane and radial pins free to slide axially', () => {
    const nodes = boundaryDomain3D(coordinateProblem())(rightFace)
    const normal = unit3D([.52, .78, .35])
    const support = { id: 'roller', kind: 'roller' as const, axis: 'normal' as const, target: { ...rightFace, normal } }
    const compiled = compileSupportRegion3D(support, nodes)
    const problem = { ...coordinateProblem(), supportRegions: [...coordinateProblem().supportRegions!, support] }
    for (const Solver of [Simp3D, LevelSet3D]) {
      const displacement = new Solver(problem).step().displacements[0]
      expect(compiled.every(({ node }) => Math.abs(dot3D(normal, xyz3D(displacement, 3 * node))) < 1e-12)).toBe(true)
      expect(norm3D(xyz3D(displacement, 3 * nodeIndex3D(grid, 6, 2, 2)))).toBeGreaterThan(0)
    }
    const pin = compileSupportRegion3D({ id: 'pin', kind: 'pin', target: circular, restraint: 'radial' }, ringNodes)
    const direction = pin[1].directions![0]
    expect(dot3D(direction, circular.axis)).toBeCloseTo(0, 14)
    expect(norm3D(direction)).toBeCloseTo(1, 14)
  })

  it('rejects empty or detached regions, invalid values and rigid-body mechanisms, and undoes region edits', () => {
    const base = coordinateProblem()
    expect(() => coordinatesMm3D([99, 20, 30], 0, 'mm', grid)).toThrow('coordinate3dError')
    expect(() => coordinatesMm3D([NaN, 20, 30], 0, 'cm', grid)).toThrow('coordinate3dError')
    expect(() => compileSurfaceLoad3D({ id: 'bad', kind: 'bearing', target: circular, vector: [100, 0, 0] }, ringNodes))
      .toThrow('direction3dError')
    expect(() => compileSurfaceLoad3D({ id: 'bad', kind: 'force', target: rightFace, vector: [Infinity, 0, 0] }, [])).toThrow('region3dError')
    expect(() => compileSurfaceLoad3D({ id: 'bad', kind: 'force', target: circular, vector: [Infinity, 0, 0] }, ringNodes))
      .toThrow('forceMagnitude3dError')
    const mask = blank.map((_, e) => Number(e % grid.nelx > 0))
    expect(() => boundaryDomain3D({ ...base, passive: { void: mask } })({ kind: 'point', center: [45, 20, 20] }))
      .toThrow('attachment3dError')
    expect(() => validateProblem3D({ ...base, supportRegions: [{ id: 'mechanism', kind: 'roller', axis: 'x', target: leftFace }] }))
      .toThrow('support3dError')
    const splitMask = blank.map((_, e) => Number(e % grid.nelx === 3))
    expect(() => validateProblem3D({ ...base, passive: { void: splitMask } })).toThrow('componentSupport3dError')
    const before = { ...base, supportRegions: [] }
    const history = changeBoundary3D(boundaryHistory3D(before), base)
    expect(changeBoundary3D(history, 'undo').present).toBe(before)
    expect(changeBoundary3D(changeBoundary3D(history, 'undo'), 'redo').present).toBe(base)
  })

  it('rejects XYZ points inside a void brick even when its corner nodes touch solid', () => {
    const mask = blank.slice()
    mask[elementIndex(grid, 3, 2, 1)] = 1
    const resolve = boundaryDomain3D({ ...coordinateProblem(), passive: { void: mask } })
    expect(() => resolve(coordinatesMm3D([3.5, 2.5, 1.5], 0, 'cm', grid))).toThrow('attachment3dError')
    expect(() => resolve(coordinatesMm3D([35, 25, 15], 20, 'mm', grid))).toThrow('attachment3dError')
    expect(resolve(coordinatesMm3D([30, 20, 10], 0, 'mm', grid))[0].position).toEqual([30, 20, 10])
  })
})

it('has idiomatic labels and delayed tooltip text for every region feature in EN, DE and RU', () => {
  const keys = Object.keys(dictionaries.en).filter(key => /^(boundary|hint3dBoundary)/.test(key)) as (keyof typeof dictionaries.en)[]
  expect(keys.length).toBeGreaterThan(45)
  for (const key of keys) {
    for (const locale of languages) expect(dictionaries[locale][key].trim().length).toBeGreaterThan(2)
    if (key !== 'boundaryRadial3d') expect(new Set(languages.map(locale => dictionaries[locale][key])).size).toBe(3)
  }
})
