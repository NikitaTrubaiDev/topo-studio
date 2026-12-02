import { expect, it } from 'vitest'
import { generateAdaptiveMesh3D } from '../adaptiveMesh3d'
import { brickMasks3D, foldXZ3D } from '../design3d'
import { tetCentroids } from '../elementT4'
import { defaultParams3D, makePreset3D, presetGrid3D, presetSymmetry3D, resolvePresetGrid3D } from '../presets3d'
import { Simp3D, validateProblem3D } from '../simp3d'
import { elementIndex, foldsXZDiagonal3D, squareFootprint3D, symmetries3D, type Grid3D, type Symmetry3D } from '../types3d'

const square = (n: number, ny = 4): Grid3D => ({ ...presetGrid3D([n, ny, n]), widthMm: 80, depthMm: 80, heightMm: 40 })
const empty = (grid: Grid3D, symmetry: Symmetry3D) =>
  ({ grid, params: { ...defaultParams3D, symmetry }, passive: undefined })

it('adds xzDiag without changing the existing symmetry values', () => {
  expect(symmetries3D).toEqual(['none', 'x', 'y', 'z', 'xz', 'yz', 'xyz', 'xzDiag'])
  expect(presetSymmetry3D('droneFrame')).toBe('xzDiag')
  expect(presetSymmetry3D('droneFrame', true)).toBe('xzDiag')
  expect(presetSymmetry3D('aeroBracket')).toBe('xz')
})

it('detects a square X-Z footprint from the cell counts and the physical size', () => {
  expect(squareFootprint3D(square(6))).toBe(true)
  expect(squareFootprint3D({ ...square(6), depthMm: 80 * (1 + 1e-9) })).toBe(true)
  expect(squareFootprint3D({ ...square(6), depthMm: 81 })).toBe(false)
  expect(squareFootprint3D({ ...square(6), nelz: 8 })).toBe(false)
  expect(foldsXZDiagonal3D(square(6), 'xz')).toBe(false)
  expect(foldsXZDiagonal3D(square(6), 'xzDiag')).toBe(true)
})

it.each([5, 6, 8])('folds every %s x %s footprint cell into one of eight orbit members', n => {
  const grid = square(n)
  const { representatives } = brickMasks3D(empty(grid, 'xzDiag'))
  const orbits = new Set<number>()
  for (let z = 0; z < n; z++) for (let y = 0; y < grid.nely; y++) for (let x = 0; x < n; x++) {
    const e = elementIndex(grid, x, y, z)
    const orbit = new Set([[x, z], [n - 1 - x, z], [x, n - 1 - z], [n - 1 - x, n - 1 - z],
      [z, x], [z, n - 1 - x], [n - 1 - z, x], [n - 1 - z, n - 1 - x]].map(([i, k]) => elementIndex(grid, i, y, k)))
    for (const member of orbit) expect(representatives[member]).toBe(representatives[e])
    orbits.add(representatives[e])
    expect(orbit.size).toBeLessThanOrEqual(8)
  }
  // Per layer the square has ceil(n/2) (ceil(n/2) + 1) / 2 orbits.
  const half = Math.ceil(n / 2)
  expect(orbits.size).toBe(grid.nely * half * (half + 1) / 2)
  expect(foldXZ3D(0, n - 1, n, n, true, true, true)).toEqual([0, 0])
})

it('mirrors prescribed solid and void cells across the diagonal', () => {
  const grid = square(6)
  const solid = new Uint8Array(6 * 4 * 6), voidMask = new Uint8Array(6 * 4 * 6)
  solid[elementIndex(grid, 1, 2, 0)] = 1
  voidMask[elementIndex(grid, 2, 0, 1)] = 1
  const { solid: s, voidMask: v } = brickMasks3D({ ...empty(grid, 'xzDiag'), passive: { solid, void: voidMask } })
  for (const [x, z] of [[1, 0], [4, 0], [1, 5], [4, 5], [0, 1], [0, 4], [5, 1], [5, 4]]) expect(s[elementIndex(grid, x, 2, z)]).toBe(1)
  for (const [x, z] of [[2, 1], [3, 1], [2, 4], [3, 4], [1, 2], [1, 3], [4, 2], [4, 3]]) expect(v[elementIndex(grid, x, 0, z)]).toBe(1)
  expect(s.reduce((a, b) => a + b, 0)).toBe(8)
  expect(v.reduce((a, b) => a + b, 0)).toBe(8)
})

it.each([
  ['a different cell count', { ...square(6), nelz: 8 }],
  ['a different physical depth', { ...square(6), depthMm: 100 }],
] as const)('falls back to xz instead of failing on %s', (_, grid) => {
  const diag = brickMasks3D(empty(grid, 'xzDiag')).representatives
  expect(Array.from(diag)).toEqual(Array.from(brickMasks3D(empty(grid, 'xz')).representatives))
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, symmetry: 'xzDiag' })
  expect(() => validateProblem3D(problem)).not.toThrow()
})

it.each(['hex8', 'tet4'] as const)('keeps %s densities exactly invariant under D4 during SIMP', elementType => {
  const grid = square(8, 4)
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, symmetry: 'xzDiag', heaviside: true, changeTol: 0, maxIter: 6 }, undefined, elementType)
  const setup = validateProblem3D(problem)
  const solver = new Simp3D(problem)
  let frame = solver.step()
  while (!frame.done) frame = solver.step()
  frame.density.forEach((rho, e) => expect(rho).toBe(frame.density[setup.representatives[e]]))
  // Whole bricks (Hex8) and the volume-weighted brick mean (Tet4) agree under the diagonal swap.
  const n = grid.nelx, weight = [1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6]
  const mean = (brick: number) => elementType === 'hex8' ? frame.density[brick]
    : weight.reduce((sum, w, t) => sum + w * frame.density[5 * brick + t], 0)
  for (let z = 0; z < n; z++) for (let y = 0; y < grid.nely; y++) for (let x = 0; x < n; x++) {
    expect(mean(elementIndex(grid, x, y, z))).toBeCloseTo(mean(elementIndex(grid, z, y, x)), 12)
    expect(mean(elementIndex(grid, x, y, z))).toBeCloseTo(mean(elementIndex(grid, n - 1 - x, y, z)), 12)
  }
}, 60_000)

it('maps each Tet4 tetrahedron onto the geometrically matching one across the diagonal', () => {
  const grid = square(6, 2)
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, symmetry: 'xzDiag' }, undefined, 'tet4')
  const { representatives } = validateProblem3D(problem)
  const n = grid.nelx
  // Centroid of tetrahedron t of the brick at (x, y, z) in cell units.
  const centroid = (e: number) => {
    const t = e % 5, brick = (e - t) / 5
    const x = brick % n, y = Math.floor(brick / n) % grid.nely, z = Math.floor(brick / (n * grid.nely))
    const [cx, cy, cz] = tetCentroids[(x + y + z) & 1][t]
    return [x + cx, y + cy, z + cz]
  }
  const key = (p: readonly number[]) => p.map(v => v.toFixed(6)).join(',')
  const byCentroid = new Map(Array.from(representatives, (_, e) => [key(centroid(e)), e] as const))
  for (let e = 0; e < representatives.length; e++) {
    const [x, y, z] = centroid(e), r = centroid(representatives[e])
    // The tetrahedron whose centroid is the swapped one shares the orbit representative.
    expect(representatives[byCentroid.get(key([z, y, x]))!], `swap of tet ${e}`).toBe(representatives[e])
    const orbit = new Set([[x, z], [n - x, z], [x, n - z], [n - x, n - z], [z, x], [z, n - x], [n - z, x], [n - z, n - x]]
      .map(([i, k]) => key([i, y, k])))
    expect(orbit.has(key(r)), `tet ${e}`).toBe(true)
  }
})

it('refines and tessellates the adaptive drone frame with D4 symmetry', () => {
  const { grid } = resolvePresetGrid3D('droneFrame', 0, true)
  expect(grid.nelx).toBe(grid.nelz)
  const problem = makePreset3D('droneFrame', grid, { ...defaultParams3D, symmetry: 'xzDiag' }, undefined, 'adaptiveTet4')
  const mesh = generateAdaptiveMesh3D(problem)
  const leaves = new Set(mesh.leaves.map(({ origin, size, level }) => `${origin.join(',')}:${size}:${level}`))
  for (const { origin: [x, y, z], size, level } of mesh.leaves) {
    expect(leaves.has(`${z},${y},${x}:${size}:${level}`)).toBe(true)
  }
  const { representatives } = validateProblem3D({ ...problem, mesh })
  const { centroids, dimensions, pitch } = mesh
  const W = dimensions[0] * pitch[0]
  expect(Math.abs(W - dimensions[2] * pitch[2])).toBeLessThan(1e-9)
  const key = (x: number, y: number, z: number) => [x, y, z].map(v => v.toFixed(5)).join(',')
  const byCentroid = new Map(Array.from(representatives, (_, e) => [key(centroids[3 * e], centroids[3 * e + 1], centroids[3 * e + 2]), e] as const))
  for (let e = 0; e < representatives.length; e++) {
    const x = centroids[3 * e], y = centroids[3 * e + 1], z = centroids[3 * e + 2], r = representatives[e]
    expect(representatives[byCentroid.get(key(z, y, x))!], `swap of tet ${e}`).toBe(r)
    const orbit = new Set([[x, z], [W - x, z], [x, W - z], [W - x, W - z], [z, x], [z, W - x], [W - z, x], [W - z, W - x]]
      .map(([i, k]) => key(i, y, k)))
    expect(orbit.has(key(centroids[3 * r], centroids[3 * r + 1], centroids[3 * r + 2])), `tet ${e}`).toBe(true)
  }
})
