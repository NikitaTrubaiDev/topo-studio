import { beforeAll, expect, it, vi } from 'vitest'
import { planeStressD, strainDisplacement } from '../../solver/elementQ4'
import { defaultParams, materials } from '../../solver/presets'
import { stressDisplacement } from '../../solver/qm6'
import { Simp2D } from '../../solver/simp2d'
import { elementDofs } from '../../solver/stiffness'
import type { SimpProblem } from '../../solver/types'
import type { WorkerCommand3D, WorkerEvent3D } from '../../workers/protocol3d'
import { generateAdaptiveMesh3D } from '../adaptiveMesh3d'
import { elasticity3D, strainDisplacementH8, vonMises3D } from '../elementH8'
import { tetFaces } from '../elementT4'
import { defaultParams3D, makePreset3D, presetGrid3D, resolvePresetGrid3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { Stiffness3D } from '../stiffness3d'
import { cellSize, elementCount, elementIndex, nodeIndex3D, type Grid3D, type SimpProblem3D } from '../types3d'
import { verifyDesign3D } from '../verify3d'
import { loadWasmBackend3D, type WasmBackend3D } from '../wasmBackend'

const material = materials.steel
let backend: WasmBackend3D

beforeAll(async () => {
  const loaded = await loadWasmBackend3D()
  if (!loaded) throw new Error('Could not load the SIMD kernel')
  backend = loaded
})

const weight = (i: number, n: number) => i === 0 || i === n ? 0.5 / n : 1 / n
const max = (values: Float64Array) => values.reduce((peak, v) => Math.max(peak, v), 0)
const elementStress = (S: Float64Array, dofs: ArrayLike<number>, e: number, u: Float64Array, width: number) =>
  Array.from({ length: S.length / width }, (_, r) => {
    let stress = 0
    for (let j = 0; j < width; j++) stress += S[r * width + j] * u[dofs[e * width + j]]
    return stress * material.E0
  })

function beam3D(grid: Grid3D, force: number, tension = false): SimpProblem3D {
  const { nelx, nely, nelz } = grid
  const supports = [], forces = []
  for (let z = 0; z <= nelz; z++) for (let y = 0; y <= nely; y++) {
    supports.push({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: !tension || y === 0 && z === 0, fixZ: !tension || z === 0 })
    const f = force * weight(y, nely) * weight(z, nelz)
    forces.push({ node: nodeIndex3D(grid, nelx, y, z), fx: tension ? f : 0, fy: tension ? 0 : f, fz: 0 })
  }
  return { grid, material, supports, loadCases: [{ id: 'beam', forces }],
    params: { ...defaultParams3D, volFrac: 1, maxIter: 1 } }
}

function beam2D(grid: Grid3D, force: number, tension = false): SimpProblem {
  const { nelx, nely, depthMm } = grid
  const [hx, hy] = cellSize(grid)
  const supports = [], forces = []
  for (let y = 0; y <= nely; y++) {
    supports.push({ node: nodeIndex3D(grid, 0, y, 0), fixedX: true, fixedY: !tension || y === 0 })
    const f = force * weight(y, nely)
    forces.push({ node: nodeIndex3D(grid, nelx, y, 0), fx: tension ? f : 0, fy: tension ? 0 : f })
  }
  return { grid: { nelx, nely, cellSizeMm: hx, cellHeightMm: hy, thicknessMm: depthMm },
    material, supports, loadCases: [{ id: 'beam', name: 'Beam', forces }], params: { ...defaultParams, volFrac: 1, maxIter: 1 } }
}

it.each([4, 8].flatMap(ratio => [1, 2, 4, 8].map(n => [ratio, n])))(
  'recovers the interior outer fiber at L/H %i and %i cells through height', (ratio, n) => {
    const grid = { nelx: ratio * n, nely: n, nelz: Math.ceil(n * 2 / 3), widthMm: ratio * 12, heightMm: 12, depthMm: 8 }
    const [hx, hy, hz] = cellSize(grid)
    const problem = beam2D(grid, -1000)
    const frame = new Simp2D(problem).step()
    // Sample an interior element strip away from clamp and tip. Compare to the
    // beam moment at the strip midpoint, which is the cell-average moment.
    const x = n * (ratio === 4 ? 1 : 3)
    const reference = 1000 * (grid.widthMm - (x + 0.5) * hx) * 6 / 1152
    const center2 = stressDisplacement(planeStressD(1, material.nu), strainDisplacement(0, 0, hx, hy))
    const u2 = frame.displacements[0], dofs = elementDofs(problem.grid)
    const vm = ([xx, yy, shear]: number[]) => vonMises3D(xx, yy, 0, shear, 0, 0)
    const before2 = Math.max(...Array.from({ length: n }, (_, y) => vm(elementStress(center2, dofs, y * grid.nelx + x, u2, 8))))
    const after2 = Math.max(...frame.vonMises.filter((_, e) => e % grid.nelx === x))
    const auditCell = ratio === 8 && n === 1 ? 1 : undefined
    const audit2 = auditCell === undefined ? undefined : frame.vonMises[auditCell]

    const input = beam3D(grid, -1000)
    const setup = validateProblem3D(input)
    const local = new Stiffness3D(grid, [], setup.fixed).dofs
    const center3 = stressDisplacement(elasticity3D(1, material.nu), strainDisplacementH8(hx, hy, hz))
    const results = [undefined, backend].map(engine => {
      const analysis = new Analysis3D(input, setup.fixed, setup.forces, engine)
      try {
        analysis.solve(new Float64Array(elementCount(grid)).fill(1), 1, 1e-9)
        const after = max(analysis.vonMises.filter((_, e) => e % grid.nelx === x))
        let before = 0
        for (let e = x; e < analysis.vonMises.length; e += grid.nelx) {
          const [xx, yy, zz, xy, yz, zx] = elementStress(center3, local, e, analysis.displacements[0], 24)
          before = Math.max(before, vonMises3D(xx, yy, zz, xy, yz, zx))
        }
        expect(analysis.engine).toBe(engine ? 'wasm' : 'js')
        return { before, after, audit: auditCell === undefined ? undefined : analysis.vonMises[auditCell] }
      } finally {
        analysis.setBackend()
      }
    })
    if (audit2 !== undefined) {
      // The audit's original comparison band was H ≤ x < 2H, centered at x = 18 mm.
      for (const stress of [audit2, results[0].audit!, results[1].audit!]) {
        expect(Math.abs(stress / 406.25 - 1)).toBeLessThanOrEqual(0.05)
      }
    }
    if (process.env.PHASE17_BENCH) console.log(JSON.stringify({ ratio, n, reference, before2, after2, audit2, js: results[0], wasm: results[1] }))
    expect(Math.abs(after2 / reference - 1)).toBeLessThanOrEqual(0.05)
    // The short one-cell brick also resolves transverse shear and clamp warping.
    expect(Math.abs(results[0].after / reference - 1)).toBeLessThanOrEqual(ratio === 4 && n === 1 ? 0.07 : 0.05)
    expect(Math.abs(results[1].after / results[0].after - 1)).toBeLessThanOrEqual(1e-5)
  })

it('recovers the 10 MPa tensile patch at every corner', () => {
  const grid = { nelx: 4, nely: 3, nelz: 2, widthMm: 15, heightMm: 12, depthMm: 8 }
  const force = grid.heightMm * grid.depthMm * 10
  const frame = new Simp2D(beam2D({ ...grid, nelx: 2, nely: 1 }, force, true)).step()
  expect(Math.max(...frame.vonMises.map(vm => Math.abs(vm - 10)))).toBeLessThanOrEqual(1e-6)
  const input = beam3D(grid, force, true), setup = validateProblem3D(input)
  for (const engine of [undefined, backend]) {
    const analysis = new Analysis3D(input, setup.fixed, setup.forces, engine)
    try {
      analysis.solve(new Float64Array(elementCount(grid)).fill(1), 1, 1e-12)
      expect(analysis.engine).toBe(engine ? 'wasm' : 'js')
      expect(max(analysis.vonMises.map(vm => Math.abs(vm - 10)))).toBeLessThanOrEqual(1e-10)
    } finally {
      analysis.setBackend()
    }
  }
})

it('recovers exactly 300 MPa from an end couple with one cell through height', () => {
  const grid = { nelx: 8, nely: 1, nelz: 1, widthMm: 96, heightMm: 12, depthMm: 8 }
  const f = 300 * grid.heightMm * grid.depthMm / 6
  const q4 = beam2D(grid, 1)
  q4.material = { ...material, nu: 0 }
  q4.loadCases = [{ ...q4.loadCases[0], forces: q4.loadCases[0].forces.map(({ node }, i) => ({ node, fx: i ? f : -f, fy: 0 })) }]
  const frame = new Simp2D(q4).step()
  expect(frame.vonMises.every(vm => Math.abs(vm - 300) < 1e-4)).toBe(true)
  const h8 = beam3D(grid, 1)
  h8.material = q4.material
  h8.loadCases = [{ ...h8.loadCases[0], forces: h8.loadCases[0].forces.map(({ node }, i) =>
    ({ node, fx: (i % 2 ? f : -f) / 2, fy: 0, fz: 0 })) }]
  const { fixed, forces } = validateProblem3D(h8)
  for (const engine of [undefined, backend]) {
    const analysis = new Analysis3D(h8, fixed, forces, engine)
    try {
      analysis.solve(new Float64Array(elementCount(grid)).fill(1), 1, 1e-10)
      expect(analysis.engine).toBe(engine ? 'wasm' : 'js')
      expect(max(analysis.vonMises.map(vm => Math.abs(vm - 300)))).toBeLessThan(1e-5)
    } finally {
      analysis.setBackend()
    }
  }
})

function assertBinaryParity(input: SimpProblem3D, density: Float64Array, threshold: number) {
  const js = verifyDesign3D(input, density, threshold)
  const wasm = verifyDesign3D(input, density, threshold, backend)
  expect(wasm.engine).toBe('wasm')
  expect(wasm.density).toEqual(js.density)
  for (const result of [js, wasm]) {
    expect(result.relativeResidual).toBeLessThanOrEqual(1e-6)
    expect(result.density.every((rho, e) => rho === 1 || (rho === 0 && result.vonMises[e] === 0))).toBe(true)
    expect(result.compliance).toBeGreaterThan(0)
    expect(result.vonMises.every(Number.isFinite)).toBe(true)
    expect(result.maxVonMises).toBe(max(result.vonMises))
    expect(result.safetyFactor).toBe(material.yieldMPa / result.maxVonMises)
  }
  for (const metric of ['compliance', 'maxDeflection', 'maxVonMises', 'p95VonMises', 'interiorMaxVonMises'] as const) {
    expect(Math.abs((wasm[metric] ?? 0) - (js[metric] ?? 0)) / Math.max(1, js[metric] ?? 0)).toBeLessThanOrEqual(1e-5)
  }
  const stressParity = max(js.vonMises.map((v, e) => Math.abs(v - wasm.vonMises[e]))) / js.maxVonMises
  expect(stressParity).toBeLessThanOrEqual(1e-5)
  if (process.env.PHASE17_BENCH) console.log(JSON.stringify({ verification: { js: { ...js, density: undefined, vonMises: undefined },
    wasm: { ...wasm, density: undefined, vonMises: undefined }, stressParity } }))
  return js
}

it.each(['hex8', 'tet4', 'adaptiveTet4'] as const)('binary-verifies a solved %s cantilever with an island', elementType => {
  const grid = { nelx: 8, nely: 8, nelz: 4, widthMm: 32, heightMm: 32, depthMm: 16 }
  const input = { ...beam3D(grid, -1000), elementType, adaptive: { maxLevel: 1 as const, refineLoads: false, refineFeatures: false } }
  input.loadCases = [{ id: 'beam', forces: input.loadCases[0].forces.filter(({ node }) => node === nodeIndex3D(grid, 8, 0, 0)) }]
  const count = elementCount(grid)
  const island = elementIndex(grid, 6, 6, 2)
  const fixedSolid = elementIndex(grid, 1, 0, 0), fixedVoid = elementIndex(grid, 4, 7, 3)
  const solid = new Uint8Array(count), voidMask = new Uint8Array(count)
  solid[fixedSolid] = 1
  voidMask[fixedVoid] = 1
  const setup = { ...input, passive: { solid, void: voidMask }, params: { ...input.params, volFrac: 0.6 } }
  const mesh = elementType === 'adaptiveTet4' ? generateAdaptiveMesh3D(setup) : undefined
  const problem = { ...setup, mesh }
  const solver = new Simp3D(problem)
  const frame = solver.step()
  const perBrick = elementType === 'tet4' ? 5 : 1
  const isIsland = (e: number) => mesh
    ? mesh.centroids[3 * e] > 24 && mesh.centroids[3 * e + 1] > 24 && mesh.centroids[3 * e + 2] > 8
    : Math.floor(e / perBrick) === island
  // Keep the solved field on the load path and make the detached island deterministic.
  const density = frame.density.map((rho, e) => {
    const brick = mesh?.bricks[e] ?? Math.floor(e / perBrick)
    return brick === fixedVoid || isIsland(e) ? 0.95 : brick === fixedSolid ? 0.1
      : Math.floor(brick / grid.nelx) % grid.nely < 4 ? 0.75 + rho / 4 : 0.1
  })
  const verified = assertBinaryParity(problem, density, 0.5)
  const islandSize = frame.density.filter((_, e) => isIsland(e)).length
  expect(islandSize).toBeGreaterThan(0)
  expect(verified.disconnectedRemoved).toBe(islandSize)
  verified.density.forEach((rho, e) => {
    const brick = mesh?.bricks[e] ?? Math.floor(e / perBrick)
    if (brick === fixedSolid) expect(rho).toBe(1)
    if (brick === fixedVoid || isIsland(e)) expect(rho).toBe(0)
  })
  expect(verified.solidFraction).toBeCloseTo(0.5, 12)
  expect(verified.mass).toBeCloseTo(32 * 32 * 16 * 0.5 * material.densityKgM3 * 1e-6, 10)
  expect(verified.peakNearBoundary).toBe(verified.maxVonMises > verified.interiorMaxVonMises!)
  expect(verified.interiorMaxVonMises).toBeGreaterThan(0)
  expect(verified.interiorSafetyFactor).toBeGreaterThanOrEqual(verified.safetyFactor!)
})

it('verifies a solved seven-load-case drone frame', () => {
  const { grid } = resolvePresetGrid3D('droneFrame', 0)
  const problem = makePreset3D('droneFrame', grid, {
    ...defaultParams3D, volFrac: 0.13, maxIter: 12, changeTol: 0, symmetry: 'xzDiag', liteFrames: true,
  })
  const solver = new Simp3D(problem, undefined, undefined, backend)
  try {
    let frame = solver.step(true, false)
    expect(frame.vonMises.length).toBe(0)
    while (!frame.done) frame = solver.step(true, false)
    expect(solver.engine).toBe('wasm')
    const verified = assertBinaryParity(problem, frame.density, 0.18)
    expect(verified.solidFraction).toBeLessThan(0.5)
  } finally {
    solver.setBackend()
  }
}, 30_000)

it('roundtrips worker verification after transferring a completed frame', async () => {
  const events: WorkerEvent3D[] = []
  const scope = {
    onmessage: undefined as ((event: { data: WorkerCommand3D }) => void) | undefined,
    postMessage(event: WorkerEvent3D, transfer: ArrayBuffer[]) {
      events.push(structuredClone(event, { transfer }))
    },
  }
  vi.stubGlobal('self', scope)
  try {
    await import('../../workers/simp3dWorker')
    const grid = presetGrid3D([6, 4, 4])
    const problem = beam3D(grid, -100)
    const send = (data: WorkerCommand3D) => scope.onmessage!({ data })
    send({ type: 'init', problem })
    send({ type: 'step' })
    expect(events.at(-1)).toMatchObject({ type: 'frame', snapshot: { done: true } })
    send({ type: 'verify', requestId: 123, threshold: 1 })
    expect(events.at(-1)).toMatchObject({ type: 'verified', requestId: 123, result: { solidFraction: 1, disconnectedRemoved: 0 } })
    send({ type: 'verify', requestId: 124, threshold: -1 })
    expect(events.at(-1)).toMatchObject({ type: 'error', requestId: 124, recoverable: true })
    send({ type: 'verify', requestId: 125, threshold: 0.5 })
    expect(events.at(-1)).toMatchObject({ type: 'verified', requestId: 125 })
    send({ type: 'reset' })
  } finally {
    vi.unstubAllGlobals()
  }
})

it('solves the 67,584-element slender adaptive beam with the same equilibrium in JS and WASM', () => {
  const grid = { nelx: 128, nely: 16, nelz: 11, widthMm: 96, heightMm: 12, depthMm: 8 }
  const input: SimpProblem3D = { ...beam3D(grid, -1000), supports: [], loadCases: [{ id: 'beam', forces: [] }],
    params: { ...defaultParams3D, volFrac: 1, rmin: 1 }, elementType: 'adaptiveTet4',
    adaptive: { maxLevel: 1, refineFeatures: false, refineLoads: false } }
  const mesh = generateAdaptiveMesh3D(input)
  expect(mesh.stats.elements).toBe(67584)
  const { positions, tetrahedra, neighbors } = mesh
  const fixed = new Uint8Array(positions.length), rhs = new Float64Array(positions.length)
  for (let d = 0; d < fixed.length; d += 3) if (Math.abs(positions[d]) < 1e-8) fixed.fill(1, d, d + 3)
  for (let e = 0; e < tetrahedra.length; e += 4) for (let f = 0; f < 4; f++) {
    if (neighbors[e + f] >= 0) continue
    const [a, b, c] = tetFaces[f].map(j => 3 * tetrahedra[e + j])
    if ([a, b, c].some(d => Math.abs(positions[d] - grid.widthMm) > 1e-8)) continue
    const area = 0.5 * Math.abs((positions[b + 1] - positions[a + 1]) * (positions[c + 2] - positions[a + 2])
      - (positions[b + 2] - positions[a + 2]) * (positions[c + 1] - positions[a + 1]))
    for (const d of [a, b, c]) rhs[d + 1] -= area * 1000 / (3 * grid.heightMm * grid.depthMm)
  }
  const density = new Float64Array(mesh.stats.elements).fill(1)
  const solve = (engine?: WasmBackend3D) => {
    const analysis = new Analysis3D({ ...input, mesh }, fixed, [rhs], engine)
    try {
      const result = analysis.solve(density, 3, 1e-6)
      expect(analysis.engine).toBe(engine ? 'wasm' : 'js')
      expect(analysis.vonMises.every(Number.isFinite)).toBe(true)
      expect(analysis.displacements[0].every(Number.isFinite)).toBe(true)
      return { result, displacement: analysis.displacements[0], stress: analysis.vonMises }
    } finally {
      analysis.setBackend()
    }
  }
  const js = solve(), wasm = solve(backend)
  for (const { result } of [js, wasm]) {
    expect(result.relativeResidual).toBeLessThanOrEqual(1e-6)
    expect(result.iterations).toBeLessThanOrEqual(Math.floor(4108 / 3))
    expect(result.compliance).toBeCloseTo(1167.448565544, 4)
  }
  const differences = (['displacement', 'stress'] as const).map(key => {
    const scale = max(js[key].map(Math.abs))
    return max(js[key].map((v, i) => Math.abs(v - wasm[key][i]))) / scale
  })
  expect(Math.max(...differences)).toBeLessThanOrEqual(1e-5)
  if (process.env.PHASE17_BENCH) console.log(JSON.stringify({ adaptive: { js: js.result, wasm: wasm.result, differences } }))
}, 60_000)

/** 6 x 4 x 4 grid: a strip of six bricks at y = z = 0, clamped on its x = 0 face with a tip load,
 * plus extra bricks and extra loads (brick and node coordinates). */
function strip(extra: [number, number, number][], loads: [number, number, number][] = []) {
  const grid = { nelx: 6, nely: 4, nelz: 4, widthMm: 30, heightMm: 20, depthMm: 20 }
  const supports = [0, 1].flatMap(y => [0, 1].map(z => ({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: true, fixZ: true })))
  const forces = [[6, 1, 0] as const, ...loads].map(([x, y, z], i) => ({ node: nodeIndex3D(grid, x, y, z), fx: 0, fy: i ? -5 : -50, fz: 0 }))
  const problem: SimpProblem3D = { grid, material, supports, loadCases: [{ id: 'tip', forces }],
    params: { ...defaultParams3D, volFrac: 0.4, preserveBoundaryMaterial: false } }
  const density = new Float64Array(elementCount(grid))
  for (let x = 0; x < 6; x++) density[elementIndex(grid, x, 0, 0)] = 1
  for (const [x, y, z] of extra) density[elementIndex(grid, x, y, z)] = 1
  return { problem, density, appendage: elementIndex(grid, 3, 1, 1) }
}

const solidCount = (density: Float64Array) => density.reduce((sum, rho) => sum + rho, 0)

it('prunes an unloaded edge-hinged appendage, keeps a rigid two-edge joint and rejects loaded mechanisms', () => {
  // Brick (3, 1, 1) shares only the edge x in [3, 4], y = z = 1 with the strip: a hinge about x.
  const hinge = strip([[3, 1, 1]])
  for (const engine of [undefined, backend]) {
    const pruned = verifyDesign3D(hinge.problem, hinge.density, 0.5, engine)
    expect(pruned).toMatchObject({ disconnectedRemoved: 0, unstableRemoved: 1 })
    expect(pruned.density[hinge.appendage]).toBe(0)
    expect(solidCount(pruned.density)).toBe(6)
    expect(pruned.relativeResidual).toBeLessThanOrEqual(1e-6)
    expect(pruned.vonMises.every(Number.isFinite) && pruned.maxVonMises > 0).toBe(true)
  }
  // A load on the hinge line stays attached to the strip, so the appendage still goes.
  const onHinge = strip([[3, 1, 1]], [[4, 1, 1]])
  expect(verifyDesign3D(onHinge.problem, onHinge.density, 0.5)).toMatchObject({ unstableRemoved: 1 })
  // A load that only the hinged appendage carries is a genuine mechanism.
  const loaded = strip([[3, 1, 1]], [[3, 2, 2]])
  expect(() => verifyDesign3D(loaded.problem, loaded.density, 0.5)).toThrow('componentSupport3dError')
  // With brick (4, 1, 0) the appendage also shares the edge x = 4, z = 1, y in [1, 2]: three non-collinear
  // shared nodes form a rigid joint, and the loaded appendage is a load path that must stay.
  const rigid = strip([[4, 1, 0], [3, 1, 1]], [[3, 2, 2]])
  const kept = verifyDesign3D(rigid.problem, rigid.density, 0.5)
  expect(kept).toMatchObject({ disconnectedRemoved: 0, unstableRemoved: 0 })
  expect(kept.density[rigid.appendage]).toBe(1)
  expect(kept.vonMises[rigid.appendage]).toBeGreaterThan(0)
  expect(kept.relativeResidual).toBeLessThanOrEqual(1e-6)
})

it('prunes symmetry orbits together when supports differ across an orbit', () => {
  const grid = { nelx: 6, nely: 4, nelz: 4, widthMm: 30, heightMm: 20, depthMm: 20 }
  const fixed = (x: number, y: number, z: number) => ({ node: nodeIndex3D(grid, x, y, z), fixX: true, fixY: true, fixZ: true })
  const supports = []
  for (let z = 0; z <= 4; z++) for (const y of [0, 1]) supports.push(fixed(0, y, z))
  // Mirrored specks (0, 3, 0) and (0, 3, 3): the first is clamped on its x = 0 face, the second hangs on one corner.
  for (const y of [3, 4]) for (const z of [0, 1]) supports.push(fixed(0, y, z))
  supports.push(fixed(0, 4, 4))
  // Mirrored islands (3, 3, 0) and (3, 3, 3): the first is free, the second is clamped on its top face.
  for (const x of [3, 4]) for (const z of [3, 4]) supports.push(fixed(x, 4, z))
  const problem: SimpProblem3D = { grid, material, supports,
    loadCases: [{ id: 'tip', forces: [{ node: nodeIndex3D(grid, 6, 1, 2), fx: 0, fy: -50, fz: 0 }] }],
    params: { ...defaultParams3D, volFrac: 0.4, preserveBoundaryMaterial: false, symmetry: 'z' } }
  const density = new Float64Array(elementCount(grid))
  for (let z = 0; z < 4; z++) for (let x = 0; x < 6; x++) density[elementIndex(grid, x, 0, z)] = 1
  const pairs = [[elementIndex(grid, 0, 3, 0), elementIndex(grid, 0, 3, 3)], [elementIndex(grid, 3, 3, 0), elementIndex(grid, 3, 3, 3)]]
  for (const pair of pairs) for (const e of pair) density[e] = 1
  const { representatives } = validateProblem3D(problem)
  expect(density.every((rho, e) => rho === density[representatives[e]])).toBe(true)

  const symmetric = verifyDesign3D(problem, density, 0.5)
  expect(symmetric).toMatchObject({ disconnectedRemoved: 2, unstableRemoved: 2 })
  for (const pair of pairs) expect(pair.map(e => symmetric.density[e])).toEqual([0, 0])
  expect(symmetric.density.every((rho, e) => rho === symmetric.density[representatives[e]])).toBe(true)
  expect(solidCount(symmetric.density) + 4).toBe(solidCount(density))
  expect(symmetric.relativeResidual).toBeLessThanOrEqual(1e-6)
  // Without symmetry only the free island and the corner-hung speck go.
  const plain = verifyDesign3D({ ...problem, params: { ...problem.params, symmetry: 'none' } }, density, 0.5)
  expect(plain).toMatchObject({ disconnectedRemoved: 1, unstableRemoved: 1 })
  expect(pairs.map(pair => pair.map(e => plain.density[e]))).toEqual([[1, 0], [0, 1]])
})
