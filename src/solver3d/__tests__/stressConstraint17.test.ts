import { expect, it } from 'vitest'
import { materials } from '../../solver/presets'
import { buildImplicitField, defaultImplicitSettings, type ImplicitSettings } from '../implicitSdf'
import { implicitExportFormats, prepareImplicitExport, type ImplicitExportResolution } from '../implicitExport'
import { Mma3D } from '../mma3d'
import { defaultParams3D, makePreset3D, presetGrid3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { StressConstraint3D } from '../stressConstraint3d'
import { elementCount, elementIndex, nodeIndex3D, type Force3D, type LoadCase3D, type SimpParams3D, type SimpProblem3D,
  type Support3D, type Symmetry3D } from '../types3d'
import { verifyDesign3D } from '../verify3d'
import { loadWasmBackend3D, type WasmBackend3D } from '../wasmBackend'

const report = !!process.env.P17_A3_REPORT

/** Clamped cantilever with a tip load case and an off-axis load case under heavy self-weight. */
function cantilever(elementType: 'hex8' | 'tet4', symmetry: Symmetry3D, params: Partial<SimpParams3D> = {}): SimpProblem3D {
  const grid = { nelx: 6, nely: 3, nelz: 3, widthMm: 30, heightMm: 15, depthMm: 15 }
  const supports: Support3D[] = []
  for (let z = 0; z <= grid.nelz; z++) for (let y = 0; y <= grid.nely; y++) {
    supports.push({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: true, fixZ: true })
  }
  const tip: Force3D[] = [{ node: nodeIndex3D(grid, 6, 1, 1), fx: 0, fy: -60, fz: 0 },
    { node: nodeIndex3D(grid, 6, 1, 2), fx: 0, fy: -60, fz: 0 }]
  const loadCases: LoadCase3D[] = [
    { id: 'tip', forces: tip },
    { id: 'side', forces: [{ node: nodeIndex3D(grid, 6, 3, 0), fx: 20, fy: 0, fz: 70 }],
      loads: [{ id: 'g', kind: 'gravity', acceleration: [0, -1500, 0] }] },
  ]
  return {
    grid, elementType, material: materials.steel, supports, loadCases,
    params: { ...defaultParams3D, rmin: 1.5, volFrac: 0.5, maxIter: 60, changeTol: 0, heaviside: true, betaMax: 8,
      symmetry, stressConstraint: { maxStressMPa: 30 }, ...params },
  }
}

/** Analytic orbit gradient of the stress constraint against central differences
 * of the full pipeline (filter, Heaviside at beta 4, symmetry, FEA, adjoint). */
function finiteDifferenceCheck(problem: SimpProblem3D) {
  const seed = new Simp3D(problem)
  const state = seed.continuationState()
  const representatives = seed.orbitRepresentatives
  for (let e = 0; e < state.design.length; e++) state.design[e] = 0.45 + 0.3 * Math.sin(1.7 * representatives[e] + 0.3)
  // Iteration 41 of the fixed schedule projects with beta = 4.
  const solver = new Simp3D(problem, { ...state, iteration: 41 })
  const design = solver.designDensity
  const gradient = solver.stressConstraintAt(design, { tolerance: 1e-12 }).gradient!
  const value = (x: Float64Array) => solver.stressConstraintAt(x, { tolerance: 1e-12, gradient: false }).value
  const orbits = [...new Set(representatives)]
  const largest = Math.max(...orbits.map(rep => Math.abs(gradient[rep])))
  const h = 1e-5
  let worst = 0, numerator = 0, denominator = 0, checked = 0
  for (const rep of orbits) {
    if (Math.abs(gradient[rep]) < 1e-2 * largest) continue
    const x = design[rep]
    const set = (v: number) => { for (let e = 0; e < design.length; e++) if (representatives[e] === rep) design[e] = v }
    set(x + h)
    const plus = value(design)
    set(x - h)
    const minus = value(design)
    set(x)
    const fd = (plus - minus) / (2 * h)
    worst = Math.max(worst, Math.abs(fd - gradient[rep]) / Math.abs(gradient[rep]))
    numerator += (fd - gradient[rep]) ** 2
    denominator += gradient[rep] ** 2
    checked++
  }
  return { worst, normwise: Math.sqrt(numerator / denominator), checked, orbits: orbits.length }
}

it.each([['hex8', 'z'], ['tet4', 'none']] as const)(
  'matches central differences through FEA, filter, Heaviside, symmetry, two load cases and gravity (%s, %s)',
  (elementType, symmetry) => {
    const result = finiteDifferenceCheck(cantilever(elementType, symmetry))
    if (report) console.log('finite differences', elementType, symmetry, result)
    expect(result.checked).toBeGreaterThan(10)
    expect(result.worst).toBeLessThan(1e-4)
    expect(result.normwise).toBeLessThan(1e-5)
  }, 120_000)

it('computes the same adjoint gradient on the WASM solver as in JS', async () => {
  const backend = await loadWasmBackend3D()
  if (!backend) throw new Error('WASM unavailable')
  const problem = cantilever('hex8', 'none')
  const js = new Simp3D(problem), wasm = new Simp3D(problem, undefined, undefined, backend)
  const design = js.designDensity
  const a = js.stressConstraintAt(design), b = wasm.stressConstraintAt(design)
  expect(wasm.engine).toBe('wasm')
  expect(Math.abs(a.value - b.value)).toBeLessThan(1e-8)
  let difference = 0, size = 0
  for (let e = 0; e < design.length; e++) {
    difference = Math.max(difference, Math.abs(a.gradient![e] - b.gradient![e]))
    size = Math.max(size, Math.abs(a.gradient![e]))
  }
  if (report) console.log('wasm parity', difference / size)
  expect(difference / size).toBeLessThan(1e-7)
})

it('keeps the p-norm finite and bounded by the sample count for large exponents and tiny loads', () => {
  for (const [p, scale] of [[8, 1], [12, 1e-120], [64, 1e120]] as const) {
    const problem = cantilever('hex8', 'none')
    problem.loadCases = problem.loadCases.slice(0, 1)
    const setup = validateProblem3D(problem)
    // Scale the assembled loads directly: the stress field is linear in them.
    const forces = setup.forces.map(force => force.map(value => value * scale))
    const analysis = new Analysis3D(problem, setup.fixed, forces)
    const density = Float64Array.from(setup.voidMask, (_, e) => 0.3 + 0.6 * ((e * 7919) % 11) / 10)
    analysis.solve(density, 3, 1e-10, false)
    const gradient = new Float64Array(density.length)
    const result = new StressConstraint3D({ maxStressMPa: 30 * scale, p }, setup.voidMask).evaluate(analysis, density, 3, gradient, 1e-10)
    const samples = 8 * analysis.vonMises.length
    expect(result.pNorm).toBeGreaterThanOrEqual(result.maxStress)
    expect(result.pNorm).toBeLessThanOrEqual(result.maxStress * samples ** (1 / p) * (1 + 1e-12))
    expect(result.maxStress / scale).toBeGreaterThan(1)
    expect(Number.isFinite(result.value) && gradient.every(Number.isFinite) && gradient.some(Boolean)).toBe(true)
  }
})

it('rejects invalid stress settings', () => {
  for (const stressConstraint of [{ maxStressMPa: 0 }, { maxStressMPa: 10, p: 0.5 }, { maxStressMPa: 10, q: 0 },
    { maxStressMPa: 10, q: 1.5 }, { maxStressMPa: Number.NaN }]) {
    expect(() => new Simp3D(cantilever('hex8', 'none', { stressConstraint }))).toThrow('settings3dError')
  }
})

it('solves a three-constraint MMA subproblem and matches the two-constraint path', () => {
  const optimize = (scale: number, constraints: 1 | 2 | 3, general = true) => {
    const mma = new Mma3D(Int32Array.of(0, 1, 2))
    const x = Float64Array.of(0.4, 0.4, 0.1)
    const candidate = new Float64Array(3)
    const objective = Float64Array.of(-3 * scale, -2 * scale, 0.1 * scale)
    for (let i = 0; i < 30; i++) {
      const list = [{ value: x[0] + x[1] + x[2] - 0.9, gradient: Float64Array.of(1, 1, 1), scale: 0.9 },
        { value: x[0] - 0.3, gradient: Float64Array.of(1, 0, 0), scale: 0.3 },
        { value: x[1] - 0.5, gradient: Float64Array.of(0, 1, 0), scale: 0.5 }].slice(0, constraints)
      if (general) mma.updateGeneral(x, candidate, objective, list, 0.15)
      else mma.update(x, candidate, objective, list[0], list[1], 0.15)
      expect(candidate.every((v, e) => v >= 0 && v <= 1 && Math.abs(v - x[e]) <= 0.15 + 1e-14)).toBe(true)
      mma.accept()
      x.set(candidate)
    }
    return x
  }
  expect(optimize(1, 1)[0]).toBeCloseTo(0.9, 6)
  const two = optimize(1, 2)
  expect(two[0]).toBeCloseTo(0.3, 6)
  expect(two[1]).toBeCloseTo(0.6, 6)
  const legacy = optimize(1, 2, false)
  for (let e = 0; e < 3; e++) expect(two[e]).toBeCloseTo(legacy[e], 8)
  const three = optimize(1, 3)
  expect(Array.from(three)).toEqual([expect.closeTo(0.3, 6), expect.closeTo(0.5, 6), 0])
  for (const scale of [1e-200, 1e200]) expect(optimize(scale, 3)).toEqual(three)
  expect(() => new Mma3D(Int32Array.of(0)).updateGeneral(Float64Array.of(0.5), new Float64Array(1), Float64Array.of(1),
    [], 0.1)).toThrow('settings3dError')
})

/** Square-footprint table: four clamped feet, a centre load and a self-weight case. */
function table(symmetry: Symmetry3D, elementType: 'hex8' | 'tet4', branching: boolean): SimpProblem3D {
  const grid = { nelx: 6, nely: 4, nelz: 6, widthMm: 30, heightMm: 20, depthMm: 30 }
  const supports: Support3D[] = []
  for (const x of [0, 1, 5, 6]) for (const z of [0, 1, 5, 6]) {
    supports.push({ node: nodeIndex3D(grid, x, 0, z), fixX: true, fixY: true, fixZ: true })
  }
  const forces = [2, 3, 4].flatMap(x => [2, 3, 4].map(z => ({ node: nodeIndex3D(grid, x, 4, z), fx: 0, fy: -20, fz: 0 })))
  return {
    grid, elementType, material: materials.steel, supports,
    loadCases: [{ id: 'top', forces }, { id: 'weight', forces: [], loads: [{ id: 'g', kind: 'gravity', acceleration: [0, -2000, 0] }] }],
    params: { ...defaultParams3D, rmin: 1.5, volFrac: 0.35, maxIter: 30, changeTol: 0, heaviside: true, betaMax: 8, symmetry,
      stressConstraint: { maxStressMPa: 12, p: 10 }, ...(branching && { branching: { radiusMm: 8, alphaMax: 0.6 } }) },
  }
}

it.each([
  ['xzDiag', 'hex8', false], ['xzDiag', 'hex8', true], ['xz', 'tet4', true], ['z', 'hex8', true],
] as const)('runs MMA with exact %s symmetry on %s (branching = %s): finite and deterministic', (symmetry, elementType, branching) => {
  const problem = table(symmetry, elementType, branching)
  const { representatives, solid, voidMask } = validateProblem3D(problem)
  const first = new Simp3D(problem), second = new Simp3D(problem)
  for (let i = 0; i < 12; i++) {
    const frame = first.step()
    expect(frame).toEqual(second.step())
    expect(first.stressConstraintState).toEqual(second.stressConstraintState)
    expect(frame.density.every((rho, e) => Number.isFinite(rho) && rho === frame.density[representatives[e]] &&
      (!solid[e] || rho === 1) && (!voidMask[e] || rho === 0))).toBe(true)
    expect(Number.isFinite(frame.compliance) && frame.vonMises.every(Number.isFinite)).toBe(true)
    const state = first.stressConstraintState!
    expect(Number.isFinite(state.value) && state.maxStress > 0 && state.pNorm >= state.maxStress).toBe(true)
    if (i > 0) expect(frame.volFrac).toBeLessThanOrEqual(problem.params.volFrac + 1e-6)
  }
}, 120_000)

it('runs the stress constraint on adaptive Tet4', () => {
  const problem = makePreset3D('cantilever3d', presetGrid3D([8, 4, 4]),
    { ...defaultParams3D, maxIter: 5, stressConstraint: { maxStressMPa: 5 } }, materials.steel, 'adaptiveTet4')
  const solver = new Simp3D(problem)
  for (let i = 0; i < 3; i++) {
    const frame = solver.step()
    expect(frame.density.every(Number.isFinite) && Number.isFinite(frame.compliance)).toBe(true)
    expect(Number.isFinite(solver.stressConstraintState!.value)).toBe(true)
  }
})

/** Classic L-bracket: clamped top of the vertical arm, tip load on a solid pad, re-entrant corner at (8, 8). */
function lBracket(params: Partial<SimpParams3D> = {}): SimpProblem3D {
  const n = 20, arm = 8, depth = 2
  const grid = { nelx: n, nely: n, nelz: depth, widthMm: 60, heightMm: 60, depthMm: 6 }
  const voidMask = new Uint8Array(elementCount(grid)), solid = new Uint8Array(voidMask.length)
  for (let z = 0; z < depth; z++) {
    for (let y = arm; y < n; y++) for (let x = arm; x < n; x++) voidMask[elementIndex(grid, x, y, z)] = 1
    for (let y = arm - 3; y < arm; y++) for (let x = n - 2; x < n; x++) solid[elementIndex(grid, x, y, z)] = 1
  }
  const supports: Support3D[] = []
  const forces: Force3D[] = []
  for (let z = 0; z <= depth; z++) {
    for (let x = 0; x <= arm; x++) supports.push({ node: nodeIndex3D(grid, x, n, z), fixX: true, fixY: true, fixZ: true })
    for (let y = arm - 2; y <= arm; y++) forces.push({ node: nodeIndex3D(grid, n, y, z), fx: 0, fy: -300 / 9, fz: 0 })
  }
  return { grid, material: materials.steel, supports, loadCases: [{ id: 'tip', forces }], passive: { void: voidMask, solid },
    params: { ...defaultParams3D, rmin: 1.5, volFrac: 0.25, maxIter: 100, changeTol: 0, heaviside: true, betaMax: 8,
      moveLimit: 0.05, preserveBoundaryMaterial: false, ...params } }
}

/** Largest relaxed stress ρ^q σ_vM(E0) over the aggregated elements of a physical density. */
function relaxedPeak(problem: SimpProblem3D, physical: Float64Array, backend?: WasmBackend3D) {
  const setup = validateProblem3D(problem)
  const analysis = new Analysis3D(problem, setup.fixed, setup.forces, backend, setup.directions, setup.gravity)
  try {
    analysis.solve(physical, problem.params.penal, 1e-8, false)
    return new StressConstraint3D({ maxStressMPa: 1 }, setup.voidMask).evaluate(analysis, physical, problem.params.penal).maxStress
  } finally {
    analysis.setBackend()
  }
}

it('reinforces the re-entrant corner of a 3D L-bracket and lowers its peak von Mises stress', async () => {
  const backend = await loadWasmBackend3D()
  const base = lBracket()
  const compliance = new Simp3D(base, undefined, undefined, backend)
  let frame
  do { frame = compliance.step() } while (!frame.done)
  const before = { relaxed: relaxedPeak(base, frame.density, backend), binary: verifyDesign3D(base, frame.density, 0.5, backend) }
  // Enable the stress constraint at 75% of the compliance design's peak and continue at beta 8.
  const limit = 0.75 * before.relaxed
  const problem = lBracket({ maxIter: 180, stressConstraint: { maxStressMPa: limit } })
  const stressed = new Simp3D(problem, compliance.continuationState(), undefined, backend)
  let refined
  do { refined = stressed.step() } while (!refined.done)
  const after = { relaxed: relaxedPeak(problem, refined.density, backend), binary: verifyDesign3D(problem, refined.density, 0.5, backend) }
  const corner = (density: Float64Array) => {
    let sum = 0
    for (let z = 0; z < 2; z++) for (let y = 8; y < 12; y++) for (let x = 5; x < 8; x++) sum += density[elementIndex(base.grid, x, y, z)]
    return sum
  }
  const summary = {
    limit, volume: [frame.volFrac, refined.volFrac], compliance: [frame.compliance, refined.compliance],
    relaxedPeak: [before.relaxed, after.relaxed], binaryPeak: [before.binary.maxVonMises, after.binary.maxVonMises],
    binaryInteriorPeak: [before.binary.interiorMaxVonMises, after.binary.interiorMaxVonMises],
    solidFraction: [before.binary.solidFraction, after.binary.solidFraction], corner: [corner(frame.density), corner(refined.density)],
    constraint: stressed.stressConstraintState,
  }
  if (report) console.log('L-bracket', summary)
  expect(Math.abs(frame.volFrac - 0.25)).toBeLessThan(1e-3)
  expect(Math.abs(refined.volFrac - 0.25)).toBeLessThan(1e-3)
  expect(stressed.stressConstraintState!.value).toBeLessThan(0.02)
  expect(after.relaxed).toBeLessThan(0.8 * before.relaxed)
  expect(after.binary.interiorMaxVonMises!).toBeLessThan(0.85 * before.binary.interiorMaxVonMises!)
  expect(after.binary.maxVonMises).toBeLessThan(0.85 * before.binary.maxVonMises)
  expect(corner(refined.density)).toBeGreaterThan(corner(frame.density) + 1)
  expect(refined.compliance).toBeLessThan(1.1 * frame.compliance)
}, 300_000)

function exportField() {
  const problem = makePreset3D('boltBracket3d', presetGrid3D([24, 12, 8]))
  const solver = new Simp3D(problem)
  const frame = solver.step()
  const field = buildImplicitField({ grid: problem.grid, elementType: 'hex8', density: frame.density, stress: frame.vonMises,
    passive: solver.passiveMasks, threshold: 0.5 })
  const settings: ImplicitSettings = { ...defaultImplicitSettings, minWallMm: 2.2, maxWallMm: 3.8 }
  return { field, settings }
}

it('serializes only the requested export format, byte-identical to a full export', () => {
  const { field, settings } = exportField()
  const full = prepareImplicitExport(field, settings, 64)
  expect(full.valid).toEqual({ stl: true, obj: true })
  for (const format of implicitExportFormats) {
    const single = prepareImplicitExport(field, settings, 64, [format])
    expect(single.valid).toEqual(full.valid)
    expect([single.vertices, single.triangles, single.projected]).toEqual([full.vertices, full.triangles, full.projected])
    for (const other of implicitExportFormats) {
      if (other === format) expect(new Uint8Array(single[other]!)).toEqual(new Uint8Array(full[other]!))
      else expect(single[other]).toBeUndefined()
    }
  }
  const pair = prepareImplicitExport(field, settings, 64, ['stl', 'threeMf'])
  expect(pair.obj).toBeUndefined()
  expect(new Uint8Array(pair.threeMf!)).toEqual(new Uint8Array(full.threeMf!))
  expect(new DataView(pair.stl!).getUint32(80, true)).toBe(full.triangles)
  expect(() => prepareImplicitExport(field, settings, 64, [])).toThrow(RangeError)
  expect(() => prepareImplicitExport(field, settings, 64, ['step' as 'stl'])).toThrow(RangeError)
}, 60_000)

it.runIf(report)('profiles single-format export memory and time', () => {
  const { field, settings } = exportField()
  for (const resolution of [128, 192] as ImplicitExportResolution[]) {
    const timed = (formats?: readonly ('stl' | 'obj' | 'threeMf')[]) => {
      const start = performance.now()
      const result = prepareImplicitExport(field, settings, resolution, formats)
      const bytes = [result.stl, result.obj, result.threeMf].reduce((sum, b) => sum + (b?.byteLength ?? 0), 0)
      return { ms: performance.now() - start, bytes, triangles: result.triangles }
    }
    timed(['stl'])
    console.log('export', resolution, { full: timed(), stl: timed(['stl']), obj: timed(['obj']), threeMf: timed(['threeMf']) })
  }
}, 600_000)

/** Main body: the bottom row y = 0 clamped on its x = 0 face. A speck element at (0, 3, 3) touches only the
 * extra support node (0, 4, 4) by a corner and shares no node with the body. */
function speckProblem(speckLoad: boolean, speckSolid: boolean) {
  const grid = { nelx: 6, nely: 4, nelz: 4, widthMm: 30, heightMm: 20, depthMm: 20 }
  const supports: Support3D[] = []
  for (let z = 0; z <= 4; z++) for (let y = 0; y <= 1; y++) supports.push({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: true, fixZ: true })
  supports.push({ node: nodeIndex3D(grid, 0, 4, 4), fixX: true, fixY: true, fixZ: true })
  const forces: Force3D[] = [{ node: nodeIndex3D(grid, 6, 1, 2), fx: 0, fy: -50, fz: 0 }]
  if (speckLoad) forces.push({ node: nodeIndex3D(grid, 1, 4, 3), fx: 0, fy: -1, fz: 0 })
  const solid = new Uint8Array(elementCount(grid))
  if (speckSolid) solid[elementIndex(grid, 0, 3, 3)] = 1
  const problem: SimpProblem3D = { grid, material: materials.steel, supports, loadCases: [{ id: 'tip', forces }],
    passive: { solid }, params: { ...defaultParams3D, volFrac: 0.4, preserveBoundaryMaterial: false } }
  const density = new Float64Array(elementCount(grid))
  for (let z = 0; z < 4; z++) for (let x = 0; x < 6; x++) density[elementIndex(grid, x, 0, z)] = 1
  density[elementIndex(grid, 0, 3, 3)] = 1
  return { problem, density, speck: elementIndex(grid, 0, 3, 3) }
}

it('drops an unloaded speck hanging on a single support node instead of failing verification', () => {
  const { problem, density, speck } = speckProblem(false, false)
  const result = verifyDesign3D(problem, density, 0.5)
  expect(result).toMatchObject({ disconnectedRemoved: 0, unstableRemoved: 1 })
  expect(result.density[speck]).toBe(0)
  expect(result.density.reduce((a, b) => a + b, 0)).toBe(24)
  expect(result.relativeResidual).toBeLessThanOrEqual(1e-6)
  expect(result.vonMises.every(Number.isFinite) && result.vonMises[speck] === 0 && result.maxVonMises > 0).toBe(true)
  // A speck that carries load or prescribed solid is a genuine support error.
  for (const [load, solid] of [[true, false], [false, true]]) {
    const other = speckProblem(load, solid)
    expect(() => verifyDesign3D(other.problem, other.density, 0.5)).toThrow('componentSupport3dError')
  }
})
