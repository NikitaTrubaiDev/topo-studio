import { expect, it, vi } from 'vitest'
import { materials } from '../../solver/presets'
import { buildImplicitField, defaultImplicitSettings, type ImplicitSettings } from '../implicitSdf'
import { implicitExportFormats, prepareImplicitExport, type ImplicitExportResolution } from '../implicitExport'
import { Mma3D } from '../mma3d'
import { defaultParams3D, makePreset3D, presetGrid3D } from '../presets3d'
import { SequencedSimp3D } from '../sequencing3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { StressConstraint3D, stressRelaxation3D, stressRelaxationKnee3D } from '../stressConstraint3d'
import { elementCount, elementIndex, nodeIndex3D, type Force3D, type LoadCase3D, type SimpParams3D, type SimpProblem3D,
  type Support3D, type Symmetry3D } from '../types3d'
import { verifyDesign3D } from '../verify3d'
import { loadWasmBackend3D, WasmSolver3D, type WasmBackend3D } from '../wasmBackend'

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
    { maxStressMPa: 10, q: 1.5 }, { maxStressMPa: Number.NaN }, { maxStressMPa: 1e-310 }, { maxStressMPa: 1e300 },
    { maxStressMPa: 10, warmupIterations: -1 }, { maxStressMPa: 10, warmupIterations: 2.5 }]) {
    expect(() => new Simp3D(cantilever('hex8', 'none', { stressConstraint }))).toThrow('settings3dError')
  }
  // The class itself rejects limits whose reciprocal or smoothing leaves the double range.
  expect(() => new StressConstraint3D({ maxStressMPa: 1e-310 }, new Uint8Array(1))).toThrow('settings3dError')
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
      stressConstraint: { maxStressMPa: 12, p: 10, warmupIterations: 4 }, ...(branching && { branching: { radiusMm: 8, alphaMax: 0.6 } }) },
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
    // Four compliance warm-up iterations, then the stress MMA with a converged dual.
    expect(frame.stressConstraint).toMatchObject({ active: i >= 4, peakMPa: state.maxStress, limitMPa: 12 })
    expect(frame.stressConstraint!.subproblemConverged).toBe(i >= 4 ? true : undefined)
  }
}, 120_000)

it('runs the stress constraint on adaptive Tet4', () => {
  const problem = makePreset3D('cantilever3d', presetGrid3D([8, 4, 4]),
    { ...defaultParams3D, maxIter: 5, stressConstraint: { maxStressMPa: 5 } }, materials.steel, 'adaptiveTet4')
  const solver = new Simp3D(problem)
  expect(solver.stressActivation).toBe(2)
  for (let i = 0; i < 3; i++) {
    const frame = solver.step()
    expect(frame.density.every(Number.isFinite) && Number.isFinite(frame.compliance)).toBe(true)
    expect(Number.isFinite(solver.stressConstraintState!.value)).toBe(true)
    expect(frame.stressConstraint!.active).toBe(i === 2)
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
  expect(refined).toMatchObject({ done: true, converged: false, stressConstraint: { active: true, satisfied: true } })

  // From scratch at the same limit: the built-in warm-up runs 50 compliance iterations, then 50 stress iterations.
  const scratchProblem = lBracket({ stressConstraint: { maxStressMPa: limit } })
  const scratch = new Simp3D(scratchProblem, undefined, undefined, backend)
  expect(scratch.stressActivation).toBe(50)
  let direct
  do { direct = scratch.step() } while (!direct.done)
  const fromScratch = { relaxed: relaxedPeak(scratchProblem, direct.density, backend),
    binary: verifyDesign3D(scratchProblem, direct.density, 0.5, backend) }
  if (report) console.log('L-bracket from scratch', { relaxedPeak: fromScratch.relaxed, binaryPeak: fromScratch.binary.maxVonMises,
    compliance: direct.compliance, status: direct.stressConstraint })
  expect(direct.stressConstraint).toMatchObject({ active: true, satisfied: true, subproblemConverged: true })
  expect(Math.abs(direct.volFrac - 0.25)).toBeLessThan(1e-3)
  expect(fromScratch.relaxed).toBeLessThan(0.8 * before.relaxed)
  expect(fromScratch.binary.maxVonMises).toBeLessThan(0.85 * before.binary.maxVonMises)
  expect(direct.compliance).toBeLessThan(1.1 * frame.compliance)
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
function speckProblem(speckLoad: boolean | 'restrained', speckSolid: boolean, gravity = false) {
  const grid = { nelx: 6, nely: 4, nelz: 4, widthMm: 30, heightMm: 20, depthMm: 20 }
  const supports: Support3D[] = []
  for (let z = 0; z <= 4; z++) for (let y = 0; y <= 1; y++) supports.push({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: true, fixZ: true })
  supports.push({ node: nodeIndex3D(grid, 0, 4, 4), fixX: true, fixY: true, fixZ: true })
  const forces: Force3D[] = [{ node: nodeIndex3D(grid, 6, 1, 2), fx: 0, fy: -50, fz: 0 }]
  // 'restrained' loads the speck's only node, the fully restrained corner: the projection removes it from the RHS.
  if (speckLoad) forces.push({ node: speckLoad === 'restrained' ? nodeIndex3D(grid, 0, 4, 4) : nodeIndex3D(grid, 1, 4, 3), fx: 0, fy: -1, fz: 0 })
  const solid = new Uint8Array(elementCount(grid))
  if (speckSolid) solid[elementIndex(grid, 0, 3, 3)] = 1
  const problem: SimpProblem3D = { grid, material: materials.steel, supports,
    loadCases: [{ id: 'tip', forces, ...(gravity && { loads: [{ id: 'g', kind: 'gravity' as const, acceleration: [0, -9810, 0] as const }] }) }],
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
  // A speck that carries load or prescribed solid is a genuine support error. That includes an explicit
  // load on its fully restrained corner, which the constraint projection removes from the RHS.
  for (const [load, solid] of [[true, false], [false, true], ['restrained', false]] as const) {
    const other = speckProblem(load, solid)
    expect(() => verifyDesign3D(other.problem, other.density, 0.5)).toThrow('componentSupport3dError')
  }
  // Self-weight does not protect a speck: it is still dropped and the mass accounts for it.
  const weighted = speckProblem(false, false, true)
  const light = verifyDesign3D(weighted.problem, weighted.density, 0.5)
  expect(light).toMatchObject({ disconnectedRemoved: 0, unstableRemoved: 1, solidFraction: 24 / 96 })
  expect(light.mass).toBeCloseTo(24 * 125 * materials.steel.densityKgM3 * 1e-6, 12)
  expect(light.relativeResidual).toBeLessThanOrEqual(1e-6)
})

/** Codex review probe: 20 x 10 x 10 mm Hex8 cantilever, clamped at x = 0, 50 N tip load, 0.001 MPa limit.
 * On the 2 x 1 x 1 grid every element touches the clamp or the load, so no stress sample exists. */
function sparseCantilever(nelx: number, nely: number, nelz: number, params: Partial<SimpParams3D> = {}): SimpProblem3D {
  const grid = { nelx, nely, nelz, widthMm: 20, heightMm: 10, depthMm: 10 }
  const supports: Support3D[] = []
  for (let z = 0; z <= nelz; z++) for (let y = 0; y <= nely; y++) supports.push({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: true, fixZ: true })
  return { grid, material: materials.steel, supports,
    loadCases: [{ id: 'tip', forces: [{ node: nodeIndex3D(grid, nelx, Math.floor(nely / 2), Math.floor(nelz / 2)), fx: 0, fy: -50, fz: 0 }] }],
    params: { ...defaultParams3D, volFrac: 0.5, rmin: 1.2, maxIter: 8, changeTol: 0, preserveBoundaryMaterial: false,
      stressConstraint: { maxStressMPa: 1e-3 }, ...params } }
}

it('never reports an unsampled stress limit as satisfied, directly or through coarse-to-fine sequencing', () => {
  const unavailable = { active: false, coverage: 0, peakMPa: 0, pNormMPa: 0, limitMPa: 1e-3, satisfied: false }
  const direct = new Simp3D(sparseCantilever(2, 1, 1))
  let frame
  do {
    frame = direct.step()
    expect(frame.stressConstraint).toEqual(unavailable)
    expect(direct.stressConstraintState!.value).toBeNaN()
  } while (!frame.done)
  // The budget ran out: done, but neither converged nor satisfied.
  expect(frame).toMatchObject({ iteration: 8, done: true, converged: false })
  for (const liteFrames of [false, true]) {
    const problem = sparseCantilever(4, 2, 2, { liteFrames, sequencing: { coarseGrid: [2, 1, 1], iterations: 3 } })
    const sequenced = new SequencedSimp3D(problem)
    const frames = []
    do {
      frame = sequenced.step()
      // A lite warm-up frame defers its stress measurement to the display frame, like the stress field.
      if (!frame.vonMises.length) {
        expect(frame.stressConstraint === undefined).toBe(frame.stage === 'coarse' || frame.iteration <= 4)
        frames.push(sequenced.displayFrame()!)
      } else frames.push(frame)
    } while (!frame.done)
    expect(frames.map(f => f.stage)).toEqual(['coarse', 'coarse', 'coarse', 'fine', 'fine', 'fine', 'fine', 'fine'])
    // The coarse stage is an unavailable-constraint compliance warm-up; fine completes the 4-iter warm-up then activates.
    for (const f of frames.slice(0, 3)) expect(f.stressConstraint).toEqual(unavailable)
    expect(frames[3].stressConstraint).toMatchObject({ active: false, coverage: 8, limitMPa: 1e-3, satisfied: false })
    for (const f of frames.slice(4)) {
      expect(f.stressConstraint).toMatchObject({ active: true, coverage: 8, limitMPa: 1e-3, satisfied: false, subproblemConverged: true })
    }
    expect(frame).toMatchObject({ iteration: 8, done: true, converged: false })
    // The reported peak is the measured relaxed peak of the frame's design, far above the limit.
    const peak = relaxedPeak(problem, frame.density)
    expect(peak).toBeGreaterThan(1e4 * 1e-3)
    expect(Math.abs(frame.stressConstraint!.peakMPa / peak - 1)).toBeLessThan(1e-4)
  }
})

it('runs a from-scratch stress run as a compliance warm-up identical to a compliance run, then switches to MMA', () => {
  const stressed = cantilever('hex8', 'none', { maxIter: 16 })
  const plain = { ...stressed, params: { ...stressed.params, stressConstraint: undefined } }
  const a = new Simp3D(stressed), b = new Simp3D(plain)
  const lite = new Simp3D({ ...stressed, params: { ...stressed.params, liteFrames: true } })
  // Half of the budget by default.
  expect(a.stressActivation).toBe(8)
  expect(a.continuationState().stressStart).toBe(8)
  for (let i = 1; i <= 12; i++) {
    const fa = a.step(), fb = b.step()
    const status = fa.stressConstraint!
    // Lite frames carry the same status, deferred to the display frame during the warm-up.
    const fl = lite.step()
    expect(fl.stressConstraint).toEqual(fl.vonMises.length || i > 8 ? status : undefined)
    if (!fl.vonMises.length) expect(lite.displayFrame()!.stressConstraint).toEqual(status)
    expect(fb.stressConstraint).toBeUndefined()
    expect(status).toMatchObject({ active: i > 8, peakMPa: a.stressConstraintState!.maxStress, limitMPa: 30 })
    expect(status.coverage).toBeGreaterThan(0)
    expect(status.satisfied).toBe(status.peakMPa <= 1.01 * 30)
    if (i <= 8) {
      expect(fa.density).toEqual(fb.density)
      expect(fa.compliance).toBe(fb.compliance)
      expect(status.subproblemConverged).toBeUndefined()
    } else expect(status.subproblemConverged).toBe(true)
  }
  expect(a.designDensity).not.toEqual(b.designDensity)

  // A converged compliance warm-up hands over before half the budget.
  const early = new Simp3D(cantilever('hex8', 'none', { maxIter: 200, heaviside: false, changeTol: 0.05 }))
  let frame
  do frame = early.step(); while (!frame.stressConstraint!.active)
  expect(frame.iteration).toBeLessThan(100)
  expect(early.stressActivation).toBe(frame.iteration - 1)
})

it('reports an infeasible but finite stress limit without claiming convergence', () => {
  const solver = new Simp3D(cantilever('hex8', 'none', { maxIter: 6, stressConstraint: { maxStressMPa: 1e-3, warmupIterations: 0 } }))
  let frame
  do {
    frame = solver.step()
    expect(frame.stressConstraint).toMatchObject({ active: true, satisfied: false, subproblemConverged: true, limitMPa: 1e-3 })
    expect(frame.stressConstraint!.peakMPa).toBeGreaterThan(1)
    expect(frame.density.every(Number.isFinite) && Number.isFinite(frame.compliance)).toBe(true)
    expect(frame.volFrac).toBeLessThanOrEqual(0.5 + 1e-6)
  } while (!frame.done)
  expect(frame).toMatchObject({ iteration: 6, done: true, converged: false })
})

it('differentiates a free zero density one-sided for p = 1 and p = 2 next to a passive void', () => {
  const grid = { nelx: 6, nely: 3, nelz: 3, widthMm: 30, heightMm: 15, depthMm: 15 }
  const supports: Support3D[] = []
  for (let z = 0; z <= 3; z++) for (let y = 0; y <= 3; y++) supports.push({ node: nodeIndex3D(grid, 0, y, z), fixX: true, fixY: true, fixZ: true })
  const voidMask = new Uint8Array(elementCount(grid))
  const passiveVoid = elementIndex(grid, 3, 2, 2), zero = elementIndex(grid, 2, 1, 1)
  voidMask[passiveVoid] = 1
  for (const p of [1, 2]) {
    // rmin = 1 is the identity filter and there is no projection, so design and physical density coincide.
    const problem: SimpProblem3D = { grid, material: materials.steel, supports, passive: { void: voidMask },
      loadCases: [{ id: 'tip', forces: [{ node: nodeIndex3D(grid, 6, 1, 1), fx: 0, fy: -60, fz: 0 }] }],
      params: { ...defaultParams3D, rmin: 1, volFrac: 0.5, maxIter: 10, preserveBoundaryMaterial: false,
        stressConstraint: { maxStressMPa: 30, p, q: 0.5 } } }
    const solver = new Simp3D(problem)
    const design = Float64Array.from(voidMask, (v, e) => v ? 0 : 0.6 + 0.2 * Math.sin(e))
    design[zero] = 0
    const value = (x: Float64Array) => solver.stressConstraintAt(x, { tolerance: 1e-13, gradient: false }).value
    const gradient = solver.stressConstraintAt(design, { tolerance: 1e-13 }).gradient!
    const base = value(design)
    const quotient = (h: number) => {
      const x = design.slice()
      x[zero] = h
      return (value(x) - base) / h
    }
    expect(gradient[passiveVoid]).toBe(0)
    if (report) console.log('zero density', { p, gradient: gradient[zero], quotients: [quotient(1e-6), quotient(1e-8)] })
    if (p === 1) {
      // With p = 1 the right derivative η'(0) s is finite and nonzero.
      expect(gradient[zero]).toBeGreaterThan(1)
      expect(Math.abs(quotient(1e-6) / gradient[zero] - 1)).toBeLessThan(1e-3)
      expect(Math.abs(quotient(1e-8) / gradient[zero] - 1)).toBeLessThan(1e-4)
    } else {
      // With p > 1 the zero density has zero weight in the p-norm.
      expect(gradient[zero]).toBe(0)
      expect(Math.abs(quotient(1e-8))).toBeLessThan(1e-5)
    }
  }
  // The relaxation is exactly ρ^q above the knee, C¹ at the knee and has a finite slope at zero.
  const knee = stressRelaxationKnee3D
  for (const q of [0.1, 0.5, 1]) {
    expect(stressRelaxation3D(0.5, q)).toEqual([0.5 ** q, q * 0.5 ** q / 0.5])
    const [at, slope] = stressRelaxation3D(knee, q), [below, slopeBelow] = stressRelaxation3D(knee * (1 - 1e-12), q)
    expect(Math.abs(at - below) / at).toBeLessThan(1e-10)
    expect(Math.abs(slope - slopeBelow) / slope).toBeLessThan(1e-10)
    const [origin, initial] = stressRelaxation3D(0, q)
    expect(origin).toBe(0)
    expect(initial).toBeCloseTo((2 - q) * knee ** (q - 1), 8)
  }
})

it('solves slack-dominated, dependent and ill-scaled MMA duals to a scale-aware KKT residual', () => {
  // Review probe: one orbit at 0.5, objective gradient -1, move 0.1 and a zero-gradient row with value 1e40.
  const single = new Mma3D(Int32Array.of(0))
  const candidate = new Float64Array(1)
  const status = single.updateGeneral(Float64Array.of(0.5), candidate, Float64Array.of(-1),
    [{ value: 1e40, gradient: Float64Array.of(0), scale: 1 }], 0.1)
  expect(status.converged).toBe(true)
  expect(status.residual).toBeLessThanOrEqual(1e-8)
  // The elastic optimum: slack y - 100 absorbs the whole violation.
  expect(single.multipliers[0] / 1e40).toBeCloseTo(1, 6)
  expect(Math.abs(candidate[0] - 0.5)).toBeLessThanOrEqual(0.1)

  const optimize = (rows: (x: Float64Array) => { value: number; gradient: Float64Array; scale: number }[]) => {
    const mma = new Mma3D(Int32Array.of(0, 1, 2))
    const x = Float64Array.of(0.45, 0.45, 0.2), next = new Float64Array(3)
    for (let i = 0; i < 40; i++) {
      const result = mma.updateGeneral(x, next, Float64Array.of(-3, -2, 0.1), rows(x), 0.15)
      expect(result.converged).toBe(true)
      expect(next.every((v, e) => v >= 0 && v <= 1 && Math.abs(v - x[e]) <= 0.15 + 1e-14)).toBe(true)
      mma.accept()
      x.set(next)
    }
    return x
  }
  const sum = (x: Float64Array) => ({ value: x[0] + x[1] - 0.5, gradient: Float64Array.of(1, 1, 0), scale: 0.5 })
  const reference = optimize(x => [sum(x)])
  expect(reference[0] + reference[1]).toBeCloseTo(0.5, 6)
  // Three copies of the same row at scales 1e-6, 1 and 1e6: the normalized rows are linearly dependent.
  const dependent = optimize(x => [1e-6, 1, 1e6].map(k => {
    const row = sum(x)
    return { value: k * row.value, gradient: row.gradient.map(g => k * g), scale: k * row.scale }
  }))
  for (let e = 0; e < 3; e++) expect(dependent[e]).toBeCloseTo(reference[e], 6)
  // An ill-scaled row with a 1e12 gradient next to the volume row.
  const scaled = optimize(x => [sum(x), { value: 1e12 * (x[0] - 0.2), gradient: Float64Array.of(1e12, 0, 0), scale: 1 },
    { value: x[2] - 0.9, gradient: Float64Array.of(0, 0, 1), scale: 0.9 }])
  expect(scaled[0]).toBeCloseTo(0.2, 6)
  expect(scaled[0] + scaled[1]).toBeCloseTo(0.5, 6)
})

it.each(['throws', 'does not converge'] as const)('falls back to JS when the WASM adjoint %s and reports the JS engine', async mode => {
  const backend = await loadWasmBackend3D()
  if (!backend) throw new Error('WASM unavailable')
  const problem = cantilever('hex8', 'none', { maxIter: 4, stressConstraint: { maxStressMPa: 30, warmupIterations: 0 } })
  const reference = new Simp3D(problem), solver = new Simp3D(problem, undefined, undefined, backend)
  const solve = WasmSolver3D.prototype.solve
  let calls = 0
  // Two forward solves (two load cases) succeed. The first adjoint solve fails.
  const spy = vi.spyOn(WasmSolver3D.prototype, 'solve').mockImplementation(function (this: WasmSolver3D, ...args) {
    if (++calls !== 3) return solve.apply(this, args)
    if (mode === 'throws') throw new Error('trap')
    return { converged: false, iterations: 4000, relativeResidual: 1, compliance: 0 }
  })
  try {
    expect(solver.engine).toBe('wasm')
    const frame = solver.step(), expected = reference.step()
    expect(calls).toBe(3)
    expect(solver.engine).toBe('js')
    expect(frame.stressConstraint!.subproblemConverged).toBe(true)
    expect(Math.abs(frame.compliance / expected.compliance - 1)).toBeLessThan(1e-5)
    const a = solver.designDensity, b = reference.designDensity
    expect(Math.max(...a.map((v, e) => Math.abs(v - b[e])))).toBeLessThan(1e-4)
  } finally {
    spy.mockRestore()
    solver.setBackend()
  }
})

it('keeps a pending lite frame and the optimizer intact when the stress helper analyzes another design', () => {
  const problem = cantilever('hex8', 'none', { liteFrames: true, maxIter: 20, stressConstraint: { maxStressMPa: 30, warmupIterations: 0 } })
  const a = new Simp3D(problem), b = new Simp3D(problem)
  for (let i = 0; i < 2; i++) expect(a.step()).toEqual(b.step())
  // Iteration 3 is a lite frame: stress and displacements are deferred to displayFrame().
  expect(a.step().vonMises.length).toBe(0)
  b.step()
  a.stressConstraintAt(Float64Array.from(a.designDensity, () => 0.9))
  expect(a.displayFrame()).toEqual(b.displayFrame())
  for (let i = 0; i < 2; i++) expect(a.step()).toEqual(b.step())
})
