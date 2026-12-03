import { expect, it } from 'vitest'
import { applyOverhang3D, applyOverhangAdjoint3D, OverhangFilter3D, overhangAngles3D, overhangMinimum3D,
  overhangStatus3D, overhangSupport3D } from '../overhang3d'
import { defaultParams3D, makePreset3D } from '../presets3d'
import { Simp3D } from '../simp3d'
import { buildDirections3D, elementCount, elementIndex, type BuildDirection3D } from '../types3d'
import { loadWasmBackend3D } from '../wasmBackend'

const gridAt = (nelx: number, nely: number, nelz: number) => ({
  nelx, nely, nelz, widthMm: 5 * nelx, heightMm: 5 * nely, depthMm: 5 * nelz,
})
const grid = gridAt(5, 6, 4)
const size = elementCount(grid)
const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) =>
  Array.from(a).reduce((max, value, e) => Math.max(max, Math.abs(value - b[e])), 0)
const random = (seed: number) => () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
  return seed / 2 ** 32
}

it('keeps the KS support mean smooth, bounded and exact on equal inputs', () => {
  const rng = random(16)
  const weights = new Float64Array(5)
  for (let count = 1; count <= 5; count++) {
    for (const c of [0, 0.17, 0.5, 1]) expect(overhangSupport3D(Array(count).fill(c))).toBe(c)
    for (let sample = 0; sample < 80; sample++) {
      const inputs = Array.from({ length: count }, () => sample === 0 ? 0 : sample === 1 ? 1 : rng())
      const mean = inputs.reduce((a, b) => a + b, 0) / count
      const value = overhangSupport3D(inputs, 2000, count, weights)
      expect(value).toBeGreaterThanOrEqual(mean - 1e-15)
      expect(value).toBeLessThanOrEqual(Math.max(...inputs))
      expect(weights.slice(0, count).reduce((a, b) => a + b)).toBeCloseTo(1, 15)
      const larger = inputs.map(x => Math.min(1, x + 0.03))
      expect(overhangSupport3D(larger)).toBeGreaterThanOrEqual(value)
    }
  }
  const nearTie = [0.50001, 0.5]
  overhangSupport3D(nearTie, 2000, 2, weights)
  const slope = (overhangSupport3D([nearTie[0] + 1e-7, nearTie[1]]) -
    overhangSupport3D([nearTie[0] - 1e-7, nearTie[1]])) / 2e-7
  expect(slope).toBeCloseTo(weights[0], 8)
})

it('keeps the corrected minimum in bounds with nonnegative partials and exact zero support', () => {
  const rng = random(79)
  const slopes = new Float64Array(2)
  expect(overhangMinimum3D(0, 0)).toBe(0)
  expect(overhangMinimum3D(1, 1)).toBe(1)
  for (const x of [0, 1, ...Array.from({ length: 60 }, rng)]) {
    expect(overhangMinimum3D(x, 0)).toBe(0)
    expect(overhangMinimum3D(x, 1)).toBeCloseTo(x, 2)
    for (const support of [0, 1, x, ...Array.from({ length: 40 }, rng)]) {
      const value = overhangMinimum3D(x, support, undefined, slopes)
      expect(value).toBeGreaterThanOrEqual(0)
      expect(value).toBeLessThanOrEqual(Math.max(x, support))
      expect(slopes.every(slope => Number.isFinite(slope) && slope >= 0)).toBe(true)
      expect(overhangMinimum3D(Math.min(1, x + 0.02), support)).toBeGreaterThanOrEqual(value - 1e-15)
      expect(overhangMinimum3D(x, Math.min(1, support + 0.02))).toBeGreaterThanOrEqual(value - 1e-15)
    }
  }
  for (const delta of [-1e-7, 0, 1e-7]) {
    const x = 0.6 + delta, support = 0.6, h = 1e-7
    overhangMinimum3D(x, support, undefined, slopes)
    expect((overhangMinimum3D(x + h, support) - overhangMinimum3D(x - h, support)) / (2 * h)).toBeCloseTo(slopes[0], 8)
    expect((overhangMinimum3D(x, support + h) - overhangMinimum3D(x, support - h)) / (2 * h)).toBeCloseTo(slopes[1], 8)
  }
})

it('retains the 45° staircase and removes a floating block and a two-cell-per-layer slope', () => {
  const grid = gridAt(23, 10, 3)
  const input = new Float64Array(elementCount(grid))
  const output = input.slice()
  const at = (x: number, y: number, z = 1) => elementIndex(grid, x, y, z)
  const filter = new OverhangFilter3D(grid, '+Y')
  for (let y = 2; y <= 7; y++) for (let x = 4; x < 8; x++) input[at(x, y)] = 1
  expect(filter.apply(input, output).every(x => x === 0)).toBe(true)
  for (const shift of [1, 2]) {
    input.fill(0)
    for (let y = 0; y < 10; y++) input[at(2 + shift * y, y)] = 1
    const printed = filter.apply(input, output)
    expect(printed[at(2 + shift * 9, 9)]).toBeGreaterThanOrEqual(shift === 1 ? 0.98 : 0)
    if (shift === 2) for (let y = 1; y < 10; y++) expect(printed[at(2 + shift * y, y)]).toBeLessThan(0.01)
  }
})

it('honors passive masks, including void precedence, and measures passive violations separately', () => {
  const grid = gridAt(1, 4, 1)
  const input = new Float64Array([1, 1, 0, 1])
  const solid = new Uint8Array([1, 0, 1, 0]), voidMask = new Uint8Array([1, 0, 0, 0])
  const masks = { solid, void: voidMask }
  const filter = new OverhangFilter3D(grid, '+Y', masks)
  const output = filter.apply(input, input.slice())
  expect([...output]).toEqual([0, 0, 1, 1])
  expect(filter.status(output)).toMatchObject({ unsupported: 0, solidAbovePlate: 1, passiveUnsupported: 1, violationPct: 0 })
  expect(overhangStatus3D(grid, new Float64Array([1, 1, 0, 1]), '+Y', 0.5, masks)).toMatchObject({
    unsupported: 1, solidAbovePlate: 2, passiveUnsupported: 0, violationPct: 50,
  })
  expect(overhangAngles3D({ ...grid, widthMm: 10, depthMm: 2.5 }, '+Y')).toEqual(
    [Math.atan(2) * 180 / Math.PI, Math.atan(0.5) * 180 / Math.PI])
})

it.each(buildDirections3D)('is equivariant under axis permutation and plate reversal (%s)', direction => {
  const rng = random(26)
  const input = Float64Array.from({ length: size }, rng)
  const baseline = new OverhangFilter3D(grid, '+Y').apply(input, input.slice())
  const axis = 'XYZ'.indexOf(direction[1])
  const permutation = [0, 1, 2]
  ;[permutation[axis], permutation[1]] = [permutation[1], permutation[axis]]
  const dims = [grid.nelx, grid.nely, grid.nelz]
  const transformedGrid = gridAt(dims[permutation[0]], dims[permutation[1]], dims[permutation[2]])
  const transform = (field: Float64Array) => {
    const rotated = new Float64Array(size)
    for (let z = 0; z < grid.nelz; z++) for (let y = 0; y < grid.nely; y++) for (let x = 0; x < grid.nelx; x++) {
      const coords = [x, direction[0] === '+' ? y : grid.nely - 1 - y, z]
      const target = elementIndex(transformedGrid, coords[permutation[0]], coords[permutation[1]], coords[permutation[2]])
      rotated[target] = field[elementIndex(grid, x, y, z)]
    }
    return rotated
  }
  const transformed = new OverhangFilter3D(transformedGrid, direction).apply(transform(input), input.slice())
  expect(maxDiff(transformed, transform(baseline))).toBeLessThan(1e-12)
})

const fdCases = buildDirections3D.flatMap(direction => [false, true].flatMap(masked => [
  { direction, masked, sharpness: 2000, epsilon: 1e-4 },
  { direction, masked, sharpness: 60, epsilon: 1e-3 },
]))

it.each(fdCases)('matches standalone adjoint FD ($direction, masks=$masked, s=$sharpness, eps=$epsilon)', options => {
  const rng = random(537)
  const input = Float64Array.from({ length: size }, () => 0.05 + 0.9 * rng())
  const c = Float64Array.from({ length: size }, () => 2 * rng() - 1)
  const masks = options.masked ? { solid: new Uint8Array(size), void: new Uint8Array(size) } : undefined
  if (masks) {
    for (const e of [0, 31, 56, 103]) input[e] = masks.solid[e] = 1
    for (const e of [3, 21, 86, 115]) { input[e] = 0; masks.void[e] = 1 }
  }
  const filter = new OverhangFilter3D(grid, options.direction, masks, options)
  const output = new Float64Array(size)
  const evaluate = () => applyOverhang3D(filter, input, output, false).reduce((sum, value, e) => sum + c[e] * value, 0)
  applyOverhang3D(filter, input, output)
  const h = 2e-7
  const fd = input.map((x, e) => {
    input[e] = x + h
    const plus = evaluate()
    input[e] = x - h
    const minus = evaluate()
    input[e] = x
    return (plus - minus) / (2 * h)
  })
  // Value-only trials leave the cached derivative from the original point.
  const adjoint = c.slice()
  applyOverhangAdjoint3D(filter, adjoint, adjoint)
  const error = maxDiff(fd, adjoint) / Math.max(1e-30, ...adjoint.map(Math.abs))
  console.info('overhang adjoint FD', options.direction, options.masked ? 'masked' : 'free',
    options.sharpness, options.epsilon, error.toExponential(6))
  expect(error).toBeLessThan(1e-6)
})

it.each(['none', 'z'] as const)('checks volume, compliance, stress and Wu gradients through the full chain (%s)', async symmetry => {
  const grid = gridAt(8, 4, 3)
  const problem = makePreset3D('cantilever3d', grid, {
    ...defaultParams3D, symmetry, heaviside: true, overhang: '+Y', volFrac: 0.48,
    stressConstraint: { maxStressMPa: 40 }, branching: { radiusMm: 10, alphaMax: 0.7 },
  })
  const backend = await loadWasmBackend3D()
  const seed = new Simp3D(problem)
  const solver = new Simp3D(problem, { ...seed.continuationState(), iteration: 41 }, undefined, backend)
  const reps = solver.orbitRepresentatives
  const { solid, void: voidMask } = solver.passiveMasks
  const rng = random(8)
  const values = solver.designDensity.map(() => 0.42 + 0.36 * rng())
  const design = values.map((_, e) => solid[e] ? 1 : voidMask[e] ? 0 : values[reps[e]])
  const free = [...new Set(reps)].filter(e => !solid[e] && !voidMask[e])
  expect(solver.step(false).beta).toBe(4)
  const volume = solver.volumeAt(design)
  expect(volume.value).toBe(volume.density.reduce((sum, rho) => sum + rho, 0))
  expect(maxDiff(volume.density, volume.density.map((_, e) => volume.density[reps[e]]))).toBeLessThan(1e-12)
  const checks = {
    volume: (gradient: boolean) => solver.volumeAt(design, { gradient }),
    compliance: (gradient: boolean) => solver.complianceAt(design, { gradient, tolerance: 1e-13 }),
    stress: (gradient: boolean) => solver.stressConstraintAt(design, { gradient, tolerance: 1e-13 }),
    localVolume: (gradient: boolean) => solver.localVolumeAt(design, { gradient }),
  }
  for (const [name, evaluate] of Object.entries(checks)) {
    const gradient = evaluate(true).gradient!
    const h = name === 'compliance' || name === 'stress' ? 1e-6 : 2e-7
    const fd = free.map(rep => {
      const x = design[rep]
      const set = (value: number) => reps.forEach((member, e) => { if (member === rep) design[e] = value })
      set(x + h)
      const plus = evaluate(false).value
      set(x - h)
      const minus = evaluate(false).value
      set(x)
      return (plus - minus) / (2 * h)
    })
    const adjoint = free.map(rep => gradient[rep])
    const error = maxDiff(fd, adjoint) / Math.max(1e-30, ...adjoint.map(Math.abs))
    console.info('overhang full-chain FD', symmetry, name, free.length, error.toExponential(6))
    expect(error, name).toBeLessThan(1e-6)
  }
  solver.setBackend()
})

it('preserves mirror and diagonal symmetry with a vertical build', () => {
  const grid = gridAt(5, 4, 5)
  const problem = makePreset3D('cantilever3d', grid, { ...defaultParams3D, symmetry: 'xzDiag', overhang: '+Y' })
  const solver = new Simp3D(problem)
  const density = solver.volumeAt(solver.designDensity.map((_, e) => 0.5 + 0.45 * Math.sin(e)), { gradient: false }).density
  const reps = solver.orbitRepresentatives
  expect(maxDiff(density, density.map((_, e) => density[reps[e]]))).toBeLessThan(1e-12)
})

it('rejects invalid directions, unsupported element types and build-axis symmetry', () => {
  const base = makePreset3D('cantilever3d', gridAt(5, 4, 5))
  for (const elementType of ['tet4', 'adaptiveTet4'] as const) {
    expect(() => new Simp3D({ ...base, elementType, params: { ...base.params, overhang: '+Y' } })).toThrow('settings3dError')
  }
  for (const [overhang, symmetry] of [['+Y', 'y'], ['-Y', 'yz'], ['+Y', 'xyz'], ['+X', 'xzDiag'], ['-Z', 'xzDiag'],
    ['east' as BuildDirection3D, 'none']] as const) {
    expect(() => new Simp3D({ ...base, params: { ...base.params, overhang, symmetry } })).toThrow('settings3dError')
  }
})
