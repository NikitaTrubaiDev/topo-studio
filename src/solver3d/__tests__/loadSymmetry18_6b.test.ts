import { afterAll, beforeAll, expect, it, vi } from 'vitest'
import { materials } from '../../solver/presets'
import { mirrorDisplacement3D, mirroredLoadCases3D, mirrorElements3D, symmetricField3D } from '../loadSymmetry3d'
import { enableParallelSolves3D, type SolverPool3D } from '../parallel3d'
import { defaultParams3D, makePreset3D, presetSize3D, presetSymmetry3D, presetVolumeFraction3D, type Preset3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import type { SimpProblem3D } from '../types3d'
import { loadWasmBackend3D, WasmSolver3D, type WasmBackend3D } from '../wasmBackend'

let plain: WasmBackend3D
let mirrored: WasmBackend3D
let mirroredParallel: WasmBackend3D
let pool: SolverPool3D | undefined

beforeAll(async () => {
  const [a, b, c] = await Promise.all([loadWasmBackend3D(), loadWasmBackend3D(), loadWasmBackend3D()])
  if (!a || !b || !c) throw new Error('Could not load the SIMD kernel. Run npm run build:wasm.')
  plain = a
  mirrored = b
  mirrored.mirrorLoadCases = true
  mirroredParallel = c
  mirroredParallel.mirrorLoadCases = true
  pool = await enableParallelSolves3D(mirroredParallel, { threads: 4, memoryBytes: 2 ** 31 })
})

afterAll(() => pool?.terminate())

function preset(id: Preset3D, resolution: [number, number, number], extra = {}): SimpProblem3D {
  const [nelx, nely, nelz] = resolution
  return makePreset3D(id, { ...presetSize3D(id), nelx, nely, nelz }, {
    ...defaultParams3D, volFrac: presetVolumeFraction3D(id), symmetry: presetSymmetry3D(id), changeTol: 0, maxIter: 40, ...extra,
  }, materials.steel, 'hex8')
}

function pairing(problem: SimpProblem3D) {
  const { fixed, forces } = validateProblem3D(problem)
  const analysis = new Analysis3D(problem, fixed, forces)
  return { fixed, forces, analysis, mirrors: mirroredLoadCases3D(problem.grid, analysis.matrices[0] as Float64Array, fixed, undefined, forces) }
}

it('pairs the drone frame cases with their diagonal twins', () => {
  const { mirrors } = pairing(preset('droneFrame', [24, 8, 24]))
  // hover, roll, pitch, side-x, side-z, landing, reversed hover
  expect(mirrors?.map(m => m?.source ?? -1)).toEqual([-1, -1, 1, -1, 3, -1, 0])
  for (const m of mirrors!.filter(Boolean)) expect(m!.symmetry.components).toEqual([2, 1, 0])
})

it('pairs the aero bracket side loads across its mirror plane', () => {
  const { mirrors } = pairing(preset('aeroBracket', [18, 12, 12]))
  expect(mirrors?.map(m => m?.source ?? -1)).toEqual([-1, -1, -1, 1, 2, -1])
  for (const m of mirrors!.filter(Boolean)) {
    expect(m!.symmetry.signs).toEqual([-1, 1, 1])
    expect(m!.symmetry.components).toEqual([0, 1, 2])
  }
})

it('finds no pairing without a symmetric problem', () => {
  // The suspension upright's load cases are not mirror images of each other.
  expect(pairing(preset('suspensionUpright', [12, 18, 8])).mirrors).toBeUndefined()
  // A non-square footprint has no diagonal; the drone cases then only map onto themselves.
  expect(pairing(preset('droneFrame', [24, 8, 20], { symmetry: 'xz' })).mirrors).toBeUndefined()
  // A support that breaks the mirror symmetry disables every pairing.
  const drone = preset('droneFrame', [24, 8, 24])
  const lopsided = { ...drone, supports: [...drone.supports, { node: 1, fixX: true, fixY: true, fixZ: true }] }
  expect(pairing(lopsided).mirrors).toBeUndefined()
})

it('maps a mirrored case onto its direct solve within the solver tolerance', () => {
  const problem = preset('droneFrame', [24, 8, 24])
  const { fixed, forces, mirrors } = pairing(problem)
  const analysis = new Analysis3D(problem, fixed, forces, plain)
  const density = new Float64Array(24 * 8 * 24)
  for (let z = 0; z < 24; z++) for (let y = 0; y < 8; y++) for (let x = 0; x < 24; x++) {
    density[(z * 8 + y) * 24 + x] = 0.3 + 0.2 * Math.cos(0.4 * (Math.min(x, 23 - x) * Math.min(z, 23 - z))) + 0.01 * y
  }
  const mirror = mirrors![6]!
  expect(symmetricField3D(mirror.symmetry, density)).toBe(true)
  analysis.solve(density, 3, 1e-10, false)
  const mapped = mirrorDisplacement3D(mirror, analysis.displacements, new Float64Array(fixed.length))
  let error = 0, norm = 0
  for (let d = 0; d < mapped.length; d++) {
    error = Math.max(error, Math.abs(mapped[d] - analysis.displacements[6][d]))
    norm = Math.max(norm, Math.abs(analysis.displacements[6][d]))
  }
  expect(error / norm).toBeLessThan(1e-7)
  const swapped = mirrorElements3D(mirror.symmetry, mirrorElements3D(mirror.symmetry, density, new Float64Array(density.length)),
    new Float64Array(density.length))
  expect(swapped).toEqual(density)
  density[1] += 1e-12
  expect(symmetricField3D(mirror.symmetry, density)).toBe(false)
  analysis.setBackend()
})

it('stays within the solve tolerance of the full run and solves only the unpaired cases', () => {
  const problem = preset('droneFrame', [24, 8, 24])
  const a = new Simp3D(problem, undefined, undefined, plain), b = new Simp3D(problem, undefined, undefined, mirrored)
  const solves = vi.spyOn(WasmSolver3D.prototype, 'solve')
  try {
    for (let i = 0; i < 8; i++) {
      const x = a.step(true, i === 7)
      solves.mockClear()
      const y = b.step(true, i === 7)
      expect(solves).toHaveBeenCalledTimes(4)
      expect(Math.abs(y.compliance - x.compliance) / x.compliance).toBeLessThan(1e-4)
      expect(Math.abs(y.volFrac - x.volFrac)).toBeLessThan(1e-6)
    }
    expect(b.engine).toBe('wasm')
  } finally {
    solves.mockRestore()
    a.setBackend()
    b.setBackend()
  }
})

it('keeps dedup bit-identical between the parallel and the sequential engine', () => {
  const problem = preset('droneFrame', [24, 8, 24])
  const a = new Simp3D(problem, undefined, undefined, mirrored), b = new Simp3D(problem, undefined, undefined, mirroredParallel)
  try {
    for (let i = 0; i < 5; i++) {
      const display = i === 4
      const x = a.step(true, display), y = b.step(true, display)
      expect(y.compliance).toBe(x.compliance)
      expect(y.density).toEqual(x.density)
      if (display) {
        expect(y.displacements).toEqual(x.displacements)
        expect(y.vonMises).toEqual(x.vonMises)
      }
    }
  } finally {
    a.setBackend()
    b.setBackend()
  }
})

it('stays off for Tet4, self-weight and asymmetric densities', () => {
  const tet = makePreset3D('droneFrame', { ...presetSize3D('droneFrame'), nelx: 24, nely: 8, nelz: 24 },
    { ...defaultParams3D, symmetry: 'xzDiag', maxIter: 3 }, materials.steel, 'tet4')
  const { fixed, forces } = validateProblem3D(tet)
  const analysis = new Analysis3D(tet, fixed, forces, mirrored, undefined, undefined, undefined, { mirrorLoadCases: true })
  const density = new Float64Array(5 * 24 * 8 * 24).fill(0.4)
  const reference = new Analysis3D(tet, fixed, forces, plain)
  expect(analysis.solve(density, 3, 1e-8, false).compliance).toBe(reference.solve(density, 3, 1e-8, false).compliance)
  analysis.setBackend()
  reference.setBackend()

  // An asymmetric density solves every case: identical bits to the plain engine.
  const problem = preset('droneFrame', [24, 8, 24])
  const setup = validateProblem3D(problem)
  const on = new Analysis3D(problem, setup.fixed, setup.forces, mirrored, undefined, undefined, undefined, { mirrorLoadCases: true })
  const off = new Analysis3D(problem, setup.fixed, setup.forces, plain)
  const skewed = Float64Array.from({ length: 24 * 8 * 24 }, (_, e) => 0.3 + 0.4 * ((e * 7919) % 13) / 13)
  expect(on.solve(skewed, 3, 1e-8, false).compliance).toBe(off.solve(skewed, 3, 1e-8, false).compliance)
  expect(on.gradient).toEqual(off.gradient)
  on.setBackend()
  off.setBackend()
})
