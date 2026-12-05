import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { generateAdaptiveMesh3D } from '../adaptiveMesh3d'
import { materials } from '../../solver/presets'
import { defaultParams3D, makePreset3D, presetSize3D, resolvePresetGrid3D, presetSymmetry3D, presetVolumeFraction3D, type Preset3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { createSequencedSimp3D } from '../sequencing3d'
import { enableParallelSolves3D, ParallelSession3D, SolverPool3D } from '../parallel3d'
import type { ElementType3D, SimpProblem3D } from '../types3d'
import { loadWasmBackend3D, type WasmBackend3D } from '../wasmBackend'

let sequential: WasmBackend3D
let parallel: WasmBackend3D
let pool: SolverPool3D

beforeAll(async () => {
  const [a, b] = await Promise.all([loadWasmBackend3D(), loadWasmBackend3D()])
  if (!a || !b) throw new Error('Could not load the SIMD kernel. Run npm run build:wasm.')
  sequential = a
  parallel = b
  const attached = await enableParallelSolves3D(parallel, { threads: 4, memoryBytes: 2 ** 31 })
  if (!attached) throw new Error('Could not start the helper pool')
  pool = attached
})

afterAll(() => pool?.terminate())

function preset(id: Preset3D, resolution: [number, number, number], elementType: ElementType3D = 'hex8', extra = {}): SimpProblem3D {
  const [nelx, nely, nelz] = resolution
  const problem = makePreset3D(id, { ...presetSize3D(id), nelx, nely, nelz }, {
    ...defaultParams3D, volFrac: presetVolumeFraction3D(id), symmetry: presetSymmetry3D(id), changeTol: 0, maxIter: 40, ...extra,
  }, materials.steel, elementType)
  return elementType === 'adaptiveTet4' ? { ...problem, mesh: generateAdaptiveMesh3D(problem) } : problem
}

/** Run both engines in lockstep and require identical bits in every published field. */
function lockstep(problem: SimpProblem3D, steps: number) {
  const a = new Simp3D(problem, undefined, undefined, sequential)
  const b = new Simp3D(problem, undefined, undefined, parallel)
  const sessions = vi.spyOn(ParallelSession3D.prototype, 'complete')
  try {
    for (let i = 0; i < steps; i++) {
      const display = i === steps - 1
      const x = a.step(true, display), y = b.step(true, display)
      expect(y.compliance).toBe(x.compliance)
      expect(y.volFrac).toBe(x.volFrac)
      expect(y.change).toBe(x.change)
      expect(y.density).toEqual(x.density)
      expect(y.metrics.maxDeflection).toBe(x.metrics.maxDeflection)
      if (display) {
        expect(y.vonMises).toEqual(x.vonMises)
        expect(y.displacements).toEqual(x.displacements)
      }
    }
    expect(b.engine).toBe('wasm')
    expect(sessions.mock.results.filter(result => result.value === true).length).toBe(steps)
  } finally {
    sessions.mockRestore()
    a.setBackend()
    b.setBackend()
  }
}

describe('parallel load cases (Phase 18.6b)', () => {
  it('reproduces the sequential drone frame bit for bit (Hex8, 7 load cases)', () => {
    lockstep(preset('droneFrame', [24, 8, 24]), 6)
  })

  it('reproduces structured Tet4 and adaptive Tet4 multi-load runs bit for bit', () => {
    lockstep(preset('aeroBracket', [12, 8, 8], 'tet4'), 3)
    const { grid } = resolvePresetGrid3D('droneFrame', 0, true)
    lockstep(preset('droneFrame', [grid.nelx, grid.nely, grid.nelz], 'adaptiveTet4'), 2)
  })

  it('reproduces self-weight load cases bit for bit', () => {
    const base = preset('aeroBracket', [18, 12, 12])
    const problem = { ...base, loadCases: [...base.loadCases,
      { id: 'weight', forces: [], loads: [{ id: 'self-weight', kind: 'gravity' as const, acceleration: [0, -49.05, 0] as [number, number, number] }] }] }
    expect(validateProblem3D(problem).gravity).toBeDefined()
    lockstep(problem, 4)
  })

  it('keeps grid sequencing bit for bit across the coarse-to-fine transition', () => {
    const problem = preset('droneFrame', [32, 8, 32], 'hex8', { sequencing: { coarseGrid: [16, 4, 16], iterations: 2 } })
    const a = createSequencedSimp3D(problem, sequential), b = createSequencedSimp3D(problem, parallel)
    try {
      for (let i = 0; i < 4; i++) {
        const x = a.step(), y = b.step()
        expect(y.compliance).toBe(x.compliance)
        expect(y.density).toEqual(x.density)
      }
    } finally {
      a.setBackend()
      b.setBackend()
    }
  })

  it('repeats a failed concurrent run sequentially with identical results', () => {
    const problem = preset('aeroBracket', [18, 12, 12])
    const wait = vi.spyOn(ParallelSession3D.prototype, 'wait').mockImplementation(function (this: ParallelSession3D) { return false })
    try {
      lockstepUnchecked(problem, 3)
    } finally {
      wait.mockRestore()
    }
  })

  it('keeps single-load-case and probe analyses on the calling thread', () => {
    const problem = preset('aeroBracket', [18, 12, 12])
    const { fixed, forces } = validateProblem3D(problem)
    const dispatch = vi.spyOn(ParallelSession3D.prototype, 'dispatch')
    try {
      const single = new Analysis3D(problem, fixed, forces.slice(0, 1), parallel, undefined, undefined, undefined, { parallel: true })
      const probe = new Analysis3D(problem, fixed, forces, parallel)
      const density = new Float64Array(forces[0].length / 3).fill(0.5).subarray(0, 18 * 12 * 12)
      single.solve(density, 3, 1e-6, false)
      probe.solve(density, 3, 1e-6, false)
      expect(dispatch).not.toHaveBeenCalled()
      single.setBackend()
      probe.setBackend()
    } finally {
      dispatch.mockRestore()
    }
  })

  it('declines sessions beyond the memory budget and releases reservations', () => {
    const problem = preset('droneFrame', [24, 8, 24])
    const solver = new Simp3D(problem, undefined, undefined, parallel)
    solver.step()
    const plan = { kind: 'structured', count: 10, dofs: 30 } as Parameters<SolverPool3D['session']>[0]
    expect(pool.session(plan, 7, 7, 2 ** 40)).toBeUndefined()
    expect(pool.session(plan, 7, 1, 1)).toBeUndefined()
    const session = pool.session(plan, 7, 7, 2 ** 20)!
    expect(session.helperCount).toBe(3)
    session.dispose()
    solver.setBackend()
  })
})

function lockstepUnchecked(problem: SimpProblem3D, steps: number) {
  const a = new Simp3D(problem, undefined, undefined, sequential)
  const b = new Simp3D(problem, undefined, undefined, parallel)
  try {
    for (let i = 0; i < steps; i++) {
      const x = a.step(true, true), y = b.step(true, true)
      expect(y.compliance).toBe(x.compliance)
      expect(y.density).toEqual(x.density)
      expect(y.displacements).toEqual(x.displacements)
    }
    expect(b.engine).toBe('wasm')
  } finally {
    a.setBackend()
    b.setBackend()
  }
}
