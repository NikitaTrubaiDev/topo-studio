import { readFile } from 'node:fs/promises'
import { expect, test } from 'vitest'
import { h8Stiffness } from '../elementH8'
import { tet4Templates } from '../elementT4'
import { Pcg3D } from '../pcg3d'
import { defaultParams3D, makePreset3D, presetGrid3D, presetSize3D, presetSymmetry3D, presetVolumeFraction3D, skeletalParams3D } from '../presets3d'
import { Simp3D, validateProblem3D } from '../simp3d'
import { cellSize, elementCount, elementIndex, nodeCount, nodeIndex3D } from '../types3d'
import { estimateStructuredBytes, loadWasmBackend3D, WasmBackend3D, WasmMemory3D } from '../wasmBackend'

const material = { ...makePreset3D('cantilever3d', presetGrid3D([4, 4, 4])).material, E0: 1, Emin: 1e-8 }

test.each([
  ['hex8', [8, 8, 8], true], ['hex8', [9, 7, 5], false],
  ['tet4', [8, 8, 8], true], ['tet4', [8, 4, 4], false],
] as const)('reports and estimates the %s hierarchy on %j', async (type, dims, galerkin) => {
  const backend = (await loadWasmBackend3D())!
  const grid = presetGrid3D(dims)
  const fixed = new Uint8Array(3 * nodeCount(grid))
  const matrices = type === 'hex8' ? [h8Stiffness(1, material.nu, ...cellSize(grid))]
    : tet4Templates(1, material.nu, ...cellSize(grid)).map(t => t.Ke)
  const solver = backend.structured(grid, fixed, type, matrices, material.nu)
  try {
    const stats = solver.stats
    expect(stats.galerkin).toBe(galerkin)
    expect(stats.mgLevels).toBe(dims[1] >= 7 && dims[2] >= 8 ? 3 : 2)
    expect(stats.coarsestDofs).toBeGreaterThan(0)
    expect(stats.bytes).toBeLessThanOrEqual(estimateStructuredBytes(grid, type))
  } finally {
    solver.dispose()
  }
})

test.each(['hex8', 'tet4'] as const)('eliminates passive voids and restores their DOFs for %s', async type => {
  const { abi } = (await loadWasmBackend3D())!
  let handle = 0
  const backend = new WasmBackend3D({ ...abi, solver_structured(...args) {
    handle = abi.solver_structured(...args)
    return handle
  } })
  const grid = presetGrid3D([8, 4, 4])
  const n = 3 * nodeCount(grid), fixed = new Uint8Array(n)
  for (let z = 0; z <= grid.nelz; z++) for (let y = 0; y <= grid.nely; y++) {
    const d = 3 * nodeIndex3D(grid, 0, y, z)
    fixed.fill(1, d, d + 3)
  }
  const originalFixed = fixed.slice()
  const mask = new Uint8Array(elementCount(grid))
  for (let z = 0; z < grid.nelz; z++) for (let y = 0; y < grid.nely; y++) {
    mask[elementIndex(grid, 7, y, z)] = 1
  }
  const matrices = type === 'hex8' ? [h8Stiffness(1, material.nu, ...cellSize(grid))]
    : tet4Templates(1, material.nu, ...cellSize(grid)).map(t => t.Ke)
  const solver = backend.structured(grid, fixed, type, matrices, material.nu, mask)
  const stage = new WasmMemory3D(backend.abi)
  const removed = 3 * nodeIndex3D(grid, 8, 2, 2) + 1
  const attachment = 3 * nodeIndex3D(grid, 7, 2, 2) + 1
  const forces = new Float64Array(n)
  forces[removed] = -1
  forces[attachment] = -2
  const solution = new Float64Array(n)
  const density = new Float64Array(solver.count).fill(0.7)
  try {
    const short = stage.allocate(solver.count - 1)
    const emptyMask = stage.allocate(solver.count)
    expect(abi.solver_passive(0, emptyMask)).toBe(-1)
    expect(abi.solver_stats_ex(0)).toBe(0)
    expect(abi.solver_passive(handle, short)).toBe(-1)
    expect(abi.solver_passive(handle, emptyMask + 1)).toBe(-1)

    solver.prepare(density, material, 3)
    solution[removed] = 123
    const masked = solver.solve(forces, solution, 1e-9)
    expect(masked.converged).toBe(true)
    expect(solution[removed]).toBe(0)
    expect(solution[attachment]).toBeLessThan(0)
    expect(solution.every((u, d) => Number.isFinite(u) && (!fixed[d] || u === 0))).toBe(true)
    expect(fixed).toEqual(originalFixed)
    expect(solver.gradient.every((g, e) => !mask[Math.floor(e / solver.perBrick)] || g === 0)).toBe(true)
    expect(solver.elementEnergy.every((energy, e) => !mask[Math.floor(e / solver.perBrick)] || energy === 0)).toBe(true)
    expect(solver.solve(forces, new Float64Array(n), 1e-9)).toEqual(masked)

    const activeFixed = fixed.slice()
    for (let z = 0; z <= grid.nelz; z++) for (let y = 0; y <= grid.nely; y++) {
      const d = 3 * nodeIndex3D(grid, grid.nelx, y, z)
      activeFixed.fill(1, d, d + 3)
    }
    const js = new Pcg3D(grid, matrices[0], activeFixed, { elementType: type, matrices })
    const jsDensity = Float64Array.from(density, (rho, e) => mask[Math.floor(e / solver.perBrick)] ? 0
      : Math.cbrt(material.Emin + (1 - material.Emin) * rho ** 3))
    js.prepare(jsDensity, 1, 0, 3)
    const expected = new Float64Array(n)
    expect(js.solve(forces, expected, 1e-9).converged).toBe(true)
    expect(Math.abs(masked.compliance / (forces[attachment] * expected[attachment]) - 1)).toBeLessThan(1e-5)

    solver.setPassiveVoid(new Uint8Array(mask.length))
    expect(solver.solve(forces, solution, 1e-9).converged).toBe(false)
    solver.prepare(density, material, 3)
    expect(solver.solve(forces, solution, 1e-9).converged).toBe(true)
    expect(solution[removed]).toBeLessThan(0)
  } finally {
    stage.dispose()
    solver.dispose()
  }
})

test('matches a dense projected Hex8 V-cycle on the first CG step', async () => {
  const backend = (await loadWasmBackend3D())!
  const fine = { ...presetGrid3D([4, 4, 4]), widthMm: 4, heightMm: 4, depthMm: 4 }
  const coarse = { ...fine, nelx: 2, nely: 2, nelz: 2 }
  const n = 3 * nodeCount(fine), m = 3 * nodeCount(coarse)
  const fixed = new Uint8Array(n), coarseFixed = new Uint8Array(m)
  // Include a partially restrained, noncoincident fine node.
  fixed[3 * nodeIndex3D(fine, 2, 1, 3) + 2] = 1
  coarseFixed[3 * nodeIndex3D(coarse, 1, 1, 2) + 2] = 1
  for (let z = 0; z <= 4; z++) for (let y = 0; y <= 4; y++) fixed.fill(1, (z * 5 + y) * 15, (z * 5 + y) * 15 + 3)
  for (let z = 0; z <= 2; z++) for (let y = 0; y <= 2; y++) coarseFixed.fill(1, (z * 3 + y) * 9, (z * 3 + y) * 9 + 3)
  const ke = h8Stiffness(1, material.nu, ...cellSize(fine))
  const solver = backend.structured(fine, fixed, 'hex8', [ke], material.nu)
  const density = Float64Array.from({ length: solver.count }, (_, e) => 0.4 + 0.2 * Math.cos(e))
  const zero = new Float64Array(n)
  const force = Float64Array.from(fixed, (clamp, d) => clamp ? 0 : Math.sin(d) * Math.sin(d * 7))
  try {
    solver.prepare(density, material, 3)
    const dense = Array.from({ length: n }, () => new Float64Array(n))
    const { nodes, modulus } = solver
    for (let e = 0; e < solver.count; e++) {
      const dofs = Array.from({ length: 24 }, (_, i) => 3 * nodes[8 * e + Math.floor(i / 3)] + i % 3)
      for (let a = 0; a < 24; a++) for (let b = 0; b < 24; b++) {
        if (!fixed[dofs[a]] && !fixed[dofs[b]]) dense[dofs[a]][dofs[b]] += modulus[e] * ke[a * 24 + b]
      }
    }
    const prolongation = Array.from({ length: n }, () => new Float64Array(m))
    for (let d = 0; d < n; d++) {
      if (fixed[d]) continue
      const index = Math.floor(d / 3)
      const p = [index % 5, Math.floor(index / 5) % 5, Math.floor(index / 25)]
      for (let c = d % 3; c < m; c += 3) {
        if (coarseFixed[c]) continue
        const node = Math.floor(c / 3)
        const q = [node % 3, Math.floor(node / 3) % 3, Math.floor(node / 9)]
        prolongation[d][c] = p.reduce((w, x, axis) => w * Math.max(0, 1 - Math.abs(x / 2 - q[axis])), 1)
      }
    }
    const dot = (a: Float64Array, b: Float64Array) => a.reduce((sum, value, i) => sum + value * b[i], 0)
    const multiply = (matrix: Float64Array[], x: Float64Array) => Float64Array.from(matrix, row => dot(row, x))
    const pt = Array.from({ length: m }, (_, c) => Float64Array.from(prolongation, row => row[c]))
    const ap = pt.map(column => multiply(dense, column))
    const projected = pt.map((row, i) => Float64Array.from(ap, (col, j) => {
      if (coarseFixed[i] || coarseFixed[j]) return Number(i === j)
      return dot(row, col) * (i === j ? 1 + 1e-8 : 1)
    }))

    const u = zero.slice()
    const sweep = (reverse: boolean) => {
      for (let j = 0; j < n; j += 3) {
        const d = reverse ? n - j - 3 : j
        const block = [0, 1, 2].map(a => [0, 1, 2].map(b => fixed[d + a] ? Number(a === b) : dense[d + a][d + b]))
        const residual = block.map((_, a) => force[d + a] - dot(dense[d + a], u))
        for (let a = 0; a < 3; a++) for (let b = a + 1; b < 3; b++) {
          const ratio = block[b][a] / block[a][a]
          for (let c = a + 1; c < 3; c++) block[b][c] -= ratio * block[a][c]
          residual[b] -= ratio * residual[a]
        }
        for (let a = 2; a >= 0; a--) {
          for (let b = a + 1; b < 3; b++) residual[a] -= block[a][b] * residual[b]
          residual[a] /= block[a][a]
        }
        for (let a = 0; a < 3; a++) u[d + a] += 1.25 * residual[a]
      }
    }
    sweep(false)
    sweep(false)
    const remainder = multiply(dense, u).map((au, d) => force[d] - au)
    const correction = multiply(pt, remainder)
    // Independent dense elimination of Pᵀ A P.
    for (let i = 0; i < m; i++) for (let j = i + 1; j < m; j++) {
      const ratio = projected[j][i] / projected[i][i]
      for (let k = i + 1; k < m; k++) projected[j][k] -= ratio * projected[i][k]
      correction[j] -= ratio * correction[i]
    }
    for (let i = m - 1; i >= 0; i--) {
      for (let j = i + 1; j < m; j++) correction[i] -= projected[i][j] * correction[j]
      correction[i] /= projected[i][i]
    }
    for (let d = 0; d < n; d++) u[d] += dot(prolongation[d], correction)
    sweep(true)
    sweep(true)
    const alpha = dot(force, u) / dot(u, multiply(dense, u))
    const expected = u.map(value => alpha * value)

    const step = solver.solve(force, zero, 1e-12, 1)
    expect(step.iterations).toBe(1)
    expect(step.converged).toBe(false)
    const difference = solver.displacements.map((value, d) => value - expected[d])
    expect(Math.sqrt(dot(difference, difference) / dot(expected, expected))).toBeLessThan(3e-6)
  } finally {
    solver.dispose()
  }
})

const cases = [
  ['droneFrame', [62, 18, 62]], ['droneFrame', [64, 16, 64]],
  ['aeroBracket', [56, 38, 34]], ['aeroBracket', [56, 40, 32]],
  ['suspensionUpright', [46, 62, 24]], ['suspensionUpright', [48, 64, 24]],
  ['cantilever3d', [64, 32, 20]], ['droneFrame', [112, 32, 112]],
] as const

/** Payload capacity of the Hex8 kernel at 376947d (allocator metadata excluded). */
function baselineBytes(dims: readonly number[]) {
  const product = (values: number[]) => values.reduce((a, b) => a * b, 1)
  const nodes = (shape: readonly number[]) => product(shape.map(n => n + 1))
  const cells = (shape: readonly number[]) => product([...shape])
  const capacity = (n: number) => 2 ** Math.max(2, Math.ceil(Math.log2(n)))
  const gcd = (a: number, b: number): number => b ? gcd(b, a % b) : a
  const level = (shape: readonly number[]) => {
    const blocks = product(shape.map(n => 3 * n + 1))
    return 56 * nodes(shape) + 296 * cells(shape) + 72 * blocks + 4 * capacity(blocks) + 4648
  }
  let bytes = 219 * nodes(dims) + 32 * cells(dims) + level(dims)
  while (Math.min(...dims) >= 4) {
    const coarse = dims.map(n => Math.floor(n / 2))
    const overlaps = product(dims.map((n, d) => n + coarse[d] - gcd(n, coarse[d])))
    bytes += level(coarse) + 96 * nodes(dims) + 51 * nodes(coarse) + 12 * cells(coarse) + 4 + 16 * capacity(overlaps)
    dims = coarse
  }
  return bytes
}

test.runIf(Boolean(process.env.PHASE16_BENCH))('profiles the first WASM SIMP step at Ultra and Studio', { timeout: 300_000 }, async () => {
  const alternate = process.env.PHASE16_WASM
  const module = alternate && await WebAssembly.compile(await readFile(alternate))
  for (const [id, dims] of cases) {
    const name = `${id} ${dims.join('x')}`
    const studio = dims[0] === 112
    const mode = process.env.PHASE16_BENCH
    if (studio !== (mode === 'studio') || (process.env.PHASE16_CASE && !name.includes(process.env.PHASE16_CASE))) continue
    const backend = module ? new WasmBackend3D((await WebAssembly.instantiate(module)).exports as unknown as WasmBackend3D['abi'])
      : (await loadWasmBackend3D())!
    const { abi } = backend
    const grid = { ...presetGrid3D(dims), ...presetSize3D(id) }
    const problem = makePreset3D(id, grid, { ...defaultParams3D, ...(id === 'cantilever3d' ? {} : skeletalParams3D),
      volFrac: presetVolumeFraction3D(id), symmetry: presetSymmetry3D(id) })
    const mask = mode === 'passive' || studio ? validateProblem3D(problem).voidMask : undefined
    let handle = 0, prepareMs = 0
    let peakRss = process.memoryUsage.rss()
    const samples: { iterations: number, ms: number }[] = []
    const tracked = new WasmBackend3D({
      ...abi,
      solver_structured(...args) {
        const stage = new WasmMemory3D(abi)
        try {
          handle = abi.solver_structured(...args)
          if (mask && 'solver_passive' in abi) {
            const passive = abi.solver_passive as (handle: number, mask: number) => number
            expect(passive(handle, stage.upload(mask))).toBe(0)
          }
          return handle
        } finally {
          stage.dispose()
        }
      },
      solver_prepare(...args) {
        const start = performance.now()
        const status = abi.solver_prepare(...args)
        prepareMs += performance.now() - start
        return status
      },
      solver_solve(...args) {
        const start = performance.now()
        const converged = abi.solver_solve(...args)
        const ms = performance.now() - start
        const iterations = new Float64Array(abi.memory.buffer, abi.solver_buffer(handle, 4), 3)[0]
        samples.push({ iterations, ms })
        peakRss = Math.max(peakRss, process.memoryUsage.rss(), process.resourceUsage().maxRSS * 1024)
        return converged
      },
    })
    const solver = new Simp3D(problem, undefined, undefined, tracked)
    try {
      const frame = solver.step()
      expect(solver.engine).toBe('wasm')
      expect(samples.length).toBe(problem.loadCases.length)
      let bytes: number | undefined
      if ('solver_stats_ex' in abi) {
        const stats = abi.solver_stats_ex as (handle: number) => number
        bytes = new Float64Array(abi.memory.buffer, stats(handle), 4)[1]
      }
      if (mode === 'baseline') bytes = baselineBytes(dims)
      const nodes = dims.reduce((n, d) => n * (d + 1), 1)
      console.info(JSON.stringify({ name, cases: samples.map(({ iterations }) => iterations),
        msPerIteration: samples.map(({ iterations, ms }) => +(ms / iterations).toFixed(2)),
        solveMs: Math.round(samples.reduce((sum, { ms }) => sum + ms, 0)), prepareMs: Math.round(prepareMs),
        bytes, bytesPerNode: bytes && Math.round(bytes / nodes), linearBytes: abi.memory.buffer.byteLength,
        peakRssMiB: Math.round(peakRss / 2 ** 20), compliance: frame.compliance }))
    } finally {
      solver.setBackend()
    }
  }
})
