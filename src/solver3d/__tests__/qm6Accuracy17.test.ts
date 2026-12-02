import { beforeAll, expect, it } from 'vitest'
import { elementStiffness, incompatibleStrainDisplacementQ4, planeStressD, q4Qm6Template, strainDisplacement } from '../../solver/elementQ4'
import { Multigrid2D } from '../../solver/multigrid'
import { pcg } from '../../solver/pcg'
import { materials } from '../../solver/presets'
import { elementDofs, Stiffness2D } from '../../solver/stiffness'
import { elasticity3D, h8Corners, h8Qm6Template, h8Stiffness, incompatibleStrainDisplacementH8, strainDisplacementH8, vonMises3D } from '../elementH8'
import { Pcg3D } from '../pcg3d'
import { defaultParams3D } from '../presets3d'
import { Analysis3D, Simp3D, validateProblem3D } from '../simp3d'
import { cellSize, elementCount, nodeIndex3D, type Grid3D, type SimpProblem3D } from '../types3d'
import { loadWasmBackend3D, type WasmBackend3D } from '../wasmBackend'

const material = materials.steel
const { E0: E, nu } = material
const q4Corners = [[0, 0], [1, 0], [1, 1], [0, 1]] as const
let backend: WasmBackend3D

beforeAll(async () => {
  const loaded = await loadWasmBackend3D()
  if (!loaded) throw new Error('Could not load the SIMD kernel')
  backend = loaded
})

const dot = (a: Float64Array, b: Float64Array) => a.reduce((sum, value, i) => sum + value * b[i], 0)
const maxAbs = (values: Float64Array) => values.reduce((max, value) => Math.max(max, Math.abs(value)), 0)

function multiply(matrix: Float64Array, u: Float64Array) {
  return Float64Array.from({ length: matrix.length / u.length }, (_, i) =>
    u.reduce((sum, value, j) => sum + matrix[i * u.length + j] * value, 0))
}

// Cyclic Jacobi rotations for the small symmetric element matrices.
function eigenvalues(matrix: Float64Array) {
  const n = Math.sqrt(matrix.length)
  const a = matrix.slice()
  const tol = 1e-15 * maxAbs(a)
  for (let sweep = 0; sweep < 20; sweep++) {
    let largest = 0
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const off = a[p * n + q]
      largest = Math.max(largest, Math.abs(off))
      if (Math.abs(off) <= tol) continue
      const tau = (a[q * n + q] - a[p * n + p]) / (2 * off)
      const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.hypot(1, tau))
      const c = 1 / Math.hypot(1, t), s = t * c
      a[p * n + p] -= t * off
      a[q * n + q] += t * off
      a[p * n + q] = a[q * n + p] = 0
      for (let j = 0; j < n; j++) {
        if (j === p || j === q) continue
        const x = a[j * n + p], y = a[j * n + q]
        a[j * n + p] = a[p * n + j] = c * x - s * y
        a[j * n + q] = a[q * n + j] = s * x + c * y
      }
    }
    if (largest <= tol) return Array.from({ length: n }, (_, i) => a[i * (n + 1)]).sort((a, b) => a - b)
  }
  throw new Error('Element eigensolve did not converge')
}

type Recovery = ReturnType<typeof q4Qm6Template> | ReturnType<typeof h8Qm6Template>

function recoverStrain(Bu: Float64Array, Ba: Float64Array, localU: Float64Array, alpha: Float64Array) {
  const compatible = multiply(Bu, localU), incompatible = multiply(Ba, alpha)
  return compatible.map((value, i) => value + incompatible[i])
}

function recoveredStrains(template: Recovery, localU: Float64Array) {
  const alpha = multiply(template.recovery, localU)
  return template.gaussPoints.map(({ Bu, Ba }) => recoverStrain(Bu, Ba, localU, alpha))
}

const pitches = [[4, 4, 4], [2, 4, 6]] as const

it.each(pitches)('has only rigid-body null modes for pitch (%s, %s, %s)', (hx, hy, hz) => {
  for (const [Ke, nullity] of [[elementStiffness(1, nu, hx, hy), 3], [h8Stiffness(1, nu, hx, hy, hz), 6]] as const) {
    const n = Math.sqrt(Ke.length)
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) expect(Ke[i * n + j]).toBe(Ke[j * n + i])
    const spectrum = eigenvalues(Ke)
    expect(Math.max(...spectrum.slice(0, nullity).map(Math.abs))).toBeLessThan(1e-12)
    expect(spectrum[nullity]).toBeGreaterThan(1e-10)
  }
})

it.each(pitches)('recovers the exact shear-free pure bending strain for pitch (%s, %s, %s)', (hx, hy, hz) => {
  const bending = ([x, y]: readonly number[]) => [-x * hx * (y - 0.5) * hy, (x * hx) ** 2 / 2]
  const q4 = q4Qm6Template(1, 0, hx, hy)
  const h8 = h8Qm6Template(1, 0, hx, hy, hz)
  const u2 = Float64Array.from(q4Corners.flatMap(bending))
  const u3 = Float64Array.from(h8Corners.flatMap(corner => [...bending(corner), 0]))

  for (const [template, u, volume] of [[q4, u2, hx * hy], [h8, u3, hx * hy * hz]] as const) {
    const strains = recoveredStrains(template, u)
    strains.forEach((strain, i) => {
      expect(strain[0]).toBeCloseTo(-template.gaussPoints[i].point[1] * hy / 2, 13)
      expect(maxAbs(strain.subarray(1))).toBeLessThan(1e-13)
    })
    expect(dot(u, multiply(template.Ke, u)) / (volume * hy ** 2 / 12)).toBeCloseTo(1, 13)
  }
  for (const eta of [-1, 1]) {
    const q4Strain = recoverStrain(strainDisplacement(0, eta, hx, hy), incompatibleStrainDisplacementQ4(0, eta, hx, hy),
      u2, multiply(q4.recovery, u2))
    const h8Strain = recoverStrain(strainDisplacementH8(hx, hy, hz, 0, eta, 0), incompatibleStrainDisplacementH8(hx, hy, hz, 0, eta, 0),
      u3, multiply(h8.recovery, u3))
    for (const strain of [q4Strain, h8Strain]) {
      expect(strain[0]).toBeCloseTo(-eta * hy / 2, 13)
      expect(maxAbs(strain.subarray(1))).toBeLessThan(1e-13)
    }
  }
})

function endLoad(grid: Grid3D, dimension: 2 | 3, total: number, patch: boolean) {
  const { nelx, nely, nelz } = grid
  const layers = dimension === 3 ? nelz : 0
  const fixed = new Uint8Array(dimension * (nelx + 1) * (nely + 1) * (layers + 1))
  const rhs = new Float64Array(fixed.length)
  const weight = (i: number, max: number) => i === 0 || i === max ? 0.5 : 1
  for (let z = 0; z <= layers; z++) for (let y = 0; y <= nely; y++) {
    const d = dimension * nodeIndex3D(grid, 0, y, z)
    fixed[d] = 1
    fixed[d + 1] = Number(!patch || y === 0 && z === 0)
    if (dimension === 3) fixed[d + 2] = Number(!patch || z === 0)
    const fraction = weight(y, nely) / nely * (layers ? weight(z, layers) / layers : 1)
    rhs[d + dimension * nelx + (patch ? 0 : 1)] = total * fraction
  }
  return { fixed, rhs }
}

function solve2D(grid: Grid3D, total: number, patch: boolean) {
  const [hx, hy] = cellSize(grid)
  const { nelx, nely, depthMm } = grid
  const grid2D = { nelx, nely, cellSizeMm: hx, cellHeightMm: hy, thicknessMm: depthMm }
  const { fixed, rhs } = endLoad(grid, 2, total, patch)
  const dofs = elementDofs(grid2D)
  const stiffness = new Stiffness2D(grid2D, fixed, dofs)
  stiffness.assemble(new Float64Array(nelx * nely).fill(E), elementStiffness(depthMm, nu, 1, hy / hx))
  const precondition = nely >= 2 && fixed.length / 2 > 40 ? new Multigrid2D(grid2D, fixed, stiffness).prepare() : undefined
  const result = pcg(stiffness.multiply, stiffness.diagonal, rhs, fixed, { tolerance: patch ? 1e-11 : 1e-6, precondition })
  expect(result.converged).toBe(true)
  return { ...result, dofs, compliance: dot(rhs, result.u) }
}

const problemFor = (grid: Grid3D): SimpProblem3D =>
  ({ grid, material, params: defaultParams3D, elementType: 'hex8', supports: [], loadCases: [] })

function checkPatch(template: Recovery, dofs: Uint32Array | Int32Array, u: Float64Array, dimension: 2 | 3) {
  const width = dimension === 2 ? 8 : 24
  const D = dimension === 2 ? planeStressD(E, nu) : elasticity3D(E, nu)
  let axialError = 0, lateralError = 0, shearError = 0, vmError = 0
  for (let offset = 0; offset < dofs.length; offset += width) {
    const local = Float64Array.from(dofs.subarray(offset, offset + width), d => u[d])
    for (const strain of recoveredStrains(template, local)) {
      axialError = Math.max(axialError, Math.abs(strain[0] - 10 / E))
      for (let d = 1; d < dimension; d++) lateralError = Math.max(lateralError, Math.abs(strain[d] + nu * 10 / E))
      const [xx, yy, third, xy, yz, zx] = multiply(D, strain)
      const vm = dimension === 2 ? vonMises3D(xx, yy, 0, third, 0, 0) : vonMises3D(xx, yy, third, xy, yz, zx)
      vmError = Math.max(vmError, Math.abs(vm - 10))
      shearError = Math.max(shearError, maxAbs(strain.subarray(dimension)))
    }
  }
  expect(axialError).toBeLessThan(5e-16)
  expect(lateralError).toBeLessThan(5e-16)
  expect(shearError).toBeLessThan(1e-15)
  expect(vmError).toBeLessThanOrEqual(dimension === 2 ? 1e-6 : 1e-10)
}

it.each(pitches)('recovers the 10 MPa tensile patch for pitch (%s, %s, %s)', (hx, hy, hz) => {
  const grid = { nelx: 4, nely: 3, nelz: 2, widthMm: 4 * hx, heightMm: 3 * hy, depthMm: 2 * hz }
  const total = 10 * grid.heightMm * grid.depthMm
  const q4 = solve2D(grid, total, true)
  checkPatch(q4Qm6Template(1, nu, hx, hy), q4.dofs, q4.u, 2)

  const h8 = h8Qm6Template(1, nu, hx, hy, hz)
  const { fixed, rhs } = endLoad(grid, 3, total, true)
  const { dofs } = new Pcg3D(grid, h8.Ke, fixed)
  for (const engine of [undefined, backend]) {
    const analysis = new Analysis3D(problemFor(grid), fixed, [rhs], engine)
    try {
      analysis.solve(new Float64Array(elementCount(grid)).fill(1), 3, 5e-12)
      expect(analysis.engine).toBe(engine ? 'wasm' : 'js')
      expect(maxAbs(analysis.vonMises.map(vm => vm - 10))).toBeLessThanOrEqual(1e-10)
      checkPatch(h8, dofs, analysis.displacements[0], 3)
    } finally {
      analysis.setBackend()
    }
  }
})

const refinements = ([4, 8] as const).flatMap(ratio => [1, 2, 4, 8].map(n => [ratio, n] as const))

it.each(refinements)('matches a Timoshenko cantilever with L/H = %s and %s elements through height', (ratio, n) => {
  const H = 12, B = 8, L = H * ratio, F = 1000
  const grid = { nelx: n * ratio, nely: n, nelz: Math.ceil(n * B / H), widthMm: L, heightMm: H, depthMm: B }
  const I = B * H ** 3 / 12, G = E / (2 * (1 + nu))
  const reference = F * L ** 3 / (3 * E * I) + F * L / ((5 / 6) * G * B * H)
  const relativeError = (compliance: number) => Math.abs(compliance / (F * reference) - 1)
  const q4 = solve2D(grid, -F, false)
  expect(relativeError(q4.compliance)).toBeLessThan(n === 8 ? 0.01 : 0.03)

  const { fixed, rhs } = endLoad(grid, 3, -F, false)
  const js = new Analysis3D(problemFor(grid), fixed, [rhs])
  const wasm = new Analysis3D(problemFor(grid), fixed, [rhs], backend)
  const density = new Float64Array(elementCount(grid)).fill(1)
  try {
    const a = js.solve(density, 3, 1e-9, false).compliance
    const b = wasm.solve(density, 3, 1e-9, false).compliance
    expect(wasm.engine).toBe('wasm')
    expect(Math.abs(b / a - 1)).toBeLessThan(1e-5)
    // The short 3D specimen includes clamp and free-side effects absent from the beam model.
    const tolerance = n === 8 ? (ratio === 4 ? 0.02 : 0.01) : 0.05
    expect(relativeError(a)).toBeLessThan(tolerance)
    expect(relativeError(b)).toBeLessThan(tolerance)
  } finally {
    wasm.setBackend()
  }
})

it.each(['js', 'wasm'] as const)('matches H8-QM6 SIMP compliance gradients to central differences in %s', engine => {
  const grid = { nelx: 4, nely: 2, nelz: 2, widthMm: 8, heightMm: 8, depthMm: 12 }
  const { fixed, rhs } = endLoad(grid, 3, -100, false)
  const density = Float64Array.from({ length: elementCount(grid) }, (_, e) => 0.6 + 0.2 * Math.cos(e))
  const analysis = new Analysis3D(problemFor(grid), fixed, [rhs], engine === 'wasm' ? backend : undefined)
  const p = 3, h = 1e-4
  const solve = (rho: Float64Array) => analysis.solve(rho, p, 1e-12, false).compliance
  try {
    solve(density)
    const gradient = analysis.gradient.slice()
    const Ke = h8Stiffness(1, nu, ...cellSize(grid))
    const { dofs } = new Pcg3D(grid, Ke, fixed)
    const u = analysis.displacements[0].slice()
    for (const e of [0, 6, 15]) {
      const local = Float64Array.from(dofs.subarray(24 * e, 24 * (e + 1)), d => u[d])
      const energyDerivative = -p * (E - material.Emin) * density[e] ** (p - 1) * dot(local, multiply(Ke, local))
      expect(Math.abs(gradient[e] / energyDerivative - 1)).toBeLessThan(1e-12)
      const plus = density.slice(), minus = density.slice()
      plus[e] += h
      minus[e] -= h
      const difference = (solve(plus) - solve(minus)) / (2 * h)
      expect(Math.abs(difference / gradient[e] - 1)).toBeLessThanOrEqual(1e-6)
      expect(Math.abs(difference - gradient[e])).toBeLessThanOrEqual(1e-6)
      expect(analysis.engine).toBe(engine)
    }
  } finally {
    analysis.setBackend()
  }
})

it.each(['js', 'wasm'] as const)('preserves D4 densities and centroid stresses under symmetric loads in %s', engine => {
  const grid = { nelx: 8, nely: 4, nelz: 8, widthMm: 16, heightMm: 12, depthMm: 16 }
  const supports = []
  for (let z = 0; z <= grid.nelz; z++) for (let x = 0; x <= grid.nelx; x++) {
    supports.push({ node: nodeIndex3D(grid, x, 0, z), fixX: true, fixY: true, fixZ: true })
  }
  const problem: SimpProblem3D = {
    ...problemFor(grid), supports,
    params: { ...defaultParams3D, symmetry: 'xzDiag', volFrac: 0.5, maxIter: 4, changeTol: 0 },
    loadCases: [{ id: 'center', forces: [{ node: nodeIndex3D(grid, 4, 4, 4), fx: 0, fy: -1000, fz: 0 }] }],
  }
  const { representatives, fixed, forces } = validateProblem3D(problem)
  const selectedBackend = engine === 'wasm' ? backend : undefined
  const solver = new Simp3D(problem, undefined, undefined, selectedBackend)
  const analysis = new Analysis3D(problem, fixed, forces, selectedBackend)
  try {
    let frame = solver.step()
    while (!frame.done) frame = solver.step()
    expect(solver.engine).toBe(engine)
    frame.density.forEach((rho, e) => expect(rho).toBe(frame.density[representatives[e]]))
    // Resolve the final field tightly so this measures stress symmetry independent of the optimization solve tolerance.
    analysis.solve(frame.density, problem.params.penal, 1e-10)
    expect(analysis.engine).toBe(engine)
    const stress = analysis.vonMises
    expect(maxAbs(stress)).toBeGreaterThan(1)
    expect(maxAbs(stress.map((vm, e) => vm - stress[representatives[e]]))).toBeLessThanOrEqual(1e-6)
  } finally {
    solver.setBackend()
    analysis.setBackend()
  }
})
