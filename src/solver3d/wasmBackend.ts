import wasmUrl from '../wasm/topo_solver.wasm?url&no-inline'
import { h8Stiffness } from './elementH8'
import { tetCorners } from './elementT4'
import type { AdaptiveTransfer3D } from './adaptiveCoarse3d'
import { cellSize, type ElementType3D, type Grid3D, type SimpProblem3D } from './types3d'
import type { SolverPool3D } from './parallel3d'

export type SolverEngine3D = 'wasm' | 'js'

export interface SolverExports {
  memory: WebAssembly.Memory
  wasm_simd_enabled(): number
  wasm_alloc(bytes: number): number
  wasm_dealloc(ptr: number, bytes: number): number
  solver_structured(nx: number, ny: number, nz: number, fixed: number, ke: number, corners: number, coarseKe: number, levels: number): number
  solver_adaptive(dofs: number, fixed: number, count: number, nodes: number, templates: number, packed: number, templateCount: number): number
  solver_adaptive_coarse(handle: number, dofs: number, columns: number, weights: number): number
  solver_drop(handle: number): number
  solver_buffer(handle: number, field: number): number
  solver_colors(handle: number): number
  solver_passive(handle: number, mask: number): number
  solver_stats_ex(handle: number): number
  solver_prepare(handle: number, e0: number, emin: number, penal: number): number
  solver_solve(handle: number, tolerance: number, limit: number): number
  filter_csr(rows: number, count: number, starts: number, columns: number, weights: number, input: number, output: number, transpose: number): number
  filter_stencil(nx: number, ny: number, nz: number, perCell: number, starts: number, offsets: number, weights: number, inverse: number,
    input: number, output: number, transpose: number): number
}

type NumericBuffer = Float64Array | Uint32Array | Int32Array | Uint8Array

// Rust slices and allocations are limited to isize::MAX on wasm32.
function checkedProduct(...factors: number[]) {
  let product = 1
  for (const factor of factors) {
    product *= factor
    if (!Number.isInteger(factor) || factor < 0 || factor > 0x7fffffff || product > 0x7fffffff) {
      throw new RangeError('WASM ABI size out of bounds')
    }
  }
  return product
}

function requireLength(array: ArrayLike<unknown>, length: number) {
  if (array.length !== length) throw new RangeError('Unexpected WASM ABI array length')
}

/** Upper estimate for the structured solver's owned storage, including a possible void mask. */
export function estimateStructuredBytes(grid: Grid3D, elementType: ElementType3D): number {
  if (elementType === 'adaptiveTet4') return Infinity // The adaptive mesh is needed to size its sparse operator.
  let dims = [grid.nelx, grid.nely, grid.nelz]
  const cells = (shape: number[]) => checkedProduct(...shape)
  const nodes = (shape: number[]) => checkedProduct(...shape.map(n => n + 1))
  if (cells(dims) === 0) throw new RangeError('Empty WASM grid')

  const tet = elementType === 'tet4'
  const fineNodes = nodes(dims), fineCells = cells(dims)
  const factorBytes = (shape: number[]) => {
    const dofs = 3 * nodes(shape)
    if (dofs > 6000) return 0
    const [sx, sy] = shape.map(n => n + 1).sort((a, b) => a - b)
    return dofs * (8 * (3 * (sx * sy + sx + 1) + 3) + 16)
  }
  let bytes = 1024 + (tet ? 1440 : 576) * 8 + 222 * fineNodes + (tet ? 269 : 73) * fineCells
  if (Math.min(...dims) < 4) return bytes

  bytes += (tet ? 412 : 556) * fineNodes + (tet ? 8 * fineCells : 36_864)
  let coarseLevels = 0
  while (Math.min(...dims) >= 4) {
    const coarse = dims.map(n => Math.floor(n / 2))
    const axes = 12 * dims.reduce((sum, n) => sum + n + 1, 0) + 40 * coarse.reduce((sum, n) => sum + n, 0)
    bytes += 5120 + 547 * nodes(coarse) + 48 * cells(coarse) + axes
    dims = coarse
    const factor = factorBytes(dims)
    if (++coarseLevels >= 2 && factor && Math.floor(factor / fineNodes) <= 155) break
  }
  return bytes + factorBytes(dims)
}

export class WasmMemory3D {
  private allocations: [number, number][] = []

  constructor(readonly abi: SolverExports) {}

  allocate(bytes: number) {
    checkedProduct(bytes)
    const ptr = this.abi.wasm_alloc(bytes) >>> 0
    if (ptr === 0) throw new RangeError('WASM linear memory allocation failed')
    this.allocations.push([ptr, bytes])
    return ptr
  }

  upload(array: NumericBuffer) {
    const ptr = this.allocate(array.byteLength)
    new Uint8Array(this.abi.memory.buffer, ptr, array.byteLength)
      .set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength))
    return ptr
  }

  f64(ptr: number, length: number) {
    return new Float64Array(this.abi.memory.buffer, ptr, length)
  }

  u32(ptr: number, length: number) {
    return new Uint32Array(this.abi.memory.buffer, ptr, length)
  }

  dispose() {
    const allocations = this.allocations
    this.allocations = []
    try {
      for (const [ptr, bytes] of allocations) this.abi.wasm_dealloc(ptr, bytes)
    } catch {
      // The instance may already have trapped. Detached allocations are never retried.
    }
  }
}

let compilation: Promise<WebAssembly.Module> | undefined

async function compile() {
  if (typeof process !== 'undefined' && process.versions?.node && import.meta.url.startsWith('file:')) {
    const specifier = 'node:fs/promises'
    const { readFile } = await import(/* @vite-ignore */ specifier) as typeof import('node:fs/promises')
    const asset = wasmUrl.startsWith('file:') ? new URL(wasmUrl) : new URL(['..', 'wasm', 'topo_solver.wasm'].join('/'), import.meta.url)
    return WebAssembly.compile(await readFile(asset))
  }
  const response = await fetch(wasmUrl)
  if (!response.ok) throw new Error(`WASM request failed (${response.status})`)
  return WebAssembly.compile(await response.arrayBuffer())
}

/** Compile once per realm. Each backend instance owns independent linear memory. */
export async function loadWasmBackend3D(engine: SolverEngine3D = 'wasm') {
  if (engine === 'js') return undefined
  try {
    const module = await (compilation ??= compile())
    const instance = await WebAssembly.instantiate(module)
    const abi = instance.exports as unknown as SolverExports
    if (abi.wasm_simd_enabled() === 1) return new WasmBackend3D(abi, module)
  } catch {
    compilation = undefined
  }
  return undefined
}

/** Every input of one WASM solver construction in ABI layout. A helper thread
 * that replays it on its own instance builds a bit-identical solver. */
export type WasmSolverPlan3D = {
  count: number
  dofs: number
  width: number
  perBrick: number
  fixed: Uint8Array
  /** Per-element passive void mask (already expanded for structured Tet4). */
  passive?: Uint8Array
} & ({
  kind: 'structured'
  dims: [number, number, number]
  ke: Float64Array
  corners?: Uint8Array
  coarseKe: Float64Array
  levels: number
} | {
  kind: 'adaptive'
  nodes: Uint32Array
  templates: Int32Array
  packed: Float64Array
  templateCount: number
  transfer?: AdaptiveTransfer3D
})

function expandPassive(mask: Uint8Array, count: number, perBrick: number) {
  if (perBrick > 1 && mask.length === count / perBrick) {
    const expanded = new Uint8Array(count)
    for (let e = 0; e < mask.length; e++) expanded.fill(mask[e], e * perBrick, (e + 1) * perBrick)
    mask = expanded
  }
  requireLength(mask, count)
  return mask
}

export function structuredPlan3D(grid: Grid3D, fixed: Uint8Array, elementType: ElementType3D, matrices: readonly Float64Array[],
  nu: number, passiveVoid?: Uint8Array): WasmSolverPlan3D {
  const { nelx, nely, nelz } = grid
  if (elementType !== 'hex8' && elementType !== 'tet4') throw new RangeError('Expected a structured element type')
  const tet = elementType === 'tet4'
  const width = tet ? 12 : 24
  const count = checkedProduct(nelx, nely, nelz, tet ? 5 : 1)
  if (count === 0) throw new RangeError('Empty WASM grid')
  const nodeCount = checkedProduct(nelx + 1, nely + 1, nelz + 1)
  checkedProduct(nodeCount, 3, 8)
  checkedProduct(count, width / 3, 4)
  if (Math.min(nelx, nely, nelz) >= 4) {
    checkedProduct(nodeCount, tet ? 10 : 14, 9, 4)
  }
  requireLength(fixed, nodeCount * 3)
  if (passiveVoid && passiveVoid.length !== count) requireLength(passiveVoid, count / (tet ? 5 : 1))
  requireLength(matrices, tet ? 10 : 1)
  for (const matrix of matrices) requireLength(matrix, width * width)
  const ke = new Float64Array(matrices.length * width * width)
  matrices.forEach((matrix, i) => ke.set(matrix, i * width * width))
  const coarse = []
  let dims = [nelx, nely, nelz]
  while (Math.min(...dims) >= 4) {
    dims = dims.map(n => Math.floor(n / 2))
    coarse.push(h8Stiffness(1, nu, ...cellSize({ ...grid, nelx: dims[0], nely: dims[1], nelz: dims[2] })))
  }
  const coarseKe = new Float64Array(576 * coarse.length)
  coarse.forEach((matrix, i) => coarseKe.set(matrix, 576 * i))
  const perBrick = tet ? 5 : 1
  return { kind: 'structured', dims: [nelx, nely, nelz], fixed, ke, coarseKe, levels: coarse.length,
    ...(tet && { corners: Uint8Array.from(tetCorners.flat(2)) }), count, dofs: fixed.length, width, perBrick,
    ...(passiveVoid && { passive: expandPassive(passiveVoid, count, perBrick) }) }
}

export function adaptivePlan3D(fixed: Uint8Array, nodes: Uint32Array, templates: Int32Array, matrices: readonly Float64Array[],
  passiveVoid?: Uint8Array, transfer?: AdaptiveTransfer3D): WasmSolverPlan3D {
  const nodeCount = fixed.length / 3
  if (!Number.isInteger(nodeCount) || !nodeCount || !templates.length || !matrices.length) {
    throw new RangeError('Invalid adaptive WASM mesh dimensions')
  }
  checkedProduct(fixed.length, 8)
  checkedProduct(templates.length, 4, 4)
  checkedProduct(templates.length * 12 + nodeCount, 9, 8)
  checkedProduct(matrices.length, 16, 9, 8)
  requireLength(nodes, templates.length * 4)
  if (nodes.some(node => node >= nodeCount) || templates.some(template => template < 0 || template >= matrices.length)) {
    throw new RangeError('Adaptive WASM node or template index out of bounds')
  }
  for (const matrix of matrices) requireLength(matrix, 144)
  const packed = new Float64Array(78 * matrices.length)
  let k = 0
  for (const matrix of matrices) {
    for (let i = 0; i < 12; i++) for (let j = i; j < 12; j++) packed[k++] = matrix[12 * i + j]
  }
  const count = templates.length
  return { kind: 'adaptive', fixed, nodes, templates, packed, templateCount: matrices.length, transfer,
    count, dofs: fixed.length, width: 12, perBrick: 1, ...(passiveVoid && { passive: expandPassive(passiveVoid, count, 1) }) }
}

export class WasmBackend3D {
  /** Helper-thread pool for concurrent load cases, attached by `enableParallelSolves3D`. */
  pool?: SolverPool3D
  /** Map mirror-image load cases of exactly symmetric problems from their solved twin (Phase 18.6b). */
  mirrorLoadCases = false

  constructor(readonly abi: SolverExports, readonly module?: WebAssembly.Module) {}

  structured(grid: Grid3D, fixed: Uint8Array, elementType: ElementType3D, matrices: readonly Float64Array[], nu: number,
    passiveVoid?: Uint8Array) {
    return this.create(structuredPlan3D(grid, fixed, elementType, matrices, nu, passiveVoid))
  }

  adaptive(fixed: Uint8Array, nodes: Uint32Array, templates: Int32Array, matrices: readonly Float64Array[],
    passiveVoid?: Uint8Array, transfer?: AdaptiveTransfer3D) {
    return this.create(adaptivePlan3D(fixed, nodes, templates, matrices, passiveVoid, transfer))
  }

  /** Build a solver from a plan. `solverHelper3D` replays the same ABI calls on helper threads. */
  create(plan: WasmSolverPlan3D) {
    const stage = new WasmMemory3D(this.abi)
    try {
      const handle = plan.kind === 'structured'
        ? this.abi.solver_structured(...plan.dims, stage.upload(plan.fixed), stage.upload(plan.ke),
          plan.corners ? stage.upload(plan.corners) : 0, stage.upload(plan.coarseKe), plan.levels)
        : this.abi.solver_adaptive(plan.fixed.length, stage.upload(plan.fixed), plan.count,
          stage.upload(plan.nodes), stage.upload(plan.templates), stage.upload(plan.packed), plan.templateCount)
      const solver = new WasmSolver3D(this.abi, handle, plan.count, plan.dofs, plan.width, plan.perBrick, plan)
      try {
        const { transfer } = plan.kind === 'adaptive' ? plan : {}
        if (transfer && this.abi.solver_adaptive_coarse(handle, transfer.dofs, stage.upload(transfer.columns),
          stage.upload(transfer.weights)) !== 0) throw new RangeError('WASM solver rejected the adaptive coarse grid')
        if (plan.passive) solver.setPassiveVoid(plan.passive)
        return solver
      } catch (error) {
        solver.dispose()
        throw error
      }
    } finally {
      stage.dispose()
    }
  }
}

export class WasmSolver3D {
  private readonly addresses: number[]
  private readonly memory: WasmMemory3D
  private handle: number

  constructor(private readonly abi: SolverExports, handle: number, readonly count: number,
    private readonly dofs: number, readonly width: number, readonly perBrick: number,
    /** Construction inputs, replayed by helper threads. */
    readonly plan?: WasmSolverPlan3D) {
    if (!handle) throw new RangeError('WASM solver rejected its inputs')
    this.handle = handle
    this.memory = new WasmMemory3D(abi)
    this.addresses = Array.from({ length: 10 }, (_, field) => abi.solver_buffer(handle, field) >>> 0)
  }

  get modulus() { return this.memory.f64(this.addresses[0], this.count) }
  get force() { return this.memory.f64(this.addresses[1], this.dofs) }
  get displacements() { return this.memory.f64(this.addresses[2], this.dofs) }
  get gradient() { return this.memory.f64(this.addresses[3], this.count) }
  get elementEnergy() { return this.memory.f64(this.addresses[9], this.count) }
  get nodes() { return this.memory.u32(this.addresses[5], this.count * (this.width / 3)) }
  get templates() { return this.memory.u32(this.addresses[6], this.count) }

  get coloring() {
    return {
      starts: this.memory.u32(this.addresses[7], this.abi.solver_colors(this.handle) + 1),
      order: this.memory.u32(this.addresses[8], this.count / this.perBrick),
    }
  }

  /** Accept per-element masks, or per-brick masks for structured Tet4. */
  setPassiveVoid(mask: Uint8Array) {
    mask = expandPassive(mask, this.count, this.perBrick)
    const stage = new WasmMemory3D(this.abi)
    try {
      if (this.abi.solver_passive(this.handle, stage.upload(mask)) !== 0) throw new Error('WASM solver rejected the passive void mask')
    } finally {
      stage.dispose()
    }
  }

  get stats() {
    const pointer = this.abi.solver_stats_ex(this.handle) >>> 0
    // A stale or invalid handle yields a NULL pointer: report zeros instead of reading address 0.
    if (!pointer) return { mgLevels: 0, bytes: 0, coarsestDofs: 0, galerkin: false }
    const [mgLevels, bytes, coarsestDofs, scheme] = this.memory.f64(pointer, 4)
    return { mgLevels, bytes, coarsestDofs, galerkin: scheme === 1 }
  }

  prepare(density: Float64Array, material: SimpProblem3D['material'], penal: number) {
    requireLength(density, this.count)
    this.modulus.set(density)
    if (this.abi.solver_prepare(this.handle, material.E0, material.Emin, penal) !== 0) throw new Error('WASM solver prepare failed')
  }

  solve(force: Float64Array, displacements: Float64Array, tolerance: number, limit = 4000) {
    requireLength(force, this.dofs)
    requireLength(displacements, this.dofs)
    this.force.set(force)
    this.displacements.set(displacements)
    const converged = this.abi.solver_solve(this.handle, tolerance, limit) !== 0
    if (converged) displacements.set(this.displacements)
    const [iterations, relativeResidual, compliance] = this.memory.f64(this.addresses[4], 3)
    return { converged, iterations, relativeResidual, compliance }
  }

  dispose() {
    const handle = this.handle
    this.handle = 0
    if (!handle) return
    try {
      this.abi.solver_drop(handle)
    } catch {
      // Cleanup can trap on a failed instance. The handle is already detached.
    }
  }
}

/** Reuse WASM input/output storage for every forward and transpose pass. */
export class WasmFilter3D {
  private readonly memory: WasmMemory3D
  private readonly input: number
  private readonly output: number
  private readonly kernel: (input: number, output: number, transpose: number) => number

  constructor(backend: WasmBackend3D, private readonly count: number,
    initialize: (memory: WasmMemory3D) => WasmFilter3D['kernel']) {
    this.memory = new WasmMemory3D(backend.abi)
    try {
      this.input = this.memory.allocate(8 * count)
      this.output = this.memory.allocate(8 * count)
      this.kernel = initialize(this.memory)
    } catch (error) {
      this.memory.dispose()
      throw error
    }
  }

  apply(input: Float64Array, output: Float64Array, transpose: boolean) {
    requireLength(input, this.count)
    requireLength(output, this.count)
    this.memory.f64(this.input, this.count).set(input)
    if (this.kernel(this.input, this.output, Number(transpose)) !== 0) throw new Error('WASM filter rejected its inputs')
    output.set(this.memory.f64(this.output, this.count))
    return output
  }

  dispose() { this.memory.dispose() }
}
