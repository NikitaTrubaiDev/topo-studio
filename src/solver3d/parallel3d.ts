import type { WasmBackend3D, WasmSolverPlan3D, WasmSolver3D } from './wasmBackend'

/**
 * Concurrent load cases on helper threads (Phase 18.6b).
 *
 * Every helper owns an independent WebAssembly instance of the same module. It replays the
 * main solver's construction plan, prepares the operator from the shared density and solves the
 * load cases it claims. A solve is a pure function of (density, force, warm start), so a helper
 * returns the bits the main instance would have produced. The caller reduces the per-case results
 * in load-case order, which keeps compliance and sensitivities bit-identical to the sequential loop.
 *
 * Data moves through SharedArrayBuffers and the main solver thread blocks in `Atomics.wait`, so
 * `Simp3D.step()` stays synchronous. Without SharedArrayBuffer, `Atomics.wait`, workers or cross-origin
 * isolation no pool is created and the sequential path runs unchanged.
 */

const CLAIM = 0
const DONE = 1
const CONTROL_WORDS = 2
/** Per-job stats: [status (1 converged, 0 not converged, -1 failed), iterations, relative residual, compliance]. */
const STATS = 4
/** Default upper bound of solver threads (main + helpers). Beyond it the solves are memory-bandwidth bound. */
export const defaultMaxSolverThreads3D = 8
/** Product default of `WasmBackend3D.mirrorLoadCases` (see loadSymmetry3d). */
export const defaultMirrorLoadCases3D = true
/** Share of the device memory that the main solver plus all helper instances may use. */
export const parallelMemoryShare3D = 0.5

type HelperMessage = { type: 'init'; module: WebAssembly.Module }
  | { type: 'session'; id: number; plan: WasmSolverPlan3D; shared: SharedArrayBuffer[] }
  | { type: 'run'; id: number; run: number; jobs: number; E0: number; Emin: number; penal: number; tolerance: number }
  | { type: 'drop'; id: number }

interface HelperPort {
  post(message: HelperMessage): void
  terminate(): void
  /** Listeners for helper replies and failures. */
  listeners: Set<(message: { type?: string }) => void>
}

/**
 * Helper thread body. It is serialized with `Function.prototype.toString`, so it must stay
 * self-contained: no imports, no outer bindings, no classes (bundlers may inject helpers for them).
 */
function solverHelper3D(port: { listen(handler: (message: HelperMessage) => void): void; post(message: unknown): void }) {
  type Exports = {
    memory: WebAssembly.Memory
    wasm_alloc(bytes: number): number
    wasm_dealloc(ptr: number, bytes: number): number
    solver_structured(nx: number, ny: number, nz: number, fixed: number, ke: number, corners: number, coarseKe: number, levels: number): number
    solver_adaptive(dofs: number, fixed: number, count: number, nodes: number, templates: number, packed: number, templateCount: number): number
    solver_adaptive_coarse(handle: number, dofs: number, columns: number, weights: number): number
    solver_passive(handle: number, mask: number): number
    solver_buffer(handle: number, field: number): number
    solver_prepare(handle: number, e0: number, emin: number, penal: number): number
    solver_solve(handle: number, tolerance: number, limit: number): number
  }
  type Built = { abi: Exports; handle: number; addresses: number[] }
  type Session = { plan: WasmSolverPlan3D; control: Int32Array; density: Float64Array; forces: Float64Array
    displacements: Float64Array; gradients: Float64Array; stats: Float64Array; built?: Built }
  let module: WebAssembly.Module | undefined
  const sessions = new Map<number, Session>()

  const build = (plan: WasmSolverPlan3D): Built => {
    const abi = new WebAssembly.Instance(module!, {}).exports as unknown as Exports
    const staged: [number, number][] = []
    const upload = (array: Uint8Array | Uint32Array | Int32Array | Float64Array) => {
      const ptr = abi.wasm_alloc(array.byteLength) >>> 0
      if (!ptr) throw new RangeError('WASM linear memory allocation failed')
      staged.push([ptr, array.byteLength])
      new Uint8Array(abi.memory.buffer, ptr, array.byteLength).set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength))
      return ptr
    }
    try {
      const handle = plan.kind === 'structured'
        ? abi.solver_structured(plan.dims[0], plan.dims[1], plan.dims[2], upload(plan.fixed), upload(plan.ke),
          plan.corners ? upload(plan.corners) : 0, upload(plan.coarseKe), plan.levels)
        : abi.solver_adaptive(plan.fixed.length, upload(plan.fixed), plan.count, upload(plan.nodes), upload(plan.templates),
          upload(plan.packed), plan.templateCount)
      if (!handle) throw new RangeError('WASM solver rejected its inputs')
      const transfer = plan.kind === 'adaptive' ? plan.transfer : undefined
      if (transfer && abi.solver_adaptive_coarse(handle, transfer.dofs, upload(transfer.columns), upload(transfer.weights)) !== 0) {
        throw new RangeError('WASM solver rejected the adaptive coarse grid')
      }
      if (plan.passive && abi.solver_passive(handle, upload(plan.passive)) !== 0) throw new RangeError('WASM solver rejected the passive mask')
      return { abi, handle, addresses: [0, 1, 2, 3, 4].map(field => abi.solver_buffer(handle, field) >>> 0) }
    } finally {
      for (const [ptr, bytes] of staged) abi.wasm_dealloc(ptr, bytes)
    }
  }

  const claim = (control: Int32Array, run: number, jobs: number) => {
    for (;;) {
      const word = Atomics.load(control, 0)
      if (word >>> 16 !== run || (word & 0xffff) >= jobs) return -1
      if (Atomics.compareExchange(control, 0, word, word + 1) === word) return word & 0xffff
    }
  }

  const run = (message: Extract<HelperMessage, { type: 'run' }>) => {
    const session = sessions.get(message.id)
    if (!session) return
    const { control, plan } = session
    const { count, dofs } = plan
    let prepared = false
    for (let job = claim(control, message.run, message.jobs); job >= 0; job = claim(control, message.run, message.jobs)) {
      try {
        const built = session.built ??= build(plan)
        const { abi, handle, addresses } = built
        // Linear memory can grow during a call. Views are created after every call.
        const view = (field: number, length: number) => new Float64Array(abi.memory.buffer, addresses[field], length)
        if (!prepared) {
          view(0, count).set(session.density)
          if (abi.solver_prepare(handle, message.E0, message.Emin, message.penal) !== 0) throw new Error('prepare failed')
          prepared = true
        }
        const displacement = session.displacements.subarray(job * dofs, (job + 1) * dofs)
        view(1, dofs).set(session.forces.subarray(job * dofs, (job + 1) * dofs))
        view(2, dofs).set(displacement)
        const converged = abi.solver_solve(handle, message.tolerance, 4000) !== 0
        if (converged) {
          displacement.set(view(2, dofs))
          session.gradients.set(view(3, count), job * count)
        }
        const [iterations, residual, compliance] = view(4, 3)
        session.stats.set([converged ? 1 : 0, iterations, residual, compliance], 4 * job)
      } catch {
        session.stats[4 * job] = -1
        // A trapped instance is discarded. The next run of this session rebuilds it.
        session.built = undefined
        prepared = false
      }
      Atomics.add(control, 1, 1)
      Atomics.notify(control, 1)
    }
  }

  port.listen(message => {
    switch (message.type) {
      case 'init':
        module = message.module
        port.post({ type: 'ready' })
        break
      case 'session': {
        const { id, plan, shared } = message
        const [control, density, forces, displacements, gradients, stats] = shared
        sessions.set(id, { plan, control: new Int32Array(control), density: new Float64Array(density),
          forces: new Float64Array(forces), displacements: new Float64Array(displacements),
          gradients: new Float64Array(gradients), stats: new Float64Array(stats) })
        break
      }
      case 'run':
        run(message)
        break
      case 'drop':
        sessions.delete(message.id)
        break
    }
  })
}

/** True where a pool can work: shared memory, blocking waits and worker threads. */
export function parallelSupported3D() {
  if (typeof SharedArrayBuffer !== 'function' || typeof Atomics !== 'object' || typeof Atomics.wait !== 'function') return false
  if (isNode()) return true
  const scope = globalThis as typeof globalThis & { crossOriginIsolated?: boolean; WorkerGlobalScope?: unknown }
  // Browsers expose SharedArrayBuffer only to cross-origin isolated pages, and only workers may block.
  return scope.crossOriginIsolated === true && typeof Worker === 'function' && typeof scope.WorkerGlobalScope !== 'undefined'
}

function isNode() {
  return typeof process !== 'undefined' && !!process.versions?.node
}

const helperSource = (adapter: string) => `"use strict";(${solverHelper3D.toString()})(${adapter});`

async function spawnHelpers(count: number): Promise<HelperPort[]> {
  if (isNode()) {
    const specifier = 'node:worker_threads'
    const { Worker: NodeWorker } = await import(/* @vite-ignore */ specifier) as typeof import('node:worker_threads')
    const source = helperSource(`(() => { const p = require('node:worker_threads').parentPort;
      return { listen: f => p.on('message', f), post: m => p.postMessage(m) } })()`)
    return Array.from({ length: count }, () => {
      const worker = new NodeWorker(source, { eval: true })
      const listeners: HelperPort['listeners'] = new Set()
      worker.on('message', message => listeners.forEach(listener => listener(message)))
      worker.on('error', () => listeners.forEach(listener => listener({ type: 'error' })))
      // After the listeners: adding a 'message' listener refs the worker again. Idle helpers never keep Node alive.
      worker.unref()
      return { post: message => worker.postMessage(message), terminate: () => void worker.terminate(), listeners }
    })
  }
  const url = URL.createObjectURL(new Blob([helperSource(`{ listen: f => { self.onmessage = e => f(e.data) }, post: m => self.postMessage(m) }`)],
    { type: 'text/javascript' }))
  try {
    return Array.from({ length: count }, () => {
      const worker = new Worker(url)
      const listeners: HelperPort['listeners'] = new Set()
      worker.onmessage = ({ data }) => listeners.forEach(listener => listener(data))
      worker.onerror = () => listeners.forEach(listener => listener({ type: 'error' }))
      return { post: message => worker.postMessage(message), terminate: () => worker.terminate(), listeners }
    })
  } finally {
    // Workers fetch their script during construction.
    setTimeout(() => URL.revokeObjectURL(url), 60_000)
  }
}

export type ParallelOptions3D = {
  /** Solver threads including the calling thread. Default: min(hardwareConcurrency - 1, 8). */
  threads?: number
  /** Bytes the main solver and all helper instances may use together. Default: half the device memory. */
  memoryBytes?: number
}

async function defaultMemoryBytes() {
  if (isNode()) {
    const specifier = 'node:os'
    const os = await import(/* @vite-ignore */ specifier) as typeof import('node:os')
    return os.totalmem() * parallelMemoryShare3D
  }
  const memory = (globalThis.navigator as Navigator & { deviceMemory?: number } | undefined)?.deviceMemory
  return (typeof memory === 'number' && memory > 0 ? memory : 4) * 2 ** 30 * parallelMemoryShare3D
}

function hardwareThreads() {
  const count = globalThis.navigator?.hardwareConcurrency
  return typeof count === 'number' && count > 0 ? count : 1
}

/** Bounded helper-thread pool. One per realm and module. */
export class SolverPool3D {
  private reserved = 0
  private nextSession = 1
  /** Set when a helper failed to answer in time. The pool then stays unused. */
  broken = false

  private constructor(private readonly helpers: HelperPort[], readonly memoryBytes: number) {}

  /** Helper threads, excluding the calling solver thread. */
  get size() { return this.broken ? 0 : this.helpers.length }

  static async create(module: WebAssembly.Module, options: ParallelOptions3D = {}) {
    if (!parallelSupported3D()) return undefined
    const threads = Math.floor(options.threads ?? Math.min(hardwareThreads() - 1, defaultMaxSolverThreads3D))
    if (!(threads >= 2)) return undefined
    const memoryBytes = options.memoryBytes ?? await defaultMemoryBytes()
    let helpers: HelperPort[] = []
    try {
      helpers = await spawnHelpers(threads - 1)
      const ready = await Promise.all(helpers.map(helper => new Promise<boolean>(resolve => {
        const timeout = setTimeout(() => resolve(false), 15_000)
        helper.listeners.add(({ type }) => {
          if (type === 'ready' || type === 'error') {
            clearTimeout(timeout)
            resolve(type === 'ready')
          }
        })
        helper.post({ type: 'init', module })
      })))
      if (!ready.every(Boolean)) throw new Error('A solver helper did not start')
      const pool = new SolverPool3D(helpers, memoryBytes)
      // A helper that dies later disables the pool before the next run.
      for (const helper of helpers) helper.listeners.add(({ type }) => { if (type === 'error') pool.broken = true })
      return pool
    } catch {
      helpers.forEach(helper => helper.terminate())
      return undefined
    }
  }

  /**
   * A session for one solver with `slots` shared load-case slots. Up to `concurrent - 1` helpers
   * join the caller. Each helper instance needs about `instanceBytes`; the main instance counts
   * against the same budget. Undefined when the budget or the pool allows no helper.
   */
  session(plan: WasmSolverPlan3D, slots: number, concurrent: number, instanceBytes: number) {
    if (this.broken || concurrent < 2 || slots < concurrent || slots > 0xffff || !(instanceBytes > 0)) return undefined
    const { count, dofs } = plan
    const sharedBytes = 8 * (count + slots * (2 * dofs + count + STATS))
    const available = this.memoryBytes - this.reserved - instanceBytes - sharedBytes
    const helpers = Math.min(this.helpers.length, concurrent - 1, Math.floor(available / instanceBytes))
    if (helpers < 1) return undefined
    const reservation = helpers * instanceBytes + sharedBytes
    this.reserved += reservation
    return new ParallelSession3D(this, this.helpers.slice(0, helpers), this.nextSession++, plan, slots, () => {
      this.reserved -= reservation
    })
  }

  /** Stop all helpers (tests and teardown). */
  terminate() {
    this.broken = true
    this.helpers.forEach(helper => helper.terminate())
  }
}

/** Shared buffers and run protocol of one solver's concurrent load cases. */
export class ParallelSession3D {
  readonly density: Float64Array
  private readonly control: Int32Array
  private readonly forces: Float64Array
  private readonly displacements: Float64Array
  private readonly gradients: Float64Array
  private readonly stats: Float64Array
  private run = 0
  /** Jobs of the current run, at most `slots`. */
  private jobs = 0
  private disposed = false

  constructor(private readonly pool: SolverPool3D, private readonly helpers: HelperPort[], private readonly id: number,
    readonly plan: WasmSolverPlan3D, readonly slots: number, private readonly release: () => void) {
    const { count, dofs } = plan
    const shared = [4 * CONTROL_WORDS, 8 * count, 8 * slots * dofs, 8 * slots * dofs, 8 * slots * count, 8 * STATS * slots]
      .map(bytes => new SharedArrayBuffer(bytes))
    this.control = new Int32Array(shared[0])
    this.density = new Float64Array(shared[1])
    this.forces = new Float64Array(shared[2])
    this.displacements = new Float64Array(shared[3])
    this.gradients = new Float64Array(shared[4])
    this.stats = new Float64Array(shared[5])
    for (const helper of helpers) helper.post({ type: 'session', id, plan, shared })
  }

  get helperCount() { return this.helpers.length }
  get usable() { return !this.disposed && !this.pool.broken }

  force(job: number) { return this.forces.subarray(job * this.plan.dofs, (job + 1) * this.plan.dofs) }
  displacement(job: number) { return this.displacements.subarray(job * this.plan.dofs, (job + 1) * this.plan.dofs) }
  gradient(job: number) { return this.gradients.subarray(job * this.plan.count, (job + 1) * this.plan.count) }

  /** Result of a finished job in `WasmSolver3D.solve` form. */
  result(job: number) {
    const [status, iterations, relativeResidual, compliance] = this.stats.subarray(STATS * job, STATS * job + STATS)
    return { converged: status === 1, iterations, relativeResidual, compliance }
  }

  /** Start a run of jobs 0..jobs-1. Density, forces and warm starts must already be in the shared buffers. */
  dispatch(jobs: number, E0: number, Emin: number, penal: number, tolerance: number) {
    if (!(jobs >= 1 && jobs <= this.slots)) throw new RangeError('Invalid parallel job count')
    this.jobs = jobs
    this.run = (this.run + 1) & 0x7fff
    this.stats.fill(0)
    Atomics.store(this.control, DONE, 0)
    Atomics.store(this.control, CLAIM, this.run << 16)
    // Only as many helpers as there are other jobs: an idle helper then never builds an instance.
    for (const helper of this.helpers.slice(0, jobs - 1)) {
      helper.post({ type: 'run', id: this.id, run: this.run, jobs, E0, Emin, penal, tolerance })
    }
  }

  private claim() {
    for (;;) {
      const word = Atomics.load(this.control, CLAIM)
      if (word >>> 16 !== this.run || (word & 0xffff) >= this.jobs) return -1
      if (Atomics.compareExchange(this.control, CLAIM, word, word + 1) === word) return word & 0xffff
    }
  }

  /**
   * Solve claimed jobs on the calling thread with its prepared solver, then wait for the helpers.
   * True when every job converged. False on any failure or timeout; the caller then repeats the
   * run sequentially, which reproduces the sequential path exactly because no caller-visible
   * state changed.
   */
  complete(solver: WasmSolver3D, tolerance: number) {
    const start = performance.now()
    for (let job = this.claim(); job >= 0; job = this.claim()) {
      try {
        const result = solver.solve(this.force(job), this.displacement(job), tolerance)
        if (result.converged) this.gradient(job).set(solver.gradient)
        this.stats.set([result.converged ? 1 : 0, result.iterations, result.relativeResidual, result.compliance], STATS * job)
      } catch {
        this.stats[STATS * job] = -1
      }
      Atomics.add(this.control, DONE, 1)
    }
    return this.wait(performance.now() - start)
  }

  /** Block until every job is done. A helper that died mid-job is only detected by the timeout. */
  wait(busyMs: number) {
    const deadline = performance.now() + Math.max(300_000, 50 * busyMs)
    for (let done = Atomics.load(this.control, DONE); done < this.jobs; done = Atomics.load(this.control, DONE)) {
      const remaining = deadline - performance.now()
      if (remaining <= 0) {
        this.pool.broken = true
        return false
      }
      Atomics.wait(this.control, DONE, done, Math.min(remaining, 1000))
    }
    for (let job = 0; job < this.jobs; job++) if (this.stats[STATS * job] !== 1) return false
    return true
  }

  dispose() {
    if (this.disposed) return
    this.disposed = true
    for (const helper of this.helpers) helper.post({ type: 'drop', id: this.id })
    this.release()
  }
}

const pools = new WeakMap<WebAssembly.Module, Promise<SolverPool3D | undefined>>()

/**
 * Attach the realm's helper pool to `backend` once it is ready. Sessions start on the next
 * analysis after that. Without support the backend stays sequential.
 */
export async function enableParallelSolves3D(backend: WasmBackend3D, options: ParallelOptions3D = {}) {
  const { module } = backend
  if (!module || !parallelSupported3D()) return undefined
  let pool = pools.get(module)
  if (!pool) pools.set(module, pool = SolverPool3D.create(module, options))
  const ready = await pool
  if (ready && !ready.broken) backend.pool = ready
  return backend.pool
}
