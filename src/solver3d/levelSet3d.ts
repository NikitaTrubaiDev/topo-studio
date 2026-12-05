import type { PassiveMasks } from '../solver/types'
import { bricksAtNode3D, rigidRank3D } from './design3d'
import { Analysis3D, validateProblem3D } from './simp3d'
import { cellSize, elementCount, ProblemError3D, type Grid3D, type SimpProblem3D, type Snapshot3D } from './types3d'
import type { WasmBackend3D } from './wasmBackend'

export interface LevelSetSettings3D {
  /** Diffusivity in units of the shortest cell side squared per iteration. */
  surfaceTension: number
}

export const defaultSurfaceTension3D = 0.24
export const levelSetRampIterations3D = 18

const transition = 0.16
const reaction = 0.55

/** Compact, continuously differentiable Heaviside with its midpoint at the zero set. */
function materialFraction(phi: number) {
  const t = Math.min(1, Math.max(0, (phi + transition) / (2 * transition)))
  return t * t * (3 - 2 * t)
}

export function initialLevelSet3D(grid: Grid3D, passive?: PassiveMasks) {
  return Float64Array.from({ length: elementCount(grid) }, (_, e) => passive?.void?.[e] ? -1 : 1)
}

/** Below the explicit diffusion CFL limit, evolve both the field and its
 * response to a spatially uniform multiplier. Passive cells are Dirichlet
 * data and outer faces have zero flux. Linearity makes volume bisection
 * independent of the number of diffusion substeps. */
class ReactionDiffusion3D {
  readonly neighbors: Int32Array
  private readonly weights: number[]
  private readonly timeSteps: number[]
  private base: Float64Array
  private response: Float64Array
  private nextBase: Float64Array
  private nextResponse: Float64Array

  constructor(grid: Grid3D, tau: number) {
    const { nelx: nx, nely: ny, nelz: nz } = grid
    const count = elementCount(grid), layer = nx * ny
    const pitch = cellSize(grid), shortest = Math.min(...pitch)
    const rates = pitch.map(h => tau * (shortest / h) ** 2)
    const maximumStep = Math.min(1, 0.225 / rates.reduce((sum, rate) => sum + rate, 0))
    const full = Math.floor(1 / maximumStep)
    this.timeSteps = Array.from({ length: full }, () => maximumStep)
    if (1 - full * maximumStep > 1e-12) this.timeSteps.push(1 - full * maximumStep)
    this.weights = rates
    this.base = new Float64Array(count)
    this.response = new Float64Array(count)
    this.nextBase = new Float64Array(count)
    this.nextResponse = new Float64Array(count)
    this.neighbors = new Int32Array(6 * count)
    for (let z = 0, e = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, e++) {
      const j = 6 * e
      this.neighbors[j] = x ? e - 1 : e
      this.neighbors[j + 1] = x + 1 < nx ? e + 1 : e
      this.neighbors[j + 2] = y ? e - nx : e
      this.neighbors[j + 3] = y + 1 < ny ? e + nx : e
      this.neighbors[j + 4] = z ? e - layer : e
      this.neighbors[j + 5] = z + 1 < nz ? e + layer : e
    }
  }

  evolve(phi: Float64Array, sensitivity: Float64Array, fixed: Int8Array, diffusionScale = 1) {
    this.base.set(phi)
    this.response.fill(0)
    const { neighbors, weights, timeSteps } = this
    for (const dt of timeSteps) {
      const step = reaction * dt
      const diffusionStep = dt * diffusionScale
      const wx = diffusionStep * weights[0], wy = diffusionStep * weights[1], wz = diffusionStep * weights[2]
      const center = 1 - 2 * (wx + wy + wz)
      const { base, response, nextBase, nextResponse } = this
      for (let e = 0, j = 0; e < phi.length; e++, j += 6) {
        if (fixed[e]) {
          nextBase[e] = fixed[e]
          nextResponse[e] = 0
          continue
        }
        const a = neighbors[j], b = neighbors[j + 1], c = neighbors[j + 2]
        const d = neighbors[j + 3], f = neighbors[j + 4], g = neighbors[j + 5]
        nextBase[e] = center * base[e] + wx * (base[a] + base[b]) + wy * (base[c] + base[d])
          + wz * (base[f] + base[g]) + step * sensitivity[e]
        nextResponse[e] = center * response[e] + wx * (response[a] + response[b]) + wy * (response[c] + response[d])
          + wz * (response[f] + response[g]) + step
      }
      this.base = nextBase
      this.nextBase = base
      this.response = nextResponse
      this.nextResponse = response
    }
    return { base: this.base, response: this.response }
  }
}

/** One reaction-free step, using the same anisotropic stencil as the optimizer. */
export function diffuseLevelSet3D(grid: Grid3D, phi: Float64Array, surfaceTension: number) {
  checkSurfaceTension(surfaceTension)
  return new ReactionDiffusion3D(grid, surfaceTension)
    .evolve(phi, new Float64Array(phi.length), new Int8Array(phi.length)).base
}

function checkSurfaceTension(value: number) {
  if (!Number.isFinite(value) || value < 0 || value > 2) throw new ProblemError3D('settings3dError')
}

export interface LevelSetSnapshot3D extends Snapshot3D {
  phi: Float64Array
  targetVolFrac: number
  lambda: number
}

/** Face connectivity excludes line and point contacts that can carry load in the numerical model. */
class SolidConnectivity3D {
  private readonly queue: Int32Array
  private readonly labels: Int32Array
  private readonly stock: Int32Array
  private readonly keep: Int32Array
  private readonly sizes: Int32Array
  private readonly roots: Int32Array
  private readonly attachments: Int32Array[] = []
  private readonly supports: { support: SimpProblem3D['supports'][number]; cells: Int32Array }[]

  constructor(private readonly problem: SimpProblem3D, private readonly neighbors: Int32Array,
    initial: Float64Array, forces: Float64Array[], supports: SimpProblem3D['supports']) {
    this.queue = new Int32Array(initial.length)
    this.labels = new Int32Array(initial.length)
    const stockCount = this.label(initial)
    this.stock = this.labels.slice()
    this.keep = new Int32Array(stockCount)
    this.sizes = new Int32Array(stockCount)
    this.roots = new Int32Array(stockCount)
    const cellsAt = (node: number) => Int32Array.from(bricksAtNode3D(problem.grid, node))
    for (let d = 0; d < forces[0].length; d += 3) {
      if (forces.some(f => f[d] || f[d + 1] || f[d + 2])) this.attachments.push(cellsAt(d / 3))
    }
    this.supports = supports.map(support => ({ support, cells: cellsAt(support.node) }))
  }

  /** Trace attachment paths through the previous solid phase. Prefer cells
   * near the proposed surface over cells the reaction is trying to remove. */
  attachmentPaths(previous: Float64Array, proposed: Float64Array, fixed: Int8Array,
    representatives: Int32Array, paths: Uint8Array) {
    const { stock, roots, neighbors } = this
    roots.fill(-1)
    const terminals: number[] = []
    const add = (e: number) => {
      terminals.push(e)
      const region = stock[e], root = roots[region]
      if (root < 0 || proposed[e] > proposed[root]) roots[region] = e
    }
    for (let e = 0; e < fixed.length; e++) if (fixed[e] > 0) add(e)
    const addAttachment = (cells: Int32Array) => {
      let best = -1
      for (const e of cells) if (previous[e] > 0 && (best < 0 || proposed[e] > proposed[best])) best = e
      if (best >= 0) add(best)
    }
    for (const cells of this.attachments) addAttachment(cells)
    const anchors: SimpProblem3D['supports'][number][] = []
    let rank = 0
    for (const { support, cells } of this.supports) {
      if (!cells.some(e => previous[e] > 0)) continue
      const nextRank = rigidRank3D(this.problem.grid, [...anchors, support])
      if (nextRank <= rank) continue
      anchors.push(support)
      addAttachment(cells)
      rank = nextRank
      if (rank === 6) break
    }

    const parent = new Int32Array(previous.length).fill(-1)
    const cost = new Int32Array(previous.length).fill(0x7fffffff)
    const buckets: number[][] = [[]]
    for (const root of roots) if (root >= 0) {
      cost[root] = 0
      parent[root] = root
      buckets[0].push(root)
    }
    for (let distance = 0; distance < buckets.length; distance++) {
      const bucket = buckets[distance]
      if (!bucket) continue
      for (const e of bucket) {
        if (cost[e] !== distance) continue
        for (let j = 6 * e; j < 6 * e + 6; j++) {
          const next = neighbors[j]
          if (previous[next] <= 0) continue
          const nextCost = distance + 1 + Math.ceil(12 * Math.max(0, -proposed[next]))
          if (nextCost >= cost[next]) continue
          cost[next] = nextCost
          parent[next] = e
          const nextBucket = buckets[nextCost] ??= []
          nextBucket.push(next)
        }
      }
    }
    for (let e of terminals) while (e >= 0 && !paths[e]) {
      paths[e] = 1
      if (parent[e] === e) break
      e = parent[e]
    }
    for (let e = 0; e < paths.length; e++) if (paths[e]) paths[representatives[e]] = 1
  }

  private label(phi: Float64Array, onComponent?: (start: number, label: number, size: number) => void) {
    const { labels, queue, neighbors } = this
    labels.fill(-1)
    let label = 0
    for (let e = 0; e < phi.length; e++) {
      if (phi[e] <= 0 || labels[e] >= 0) continue
      labels[e] = label
      queue[0] = e
      let end = 1
      for (let i = 0; i < end; i++) {
        const start = 6 * queue[i]
        for (let j = start; j < start + 6; j++) {
          const neighbor = neighbors[j]
          if (phi[neighbor] <= 0 || labels[neighbor] >= 0) continue
          labels[neighbor] = label
          queue[end++] = neighbor
        }
      }
      onComponent?.(e, label, end)
      label++
    }
    return label
  }

  /** Free islands are excluded from the next volume projection. Reject a trial
   * when a load or passive pad lies outside the main body of its stock region. */
  project(phi: Float64Array, fixed: Int8Array, paths: Uint8Array, representatives: Int32Array, excluded: Uint8Array) {
    const { stock, keep, sizes, labels } = this
    keep.fill(-1)
    sizes.fill(0)
    this.label(phi, (start, label, size) => {
      const region = stock[start]
      if (size > sizes[region]) {
        keep[region] = label
        sizes[region] = size
      }
    })
    for (let e = 0; e < phi.length; e++) if (paths[representatives[e]]) keep[stock[e]] = labels[e]
    const attached = (e: number) => labels[e] >= 0 && labels[e] === keep[stock[e]]
    for (let e = 0; e < phi.length; e++) if ((fixed[e] > 0 || paths[representatives[e]]) && !attached(e)) return 'reject'
    if (this.attachments.some(cells => !cells.some(attached))) return 'reject'
    const supports = this.supports.filter(({ cells }) => cells.some(attached)).map(({ support }) => support)
    if (rigidRank3D(this.problem.grid, supports) < 6) return 'reject'
    let pruned = false
    for (let e = 0; e < phi.length; e++) if (phi[e] > 0 && !attached(e)) {
      excluded[representatives[e]] = 1
      pruned = true
    }
    return pruned ? 'pruned' : 'connected'
  }
}

/** Yamada et al. (2010), doi:10.1016/j.cma.2010.05.013, discretized on Hex8
 * cell centers. Linear ersatz elasticity separates numerical stiffness in
 * voids from the physical material fraction used by the volume constraint. */
export class LevelSet3D {
  private readonly setup
  private readonly analysis: Analysis3D
  private readonly phi: Float64Array
  private readonly density: Float64Array
  private readonly candidate: Float64Array
  private readonly candidateDensity: Float64Array
  private readonly sensitivity: Float64Array
  private readonly minimum: Float64Array
  private readonly maximum: Float64Array
  private readonly excluded: Uint8Array
  private readonly paths: Uint8Array
  private readonly fixed: Int8Array
  private readonly orbitSizes: Uint8Array
  private readonly diffusion: ReactionDiffusion3D
  private readonly connectivity: SolidConnectivity3D
  private readonly solidCount: number
  private volume: number
  private solved?: ReturnType<Analysis3D['solve']>
  private iteration = 0

  constructor(readonly problem: SimpProblem3D, { surfaceTension }: LevelSetSettings3D = {
    surfaceTension: defaultSurfaceTension3D,
  }, backend?: WasmBackend3D, resume?: { phi: Float64Array; iteration: number }) {
    checkSurfaceTension(surfaceTension)
    if ((problem.elementType && problem.elementType !== 'hex8') || problem.material.Emin >= problem.material.E0) {
      throw new ProblemError3D('settings3dError')
    }
    this.setup = validateProblem3D(problem)
    this.analysis = new Analysis3D(problem, this.setup.fixed, this.setup.forces, backend,
      this.setup.directions, this.setup.gravity, undefined, { parallel: true, mirrorLoadCases: true })
    if (resume && (resume.phi.length !== elementCount(problem.grid) || !resume.phi.every(Number.isFinite) ||
      !Number.isSafeInteger(resume.iteration) || resume.iteration < 0)) throw new ProblemError3D('settings3dError')
    const stock = initialLevelSet3D(problem.grid, this.setup.brickMasks)
    this.phi = resume?.phi.slice() ?? stock
    this.iteration = resume?.iteration ?? 0
    this.density = this.phi.map(materialFraction)
    this.candidate = this.phi.slice()
    this.candidateDensity = this.density.slice()
    this.sensitivity = new Float64Array(this.phi.length)
    this.minimum = new Float64Array(this.phi.length)
    this.maximum = new Float64Array(this.phi.length)
    this.excluded = new Uint8Array(this.phi.length)
    this.paths = new Uint8Array(this.phi.length)
    this.fixed = Int8Array.from(this.setup.solid, (solid, e) => solid - this.setup.voidMask[e])
    this.solidCount = this.setup.solid.reduce((count, solid) => count + solid, 0)
    this.volume = resume ? this.density.reduce((sum, value) => sum + value, 0) : this.setup.allowed
    this.orbitSizes = new Uint8Array(this.phi.length)
    for (const rep of this.setup.representatives) this.orbitSizes[rep]++
    this.diffusion = new ReactionDiffusion3D(problem.grid, surfaceTension)
    this.connectivity = new SolidConnectivity3D(problem, this.diffusion.neighbors, stock, this.setup.forces, this.setup.supports)
  }

  resumeState() { return { phi: this.phi.slice(), iteration: this.iteration } }

  get engine() { return this.analysis.engine }
  get passiveMasks() { return this.setup.brickMasks }
  get volumeRange() { return [this.solidCount / this.phi.length, this.setup.allowed / this.phi.length] as const }

  setBackend(backend?: WasmBackend3D) { this.analysis.setBackend(backend) }
  initialPhi() { return initialLevelSet3D(this.problem.grid, this.passiveMasks) }
  initialDensity() { return this.initialPhi().map(materialFraction) }

  private solve(density: Float64Array) {
    // Use linear material interpolation in the reaction field. Analysis also
    // includes the derivative of the force when self-weight is present.
    return this.analysis.solve(density, 1, 1e-8)
  }

  private reactionField() {
    const { phi, density, sensitivity, fixed, orbitSizes } = this
    const { representatives } = this.setup
    const { E0, Emin } = this.problem.material
    sensitivity.fill(0)
    let mean = 0, count = 0
    for (let e = 0; e < phi.length; e++) {
      if (fixed[e]) continue
      const benefit = -this.analysis.gradient[e] / (E0 - Emin)
      // Dampen the artificial strain of ersatz voids while allowing regrowth.
      // A positive compliance derivative from self-weight favors removal.
      const value = Math.sign(benefit) * Math.sqrt(Math.abs(benefit) * (Emin / E0 + (1 - Emin / E0) * density[e]))
      sensitivity[representatives[e]] += value
      mean += Math.abs(value)
      count++
    }
    mean /= Math.max(1, count)
    for (let e = 0; e < phi.length; e++) if (representatives[e] === e && !fixed[e]) {
      const value = sensitivity[e] / orbitSizes[e]
      sensitivity[e] = value / Math.max(Number.MIN_VALUE, Math.abs(value) + mean)
    }
    for (let e = 0; e < phi.length; e++) sensitivity[e] = sensitivity[representatives[e]]
    return this.diffusion.evolve(phi, sensitivity, fixed)
  }

  private matchVolume({ base, response }: ReturnType<ReactionDiffusion3D['evolve']>, target: number,
    retention: number, damping: number, preserveShape: boolean) {
    const { phi, density, minimum, maximum, excluded, paths, fixed, orbitSizes, candidate, candidateDensity } = this
    const { representatives } = this.setup
    let low = Infinity, high = -Infinity, minVolume = this.solidCount, maxVolume = this.solidCount
    for (let e = 0; e < phi.length; e++) if (representatives[e] === e && !fixed[e]) {
      const center = phi[e] + damping * (base[e] - phi[e])
      low = Math.min(low, (center - 1) / response[e])
      high = Math.max(high, (center + 1) / response[e])
      const retained = excluded[e] ? 0 : density[e] * retention
      const floor = retained > 0 ? -2 * transition * Math.sin(Math.asin(1 - 2 * retained) / 3) : -1
      minimum[e] = paths[e] ? Math.max(0.035, floor)
        : preserveShape && phi[e] > 0 ? Math.max(Math.min(phi[e], 0.01), floor) : floor
      maximum[e] = excluded[e] ? -transition : preserveShape && phi[e] <= 0 ? 0 : 1
      minVolume += orbitSizes[e] * materialFraction(minimum[e])
      maxVolume += orbitSizes[e] * materialFraction(maximum[e])
    }
    const tolerance = phi.length * 1e-10
    if (target < minVolume - tolerance || target > maxVolume + tolerance) return
    const valueAt = (e: number, lambda: number) => fixed[e] || Math.min(maximum[e], Math.max(minimum[e],
      phi[e] + damping * (base[e] - phi[e]) - lambda * response[e]))
    let lambda = 0
    if (Number.isFinite(low)) for (let i = 0; i < 48; i++) {
      lambda = (low + high) / 2
      let volume = 0
      for (let e = 0; e < phi.length; e++) {
        if (representatives[e] === e) volume += orbitSizes[e] * materialFraction(valueAt(e, lambda))
      }
      if (Math.abs(volume - target) <= tolerance) break
      if (volume > target) low = lambda
      else high = lambda
    }
    let change = 0
    for (let e = 0; e < phi.length; e++) {
      const value = valueAt(representatives[e], lambda)
      change = Math.max(change, Math.abs(phi[e] - value))
      candidate[e] = value
      candidateDensity[e] = materialFraction(value)
    }
    return { change, lambda }
  }

  private tryEquilibrium(field: ReturnType<ReactionDiffusion3D['evolve']>, target: number,
    previousCompliance: number, allowance: number, relaxDiffusion = false) {
    const { phi, density } = this
    const ratio = this.volume > this.solidCount
      ? Math.min(1, Math.max(0, (target - this.solidCount) / (this.volume - this.solidCount))) : 1
    const removing = target < this.volume - phi.length * 1e-8
    const limit = previousCompliance * allowance / Math.max(ratio ** 2, 1e-12)
    const previousGradient = this.analysis.gradient.slice()
    let analyzed = false
    this.paths.fill(0)
    // Limit changes to the last accepted equilibrium and redistribute the
    // volume of discarded islands inside the same constrained solve.
    const attempt = (damping: number, retention: number, preserveShape = false, trialField = field) => {
      this.excluded.fill(0)
      for (let pass = 0; pass < 4; pass++) {
        const trial = this.matchVolume(trialField, target, retention, damping, preserveShape)
        if (!trial) return
        const connectivity = this.connectivity.project(this.candidate, this.fixed, this.paths, this.setup.representatives, this.excluded)
        if (connectivity === 'reject') return
        if (connectivity === 'pruned') continue
        let changeInWork = 0
        for (let e = 0; e < density.length; e++) changeInWork += (this.candidateDensity[e] - density[e]) * previousGradient[e]
        // For linear K and f, evaluating 2 fᵀu − uᵀKu at the old displacement
        // bounds the new compliance from below. Fixed loads also allow a
        // tighter Cauchy–Schwarz bound using the new stiffness alone.
        if (this.setup.gravity) {
          if (previousCompliance + changeInWork > (1 + 1e-6) * limit) return
        } else if (previousCompliance - changeInWork < (1 - 1e-6) * previousCompliance * (previousCompliance / limit)) return
        try {
          analyzed = true
          const next = this.solve(this.candidateDensity)
          if (next.compliance > limit) return
          this.solved = next
          return trial
        } catch (error) {
          if (!(error instanceof ProblemError3D) || error.code !== 'solve3dError') throw error
          return
        }
      }
    }
    let update = attempt(1, 0) ?? attempt(0.55, 0.68 * ratio) ?? attempt(0.25, 0.88 * ratio)
    if (!update && removing) {
      this.connectivity.attachmentPaths(phi, this.candidate, this.fixed, this.setup.representatives, this.paths)
      update = attempt(0.25, 0.68 * ratio) ?? attempt(0.10, 0.9 * ratio) ?? attempt(0.025, 0.97 * ratio)
        ?? attempt(0.025, 0.86 * ratio) ?? attempt(0, 0.9 * ratio) ?? attempt(0, 0.98 * ratio)
      this.paths.fill(0)
      update ??= attempt(0, ratio) ?? attempt(0, ratio, true) ?? attempt(0, 0.97 * ratio, true)
    } else if (!update) {
      // A diffusion-dominated step can soften a load path even at constant
      // volume. Reduce diffusion relative to the equilibrium reaction and
      // retry with the same compliance, volume and connectivity checks.
      let finalField = field
      if (relaxDiffusion) {
        for (const scale of [0.5, 0.25, 0]) {
          const relaxed = this.diffusion.evolve(phi, this.sensitivity, this.fixed, scale)
          update = attempt(0.55, 0.68, false, relaxed) ?? attempt(0.25, 0.88, false, relaxed)
          if (update) break
        }
        if (!update) finalField = this.diffusion.evolve(phi, this.sensitivity, this.fixed)
      }
      update ??= attempt(0.10, 0.94, false, finalField) ?? attempt(0.025, 0.98, false, finalField)
    }
    if (!update && analyzed) this.solved = this.solve(density)
    return update
  }

  step(): LevelSetSnapshot3D {
    const previous = this.solved ??= this.solve(this.density)
    const { params, grid, material } = this.problem
    const { phi, density } = this
    const progress = Math.min(1, (this.iteration + 1) / levelSetRampIterations3D)
    const initial = this.setup.allowed / phi.length
    const scheduled = (initial + (params.volFrac - initial) * (progress * (2 - progress))) * phi.length
    const field = this.reactionField()
    let target = Math.min(this.volume, scheduled)
    let update = this.tryEquilibrium(field, target, previous.compliance, 1.001, true)
    // Very narrow load paths can require several smaller reductions. Keep
    // following the scheduled target from the volume actually accepted.
    const removing = target < this.volume - phi.length * 1e-8
    if (!update && removing) {
      for (let retry = 0; retry < 4 && !update; retry++) {
        target = (target + this.volume) / 2
        update = this.tryEquilibrium(field, target, previous.compliance, 1.02)
      }
      if (!update) {
        target = this.volume
        update = this.tryEquilibrium(field, target, previous.compliance, 1.001)
      }
      if (!update) throw new ProblemError3D('levelSetLoadPath3dError')
    }
    if (update) {
      phi.set(this.candidate)
      density.set(this.candidateDensity)
    }
    const { change, lambda } = update ?? { change: 0, lambda: 0 }
    const targetVolFrac = target / phi.length
    this.iteration++
    const { compliance, maxDeflection } = this.solved ?? previous
    const { vonMises, displacements } = this.analysis
    let volume = 0, maxVonMises = 0
    const stress: number[] = []
    for (let e = 0; e < phi.length; e++) {
      volume += density[e]
      if (phi[e] <= 0) continue
      stress.push(vonMises[e])
      maxVonMises = Math.max(maxVonMises, vonMises[e])
    }
    stress.sort((a, b) => a - b)
    const p95VonMises = stress[Math.ceil(stress.length * 0.95) - 1] ?? 0
    const massPerCell = cellSize(grid).reduce((a, b) => a * b) * material.densityKgM3 * 1e-6
    const initialMass = this.setup.allowed * massPerCell
    const mass = volume * massPerCell
    this.volume = volume
    const reachedTarget = Math.abs(volume / phi.length - params.volFrac) <= 1e-8
    const done = this.iteration >= params.maxIter || (progress === 1 && reachedTarget && change <= params.changeTol)
    return { iteration: this.iteration, phi: phi.slice(), density: density.slice(), vonMises: vonMises.slice(),
      displacements: displacements.map(u => u.slice()), compliance, volFrac: volume / phi.length, targetVolFrac,
      change, lambda, maxVonMises, p95VonMises, done, metrics: {
        mass, initialMass, saved: 100 * (1 - mass / initialMass), maxDeflection,
        safetyFactor: maxVonMises > 0 ? material.yieldMPa / maxVonMises : undefined,
        p95SafetyFactor: p95VonMises > 0 ? material.yieldMPa / p95VonMises : undefined,
      } }
  }
}
