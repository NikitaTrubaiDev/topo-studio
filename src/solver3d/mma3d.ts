import { ProblemError3D } from './types3d'

const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))
const tolerance = 1e-8
const positive = (value: number) => Number.isFinite(value) && value > 0
// Linear plus unit quadratic slack cost. Slack keeps the subproblem feasible
// when the move bounds cannot recover a violated constraint in one step.
const slackCost = 100

export interface Constraint3D {
  value: number
  gradient: Float64Array
  scale: number
}

/** Most constraints the general dual solver accepts: global volume, local volume and stress. */
export const maxMmaConstraints3D = 3

/** Outcome of a general MMA dual solve. */
export interface MmaStatus3D {
  /** Largest projected dual gradient relative to the magnitude of its terms
   * (scale-aware KKT residual of the dual subproblem). */
  residual: number
  /** `residual` reached the dual tolerance. When false the candidate comes from the
   * best multipliers found and the caller must not treat the iteration as converged. */
  converged: boolean
}

/** Relative tolerance of the scale-aware dual KKT residual. */
const dualTolerance = 1e-8
/** Damped-Newton budget, consecutive capped steps that count as stalled, and coordinate-recovery sweeps. */
const newtonBudget = 60, stalledSteps = 3, recoverySweeps = 24

interface DualPoint {
  value: number
  g1: number
  g2: number
  h11: number
  h12: number
  h22: number
}

/** Svanberg MMA for one or two constraints. Each variable represents one
 * free symmetry orbit. The caller scatters the orbit values and passive masks.
 * `updateGeneral` accepts one to three constraints. Its dual is solved by a
 * projected damped-Newton active-set iteration with an exact cyclic
 * coordinate-ascent recovery, and it reports a scale-aware KKT status.
 * `update` keeps the original two-constraint path. */
export interface MmaResume3D {
  previous: Float64Array
  older: Float64Array
  distance: Float64Array
  history: number
  y1: number
  y2: number
  y: Float64Array
  constraints: number
}

export class Mma3D {
  private readonly previous: Float64Array
  private readonly older: Float64Array
  private readonly distance: Float64Array
  private readonly model: Float64Array
  private history = 0
  private offset1 = 0
  private offset2 = 0
  private y1 = 0
  private y2 = 0
  private nextY1 = 0
  private nextY2 = 0
  /** General model, stride 6 + 2m per orbit: x, span, lower, upper, p0, q0, then (p_j, q_j). */
  private general?: Float64Array
  private readonly offsets = new Float64Array(maxMmaConstraints3D)
  private readonly y = new Float64Array(maxMmaConstraints3D)
  private readonly nextY = new Float64Array(maxMmaConstraints3D)
  private readonly slope = new Float64Array(maxMmaConstraints3D)
  /** Constraint count of the last general update, or 0 after a legacy update. */
  private constraints = 0

  constructor(private readonly freeOrbits: Int32Array) {
    const n = freeOrbits.length
    this.previous = new Float64Array(n)
    this.older = new Float64Array(n)
    this.distance = new Float64Array(n)
    this.model = new Float64Array(10 * n)
  }

  resumeState(): MmaResume3D {
    return { previous: this.previous.slice(), older: this.older.slice(), distance: this.distance.slice(),
      history: this.history, y1: this.y1, y2: this.y2, y: this.y.slice(), constraints: this.constraints }
  }

  restore(state: MmaResume3D) {
    if ([state.previous, state.older, state.distance].some(values => values.length !== this.freeOrbits.length) ||
      state.y.length !== this.y.length || state.constraints < 0 || state.constraints > maxMmaConstraints3D) {
      throw new ProblemError3D('settings3dError')
    }
    this.previous.set(state.previous)
    this.older.set(state.older)
    this.distance.set(state.distance)
    this.history = state.history
    this.nextY1 = this.y1 = state.y1
    this.nextY2 = this.y2 = state.y2
    this.y.set(state.y)
    this.nextY.set(state.y)
    this.constraints = state.constraints
    // A compliance warm-up can accept before an MMA model has been evaluated.
    if (this.constraints) this.general = new Float64Array((6 + 2 * this.constraints) * this.freeOrbits.length)
  }

  reset() {
    this.history = this.y1 = this.y2 = 0
    this.y.fill(0)
  }

  update(design: Float64Array, candidate: Float64Array, objective: Float64Array,
    first: Constraint3D, second: Constraint3D | undefined, move: number) {
    const { freeOrbits, previous, older, distance, model } = this
    this.constraints = 0
    if (!freeOrbits.length) return
    let largest = 0
    for (const e of freeOrbits) largest = Math.max(largest, Math.abs(objective[e]))
    if (!Number.isFinite(largest)) throw new ProblemError3D('solve3dError')
    if (largest === 0) largest = 1
    let magnitude = 0
    for (const e of freeOrbits) magnitude += Math.abs(objective[e] / largest)
    magnitude = Math.max(1, magnitude)
    const regularization = 1e-5 / freeOrbits.length
    this.offset1 = first.value / first.scale
    this.offset2 = second ? second.value / second.scale : 0
    for (let i = 0, k = 0; i < freeOrbits.length; i++, k += 10) {
      const e = freeOrbits[i], x = design[e]
      const trend = (x - previous[i]) * (previous[i] - older[i])
      const factor = trend < 0 ? 0.7 : trend > 0 ? 1.2 : 1
      const d = this.history < 2 ? 0.5 : clamp(distance[i] * factor, 0.01, 10)
      const low = x - d, span = 2 * d
      model[k] = x
      model[k + 1] = span
      model[k + 2] = Math.max(0, x - move, low + 0.1 * span)
      model[k + 3] = Math.min(1, x + move, low + 0.9 * span)

      const df = (objective[e] / largest) / magnitude
      const dg1 = first.gradient[e] / first.scale
      const dg2 = second ? second.gradient[e] / second.scale : 0
      const r0 = 0.001 * Math.abs(df) + regularization
      const r1 = 0.001 * Math.abs(dg1) + regularization
      const r2 = second ? 0.001 * Math.abs(dg2) + regularization : 0
      const d2 = d * d
      model[k + 4] = (Math.max(df, 0) + r0) * d2
      model[k + 5] = (Math.max(-df, 0) + r0) * d2
      model[k + 6] = (Math.max(dg1, 0) + r1) * d2
      model[k + 7] = (Math.max(-dg1, 0) + r1) * d2
      model[k + 8] = (Math.max(dg2, 0) + r2) * d2
      model[k + 9] = (Math.max(-dg2, 0) + r2) * d2
      this.offset1 -= (model[k + 6] + model[k + 7]) / d
      this.offset2 -= (model[k + 8] + model[k + 9]) / d
    }
    this.solveDual(candidate, second !== undefined)
  }

  /** Commit the accepted model so a stricter reanalysis can repeat an update
   * without changing the asymptote history or dual warm start. */
  accept() {
    const { older, previous, distance } = this
    const general = this.constraints > 0
    const model = general ? this.general! : this.model
    const stride = general ? 6 + 2 * this.constraints : 10
    for (let i = 0, k = 0; i < previous.length; i++, k += stride) {
      older[i] = previous[i]
      previous[i] = model[k]
      distance[i] = 0.5 * model[k + 1]
    }
    this.history++
    this.y1 = this.nextY1
    this.y2 = this.nextY2
    if (general) this.y.set(this.nextY)
  }

  /** Dual multipliers of the last general update. */
  get multipliers() { return this.nextY.slice(0, this.constraints) }

  /** MMA update with one to three constraints g_j(x) <= 0. The convex model,
   * asymptote adaptation, move bounds and slack match `update`; only the dual
   * solve is general. Returns the dual KKT status. */
  updateGeneral(design: Float64Array, candidate: Float64Array, objective: Float64Array,
    constraints: readonly Constraint3D[], move: number): MmaStatus3D {
    const { freeOrbits, previous, older, distance, offsets } = this
    const m = constraints.length
    if (m < 1 || m > maxMmaConstraints3D) throw new ProblemError3D('settings3dError')
    // A different constraint set starts a fresh dual warm start.
    if (m !== this.constraints) this.y.fill(0)
    this.constraints = m
    if (!freeOrbits.length) {
      this.nextY.fill(0)
      return { residual: 0, converged: true }
    }
    const stride = 6 + 2 * m
    const model = this.general?.length === stride * freeOrbits.length ? this.general
      : this.general = new Float64Array(stride * freeOrbits.length)
    let largest = 0
    for (const e of freeOrbits) largest = Math.max(largest, Math.abs(objective[e]))
    if (!Number.isFinite(largest)) throw new ProblemError3D('solve3dError')
    for (const { value, scale, gradient } of constraints) {
      if (!Number.isFinite(value) || !positive(scale)) throw new ProblemError3D('solve3dError')
      for (const e of freeOrbits) if (!Number.isFinite(gradient[e])) throw new ProblemError3D('solve3dError')
    }
    if (largest === 0) largest = 1
    let magnitude = 0
    for (const e of freeOrbits) magnitude += Math.abs(objective[e] / largest)
    magnitude = Math.max(1, magnitude)
    const regularization = 1e-5 / freeOrbits.length
    for (let j = 0; j < m; j++) offsets[j] = constraints[j].value / constraints[j].scale
    for (let i = 0, k = 0; i < freeOrbits.length; i++, k += stride) {
      const e = freeOrbits[i], x = design[e]
      const trend = (x - previous[i]) * (previous[i] - older[i])
      const factor = trend < 0 ? 0.7 : trend > 0 ? 1.2 : 1
      const d = this.history < 2 ? 0.5 : clamp(distance[i] * factor, 0.01, 10)
      const low = x - d, span = 2 * d
      model[k] = x
      model[k + 1] = span
      model[k + 2] = Math.max(0, x - move, low + 0.1 * span)
      model[k + 3] = Math.min(1, x + move, low + 0.9 * span)
      const df = (objective[e] / largest) / magnitude
      const r0 = 0.001 * Math.abs(df) + regularization
      const d2 = d * d
      model[k + 4] = (Math.max(df, 0) + r0) * d2
      model[k + 5] = (Math.max(-df, 0) + r0) * d2
      for (let j = 0; j < m; j++) {
        const dg = constraints[j].gradient[e] / constraints[j].scale
        const r = 0.001 * Math.abs(dg) + regularization
        const p = model[k + 6 + 2 * j] = (Math.max(dg, 0) + r) * d2
        const q = model[k + 7 + 2 * j] = (Math.max(-dg, 0) + r) * d2
        offsets[j] -= (p + q) / d
      }
    }
    return this.solveGeneralDual(candidate, m, model, stride)
  }

  /** Dual value W(y), its gradient and its negated Hessian (PSD) for m
   * constraints. Writes the primal minimizer x(y) into `candidate` and, per
   * constraint, 1 plus the summed magnitude of the gradient's terms into `magnitude`. */
  private evaluateGeneral(y: Float64Array, m: number, model: Float64Array, stride: number, candidate: Float64Array,
    gradient: Float64Array, hessian: Float64Array, magnitude: Float64Array) {
    const { freeOrbits, offsets, slope } = this
    let value = 0
    hessian.fill(0)
    for (let j = 0; j < m; j++) {
      const s = Math.max(0, y[j] - slackCost)
      gradient[j] = offsets[j] - s
      magnitude[j] = 1 + Math.abs(offsets[j]) + s
      value += offsets[j] * y[j] - 0.5 * s * s
      hessian[j * m + j] = y[j] > slackCost ? 1 : 0
    }
    for (let i = 0, k = 0; i < freeOrbits.length; i++, k += stride) {
      const span = model[k + 1], L = model[k] - 0.5 * span
      let p = model[k + 4], q = model[k + 5]
      for (let j = 0; j < m; j++) {
        p += y[j] * model[k + 6 + 2 * j]
        q += y[j] * model[k + 7 + 2 * j]
      }
      const pRoot = Math.sqrt(p), qRoot = Math.sqrt(q)
      const x = candidate[freeOrbits[i]] = clamp(L + span * (qRoot / (pRoot + qRoot)), model[k + 2], model[k + 3])
      const u = 1 / (L + span - x), l = 1 / (x - L)
      const pu = p * u, ql = q * l
      value += pu + ql
      for (let j = 0; j < m; j++) {
        const term = model[k + 6 + 2 * j] * u + model[k + 7 + 2 * j] * l
        gradient[j] += term
        magnitude[j] += term
      }
      if (x > model[k + 2] && x < model[k + 3]) {
        const curvature = 2 * (pu * u * u + ql * l * l)
        for (let j = 0; j < m; j++) slope[j] = model[k + 6 + 2 * j] * u * u - model[k + 7 + 2 * j] * l * l
        for (let a = 0; a < m; a++) for (let b = 0; b <= a; b++) hessian[a * m + b] += slope[a] * (slope[b] / curvature)
      }
    }
    for (let a = 0; a < m; a++) for (let b = 0; b < a; b++) hessian[b * m + a] = hessian[a * m + b]
    return value
  }

  /** Maximize the concave dual over y >= 0. Each pass takes a projected
   * damped-Newton step on the free set (positive multipliers plus bound
   * multipliers with an inward gradient) and falls back to a diagonally scaled
   * projected gradient step. Every accepted step passes an Armijo test, so W
   * never decreases. When no step is accepted, when steps stall at the trust
   * cap (a nearly flat dual far from its optimum) or when the Newton budget is
   * exhausted, exact cyclic coordinate-ascent sweeps with a safeguarded bracketed
   * root finder recover the optimum. Stationarity is a projected KKT test relative
   * to the magnitude of each gradient's terms, so it is invariant to the scale of
   * the constraint values. */
  private solveGeneralDual(candidate: Float64Array, m: number, model: Float64Array, stride: number): MmaStatus3D {
    const y = Float64Array.from(this.y.subarray(0, m), value => Number.isFinite(value) && value > 0 ? value : 0)
    const trial = new Float64Array(m), step = new Float64Array(m)
    const gradient = new Float64Array(m), hessian = new Float64Array(m * m), magnitude = new Float64Array(m)
    const trialGradient = new Float64Array(m), trialHessian = new Float64Array(m * m), trialMagnitude = new Float64Array(m)
    const at = (point: Float64Array) => this.evaluateGeneral(point, m, model, stride, candidate, gradient, hessian, magnitude)
    const residual = () => {
      let worst = 0
      for (let j = 0; j < m; j++) {
        const projected = y[j] > 0 ? Math.abs(gradient[j]) : Math.max(0, gradient[j])
        worst = Math.max(worst, projected / magnitude[j])
      }
      return Number.isFinite(worst) ? worst : Infinity
    }
    const sweep = () => {
      for (let j = 0; j < m; j++) {
        y[j] = this.bracketScaled(y[j], v => {
          trial.set(y)
          trial[j] = v
          this.evaluateGeneral(trial, m, model, stride, candidate, trialGradient, trialHessian, trialMagnitude)
          return [trialGradient[j], trialHessian[j * m + j], trialMagnitude[j]]
        })
      }
      return at(y)
    }
    let value = at(y), stalled = 0, sweeps = 0
    for (let iteration = 0; iteration < newtonBudget && residual() > dualTolerance; iteration++) {
      if (stalled < stalledSteps) {
        const free: number[] = []
        for (let j = 0; j < m; j++) if (y[j] > 0 || gradient[j] > dualTolerance * magnitude[j]) free.push(j)
        let accepted = false, capped = false
        for (let attempt = 0; attempt < 2 && !accepted; attempt++) {
          step.fill(0)
          if (attempt > 0 || !solveSmallSpd(hessian, gradient, m, free, step)) {
            for (const j of free) step[j] = gradient[j] / Math.max(hessian[j * m + j], 1e-12)
          }
          let largest = 0
          for (const j of free) largest = Math.max(largest, Math.abs(step[j]))
          if (!(largest > 0 && Number.isFinite(largest))) break
          let size = 1
          for (let j = 0; j < m; j++) size += y[j]
          // Bound the first trial so a nearly flat dual cannot cause a large search.
          let fraction = Math.min(1, 2 * size / largest)
          const cap = fraction < 1
          for (let search = 0; search < 16; search++, fraction *= 0.5) {
            let ascent = 0
            for (let j = 0; j < m; j++) {
              trial[j] = Math.max(0, y[j] + fraction * step[j])
              ascent += gradient[j] * (trial[j] - y[j])
            }
            if (!(ascent > 0)) continue
            const next = this.evaluateGeneral(trial, m, model, stride, candidate, trialGradient, trialHessian, trialMagnitude)
            if (!(next + 1e-12 >= value + 1e-4 * ascent)) continue
            y.set(trial)
            gradient.set(trialGradient)
            hessian.set(trialHessian)
            magnitude.set(trialMagnitude)
            value = next
            accepted = true
            capped = cap && search === 0
            break
          }
        }
        if (accepted) {
          stalled = capped ? stalled + 1 : 0
          continue
        }
      }
      // No ascent step, or a run of steps stuck at the trust cap.
      stalled = 0
      sweeps++
      value = sweep()
    }
    // Recovery after the Newton budget: exact coordinate ascent until the KKT residual holds.
    while (residual() > dualTolerance && sweeps < recoverySweeps) {
      sweeps++
      value = sweep()
    }
    // Leave the candidate at the final multipliers.
    at(y)
    const worst = residual()
    this.nextY.fill(0)
    this.nextY.set(y)
    return { residual: worst, converged: worst <= dualTolerance }
  }

  /** Root of the nonincreasing dual derivative g(y) on y >= 0 by safeguarded Newton
   * steps inside a bracket. g(0) > 0 and the unit quadratic slack bound the root by
   * slackCost + g(0). `at` returns [g, -g', magnitude of g's terms]. */
  private bracketScaled(initial: number, at: (y: number) => readonly [number, number, number]) {
    if (initial > 0) {
      const [gradient, , size] = at(initial)
      if (Math.abs(gradient) <= dualTolerance * size) return initial
    }
    const [zero, zeroCurvature, zeroSize] = at(0)
    if (zero <= dualTolerance * zeroSize) return 0
    let low = 0, high = slackCost + zero
    if (!Number.isFinite(high)) return initial
    let y = initial > 0 && initial < high ? initial : Math.min(high, zero / zeroCurvature)
    if (!(y > 0)) y = high
    for (let i = 0; i < 200; i++) {
      const [gradient, curvature, size] = at(y)
      if (Math.abs(gradient) <= dualTolerance * size) return y
      if (gradient > 0) low = y
      else high = y
      const next = y + gradient / curvature
      y = next > low && next < high ? next : 0.5 * (low + high)
      if (!(y > low && y < high)) return gradient > 0 ? high : low
    }
    return y
  }

  private evaluate(y1: number, y2: number, candidate: Float64Array): DualPoint {
    const { model, freeOrbits } = this
    const s1 = Math.max(0, y1 - slackCost), s2 = Math.max(0, y2 - slackCost)
    let g1 = this.offset1 - s1, g2 = this.offset2 - s2
    let value = this.offset1 * y1 + this.offset2 * y2 - 0.5 * (s1 * s1 + s2 * s2)
    let h11 = y1 > slackCost ? 1 : 0, h22 = y2 > slackCost ? 1 : 0, h12 = 0
    for (let i = 0, k = 0; i < freeOrbits.length; i++, k += 10) {
      const span = model[k + 1], L = model[k] - 0.5 * span
      const p1 = model[k + 6], q1 = model[k + 7], p2 = model[k + 8], q2 = model[k + 9]
      const p = model[k + 4] + y1 * p1 + y2 * p2, q = model[k + 5] + y1 * q1 + y2 * q2
      const pRoot = Math.sqrt(p), qRoot = Math.sqrt(q)
      const unconstrained = L + span * (qRoot / (pRoot + qRoot))
      const x = candidate[freeOrbits[i]] = clamp(unconstrained, model[k + 2], model[k + 3])
      const u = 1 / (L + span - x), l = 1 / (x - L)
      const pu = p * u, ql = q * l
      value += pu + ql
      g1 += p1 * u + q1 * l
      g2 += p2 * u + q2 * l
      if (x > model[k + 2] && x < model[k + 3]) {
        const curvature = 2 * (pu * u * u + ql * l * l)
        const d1 = p1 * u * u - q1 * l * l
        const d2 = p2 * u * u - q2 * l * l
        h11 += d1 * (d1 / curvature)
        h12 += d1 * (d2 / curvature)
        h22 += d2 * (d2 / curvature)
      }
    }
    return { value, g1, g2, h11, h12, h22 }
  }

  private solveDual(candidate: Float64Array, two: boolean) {
    let y1 = this.y1, y2 = two ? this.y2 : 0
    let point = this.evaluate(y1, y2, candidate)
    for (let iteration = 0; iteration < 16; iteration++) {
      const { g1, g2, h11, h12, h22 } = point
      const active1 = y1 > 0 || g1 > tolerance
      const active2 = two && (y2 > 0 || g2 > tolerance)
      if ((!active1 || Math.abs(g1) <= tolerance) && (!active2 || Math.abs(g2) <= tolerance)) {
        this.nextY1 = y1
        this.nextY2 = y2
        return
      }
      if (!active1 || !active2) {
        // A nonbinding multiplier stays exactly zero. The bracketed scalar
        // solve crosses move-bound plateaus even when the Hessian is zero.
        if (active1) y1 = this.solveAxis(1, y1, 0, candidate)
        else y2 = this.solveAxis(2, y2, 0, candidate)
        point = this.evaluate(y1, y2, candidate)
        continue
      }
      const diagonal = Math.max(h11, h22, 1e-12) * 1e-8
      const a = h11 + diagonal, c = h22 + diagonal
      const det = a * c - h12 * h12
      let step1 = (c * g1 - h12 * g2) / det
      let step2 = (a * g2 - h12 * g1) / det
      if ((y1 === 0 && step1 < 0) || (y2 === 0 && step2 < 0)) {
        step1 = y1 === 0 && step1 < 0 ? 0 : g1 / a
        step2 = y2 === 0 && step2 < 0 ? 0 : g2 / c
      }
      // Bound the starting trial so a nearly flat dual cannot cause a large
      // search. Backtracking uses the actual projected step in the ascent test.
      let fraction = Math.min(1, 2 * (1 + y1 + y2) / Math.max(Math.abs(step1), Math.abs(step2)))
      let accepted = false
      for (let trial = 0; trial < 12; trial++, fraction *= 0.5) {
        const next1 = Math.max(0, y1 + fraction * step1)
        const next2 = Math.max(0, y2 + fraction * step2)
        const ascent = g1 * (next1 - y1) + g2 * (next2 - y2)
        if (ascent <= 0) continue
        const next = this.evaluate(next1, next2, candidate)
        if (next.value + 1e-12 < point.value + 1e-4 * ascent) continue
        y1 = next1
        y2 = next2
        point = next
        accepted = true
        break
      }
      if (!accepted) break
    }
    // Maximize over y2 at each y1, then bracket the resulting monotone
    // derivative in y1. This also handles dependent constraint gradients.
    const profile = (first: number) => {
      y2 = two ? this.solveAxis(2, y2, first, candidate) : 0
      return this.evaluate(first, y2, candidate)
    }
    y1 = this.bracket(y1, first => {
      const p = profile(first)
      const curvature = y2 > 0 && p.h22 > 0 ? p.h11 - p.h12 * (p.h12 / p.h22) : p.h11
      return [p.g1, curvature]
    })
    profile(y1)
    this.nextY1 = y1
    this.nextY2 = y2
  }

  private solveAxis(axis: 1 | 2, initial: number, fixed: number, candidate: Float64Array) {
    return this.bracket(initial, y => {
      const p = axis === 1 ? this.evaluate(y, fixed, candidate) : this.evaluate(fixed, y, candidate)
      return axis === 1 ? [p.g1, p.h11] : [p.g2, p.h22]
    })
  }

  private bracket(initial: number, at: (y: number) => readonly [number, number]) {
    if (initial > 0) {
      const [gradient] = at(initial)
      if (Math.abs(gradient) <= tolerance) return initial
    }
    const [zero, zeroCurvature] = at(0)
    if (zero <= tolerance) return 0
    let low = 0, high = Math.max(1, initial)
    // For y >= slackCost, the unit quadratic slack guarantees that
    // slackCost + g(0) is an upper bound on the root.
    high = Math.min(high, slackCost + zero)
    let y = initial > 0 && initial <= high ? initial : Math.min(high, zero / zeroCurvature)
    if (!(y > 0)) y = high
    for (let i = 0; i < 50; i++) {
      const [gradient, curvature] = at(y)
      if (Math.abs(gradient) <= tolerance) return y
      if (gradient > 0) {
        low = y
        if (y === high) high = Math.min(2 * high, slackCost + zero)
      } else high = y
      const next = y + gradient / curvature
      y = next > low && next < high ? next : (low + high) / 2
      if (y === low || y === high) return high
    }
    return y
  }
}


/** Solve (H_FF + δI) s_F = g_F on a free set of at most three indices by
 * Cholesky, with δ = 1e-8 max diag(H_FF). Returns false when the reduced
 * system is not numerically positive definite. */
function solveSmallSpd(hessian: Float64Array, gradient: Float64Array, m: number, free: readonly number[], step: Float64Array) {
  const n = free.length
  if (!n) return false
  let diagonal = 0
  for (const j of free) diagonal = Math.max(diagonal, hessian[j * m + j])
  if (!positive(diagonal)) return false
  const shift = diagonal * 1e-8
  const L = new Float64Array(n * n)
  for (let a = 0; a < n; a++) for (let b = 0; b <= a; b++) {
    let sum = hessian[free[a] * m + free[b]] + (a === b ? shift : 0)
    for (let c = 0; c < b; c++) sum -= L[a * n + c] * L[b * n + c]
    if (a === b) {
      if (!(sum > 0)) return false
      L[a * n + a] = Math.sqrt(sum)
    } else L[a * n + b] = sum / L[b * n + b]
  }
  const z = new Float64Array(n)
  for (let a = 0; a < n; a++) {
    let sum = gradient[free[a]]
    for (let c = 0; c < a; c++) sum -= L[a * n + c] * z[c]
    z[a] = sum / L[a * n + a]
  }
  for (let a = n - 1; a >= 0; a--) {
    let sum = z[a]
    for (let c = a + 1; c < n; c++) sum -= L[c * n + a] * z[c]
    z[a] = sum / L[a * n + a]
  }
  for (let a = 0; a < n; a++) {
    if (!Number.isFinite(z[a])) return false
    step[free[a]] = z[a]
  }
  return true
}
