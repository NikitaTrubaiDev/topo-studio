import { ProblemError3D } from './types3d'

const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))
const tolerance = 1e-8
// Linear plus unit quadratic slack cost. Slack keeps the subproblem feasible
// when the move bounds cannot recover a violated constraint in one step.
const slackCost = 100

interface Constraint3D {
  value: number
  gradient: Float64Array
  scale: number
}

interface DualPoint {
  value: number
  g1: number
  g2: number
  h11: number
  h12: number
  h22: number
}

/** Svanberg MMA for one or two constraints. Each variable represents one
 * free symmetry orbit. The caller scatters the orbit values and passive masks. */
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

  constructor(private readonly freeOrbits: Int32Array) {
    const n = freeOrbits.length
    this.previous = new Float64Array(n)
    this.older = new Float64Array(n)
    this.distance = new Float64Array(n)
    this.model = new Float64Array(10 * n)
  }

  reset() {
    this.history = this.y1 = this.y2 = 0
  }

  update(design: Float64Array, candidate: Float64Array, objective: Float64Array,
    first: Constraint3D, second: Constraint3D | undefined, move: number) {
    const { freeOrbits, previous, older, distance, model } = this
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
    const { older, previous, distance, model } = this
    for (let i = 0, k = 0; i < previous.length; i++, k += 10) {
      older[i] = previous[i]
      previous[i] = model[k]
      distance[i] = 0.5 * model[k + 1]
    }
    this.history++
    this.y1 = this.nextY1
    this.y2 = this.nextY2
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

