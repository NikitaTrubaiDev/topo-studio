import type { Analysis3D } from './simp3d'
import type { StressConstraintParams3D } from './types3d'
import { ProblemError3D } from './types3d'

/** Default p-norm exponent and qp-relaxation exponent (Le et al. 2010). */
export const defaultStressNorm3D = 8
export const defaultStressRelaxation3D = 0.5
/** Smoothing of sqrt(σ_vM² + ε²), relative to the stress limit. It keeps the
 * aggregate C¹ at zero stress and changes stresses near the limit by < 1e-12. */
export const stressSmoothing3D = 1e-6
/** Supported stress limits in MPa. Outside this range σ / σ_limit, 1 / σ_limit or ε² can leave the double range. */
export const stressLimitRange3D = [1e-6, 1e9] as const
/** Densities below this knee use the quadratic part of the zero-preserving relaxation. */
export const stressRelaxationKnee3D = 1e-3
/** Relative tolerance on the measured relaxed peak for stress feasibility. */
export const stressFeasibilityTolerance3D = 1e-2

/**
 * Zero-preserving qp relaxation η(ρ). Above the knee ρ0 it is exactly ρ^q. Below it, it is the
 * C¹ quadratic ρ0^q ((2 − q) t − (1 − q) t²) with t = ρ / ρ0, which is positive and increasing on
 * (0, ρ0], vanishes at 0 and has the finite slope η'(0) = (2 − q) ρ0^(q − 1). The right derivative at a
 * free zero therefore exists for every 0 < q <= 1 and p >= 1. Writes [η, η'] into `out`.
 */
export function stressRelaxation3D(rho: number, q: number, out: Float64Array | number[] = [0, 0]) {
  const knee = stressRelaxationKnee3D
  if (rho >= knee) {
    const eta = rho ** q
    out[0] = eta
    out[1] = q * eta / rho
  } else {
    const t = rho / knee, base = knee ** q
    out[0] = base * t * ((2 - q) - (1 - q) * t)
    out[1] = base / knee * ((2 - q) - 2 * (1 - q) * t)
  }
  return out
}

export interface StressEvaluation3D {
  /** Constraint value c σ_PN / σ_limit − 1. NaN when `coverage` is 0: the constraint is
   * unavailable and NaN never satisfies `value <= 0`. */
  value: number
  /** p-norm of the relaxed stresses over aggregated elements, points and load cases, MPa. */
  pNorm: number
  /** Largest relaxed stress η(ρ) σ_vM(E0) over the same samples, MPa. */
  maxStress: number
  /** Adaptive normalization c used in `value`. */
  normalization: number
  /** Aggregated elements on this mesh, independent of the density (geometric coverage). */
  coverage: number
}

/**
 * Stress constraint of Le, Norato, Bruns, Ha & Tortorelli (2010) for 3D SIMP.
 *
 * Relaxed stress: s̃ = η(ρ_e) · sqrt(σ_vM(σ0)² + ε²) with σ0 = E0 S_k u_e, where S_k is the
 * unit-modulus QM6 corner recovery (Hex8) or the constant-strain matrix (Tet4), and η is the
 * zero-preserving qp relaxation (`stressRelaxation3D`, exactly ρ^q above 1e-3).
 * Aggregate: σ_PN = (Σ s̃^p)^(1/p) over every evaluation point of every load case and
 * every non-void element not touching a support, nodal load or directional
 * restraint. It is evaluated max-normalized, so p = 8..64 cannot overflow.
 * Constraint: g = c σ_PN / σ_limit − 1 <= 0, where c is the adaptive normalization
 * (held constant within an iteration) that maps σ_PN onto the sampled maximum.
 * A mesh on which every element touches the boundary has no samples (`coverage` 0):
 * the constraint is then unavailable and its value is NaN, never satisfied.
 *
 * Sensitivity with K u_c = f_c(ρ): dg/dρ_e = ∂g/∂ρ_e + Σ_c λ_c^T (∂f_c/∂ρ_e − ∂K/∂ρ_e u_c),
 * with K λ_c = (∂g/∂u_c)^T solved on the already prepared operator. Self-weight
 * enters through ∂f_c/∂ρ_e. The result is the gradient with respect to the
 * physical (projected) density; the caller applies the projection, filter and
 * symmetry transposes. At ρ_e = 0 it is the right derivative.
 */
export class StressConstraint3D {
  readonly limit: number
  readonly p: number
  readonly q: number
  private readonly epsilon: number
  private readonly sigma = new Float64Array(6)
  private readonly dvm = new Float64Array(6)
  private readonly ue = new Float64Array(24)
  private readonly lambdaE = new Float64Array(24)
  private readonly relaxation = new Float64Array(2)
  private rhs?: Float64Array
  private adjoints: Float64Array[] = []
  /** Aggregated elements of the current analysis. */
  private mask?: Uint8Array
  private covered = 0

  constructor(params: StressConstraintParams3D, private readonly voidMask: Uint8Array) {
    this.limit = params.maxStressMPa
    this.p = params.p ?? defaultStressNorm3D
    this.q = params.q ?? defaultStressRelaxation3D
    this.epsilon = stressSmoothing3D * this.limit
    // Reject limits whose reciprocal, square or squared smoothing is not a normal double.
    if (!(this.limit > 0) || !Number.isFinite(1 / this.limit) || !Number.isFinite(this.limit * this.limit)
      || !(this.epsilon * this.epsilon >= 2.2250738585072014e-308)) throw new ProblemError3D('settings3dError')
  }

  private aggregated(analysis: Analysis3D) {
    if (this.mask?.length === analysis.vonMises.length) return this.mask
    const { nearBoundary, passiveVoid } = analysis
    const mask = this.mask = Uint8Array.from(analysis.vonMises, (_, e) =>
      Number(!this.voidMask[e] && !nearBoundary[e] && !passiveVoid?.[e]))
    this.covered = mask.reduce((sum, bit) => sum + bit, 0)
    return mask
  }

  /** Aggregated elements of `analysis` (geometric sample coverage, independent of the density). */
  coverage(analysis: Analysis3D) {
    this.aggregated(analysis)
    return this.covered
  }

  /** Relaxed stress at one sample. Fills `sigma` with the solid-modulus stress. */
  private sample(S: Float64Array, width: number, E0: number) {
    const { sigma, ue } = this
    for (let j = 0; j < 6; j++) {
      let value = 0
      for (let k = 0, row = j * width; k < width; k++) value += S[row + k] * ue[k]
      sigma[j] = E0 * value
    }
    const [xx, yy, zz, xy, yz, zx] = sigma
    const squared = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy * xy + yz * yz + zx * zx)
    return Math.sqrt(squared + this.epsilon * this.epsilon)
  }

  private gather(u: Float64Array, dofs: Int32Array, offset: number, width: number, out: Float64Array) {
    for (let k = 0; k < width; k++) out[k] = u[dofs[offset + k]]
  }

  /**
   * Evaluate the constraint on the displacements of the last `analysis.solve(density, penal, …)`.
   * With `gradient`, also write dg/dρ (physical density) using one adjoint solve per load case.
   * `normalization` defaults to the sampled max / σ_PN of this evaluation.
   */
  evaluate(analysis: Analysis3D, density: Float64Array, penal: number, gradient?: Float64Array,
    tolerance = 1e-6, normalization?: number): StressEvaluation3D {
    const { width, stressMatrices, matrices, displacements } = analysis
    const { E0, Emin } = analysis.problem.material
    const { p, q, ue, relaxation } = this
    const dofs = analysis.elementDofs, templates = analysis.templateIndex
    const mask = this.aggregated(analysis)
    const coverage = this.covered
    if (!coverage) {
      gradient?.fill(0)
      return { value: Number.NaN, pNorm: 0, maxStress: 0, normalization: normalization ?? 1, coverage }
    }
    // Single pass max-normalized sum: Σ (s̃ / scale)^p with a running maximum.
    // A zero density has η = 0 and contributes nothing.
    let scale = 0, sum = 0
    for (const u of displacements) {
      for (let e = 0, offset = 0; e < mask.length; e++, offset += width) {
        if (!mask[e] || !(density[e] > 0)) continue
        const eta = stressRelaxation3D(density[e], q, relaxation)[0]
        this.gather(u, dofs, offset, width, ue)
        for (const S of stressMatrices[templates[e]]) {
          const t = eta * this.sample(S, width, E0)
          if (t > scale) {
            sum = (scale > 0 ? sum * (scale / t) ** p : 0) + 1
            scale = t
          } else if (t > 0) sum += (t / scale) ** p
        }
      }
    }
    const pNorm = scale > 0 ? scale * sum ** (1 / p) : 0
    const c = normalization ?? (pNorm > 0 ? scale / pNorm : 1)
    if (!Number.isFinite(pNorm) || !(c > 0) || !Number.isFinite(c)) throw new ProblemError3D('solve3dError')
    const result = { value: c * pNorm / this.limit - 1, pNorm, maxStress: scale, normalization: c, coverage }
    if (!gradient) return result
    gradient.fill(0)
    // For p > 1 the p-norm is not differentiable at an all-zero relaxed field.
    if (!(pNorm > 0) && p > 1) return result

    const { sigma, dvm, lambdaE } = this
    const rhs = this.rhs?.length === displacements[0].length ? this.rhs : this.rhs = new Float64Array(displacements[0].length)
    if (this.adjoints.length !== displacements.length || this.adjoints[0]?.length !== rhs.length) {
      this.adjoints = displacements.map(u => new Float64Array(u.length))
    }
    const outer = c / this.limit
    const stiffness = penal * (E0 - Emin)
    const passiveVoid = analysis.passiveVoid
    for (let lc = 0; lc < displacements.length; lc++) {
      const u = displacements[lc]
      rhs.fill(0)
      for (let e = 0, offset = 0; e < mask.length; e++, offset += width) {
        const rho = density[e]
        // With p > 1 a zero density has zero weight, so skipping it is exact. With p = 1 its
        // right derivative η'(0) s is finite and nonzero.
        if (!mask[e] || !(rho > 0) && p > 1) continue
        stressRelaxation3D(rho, q, relaxation)
        const eta = relaxation[0], slope = relaxation[1]
        this.gather(u, dofs, offset, width, ue)
        for (const S of stressMatrices[templates[e]]) {
          const s = this.sample(S, width, E0)
          // dg/ds̃ = (c / σ_limit) (s̃ / σ_PN)^(p − 1), bounded by c / σ_limit.
          const weight = p === 1 ? outer : outer * (eta * s / pNorm) ** (p - 1)
          if (!(weight > 0)) continue
          gradient[e] += weight * slope * s
          // ∂s̃/∂u_e = η E0 S^T (∂σ_vM²/∂σ) / (2 s).
          const factor = weight * eta * E0 / (2 * s)
          if (factor === 0) continue
          const [xx, yy, zz, xy, yz, zx] = sigma
          dvm[0] = 2 * xx - yy - zz
          dvm[1] = 2 * yy - zz - xx
          dvm[2] = 2 * zz - xx - yy
          dvm[3] = 6 * xy
          dvm[4] = 6 * yz
          dvm[5] = 6 * zx
          for (let j = 0; j < 6; j++) {
            const a = factor * dvm[j]
            if (a === 0) continue
            for (let k = 0, row = j * width; k < width; k++) rhs[dofs[offset + k]] += a * S[row + k]
          }
        }
      }
      const lambda = this.adjoints[lc]
      analysis.solveRhs(rhs, lambda, tolerance)
      // λ^T (∂f/∂ρ_e − ∂K/∂ρ_e u) with ∂K/∂ρ_e = p (E0 − Emin) ρ^(p−1) K_e.
      for (let e = 0, offset = 0; e < mask.length; e++, offset += width) {
        if (passiveVoid?.[e]) continue
        const dE = stiffness * density[e] ** (penal - 1)
        if (!dE) continue
        this.gather(u, dofs, offset, width, ue)
        this.gather(lambda, dofs, offset, width, lambdaE)
        const Ke = matrices[templates[e]]
        let work = 0
        for (let j = 0; j < width; j++) {
          let Ku = 0
          for (let k = 0, row = j * width; k < width; k++) Ku += Ke[row + k] * ue[k]
          work += lambdaE[j] * Ku
        }
        gradient[e] -= dE * work
      }
      analysis.gravity?.addGradient(lc, gradient, lambda, 1)
    }
    for (let e = 0; e < gradient.length; e++) if (!Number.isFinite(gradient[e])) throw new ProblemError3D('solve3dError')
    return result
  }
}
