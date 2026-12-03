import type { Material, PassiveMasks } from '../solver/types'
import type { AdaptiveMesh3D, AdaptiveOptions3D } from './adaptiveMesh3d'
import type { OverhangStatus3D } from './overhang3d'

export interface Grid3D {
  nelx: number
  nely: number
  nelz: number
  widthMm: number
  heightMm: number
  depthMm: number
}

export type ElementType3D = 'hex8' | 'tet4' | 'adaptiveTet4'

export const buildDirections3D = ['+Y', '-Y', '+X', '-X', '+Z', '-Z'] as const
export type BuildDirection3D = typeof buildDirections3D[number]

/** `xzDiag` is the 8-way square symmetry of the X-Z footprint (D4): both mirror planes plus
 * the x <-> z diagonal. It needs a square footprint and silently acts as `xz` otherwise. */
export const symmetries3D = ['none', 'x', 'y', 'z', 'xz', 'yz', 'xyz', 'xzDiag'] as const
export type Symmetry3D = typeof symmetries3D[number]

/** True when the grid is square in X and Z, so the x <-> z diagonal reflection is a lattice symmetry. */
export function squareFootprint3D({ nelx, nelz, widthMm, depthMm }: Pick<Grid3D, 'nelx' | 'nelz' | 'widthMm' | 'depthMm'>) {
  return nelx === nelz && Math.abs(widthMm - depthMm) <= 1e-6 * Math.max(widthMm, depthMm)
}

/** Whether the diagonal fold applies: `xzDiag` on a square footprint. Other grids fall back to `xz`. */
export function foldsXZDiagonal3D(grid: Pick<Grid3D, 'nelx' | 'nelz' | 'widthMm' | 'depthMm'>, symmetry?: Symmetry3D) {
  return symmetry === 'xzDiag' && squareFootprint3D(grid)
}

export interface SimpParams3D {
  /** Power applied to physical density in the stiffness interpolation. */
  penal: number
  /** Radius of the spherical cone in multiples of the shortest cell side. */
  rmin: number
  /** Physical volume fraction of the full domain, including passive cells. */
  volFrac: number
  /** Maximum change in a design variable per OC update. */
  moveLimit: number
  maxIter: number
  /** Maximum absolute design change at convergence. */
  changeTol: number
  heaviside?: boolean
  /** Maximum Heaviside steepness. Defaults to 8. */
  betaMax?: number
  /** Projection schedule. Defaults to fixed stages of 20 iterations. */
  continuation?: 'fixed' | 'adaptive'
  /** Initial stiffness exponent. Defaults to penal. */
  penalStart?: number
  /** Defaults to the strict residual schedule. */
  solveTolerance?: 'strict' | 'adaptive'
  /** Start on a coarse grid before transferring the design field. */
  sequencing?: { coarseGrid: [number, number, number]; iterations: number }
  /** Compute stress and copy displacements only for display frames. Defaults to false. */
  liteFrames?: boolean
  /** Optional local volume constraint for bone branching. */
  branching?: { radiusMm: number; alphaMax: number; p?: number }
  /** Optional von Mises stress constraint (Le et al. 2010). When set, the update
   * is MMA with the global volume, the optional branching constraint and this one. */
  stressConstraint?: StressConstraintParams3D
  symmetry?: Symmetry3D
  /** 45° additive-manufacturing overhang filter (Langelaar 2017) with this build direction. Structured Hex8 only. */
  overhang?: BuildDirection3D
  /** Preserve one layer of material at regional loads and supports. Defaults to true. */
  preserveBoundaryMaterial?: boolean
}

/** qp-relaxed, p-norm aggregated von Mises stress constraint `c σ_PN <= maxStressMPa`.
 * The relaxed element stress is ρ^q σ(E0, u_e) at every QM6 corner (Hex8) or the
 * constant-strain point (Tet4), over all load cases. Elements touching a support,
 * a nodal load or a directional restraint are excluded (their peaks are singular). */
export interface StressConstraintParams3D {
  /** Allowable von Mises stress in MPa, 1e-6 to 1e9. */
  maxStressMPa: number
  /** p-norm aggregation exponent, 1 to 64. Defaults to 8. */
  p?: number
  /** Stress relaxation exponent, 0 < q <= 1. Defaults to 0.5. */
  q?: number
  /** Compliance iterations before the constraint activates on a run started from scratch.
   * Defaults to half of `maxIter`, or earlier once the compliance warm-up has converged.
   * A run continued from a compliance design (`continuationState`) activates it at once. */
  warmupIterations?: number
}

/** Stress-constraint status of the design analyzed for a frame. */
export interface StressConstraintStatus3D {
  /** False during the compliance warm-up and while the constraint is unavailable (`coverage` 0). */
  active: boolean
  /** Aggregated interior elements of the analysis mesh. 0 means no element can be sampled,
   * so the constraint is unavailable and never satisfied. */
  coverage: number
  /** Measured largest relaxed stress ρ^q σ_vM over the aggregated samples, MPa. */
  peakMPa: number
  /** p-norm aggregate of the same samples, MPa. */
  pNormMPa: number
  limitMPa: number
  /** `coverage` > 0 and `peakMPa` within 1% of `limitMPa`. */
  satisfied: boolean
  /** Whether the MMA dual subproblem of this iteration converged. Present while active. */
  subproblemConverged?: boolean
}

export interface Support3D {
  node: number
  fixX: boolean
  fixY: boolean
  fixZ: boolean
  /** Additional homogeneous constraints n·u = 0 in global coordinates. */
  directions?: readonly Vector3D[]
}

export interface Force3D {
  node: number
  fx: number
  fy: number
  fz: number
}

export interface LoadCase3D {
  id: string
  forces: readonly Force3D[]
  loads?: readonly LoadRegion3D[]
}

export type Vector3D = readonly [number, number, number]
export type AnalyticalFeature3D = { role: 'solid' | 'void' } & (
  | { kind: 'cylinder'; axis: 'x' | 'y' | 'z'; center: Vector3D; radius: number; halfLength: number }
  | { kind: 'box'; min: Vector3D; max: Vector3D }
)
export type SelectionMode3D = 'face' | 'bore' | 'point'
export type Axis3D = 'x' | 'y' | 'z' | 'normal' | 'bore'

export type PointTarget3D = { kind: 'point'; center: Vector3D; radiusMm?: number }
export type FaceTarget3D = { kind: 'face'; center: Vector3D; normal: Vector3D; areaMm2: number; facets: Float64Array }
export type BoreTarget3D = {
  kind: 'bore'; center: Vector3D; axis: Vector3D; radiusMm: number; lengthMm: number; facets: Float64Array
}
/** Surface facets are packed as consecutive triples of XYZ vertices in model mm. */
export type BoundaryTarget3D = PointTarget3D | FaceTarget3D | BoreTarget3D

export type LoadRegion3D = { id: string } & (
  | { kind: 'force'; target: BoundaryTarget3D; vector: Vector3D }
  | { kind: 'torque'; target: BoundaryTarget3D; axis: Axis3D; momentNm: number }
  | { kind: 'pressure'; target: FaceTarget3D; pressureMPa: number }
  | { kind: 'bearing'; target: BoreTarget3D; vector: Vector3D }
  | { kind: 'gravity'; acceleration: Vector3D }
)

export type SupportRegion3D = { id: string } & (
  | { kind: 'fixed'; target: BoundaryTarget3D }
  | { kind: 'pin'; target: BoreTarget3D; restraint: 'radial' | 'xyz' }
  | { kind: 'roller'; target: BoundaryTarget3D; axis: Exclude<Axis3D, 'bore'> }
)

export type KeepInRegion3D = { id: string; number: number; target: BoundaryTarget3D }

export interface SimpProblem3D {
  elementType?: ElementType3D
  grid: Grid3D
  adaptive?: AdaptiveOptions3D
  mesh?: AdaptiveMesh3D
  material: Material
  params: SimpParams3D
  supports: readonly Support3D[]
  supportRegions?: readonly SupportRegion3D[]
  keepInRegions?: readonly KeepInRegion3D[]
  loadCases: readonly LoadCase3D[]
  /** One mask entry per brick. In Tet4 mode all five tetrahedra inherit it. */
  passive?: PassiveMasks
  analyticalFeatures?: readonly AnalyticalFeature3D[]
}

export interface Metrics3D {
  initialMass: number
  mass: number
  saved: number
  maxDeflection: number
  safetyFactor?: number
  p95SafetyFactor?: number
  interiorMaxVonMises?: number
  interiorSafetyFactor?: number
  peakNearBoundary?: boolean
}

export interface Snapshot3D {
  iteration: number
  density: Float64Array
  /** Empty on lite frames where stress was deferred. */
  vonMises: Float64Array
  /** Empty on lite frames where displacements were deferred. */
  displacements: Float64Array[]
  compliance: number
  volFrac: number
  change: number
  maxVonMises: number
  p95VonMises: number
  metrics: Metrics3D
  beta?: number
  done: boolean
  /** True when the convergence criteria were met (design change, projection schedule and constraints).
   * `done` with `converged` false means the iteration budget ran out, possibly with an unmet stress limit. */
  converged?: boolean
  /** Present when the stress constraint is set. A lite frame that does not enforce it (warm-up or
   * unavailable) defers the measurement to its display frame, like the stress field. */
  stressConstraint?: StressConstraintStatus3D
  overhang?: OverhangStatus3D
}

export const maxCellAspectRatio3D = 4

export type ProblemIssue3D = 'settings3dError' | 'aspectRatio3dError' | 'mask3dError' | 'support3dError' | 'load3dError'
  | 'forceMagnitude3dError' | 'componentSupport3dError' | 'attachment3dError' | 'volume3dError' | 'solve3dError' | 'adaptiveBudget3dError'
  | 'levelSetLoadPath3dError' | 'region3dError' | 'direction3dError' | 'coordinate3dError'

export class ProblemError3D extends Error {
  constructor(readonly code: ProblemIssue3D, readonly relativeResidual?: number) {
    super(relativeResidual === undefined ? code : `${code}: relative residual ${relativeResidual}`)
  }
}

export function elementCount(grid: Grid3D, elementType: ElementType3D = 'hex8') {
  return grid.nelx * grid.nely * grid.nelz * (elementType === 'tet4' ? 5 : 1)
}

export function nodeCount(grid: Grid3D) {
  return (grid.nelx + 1) * (grid.nely + 1) * (grid.nelz + 1)
}

export function elementIndex(grid: Grid3D, x: number, y: number, z: number) {
  return (z * grid.nely + y) * grid.nelx + x
}

export function nodeIndex3D(grid: Grid3D, x: number, y: number, z: number) {
  return (z * (grid.nely + 1) + y) * (grid.nelx + 1) + x
}

export function cellSize(grid: Grid3D): [number, number, number] {
  return [grid.widthMm / grid.nelx, grid.heightMm / grid.nely, grid.depthMm / grid.nelz]
}

export function nodePosition(grid: Grid3D, node: number): [number, number, number] {
  const nx = grid.nelx + 1
  const ny = grid.nely + 1
  const [hx, hy, hz] = cellSize(grid)
  return [(node % nx) * hx, (Math.floor(node / nx) % ny) * hy, Math.floor(node / (nx * ny)) * hz]
}
