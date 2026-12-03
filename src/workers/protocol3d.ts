import type { Solved3D } from '../project/project3d'
import type { AdaptiveMesh3D } from '../solver3d/adaptiveMesh3d'
import type { PassiveMasks } from '../solver/types'
import type { elementSurface3D } from '../solver3d/mesh3d'
import type { Surface3D, creaseGeometry3D } from '../solver3d/surface3d'
import type { SurfaceValidity3D } from '../solver3d/surfaceValidation3d'
import type { ElementType3D, Grid3D, ProblemIssue3D, SimpProblem3D, Snapshot3D, StressConstraintParams3D } from '../solver3d/types3d'
import type { SolverEngine3D } from '../solver3d/wasmBackend'
import type { VerificationResult3D } from '../solver3d/verify3d'
import type { OverhangStatus3D } from '../solver3d/overhang3d'
import type { ImplicitField, ImplicitFieldInput, ImplicitSettings, Point3 } from '../solver3d/implicitSdf'
import type { ImplicitExportFormat, ImplicitExportResolution, prepareImplicitExport } from '../solver3d/implicitExport'
import type { LevelSetSettings3D, LevelSetSnapshot3D } from '../solver3d/levelSet3d'

export type TimedSnapshot3D = Snapshot3D & Partial<Pick<LevelSetSnapshot3D, 'phi' | 'targetVolFrac' | 'lambda'>> & {
  iterMs: number
  stage?: 'coarse' | 'fine'
  /** Active grid for sequenced progress frames. */
  grid?: Grid3D
}
export type WorkerCommand3D = { type: 'init'; problem: SimpProblem3D; levelSet?: LevelSetSettings3D }
  | { type: 'preview'; requestId: number; problem: SimpProblem3D; engine?: SolverEngine3D; levelSet?: LevelSetSettings3D }
  | { type: 'engine'; engine: SolverEngine3D }
  | { type: 'capture'; requestId: number }
  | { type: 'restore'; requestId: number; frame: Pick<Solved3D['frame'], 'density' | 'vonMises' | 'iteration' | 'done'>
      solver?: Solved3D['solver']; mesh?: AdaptiveMesh3D; runStress?: { maxStressMPa?: number }; phi?: Float64Array }
  | { type: 'start' | 'step'; display?: boolean }
  | { type: 'pause' | 'reset' }
  | { type: 'refine'; threshold?: number }
  | { type: 'verify'; requestId: number; threshold: number }
  /** Continue a paused or finished SIMP run in place from its current design with a new stress limit
   * (none: compliance only) and at least `extraIterations` (default 80) further iterations. Replies with a
   * status frame of the current design (`done: false`) and stays idle until 'start' or 'step'; a coarse sequencing stage, a level-set run or a running solve is rejected
   * as a recoverable `settings3dError`, so the UI restarts instead. */
  | { type: 'continue'; stressConstraint?: StressConstraintParams3D; extraIterations?: number }
export type WorkerEvent3D = { type: 'frame'; snapshot: TimedSnapshot3D }
  | Preview3D
  | { type: 'captured'; requestId: number; solver?: Solved3D['solver'] }
  | { type: 'restored'; requestId: number; engine: SolverEngine3D }
  | { type: 'engine'; engine: SolverEngine3D }
  | { type: 'refined'; mesh: AdaptiveMesh3D; snapshot: TimedSnapshot3D }
  | { type: 'verified'; requestId: number; result: VerificationResult3D }
  | { type: 'paused' } | { type: 'done' }
  | { type: 'error'; issue: WorkerIssue3D; relativeResidual?: number; recoverable?: boolean; requestId?: number }

type WorkerIssue3D = ProblemIssue3D | 'workerError'

export type Preview3D = {
  type: 'preview'
  requestId: number
  density: Float64Array
  phi?: Float64Array
  passive?: PassiveMasks
  mesh?: AdaptiveMesh3D
  overhang?: OverhangStatus3D
  issue?: WorkerIssue3D
}

export type SurfaceInput3D = {
  density: Float64Array
  grid: Grid3D
  threshold: number
  smoothing: number
  passive?: PassiveMasks
  mesh?: AdaptiveMesh3D
  elementType: ElementType3D
  cad?: boolean
}

export type SurfaceRequest3D = SurfaceInput3D & { requestId: number }
export type SurfaceEvent3D = { requestId: number } & (
  { type: 'surface'; surface: Surface3D; valid: SurfaceValidity3D; render?: ReturnType<typeof creaseGeometry3D> }
  | { type: 'error'; reason?: 'triangle-budget' }
)


export type FemRequest3D = Pick<SurfaceInput3D, 'grid' | 'density' | 'threshold' | 'elementType' | 'mesh'> & {
  type: 'fem'
  wireframe: boolean
  ghostThreshold?: number
}

export type FemGeometry3D = ReturnType<typeof elementSurface3D>
export type FemEvent3D = FemGeometry3D & { ghost?: FemGeometry3D }

export type ImplicitFieldRequest3D = { type: 'implicit-field'; input: ImplicitFieldInput }
export type ImplicitExportRequest3D = ({
  type: 'implicit-export'
  /** Serialize only these formats. Defaults to STL, OBJ and 3MF. */
  formats?: readonly ImplicitExportFormat[]
} | {
  type: 'implicit-mesh'
  sectionMax?: Point3
}) & {
  field: ImplicitField
  settings: ImplicitSettings
  resolution: ImplicitExportResolution
}
export type ImplicitWorkerEvent3D = { type: 'implicit-field'; field: ImplicitField }
  | { type: 'implicit-export'; result: ReturnType<typeof prepareImplicitExport> }
  | { type: 'implicit-mesh'; surface: Surface3D }
  | { type: 'error'; reason?: 'triangle-budget' }
