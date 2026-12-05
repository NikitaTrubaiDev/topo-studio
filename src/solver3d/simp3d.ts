import { generateAdaptiveMesh3D } from './adaptiveMesh3d'
import { adaptiveTransfer3D } from './adaptiveCoarse3d'
import { adaptiveElementTemplates3D, preflightAdaptiveSolver3D, unstructuredSetup3D, UnstructuredConeFilter3D, UnstructuredStiffness3D } from './unstructuredTet4'
import { forceMagnitude3D, nodeTouchesMaterial3D, rigidComponents3D, rigidComponentsStable3D, rigidRank3D, validForceMagnitude3D } from './design3d'
import { elasticity3D, h8Corners, h8Qm6Template, incompatibleStrainDisplacementH8, strainDisplacementH8, vonMises3D } from './elementH8'
import { stressDisplacement } from '../solver/qm6'
import { visitActiveCells3D } from './mesh3d'
import { tet4Templates, tetCorners, tetVolumeFraction } from './elementT4'
import { DensityFilter3D, projectDensity3D, volumeThreshold3D } from './filter3d'
import { LocalVolume3D } from './localVolume3d'
import { OverhangFilter3D, overhangSymmetryConflict3D } from './overhang3d'
import { Mma3D, type Constraint3D, type MmaStatus3D } from './mma3d'
import { StressConstraint3D, stressFeasibilityTolerance3D, stressLimitRange3D, type StressEvaluation3D } from './stressConstraint3d'
import { assembleBoundaryRhs3D, compileBoundaryRegions3D, effectiveBrickMasks3D, gravityIntegration3D,
  type DirectionalConstraints3D, type GravityIntegration3D } from './loads3d'
import type { Stiffness3D } from './stiffness3d'
import { fixedDofs3D, Pcg3D } from './pcg3d'
import type { SolverEngine3D, WasmBackend3D, WasmSolver3D } from './wasmBackend'
import type { ParallelSession3D } from './parallel3d'
import { mirrorDisplacement3D, mirroredLoadCases3D, mirrorElements3D, symmetricField3D, type MirroredCase3D } from './loadSymmetry3d'
import {
  buildDirections3D, cellSize, elementCount, maxCellAspectRatio3D, nodeCount, nodeIndex3D, nodePosition, ProblemError3D, foldsXZDiagonal3D, symmetries3D,
  type SimpParams3D, type SimpProblem3D, type Snapshot3D, type StressConstraintParams3D, type StressConstraintStatus3D,
} from './types3d'

/** Brick corner after the x <-> z diagonal swap: corner bits 0 (x) and 2 (z) trade places. */
const swapCorners = (corner: number) => (corner & 2) | ((corner & 1) << 2) | ((corner >> 2) & 1)
const positive = (value: number) => Number.isFinite(value) && value > 0
const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))
/** Largest and smallest MMA move per stress-phase iteration. Like a trust region, the move shrinks
 * by 0.6 when the measured stress violation grew by more than 0.1% of the limit and otherwise
 * recovers by 1.15. */
export const stressMoveLimit3D = 0.05
const stressMoveFloor3D = 0.005
/** Measured relaxed peak within the feasibility tolerance of the limit, on a mesh with samples. */
const stressSatisfied = ({ coverage, maxStress }: StressEvaluation3D, limit: number) =>
  coverage > 0 && maxStress <= (1 + stressFeasibilityTolerance3D) * limit
function dot(a: Float64Array, b: Float64Array) {
  let value = 0
  for (let i = 0; i < a.length; i++) value += a[i] * b[i]
  return value
}

function validateComponentSupports(problem: SimpProblem3D, voidMask: Uint8Array, loaded: Uint8Array) {
  if (!voidMask.some(Boolean)) return false
  const { grid, supports } = problem
  const { nelx, nely, nelz } = grid
  const layer = nelx * nely
  const coords = (e: number) => [e % nelx, Math.floor(e / nelx) % nely, Math.floor(e / layer)]
  // A non-void brick is rigid, including its five face-connected Tet4s.
  const components = rigidComponents3D(voidMask, loaded.length, e => {
    const [x, y, z] = coords(e)
    return [x > 0 ? e - 1 : -1, x + 1 < nelx ? e + 1 : -1,
      y > 0 ? e - nelx : -1, y + 1 < nely ? e + nelx : -1,
      z > 0 ? e - layer : -1, z + 1 < nelz ? e + layer : -1]
  }, e => {
    const [x, y, z] = coords(e)
    return h8Corners.map(([dx, dy, dz]) => nodeIndex3D(grid, x + dx, y + dy, z + dz))
  })
  const scale = Math.max(grid.widthMm, grid.heightMm, grid.depthMm)
  const position = (node: number) => nodePosition(grid, node)
  if (rigidComponentsStable3D(components, supports, scale, position)) return true
  if (!rigidComponentsStable3D(components, supports, scale, position, loaded)) throw new ProblemError3D('componentSupport3dError')
  return false
}

export function validateProblem3D(problem: SimpProblem3D) {
  const { grid, params, material, passive, supports, loadCases, elementType = 'hex8' } = problem
  const { nelx, nely, nelz } = grid
  const count = elementCount(grid)
  if (!['hex8', 'tet4', 'adaptiveTet4'].includes(elementType) || ![nelx, nely, nelz, params.maxIter].every(value => Number.isSafeInteger(value) && value > 0)
    || ![grid.widthMm, grid.heightMm, grid.depthMm, material.E0, material.Emin, material.yieldMPa,
      material.densityKgM3, params.rmin, params.volFrac, params.moveLimit].every(positive)
    || !(material.nu > -1 && material.nu < 0.5) || material.Emin > material.E0
    || !(params.penal >= 1 && Number.isFinite(params.penal)) || !(params.changeTol >= 0 && params.changeTol < 1)
    || !(params.betaMax === undefined || params.betaMax >= 1 && params.betaMax <= 32)
    || !(params.penalStart === undefined || params.penalStart >= 1 && params.penalStart <= params.penal)
    || ![undefined, 'fixed', 'adaptive'].includes(params.continuation)
    || ![undefined, 'strict', 'adaptive'].includes(params.solveTolerance)
    || params.volFrac > 1 || params.moveLimit > 1 || !symmetries3D.includes(params.symmetry ?? 'none')) {
    throw new ProblemError3D('settings3dError')
  }
  const size = cellSize(grid)
  if (params.overhang !== undefined && (!buildDirections3D.includes(params.overhang) ||
    elementType !== 'hex8' || problem.mesh || overhangSymmetryConflict3D(params.overhang, params.symmetry, grid))) {
    throw new ProblemError3D('settings3dError')
  }
  const { branching } = params
  if (branching && (elementType === 'adaptiveTet4' || problem.mesh || !positive(branching.radiusMm) ||
    !positive(branching.alphaMax) || branching.alphaMax > 1 ||
    !(branching.p === undefined || Number.isFinite(branching.p) && branching.p >= 1))) {
    throw new ProblemError3D('settings3dError')
  }
  const { stressConstraint } = params
  if (stressConstraint && (!(stressConstraint.maxStressMPa >= stressLimitRange3D[0] && stressConstraint.maxStressMPa <= stressLimitRange3D[1])
    || !(stressConstraint.p === undefined || Number.isFinite(stressConstraint.p) && stressConstraint.p >= 1 && stressConstraint.p <= 64)
    || !(stressConstraint.q === undefined || stressConstraint.q > 0 && stressConstraint.q <= 1)
    || !(stressConstraint.warmupIterations === undefined
      || Number.isSafeInteger(stressConstraint.warmupIterations) && stressConstraint.warmupIterations >= 0))) {
    throw new ProblemError3D('settings3dError')
  }
  if (Math.max(...size) / Math.min(...size) > maxCellAspectRatio3D) throw new ProblemError3D('aspectRatio3dError')
  if ((passive?.void && passive.void.length !== count) || (passive?.solid && passive.solid.length !== count)) {
    throw new ProblemError3D('mask3dError')
  }
  const masks = effectiveBrickMasks3D(problem)
  const { representatives, solid, voidMask } = masks
  const mirrorX = params.symmetry?.includes('x'), mirrorY = params.symmetry?.includes('y'), mirrorZ = params.symmetry?.includes('z')
  const diagonal = foldsXZDiagonal3D(grid, params.symmetry)
  let solids = 0, allowed = 0
  const nodes = nodeCount(grid)
  for (let e = 0; e < count; e++) {
    solids += solid[e]
    allowed += 1 - voidMask[e]
  }
  const target = count * params.volFrac
  if (target < solids - 1e-9 || target > allowed + 1e-9) throw new ProblemError3D('volume3dError')
  const validNode = (node: number) => Number.isInteger(node) && node >= 0 && node < nodes
  for (const support of supports) {
    if (!validNode(support.node)) throw new ProblemError3D('support3dError')
    if ((support.fixX || support.fixY || support.fixZ || support.directions?.length) && !nodeTouchesMaterial3D(grid, support.node, voidMask)) {
      throw new ProblemError3D('attachment3dError')
    }
  }
  const ids = new Set<string>()
  for (const load of loadCases) {
    if (!load.id || ids.has(load.id)) throw new ProblemError3D('load3dError')
    ids.add(load.id)
    for (const { node, fx, fy, fz } of load.forces) {
      if (!validNode(node)) throw new ProblemError3D('load3dError')
      const magnitude = forceMagnitude3D({ fx, fy, fz })
      if (magnitude !== 0) {
        if (!validForceMagnitude3D(magnitude)) throw new ProblemError3D('forceMagnitude3dError')
        if (!nodeTouchesMaterial3D(grid, node, voidMask)) throw new ProblemError3D('attachment3dError')
      }
    }
  }
  if (elementType === 'adaptiveTet4') {
    if (problem.adaptive && ![1, 2].includes(problem.adaptive.maxLevel)) throw new ProblemError3D('settings3dError')
    return unstructuredSetup3D(problem, problem.mesh ?? generateAdaptiveMesh3D(problem), masks)
  }
  const regions = compileBoundaryRegions3D(problem)
  const restraints = [...supports, ...regions.supports]
  const fixed = fixedDofs3D(grid, restraints)
  if (rigidRank3D(grid, restraints) < 6) throw new ProblemError3D('support3dError')
  const cases = loadCases.map(({ forces }, i) => [...forces, ...regions.cases[i]])
  const setup = (elements: Uint8Array) => {
    const boundary = assembleBoundaryRhs3D(problem, fixed, restraints, cases, gravityIntegration3D(problem, elements),
      node => nodeTouchesMaterial3D(grid, node, voidMask))
    const voidEliminable = validateComponentSupports({ ...problem, supports: restraints }, voidMask, boundary.loaded)
    return { ...boundary, voidEliminable }
  }
  if (elementType === 'hex8') return { solid, voidMask, fixed, ...setup(voidMask), representatives, allowed, brickMasks: { solid, void: voidMask } }

  const tetSolid = new Uint8Array(5 * count), tetVoid = new Uint8Array(5 * count)
  const tetRepresentatives = new Int32Array(5 * count)
  // Across an odd number of cells the mirrored brick has the opposite subdivision
  // from the reflected one. Its overlapping tetrahedra must share a single value.
  const tieBrick = (mirrorX && nelx % 2 === 1) || (mirrorY && nely % 2 === 1) || (mirrorZ && nelz % 2 === 1)
  for (let z = 0, brick = 0; z < nelz; z++) for (let y = 0; y < nely; y++) for (let x = 0; x < nelx; x++, brick++) {
    const ry = mirrorY ? Math.min(y, nely - 1 - y) : y, mz = mirrorZ ? Math.min(z, nelz - 1 - z) : z
    const mx = mirrorX ? Math.min(x, nelx - 1 - x) : x
    const reflection = (x === mx ? 0 : 1) | (y === ry ? 0 : 2) | (z === mz ? 0 : 4)
    // The x <-> z diagonal swaps corner bits 0 and 2. It keeps (x + y + z) parity, so each
    // five-tetrahedron template maps onto itself and only the corner tetrahedra permute.
    const swapped = diagonal && mx > mz
    const [rx, rz] = swapped ? [mz, mx] : [mx, mz]
    const side = tetCorners[(x + y + z) & 1]
    const reflectedSide = tetCorners[(rx + ry + rz) & 1]
    for (let t = 0; t < 5; t++) {
      const e = 5 * brick + t
      let corner = t && !tieBrick ? side[t][0] ^ reflection : -1
      if (swapped && corner >= 0) corner = swapCorners(corner)
      let mirrored = corner < 0 ? 0 : reflectedSide.findIndex((nodes, i) => i > 0 && nodes[0] === corner)
      if (diagonal && mirrored && rx === rz) {
        // A brick on the diagonal maps onto itself, so the swap pairs its corner tetrahedra instead.
        const partner = swapCorners(reflectedSide[mirrored][0])
        mirrored = Math.min(mirrored, reflectedSide.findIndex((nodes, i) => i > 0 && nodes[0] === partner))
      }
      tetRepresentatives[e] = 5 * representatives[brick] + mirrored
      tetSolid[e] = solid[brick]
      tetVoid[e] = voidMask[brick]
    }
  }
  return { solid: tetSolid, voidMask: tetVoid, fixed, ...setup(tetVoid), representatives: tetRepresentatives, allowed,
    brickMasks: { solid, void: voidMask } }
}

/** Helper-thread sessions of analyses that were collected without `setBackend()`. */
const sessionCleanup = typeof FinalizationRegistry === 'function'
  ? new FinalizationRegistry<ParallelSession3D>(session => session.dispose()) : undefined

export type AnalysisOptions3D = {
  /** Solve load cases concurrently on the backend's helper pool when one is attached. */
  parallel?: boolean
  /** Map mirror-image load cases from their solved twin instead of solving them (see loadSymmetry3d). */
  mirrorLoadCases?: boolean
}

/** Same-grid engineering analysis. The PCG work vectors and displacements remain warm between calls. */
export class Analysis3D {
  private pcg?: Pcg3D<Stiffness3D | UnstructuredStiffness3D>
  private wasm?: WasmSolver3D
  private backend?: WasmBackend3D
  private session?: ParallelSession3D
  /** Load case whose force occupies each session slot (-1: none). */
  private sessionForces?: Int32Array
  /** Mirror pairing of the load cases; null when the problem has none. */
  private mirrorPlan?: (MirroredCase3D | undefined)[] | null
  /** Sensitivities of solved cases that mirrored cases map, kept across the sequential loop. */
  private readonly sourceGradients = new Map<number, Float64Array>()
  private mirrorScratch?: Float64Array
  private readonly mesh
  /** Element degrees of freedom: 24 for Hex8, 12 for Tet4. */
  readonly width: number
  /** Unit-modulus element stiffness templates. */
  readonly matrices: readonly Float64Array[]
  private readonly geometry?: ReturnType<typeof adaptiveElementTemplates3D>
  /** Unit-modulus 6 x width stress-displacement matrices per template and evaluation point. */
  readonly stressMatrices: readonly (readonly Float64Array[])[]
  private readonly stress = new Float64Array(6)
  private readonly elementDisplacement = new Float64Array(24)
  /** Elements touching a support, a nodal load or a directional restraint. */
  readonly nearBoundary: Uint8Array
  private readonly loadedNodes: Uint8Array
  private readonly displacementNodes: Uint8Array
  private readonly workingForce?: Float64Array
  private readonly hardFixed?: Uint8Array
  /** Eliminated void elements (modulus exactly 0), when void elimination is active. */
  readonly passiveVoid?: Uint8Array
  private adjointForce?: Float64Array
  private dofMap?: Int32Array
  private templateMap?: Int32Array
  private prepared?: { density: Float64Array; penal: number }
  readonly displacements: Float64Array[]
  readonly vonMises: Float64Array
  readonly gradient: Float64Array

  constructor(readonly problem: SimpProblem3D, private readonly fixed: Uint8Array, readonly forces: Float64Array[],
    backend?: WasmBackend3D, private readonly directions?: DirectionalConstraints3D, readonly gravity?: GravityIntegration3D,
    passiveVoid?: Uint8Array, private readonly options: AnalysisOptions3D = {}) {
    const size = cellSize(problem.grid)
    const { elementType = 'hex8' } = problem
    const mesh = elementType === 'adaptiveTet4' ? problem.mesh ?? generateAdaptiveMesh3D(problem) : undefined
    const { nu } = problem.material
    const hex = elementType === 'hex8' ? h8Qm6Template(1, nu, ...size) : undefined
    const templates = elementType === 'tet4' ? tet4Templates(1, nu, ...size) : []
    this.mesh = mesh
    this.width = elementType === 'hex8' ? 24 : 12
    this.geometry = mesh && adaptiveElementTemplates3D(mesh, nu)
    this.matrices = hex ? [hex.Ke] : this.geometry?.matrices ?? templates.map(t => t.Ke)
    const D = elasticity3D(1, nu)
    this.stressMatrices = hex ? [h8Corners.map(([x, y, z]) => {
      const corner = [2 * x - 1, 2 * y - 1, 2 * z - 1] as const
      return stressDisplacement(D, strainDisplacementH8(...size, ...corner),
        incompatibleStrainDisplacementH8(...size, ...corner), hex.recovery)
    })] : (this.geometry?.strains ?? templates.map(t => t.B)).map(B => [stressDisplacement(D, B)])
    this.backend = directions?.size ? undefined : backend
    if (gravity) this.workingForce = new Float64Array(fixed.length)
    this.displacements = forces.map(force => new Float64Array(force.length))
    this.loadedNodes = new Uint8Array(fixed.length / 3)
    for (const force of forces) for (let d = 0; d < force.length; d += 3) {
      if (force[d] || force[d + 1] || force[d + 2]) this.loadedNodes[d / 3] = 1
    }
    this.displacementNodes = this.loadedNodes.slice()
    this.vonMises = new Float64Array(mesh?.stats.elements ?? elementCount(problem.grid, elementType))
    this.gradient = new Float64Array(this.vonMises.length)
    this.nearBoundary = new Uint8Array(this.vonMises.length)
    const boundary = this.loadedNodes.map((loaded, n) =>
      Number(loaded || fixed[3 * n] || fixed[3 * n + 1] || fixed[3 * n + 2] || directions?.has(n)))
    if (passiveVoid) {
      this.passiveVoid = passiveVoid.length === this.vonMises.length ? passiveVoid
        : Uint8Array.from(this.vonMises, (_, e) => passiveVoid[Math.floor(e / 5)])
    }
    const live = new Uint8Array(boundary.length)
    visitActiveCells3D(problem.grid, elementType, this.passiveVoid ?? this.vonMises, 0.5, (nodes, _, corners, e) => {
      for (const c of corners) {
        const n = nodes[c]
        live[n] = 1
        if (boundary[n]) this.nearBoundary[e] = 1
      }
    }, false, mesh, true)
    if (this.passiveVoid) this.hardFixed = fixed.map((value, d) => live[Math.floor(d / 3)] ? value : 1)
  }

  get engine(): SolverEngine3D { return this.backend ? 'wasm' : 'js' }

  setBackend(backend?: WasmBackend3D) {
    if (this.directions?.size) return
    if (this.backend === backend) return
    const previous = this.wasm
    this.wasm = undefined
    this.dofMap = this.templateMap = undefined
    this.backend = backend
    this.releaseSession()
    previous?.dispose()
    if (backend) this.pcg = undefined
  }

  private releaseSession() {
    const session = this.session
    if (!session) return
    this.session = undefined
    sessionCleanup?.unregister(this)
    session.dispose()
  }

  /**
   * Start this solve's load cases on helper threads, before the caller prepares its own
   * operator. Undefined when no pool, budget or second load case is available.
   */
  private dispatch(wasm: WasmSolver3D, density: Float64Array, penal: number, tolerance: number, jobs: number[]) {
    if (!this.options.parallel || jobs.length < 2) return undefined
    try {
      return this.startSession(wasm, density, penal, tolerance, jobs)
    } catch {
      // For example an exhausted shared-memory allocation: stay sequential on this backend.
      this.releaseSession()
      return undefined
    }
  }

  private startSession(wasm: WasmSolver3D, density: Float64Array, penal: number, tolerance: number, jobs: number[]) {
    if (this.session && !this.session.usable) this.releaseSession()
    let session = this.session
    if (!session) {
      const pool = this.backend?.pool
      if (!pool?.size || !wasm.plan) return undefined
      // Owned bytes plus allocator and page-growth slack of a helper instance.
      session = pool.session(wasm.plan, this.forces.length, jobs.length, 1.25 * wasm.stats.bytes + 2 ** 22)
      if (!session) return undefined
      this.session = session
      this.sessionForces = new Int32Array(this.forces.length).fill(-1)
      sessionCleanup?.register(this, session, this)
    }
    const slots = this.sessionForces!
    session.density.set(density)
    const fixed = this.hardFixed ?? this.fixed
    jobs.forEach((c, job) => {
      if (this.gravity) {
        const force = session.force(job)
        force.set(this.forces[c])
        this.gravity.addForce(c, force, density)
        for (let d = 0; d < force.length; d++) if (fixed[d]) force[d] = 0
      } else if (slots[job] !== c) {
        session.force(job).set(this.forces[c])
        slots[job] = c
      }
      session.displacement(job).set(this.displacements[c])
    })
    const { E0, Emin } = this.problem.material
    session.dispatch(jobs.length, E0, Emin, penal, tolerance)
    return session
  }

  /** Mirrored cases of this density: a pairing applies only while the density is exactly invariant. */
  private activeMirrors(density: Float64Array) {
    const { elementType = 'hex8', grid } = this.problem
    if (!this.options.mirrorLoadCases || !this.backend?.mirrorLoadCases || this.gravity || this.mesh || elementType !== 'hex8') return undefined
    if (this.mirrorPlan === undefined) {
      this.mirrorPlan = mirroredLoadCases3D(grid, this.matrices[0], this.fixed, this.passiveVoid, this.forces) ?? null
    }
    if (!this.mirrorPlan) return undefined
    const checked = new Map<MirroredCase3D['symmetry'], boolean>()
    const active = this.mirrorPlan.map(mirror => {
      if (!mirror) return undefined
      let symmetric = checked.get(mirror.symmetry)
      if (symmetric === undefined) checked.set(mirror.symmetry, symmetric = symmetricField3D(mirror.symmetry, density))
      return symmetric ? mirror : undefined
    })
    return active.some(Boolean) ? active : undefined
  }

  solve(density: Float64Array, penal: number, tolerance: number, display = true) {
    this.prepared = { density, penal }
    if (this.backend) {
      try {
        const { grid, elementType = 'hex8', material } = this.problem
        const { fixed, mesh, geometry, matrices } = this
        const wasm = this.wasm ??= mesh && geometry
          ? this.backend.adaptive(fixed, mesh.tetrahedra, geometry.templateIndex, matrices, this.passiveVoid, adaptiveTransfer3D(mesh))
          : this.backend.structured(grid, fixed, elementType, matrices, material.nu, this.passiveVoid)
        const mirrors = this.activeMirrors(density)
        const jobs = this.forces.flatMap((_, c) => mirrors?.[c] ? [] : [c])
        const parallel = this.dispatch(wasm, density, penal, tolerance, jobs)
        wasm.prepare(density, material, penal)
        const result = this.analyze(density, penal, tolerance, wasm, undefined, parallel && { session: parallel, jobs }, mirrors)
        if (display) this.calculateStress()
        return result
      } catch {
        this.setBackend()
      }
    }
    const pcg = this.preparePcg(density, penal)
    const result = this.analyze(density, penal, tolerance, undefined, pcg)
    if (display) this.calculateStress()
    return result
  }

  private preparePcg(density: Float64Array, penal: number) {
    const { grid, elementType, material: { nu } } = this.problem
    const { matrices, mesh, geometry, hardFixed, passiveVoid } = this
    const fixed = hardFixed ?? this.fixed
    const pcg = this.pcg ??= new Pcg3D(grid, matrices[0], fixed,
      { nu: hardFixed ? undefined : nu, elementType,
        stiffness: mesh && new UnstructuredStiffness3D(mesh, nu, fixed, geometry), matrices, directions: this.directions })
    const { E0, Emin } = this.problem.material
    if (passiveVoid) {
      for (let e = 0; e < density.length; e++) {
        pcg.modulus[e] = passiveVoid[e] ? 0 : Emin + (E0 - Emin) * density[e] ** penal
      }
      pcg.stiffness.prepare(pcg.modulus)
    } else pcg.prepare(density, E0, Emin, penal)
    return pcg
  }

  /** Solve K out = rhs with the stiffness, preconditioner and constraints of
   * the last `solve`, without reassembly. Constrained entries of `rhs` are
   * ignored and `out` is the warm start. Used for adjoint solves. */
  solveRhs(rhs: Float64Array, out: Float64Array, tolerance: number) {
    const prepared = this.prepared
    if (!prepared || rhs.length !== this.fixed.length || out.length !== rhs.length) throw new ProblemError3D('solve3dError')
    const fixed = this.hardFixed ?? this.fixed
    const force = this.adjointForce ??= new Float64Array(rhs.length)
    let any = false
    for (let d = 0; d < rhs.length; d++) {
      force[d] = fixed[d] ? 0 : rhs[d]
      if (force[d] !== 0) any = true
    }
    if (!any) {
      out.fill(0)
      return { converged: true, iterations: 0, relativeResidual: 0 }
    }
    let result
    if (this.wasm) {
      // Same policy as the forward solve: a trap, a failed convergence or a nonfinite
      // result on WASM retries on the JS solver from a zero start.
      try {
        result = this.wasm.solve(force, out, tolerance)
        if (!result.converged || !out.every(Number.isFinite)) throw new ProblemError3D('solve3dError', result.relativeResidual)
      } catch {
        result = undefined
        out.fill(0)
        this.setBackend()
      }
    }
    result ??= (this.pcg ?? this.preparePcg(prepared.density, prepared.penal)).solve(force, out, tolerance)
    if (!result.converged || !out.every(Number.isFinite)) throw new ProblemError3D('solve3dError', result.relativeResidual)
    return result
  }

  /** Global DOF index of every element DOF, `width` per element. */
  get elementDofs(): Int32Array {
    if (this.dofMap) return this.dofMap
    const { wasm, pcg, width } = this
    if (pcg) return this.dofMap = Int32Array.from(pcg.dofs)
    const nodes = wasm?.nodes
    if (!nodes) throw new ProblemError3D('solve3dError')
    const map = new Int32Array(nodes.length * 3)
    for (let i = 0; i < nodes.length; i++) for (let a = 0; a < 3; a++) map[3 * i + a] = 3 * nodes[i] + a
    if (map.length !== width * this.vonMises.length) throw new ProblemError3D('solve3dError')
    return this.dofMap = map
  }

  /** Stiffness and stress template index of every element. */
  get templateIndex(): Int32Array {
    if (this.templateMap) return this.templateMap
    const templates = this.wasm?.templates ?? this.pcg?.stiffness.templateIndex
    if (!templates) throw new ProblemError3D('solve3dError')
    return this.templateMap = Int32Array.from(templates)
  }

  calculateStress() {
    const { stressMatrices, stress, elementDisplacement, vonMises, width, wasm, pcg } = this
    const nodes = wasm?.nodes, dofs = pcg?.dofs
    const templates = wasm?.templates ?? pcg?.stiffness.templateIndex
    const modulus = wasm?.modulus ?? pcg?.modulus
    if (!templates || !modulus || (!nodes && !dofs)) throw new ProblemError3D('solve3dError')
    const corners = width / 3
    vonMises.fill(0)
    for (const u of this.displacements) {
      for (let e = 0, offset = 0; e < modulus.length; e++, offset += width) {
        const E = modulus[e]
        if (E === 0) continue
        for (let j = 0; j < corners; j++) {
          const d = nodes ? 3 * nodes[e * corners + j] : dofs![offset + 3 * j]
          elementDisplacement[3 * j] = u[d]
          elementDisplacement[3 * j + 1] = u[d + 1]
          elementDisplacement[3 * j + 2] = u[d + 2]
        }
        const samples = stressMatrices[templates[e]]
        for (let s = 0; s < samples.length; s++) {
          const S = samples[s]
          for (let j = 0; j < 6; j++) {
            let value = 0
            for (let k = 0, row = j * width; k < width; k++) value += S[row + k] * elementDisplacement[k]
            stress[j] = E * value
          }
          vonMises[e] = Math.max(vonMises[e], vonMises3D(stress[0], stress[1], stress[2], stress[3], stress[4], stress[5]))
        }
      }
    }
    if (vonMises.some(value => !Number.isFinite(value))) throw new ProblemError3D('solve3dError')
  }

  stressSummary(density: Float64Array, voidMask: Uint8Array) {
    let maxVonMises = 0, peakNearBoundary = false
    let interiorMaxVonMises: number | undefined
    const sample: number[] = []
    for (let e = 0; e < this.vonMises.length; e++) {
      if (voidMask[e]) continue
      const stress = this.vonMises[e]
      if (stress > maxVonMises) peakNearBoundary = false
      maxVonMises = Math.max(maxVonMises, stress)
      if (!this.nearBoundary[e]) interiorMaxVonMises = Math.max(interiorMaxVonMises ?? 0, stress)
      else if (stress > 0 && stress === maxVonMises) peakNearBoundary = true
      if (density[e] > 0.2) sample.push(stress)
    }
    sample.sort((a, b) => a - b)
    const p95VonMises = sample[Math.ceil(sample.length * 0.95) - 1] ?? 0
    const { yieldMPa } = this.problem.material
    return { maxVonMises, p95VonMises, interiorMaxVonMises, peakNearBoundary,
      safetyFactor: maxVonMises > 0 ? yieldMPa / maxVonMises : undefined,
      p95SafetyFactor: p95VonMises > 0 ? yieldMPa / p95VonMises : undefined,
      interiorSafetyFactor: interiorMaxVonMises ? yieldMPa / interiorMaxVonMises : undefined }
  }

  private analyze(density: Float64Array, penal: number, tolerance: number, wasm?: WasmSolver3D,
    pcg?: Pcg3D<Stiffness3D | UnstructuredStiffness3D>, parallel?: { session: ParallelSession3D; jobs: number[] },
    mirrors?: (MirroredCase3D | undefined)[]) {
    const { gradient, displacementNodes, matrices, width } = this
    const { E0, Emin } = this.problem.material
    const dofs = pcg?.dofs, fixed = this.hardFixed ?? this.fixed
    const corners = width / 3
    displacementNodes.set(this.loadedNodes)
    {
      const nodes = wasm?.nodes
      for (let e = 0, offset = 0; e < density.length; e++, offset += width) {
        if (density[e] < 0.25) continue
        for (let j = 0; j < corners; j++) displacementNodes[nodes ? nodes[e * corners + j] : dofs![offset + 3 * j] / 3] = 1
      }
    }
    // Concurrent solves finish first. A failed run is repeated sequentially below: nothing
    // caller-visible changed, so the repetition matches the sequential path bit for bit.
    const solved = wasm && parallel?.session.complete(wasm, tolerance) ? parallel.session : undefined
    const job = parallel ? new Map(parallel.jobs.map((c, j) => [c, j])) : undefined
    // Solved cases that a mirrored case maps (sequential loop: their sensitivities must outlive the next solve).
    const sources = new Set(mirrors?.flatMap(mirror => mirror ? [mirror.source] : []))
    const results: ReturnType<WasmSolver3D['solve']>[] = []
    let compliance = 0, maxDeflection = 0, relativeResidual = 0, iterations = 0
    gradient.fill(0)
    for (let c = 0; c < this.forces.length; c++) {
      const force = this.workingForce ?? this.forces[c], u = this.displacements[c]
      const mirror = mirrors?.[c]
      if (this.gravity && !solved) {
        force.set(this.forces[c])
        this.gravity.addForce(c, force, density)
        for (let d = 0; d < force.length; d++) if (fixed[d]) force[d] = 0
      }
      let partial: Float64Array | undefined
      if (mirror) {
        mirrorDisplacement3D(mirror, this.displacements, u)
        const source = solved ? solved.gradient(job!.get(mirror.source)!) : this.sourceGradients.get(mirror.source)!
        partial = mirrorElements3D(mirror.symmetry, source, this.mirrorScratch ??= new Float64Array(gradient.length))
      } else if (solved) {
        u.set(solved.displacement(job!.get(c)!))
        partial = solved.gradient(job!.get(c)!)
      }
      const wasmResult = mirror ? results[mirror.source] : solved ? solved.result(job!.get(c)!) : wasm?.solve(force, u, tolerance)
      if (wasmResult) results[c] = wasmResult
      const result = wasmResult ?? pcg!.solve(force, u, tolerance)
      if (!result.converged) throw new ProblemError3D('solve3dError', result.relativeResidual)
      relativeResidual = Math.max(relativeResidual, result.relativeResidual)
      iterations = Math.max(iterations, result.iterations)
      // A solve can grow linear memory, invalidating every existing view.
      if (wasmResult) compliance += wasmResult.compliance
      for (let d = 0; d < u.length; d += 3) {
        if (!wasm) compliance += force[d] * u[d] + force[d + 1] * u[d + 1] + force[d + 2] * u[d + 2]
        if (displacementNodes[d / 3]) maxDeflection = Math.max(maxDeflection, Math.hypot(u[d], u[d + 1], u[d + 2]))
      }
      if (pcg) for (let e = 0, offset = 0; e < density.length; e++, offset += width) {
        if (pcg.modulus[e] === 0) continue
        const Ke = matrices[pcg.stiffness.templateIndex[e]]
        let energy = 0
        for (let j = 0; j < width; j++) {
          let Ku = 0
          for (let k = 0; k < width; k++) Ku += Ke[j * width + k] * u[dofs![offset + k]]
          energy += u[dofs![offset + j]] * Ku
        }
        gradient[e] -= penal * (E0 - Emin) * density[e] ** (penal - 1) * Math.max(0, energy)
      }
      if (wasm) {
        partial ??= wasm.gradient
        if (!solved && sources.has(c)) {
          const kept = this.sourceGradients.get(c) ?? new Float64Array(partial.length)
          this.sourceGradients.set(c, kept)
          kept.set(partial)
        }
        for (let e = 0; e < gradient.length; e++) gradient[e] += partial[e]
      }
      this.gravity?.addGradient(c, gradient, u)
    }
    if (!Number.isFinite(compliance) || !Number.isFinite(maxDeflection)) {
      throw new ProblemError3D('solve3dError')
    }
    return { compliance, maxDeflection, relativeResidual, iterations }
  }
}

export type ContinuationState3D = { design: Float64Array; iteration: number; beta?: number; eta?: number;
  stageIterations?: number; change?: number
  /** Same solver grid and density parameters, so the design can be resumed exactly. */
  preserveDesign?: boolean
  /** Iteration after which the stress constraint is active. Without it, a stress
   * run continued from this state activates the constraint at once. */
  stressStart?: number
  optimizer?: {
    mma?: ReturnType<Mma3D['resumeState']>
    stress?: { active: boolean; adaptiveStart: boolean; move: number; violation?: number; normalization?: number }
  }
}

export class Simp3D {
  private readonly setup
  private readonly filter: DensityFilter3D | UnstructuredConeFilter3D
  private readonly overhang?: OverhangFilter3D
  private readonly overhangBuffers?: {
    projected: Float64Array
    printed: Float64Array
    derivative: Float64Array
    adjoint: Float64Array
  }
  private analysis?: Analysis3D
  private backend?: WasmBackend3D
  private readonly design: Float64Array
  private readonly candidate: Float64Array
  private readonly physical: Float64Array
  private readonly scratch: Float64Array
  private readonly derivative: Float64Array
  private readonly dc: Float64Array
  private readonly dv: Float64Array
  private readonly volumes: Float64Array
  private readonly volumeWeights: Float64Array
  private readonly freeVolumes: Float64Array
  private readonly freeOrbits: Int32Array
  private readonly freeElements: Int32Array
  private readonly solidVolume: number
  private readonly correction?: { anchor: Float64Array; filtered: Float64Array }
  private readonly branching?: {
    local: LocalVolume3D
    mma: Mma3D
    gradient: Float64Array
    filtered: Float64Array
    lower: Float64Array
    feasible: boolean
  }
  /** MMA shared by the branching and stress paths. */
  private readonly mma?: Mma3D
  private readonly stress?: {
    constraint: StressConstraint3D
    gradient: Float64Array
    filtered: Float64Array
    lower: Float64Array
    projection: Float64Array
    /** Adaptive normalization c, updated once per accepted stress-phase iteration. */
    normalization?: number
    /** Evaluation of the last analyzed design: with gradient while active, otherwise a measurement. */
    last?: StressEvaluation3D
    feasible: boolean
    /** Constraint enforced in the current iteration. */
    active: boolean
    /** Aggregated interior elements of the analysis mesh. */
    coverage?: number
    /** Dual status of this iteration's MMA subproblem. */
    subproblem?: MmaStatus3D
    /** Activation defaults to half the budget and may start once the compliance warm-up converges. */
    adaptiveStart: boolean
    /** Committed stress-phase move and the measured violation max(0, peak / limit − 1) it follows. */
    move: number
    violation?: number
    /** Move and violation of the current iteration, committed when the iteration is accepted. */
    pending?: { move: number; violation: number }
  }
  /** Iteration after which the stress constraint is active. */
  private stressStart = 0
  /** Isolated analysis for `stressConstraintAt`, so a probe never disturbs a pending frame. */
  private probe?: { analysis: Analysis3D; constraint: StressConstraint3D }
  private complianceProbe?: Analysis3D
  private penal = 0
  private tolerance = 1e-6
  private readonly totalVolume: number
  private minimumVolume = 0
  private maximumPrintedVolume?: number
  private readonly orbitVolume?: Float64Array
  private readonly orbitValues?: Float64Array
  private beta: number
  private eta = 0.5
  private stageIterations = 0
  private lastChange = Infinity
  private iteration = 0
  private liteSnapshot?: Snapshot3D
  private liteStressReady = false
  /** The pending lite frame still needs its warm-up stress measurement. */
  private liteStressStatus = false

  readonly problem: SimpProblem3D

  private readonly estimatedAdaptiveBytes: number

  constructor(input: SimpProblem3D, previous?: ContinuationState3D,
    prepared?: ReturnType<typeof preflightAdaptiveSolver3D>, backend?: WasmBackend3D) {
    if (input.params.branching && (input.elementType === 'adaptiveTet4' || input.mesh)) throw new ProblemError3D('settings3dError')
    if (input.params.overhang !== undefined && (input.elementType === 'adaptiveTet4' || input.mesh)) {
      throw new ProblemError3D('settings3dError')
    }
    this.problem = input.elementType === 'adaptiveTet4' && !input.mesh ? { ...input, mesh: generateAdaptiveMesh3D(input) } : input
    const { grid, params, elementType = 'hex8', mesh } = this.problem
    const count = mesh?.stats.elements ?? elementCount(grid, elementType)
    const plan = mesh && (prepared ?? preflightAdaptiveSolver3D(this.problem, mesh))
    this.estimatedAdaptiveBytes = plan?.estimatedBytes ?? 0
    this.setup = validateProblem3D(this.problem)
    // Keep prescribed solids out of the cone as well as the local windows.
    // Their filtered halo could otherwise violate a small local cap even at x = 0.
    const filterMask = params.branching ? this.setup.voidMask.map((v, e) => v | this.setup.solid[e]) : this.setup.voidMask
    this.filter = mesh && plan ? new UnstructuredConeFilter3D(mesh, plan)
      : new DensityFilter3D(grid, params.rmin, filterMask, elementType, params.continuation === 'adaptive' && params.heaviside)
    this.design = new Float64Array(count)
    this.candidate = new Float64Array(count)
    this.physical = new Float64Array(count)
    this.scratch = new Float64Array(count)
    this.derivative = new Float64Array(count)
    if (params.overhang) {
      this.overhang = new OverhangFilter3D(grid, params.overhang, this.setup.brickMasks)
      this.overhangBuffers = { projected: new Float64Array(count), printed: new Float64Array(count),
        derivative: new Float64Array(count), adjoint: new Float64Array(count) }
    }
    this.dc = new Float64Array(count)
    this.dv = new Float64Array(count)
    this.totalVolume = mesh ? grid.widthMm * grid.heightMm * grid.depthMm : elementCount(grid)
    this.volumes = mesh?.volumes ?? Float64Array.from({ length: count }, (_, i) => elementType === 'tet4' ? tetVolumeFraction(i % 5) : 1)
    this.volumeWeights = new Float64Array(count)
    this.freeVolumes = new Float64Array(count)
    let solidVolume = 0
    for (let e = 0; e < count; e++) {
      if (this.setup.solid[e]) solidVolume += this.volumes[e]
      this.freeVolumes[e] = this.setup.solid[e] || this.setup.voidMask[e] ? 0 : this.volumes[e]
    }
    this.solidVolume = solidVolume
    this.filter.transpose(this.freeVolumes, this.volumeWeights)
    const { representatives } = this.setup
    this.freeElements = Int32Array.from(representatives.keys()).filter(e => this.freeVolumes[e] > 0)
    this.freeOrbits = this.freeElements.filter(e => representatives[e] === e)
    if (params.branching || params.stressConstraint) this.mma = new Mma3D(this.freeOrbits)
    if (params.branching) {
      const { radiusMm, alphaMax, p = 16 } = params.branching
      const { solid, void: voidMask } = this.setup.brickMasks
      this.branching = {
        local: new LocalVolume3D(grid, radiusMm, alphaMax, p, solid, voidMask, elementType === 'tet4'),
        mma: this.mma!, gradient: new Float64Array(count),
        filtered: new Float64Array(count), lower: new Float64Array(count), feasible: false,
      }
    }
    if (params.stressConstraint) {
      const { warmupIterations } = params.stressConstraint
      this.stress = {
        constraint: new StressConstraint3D(params.stressConstraint, this.setup.voidMask),
        gradient: new Float64Array(count), filtered: new Float64Array(count), lower: new Float64Array(count),
        projection: new Float64Array(count), feasible: false, active: false, move: stressMoveLimit3D,
        adaptiveStart: !previous && warmupIterations === undefined,
      }
      // From scratch: a compliance warm-up first. Continuing a compliance design: active at once.
      // Continuing a stress run (for example after grid sequencing): keep its schedule.
      this.stressStart = previous ? previous.stressStart ?? previous.iteration
        : warmupIterations ?? Math.floor(params.maxIter / 2)
    }
    if (params.continuation === 'adaptive' && params.heaviside) {
      this.correction = { anchor: new Float64Array(count), filtered: new Float64Array(count) }
    }
    if (representatives.some((rep, e) => rep !== e)) {
      this.orbitVolume = new Float64Array(count)
      this.orbitValues = new Float64Array(count)
      for (let e = 0; e < count; e++) this.orbitVolume[representatives[e]] += this.volumes[e]
    }
    this.iteration = previous?.iteration ?? 0
    this.beta = this.adaptiveContinuation ? previous?.beta ?? 1 : this.projectionBeta(Math.max(1, this.iteration))
    this.eta = previous?.eta ?? 0.5
    this.stageIterations = previous?.stageIterations ?? 0
    this.lastChange = previous?.change ?? Infinity
    if (previous) {
      this.design.set(previous.design)
      if (previous.preserveDesign) {
        if (this.overhang) this.printedVolumeBounds()
        if (previous.optimizer?.mma) this.mma?.restore(previous.optimizer.mma)
        if (this.stress && previous.optimizer?.stress) Object.assign(this.stress, previous.optimizer.stress)
      } else {
        if (this.orbitValues && this.orbitVolume) {
          for (let e = 0; e < count; e++) this.orbitValues[representatives[e]] += this.design[e] * this.volumes[e]
          for (let e = 0; e < count; e++) this.design[e] = this.orbitValues[representatives[e]] / this.orbitVolume[representatives[e]]
        }
        this.matchVolume()
      }
    } else if (this.overhang || this.setup.solid.some(Boolean)) this.matchVolume()
    else {
      const physical = params.volFrac * this.totalVolume / this.setup.allowed
      const value = this.beta ? 0.5 + Math.atanh((2 * physical - 1) * Math.tanh(this.beta / 2)) / this.beta : physical
      for (let e = 0; e < count; e++) this.design[e] = this.setup.voidMask[e] ? 0 : value
    }
    this.setBackend(backend)
  }

  get designDensity() { return this.design.slice() }
  continuationState(design = this.designDensity, optimizer = true): ContinuationState3D {
    return { design, iteration: this.iteration, beta: this.beta, eta: this.eta,
      stageIterations: this.stageIterations, change: this.lastChange,
      ...(this.stress && { stressStart: this.stressStart }),
      ...(optimizer && this.mma && { optimizer: { mma: this.mma.resumeState(),
        ...(this.stress && { stress: { active: this.stress.active, adaptiveStart: this.stress.adaptiveStart,
          move: this.stress.move, violation: this.stress.violation, normalization: this.stress.normalization } }) } }) }
  }
  get engine(): SolverEngine3D { return this.backend ? 'wasm' : 'js' }
  get adaptiveBytes() {
    return this.estimatedAdaptiveBytes + (this.filter instanceof UnstructuredConeFilter3D ? this.filter.wasmBytes : 0)
  }

  setBackend(backend?: WasmBackend3D) {
    if (this.setup.directions.size) backend = undefined
    if (this.backend === backend) return
    if (this.liteSnapshot && !this.liteStressReady) {
      this.analysis!.calculateStress()
      this.liteStressReady = true
    }
    if (this.liteSnapshot && this.liteStressStatus) {
      this.liteSnapshot = this.withStressStatus(this.liteSnapshot)
      this.liteStressStatus = false
    }
    this.backend = backend
    this.analysis?.setBackend(backend)
    this.probe?.analysis.setBackend(backend)
    this.complianceProbe?.setBackend(backend)
    this.filter.setBackend(backend)
  }

  private get constraintsFeasible() {
    return this.stress?.feasible ?? this.branching?.feasible ?? true
  }

  /** Last stress-constraint evaluation, when the stress constraint is set. During the warm-up
   * and on non-advancing steps it is a measurement at the self normalization. */
  get stressConstraintState() {
    const last = this.stress?.last
    return last && { ...last }
  }

  /** Iteration after which the stress constraint is active, when it is set. */
  get stressActivation() { return this.stress ? this.stressStart : undefined }

  /** Decide whether this iteration enforces the stress constraint. Entering the stress
   * phase restarts the MMA asymptotes, multipliers and p-norm normalization. */
  private activateStress(stress: NonNullable<Simp3D['stress']>, analysis: Analysis3D) {
    stress.coverage ??= stress.constraint.coverage(analysis)
    const active = stress.coverage > 0 && this.iteration > this.stressStart
    if (active && !stress.active) {
      this.mma!.reset()
      stress.normalization = stress.violation = undefined
      stress.move = stressMoveLimit3D
    }
    stress.active = active
    stress.subproblem = stress.pending = undefined
    if (!active) stress.feasible = false
  }

  private stressStatus(): StressConstraintStatus3D | undefined {
    const stress = this.stress, last = stress?.last
    if (!stress || !last) return
    const limit = stress.constraint.limit
    return {
      active: stress.active, coverage: last.coverage, peakMPa: last.maxStress, pNormMPa: last.pNorm, limitMPa: limit,
      satisfied: stressSatisfied(last, limit),
      ...(stress.subproblem && { subproblemConverged: stress.subproblem.converged }),
    }
  }

  private get adaptiveContinuation() {
    return this.problem.params.heaviside && this.problem.params.continuation === 'adaptive'
  }

  private get betaMax() { return this.problem.params.betaMax ?? 8 }

  private projectionBeta(iteration: number) {
    return this.problem.params.heaviside ? Math.min(this.betaMax, 2 ** Math.floor((iteration - 1) / 20)) : 0
  }

  private filterDesign(input: Float64Array, output: Float64Array) {
    this.filter.apply(input, output)
    const { orbitVolume, orbitValues, volumes } = this
    if (orbitVolume && orbitValues) {
      const { representatives } = this.setup
      orbitValues.fill(0)
      for (let e = 0; e < output.length; e++) orbitValues[representatives[e]] += output[e] * volumes[e]
      for (let e = 0; e < output.length; e++) {
        const rep = representatives[e]
        output[e] = orbitValues[rep] / orbitVolume[rep]
      }
    }
  }

  private density(input: Float64Array, output: Float64Array) {
    this.filterDesign(input, output)
    projectDensity3D(output, this.derivative, this.beta, this.setup.solid, this.setup.voidMask, this.eta)
    if (this.overhang) {
      const { projected } = this.overhangBuffers!
      projected.set(output)
      this.overhang.apply(projected, output)
    }
    return dot(output, this.volumes)
  }

  private printedVolumeBounds() {
    this.candidate.set(this.setup.solid)
    this.minimumVolume = this.density(this.candidate, this.scratch)
    for (const e of this.freeElements) this.candidate[e] = 1
    this.maximumPrintedVolume = this.density(this.candidate, this.scratch)
    return this.maximumPrintedVolume
  }

  private get nonlinearVolume() { return this.beta > 0 || !!this.overhang }

  private matchVolume(target = this.problem.params.volFrac * this.totalVolume) {
    const { solid, voidMask } = this.setup
    for (let e = 0; e < this.design.length; e++) {
      if (solid[e] || voidMask[e]) this.design[e] = solid[e]
    }
    if (!this.overhang && this.adaptiveContinuation && this.beta >= 8) {
      this.filterDesign(this.design, this.scratch)
      const eta = volumeThreshold3D(this.scratch, this.freeVolumes, this.beta, target - this.solidVolume, this.eta, target * 1e-8)
      if (eta !== undefined) {
        this.eta = eta
        this.candidate.set(solid)
        this.minimumVolume = this.density(this.candidate, this.scratch)
        return
      }
    }
    // Prescribed solid cells also contribute to their free neighbors through H.
    if (this.overhang && target >= this.printedVolumeBounds()) {
      this.design.set(this.candidate)
      return
    }
    this.candidate.set(solid)
    const minimum = this.overhang ? this.minimumVolume : (this.minimumVolume = this.density(this.candidate, this.scratch))
    const nonlinear = this.nonlinearVolume
    const linearOffset = nonlinear ? 0 : minimum - dot(this.candidate, this.volumeWeights)
    if (target < minimum - 1e-10 * this.totalVolume) throw new ProblemError3D('volume3dError')
    let low = -1, high = 1
    for (let i = 0; i < 40; i++) {
      const shift = (low + high) * 0.5
      for (let e = 0; e < this.design.length; e++) {
        this.candidate[e] = solid[e] ? 1 : voidMask[e] ? 0 : clamp(this.design[e] + shift, 0, 1)
      }
      const volume = nonlinear ? this.density(this.candidate, this.scratch) : linearOffset + dot(this.candidate, this.volumeWeights)
      if (volume > target) high = shift
      else low = shift
    }
    this.design.set(this.candidate)
  }

  initialDensity() {
    const density = new Float64Array(this.design.length)
    this.density(this.design, density)
    return density
  }

  get passiveMasks() {
    return this.setup.brickMasks
  }

  get volumeRange() {
    return [this.minimumVolume / this.totalVolume, (this.maximumPrintedVolume ?? this.setup.allowed) / this.totalVolume] as const
  }

  private transposeDensity(input: Float64Array, output: Float64Array) {
    const { orbitVolume, orbitValues, volumes } = this
    if (orbitVolume && orbitValues) {
      const { representatives } = this.setup
      orbitValues.fill(0)
      for (let e = 0; e < input.length; e++) orbitValues[representatives[e]] += input[e]
      for (let e = 0; e < input.length; e++) {
        const rep = representatives[e]
        input[e] = volumes[e] * orbitValues[rep] / orbitVolume[rep]
      }
    }
    this.filter.transpose(input, output)
  }

  private pullBack(gradient: Float64Array, output: Float64Array) {
    const projectedGradient = this.overhang ? this.overhang.transpose(gradient, this.overhangBuffers!.adjoint) : gradient
    for (let e = 0; e < gradient.length; e++) this.scratch[e] = projectedGradient[e] * this.derivative[e]
    this.transposeDensity(this.scratch, output)
  }

  private sensitivities(gradient: Float64Array) {
    const { representatives } = this.setup
    this.pullBack(gradient, this.dc)
    this.pullBack(this.volumes, this.dv)
    for (let e = 0; e < representatives.length; e++) {
      const rep = representatives[e]
      if (rep === e) continue
      this.dc[rep] += this.dc[e]
      this.dv[rep] += this.dv[e]
    }
  }

  private update(gradient: Float64Array, volume: number) {
    this.sensitivities(gradient)
    if (this.stress?.active) return this.updateStress(this.stress, volume)
    if (this.branching) return this.updateBranching(this.branching, volume)
    const { representatives, solid, voidMask } = this.setup
    const { moveLimit, volFrac } = this.problem.params
    // Normalize the gradient ratio before bisection so the update is load-scale invariant.
    let scale = 0, least = 0
    for (let e = 0; e < this.dc.length; e++) {
      if (solid[e] || voidMask[e] || representatives[e] !== e || this.dv[e] === 0) continue
      const ratio = -this.dc[e] / this.dv[e]
      scale = Math.max(scale, ratio)
      least = Math.min(least, ratio)
    }
    // At fixed volume a common shift of the sensitivity per unit volume
    // preserves the descent direction. Self-weight may give mixed signs.
    // At steep projection slopes regularize the OC ratio with the same
    // volume-gradient shift. This damps updates in weakly sensitive regions.
    const regularization = this.correction && this.beta >= 8 ? (this.beta >= 32 ? 0.85 : 0.1) * scale : 0
    const shift = (this.setup.gravity && least < 0 ? 1.05 * -least : 0) + regularization
    scale += shift
    if (!positive(scale)) return 0
    for (let e = 0; e < this.dc.length; e++) {
      if (representatives[e] === e) this.dc[e] = this.dv[e] > 0 ? (-this.dc[e] / this.dv[e] + shift) / scale : 0
    }
    const target = volFrac * this.totalVolume
    if (this.correction) {
      this.linearizedUpdate(volume, target, moveLimit)
      return this.acceptCandidate()
    }
    const nonlinear = this.nonlinearVolume
    const linearOffset = nonlinear ? 0 : volume - dot(this.design, this.volumeWeights)
    // The normalized sensitivity ratio is at most one, so this upper
    // endpoint cannot increase the current volume.
    let low = 0, high = 1
    for (let i = 0; i < 64; i++) {
      const multiplier = (low + high) * 0.5
      for (let e = 0; e < this.design.length; e++) {
        if (solid[e] || voidMask[e]) {
          this.candidate[e] = solid[e]
          continue
        }
        const x = this.design[e]
        const ratio = this.dc[representatives[e]]
        this.candidate[e] = clamp(Math.max(x, 1e-9) * Math.sqrt(ratio / multiplier),
          Math.max(0, x - moveLimit), Math.min(1, x + moveLimit))
      }
      const volume = nonlinear ? this.density(this.candidate, this.scratch) : linearOffset + dot(this.candidate, this.volumeWeights)
      const error = volume - target
      if (Math.abs(error) <= this.totalVolume * 1e-8) break
      if (error > 0) low = multiplier
      else high = multiplier
    }
    return this.acceptCandidate()
  }

  private updateBranching(branching: NonNullable<Simp3D['branching']>, volume: number) {
    const { local, mma, gradient } = branching
    const { volFrac, moveLimit } = this.problem.params
    const { representatives, solid } = this.setup
    const { value } = local.evaluate(this.physical, gradient)
    const volumeError = volume / this.totalVolume - volFrac
    branching.feasible = value <= 1e-6 && volumeError <= 1e-6
    for (const e of this.freeElements) this.dv[e] /= this.totalVolume
    this.chainToDesign(gradient)
    // At steep projection slopes limit moves in design space so the convex
    // approximations stay local in physical density space.
    const move = Math.min(moveLimit, 0.8 / Math.max(1, this.beta))
    this.candidate.set(solid)
    mma.update(this.design, this.candidate, this.dc, { value: volumeError, gradient: this.dv, scale: Math.max(volFrac, 1e-6) },
      { value, gradient, scale: Math.max(local.alphaMax, 1e-6) }, move)
    for (const e of this.freeElements) this.candidate[e] = this.candidate[representatives[e]]
    this.correctVolumeConstraints(branching, branching.local, branching.gradient, move)
    return this.acceptCandidate()
  }

  /** Chain a physical-density gradient through the overhang, projection, filter and
   * symmetry transposes into orbit-summed design sensitivities, in place. */
  private chainToDesign(gradient: Float64Array) {
    const { representatives } = this.setup
    this.pullBack(gradient, gradient)
    for (const e of this.freeElements) {
      const rep = representatives[e]
      if (rep !== e) gradient[rep] += gradient[e]
    }
  }

  /** MMA with m = 2 (volume, stress) or m = 3 (volume, local volume, stress). */
  private updateStress(stress: NonNullable<Simp3D['stress']>, volume: number) {
    const { volFrac, moveLimit } = this.problem.params
    const { representatives, solid } = this.setup
    const analysis = this.analysis!
    const evaluation = stress.last = stress.constraint.evaluate(analysis, this.physical, this.penal, stress.gradient,
      this.tolerance, stress.normalization)
    stress.normalization ??= evaluation.normalization
    const volumeError = volume / this.totalVolume - volFrac
    for (const e of this.freeElements) this.dv[e] /= this.totalVolume
    const constraints: Constraint3D[] = [{ value: volumeError, gradient: this.dv, scale: Math.max(volFrac, 1e-6) }]
    let localValue = -Infinity
    const branching = this.branching
    if (branching) {
      localValue = branching.local.evaluate(this.physical, branching.gradient).value
      this.chainToDesign(branching.gradient)
      constraints.push({ value: localValue, gradient: branching.gradient, scale: Math.max(branching.local.alphaMax, 1e-6) })
    }
    this.chainToDesign(stress.gradient)
    constraints.push({ value: evaluation.value, gradient: stress.gradient, scale: 1 })
    // The relaxed stress is strongly nonlinear in the design. Keep the MMA steps conservative and
    // shrink them like a trust region when the last step increased the measured violation.
    const violation = Math.max(0, evaluation.maxStress / stress.constraint.limit - 1)
    const previous = stress.violation
    const trust = previous === undefined ? stress.move
      : violation > previous + 1e-3 ? Math.max(stressMoveFloor3D, 0.6 * stress.move)
        : Math.min(stressMoveLimit3D, 1.15 * stress.move)
    stress.pending = { move: trust, violation }
    const move = Math.min(moveLimit, 0.8 / Math.max(1, this.beta), trust)
    this.candidate.set(solid)
    const status = stress.subproblem = this.mma!.updateGeneral(this.design, this.candidate, this.dc, constraints, move)
    // Feasible when the measured relaxed peak is within 1% of the limit (the lagged p-norm model
    // certifies a peak only once its normalization has caught up), the volume tolerances hold
    // and the dual subproblem converged.
    stress.feasible = status.converged && volumeError <= 1e-6 && localValue <= 1e-6
      && stressSatisfied(evaluation, stress.constraint.limit)
    if (branching) branching.feasible = stress.feasible
    for (const e of this.freeElements) this.candidate[e] = this.candidate[representatives[e]]
    // Restore only the volume constraints: removing material cannot relieve stress.
    this.correctVolumeConstraints(stress, branching?.local, stress.projection, move)
    return this.acceptCandidate()
  }

  /** After an accepted iteration: commit the stress-phase trust move and update the adaptive
   * p-norm normalization c (Le et al. 2010, alpha = 0.5). */
  private acceptStressNormalization() {
    const stress = this.stress
    if (stress?.pending) {
      stress.move = stress.pending.move
      stress.violation = stress.pending.violation
    }
    if (!stress?.active || !stress.last || !(stress.last.pNorm > 0)) return
    const ratio = stress.last.maxStress / stress.last.pNorm
    stress.normalization = 0.5 * ratio + 0.5 * (stress.normalization ?? ratio)
  }

  /**
   * Stress constraint value and its exact orbit-summed design gradient at `design`,
   * through the density filter, Heaviside projection at the current beta, symmetry
   * and FEA at the final penalty, with the normalization held at `normalization`.
   * Verification aid with its own analysis and constraint state: the optimizer, its
   * warm starts and a pending lite frame are unchanged.
   */
  stressConstraintAt(design: Float64Array, options: { normalization?: number; tolerance?: number; gradient?: boolean } = {}) {
    const stress = this.stress
    if (!stress || design.length !== this.design.length) throw new ProblemError3D('settings3dError')
    const { normalization = 1, tolerance = 1e-10 } = options
    const physical = new Float64Array(design.length)
    this.density(design, physical)
    const probe = this.probe ??= { analysis: this.createAnalysis(),
      constraint: new StressConstraint3D(this.problem.params.stressConstraint!, this.setup.voidMask) }
    const { penal } = this.problem.params
    probe.analysis.solve(physical, penal, tolerance, false)
    const gradient = options.gradient === false ? undefined : new Float64Array(design.length)
    const evaluation = probe.constraint.evaluate(probe.analysis, physical, penal, gradient, tolerance, normalization)
    if (gradient) this.chainToDesign(gradient)
    return { ...evaluation, gradient }
  }

  /** Printed volume in the solver's volume units and its orbit-summed gradient. */
  volumeAt(design: Float64Array, { gradient = true } = {}) {
    if (design.length !== this.design.length) throw new ProblemError3D('settings3dError')
    const density = new Float64Array(design.length)
    const value = this.density(design, density)
    const derivative = gradient ? this.volumes.slice() : undefined
    if (derivative) this.chainToDesign(derivative)
    return { value, density, gradient: derivative }
  }

  /** Verification probe at the current projection and final stiffness penalty. */
  complianceAt(design: Float64Array, { tolerance = 1e-10, gradient = true } = {}) {
    const { density } = this.volumeAt(design, { gradient: false })
    const analysis = this.complianceProbe ??= this.createAnalysis()
    const { compliance: value } = analysis.solve(density, this.problem.params.penal, tolerance, false)
    const derivative = gradient ? analysis.gradient.slice() : undefined
    if (derivative) this.chainToDesign(derivative)
    return { value, gradient: derivative }
  }

  /** Wu local-volume constraint evaluated on the printed field. */
  localVolumeAt(design: Float64Array, { gradient = true } = {}) {
    if (!this.branching) throw new ProblemError3D('settings3dError')
    const { density } = this.volumeAt(design, { gradient: false })
    const derivative = gradient ? new Float64Array(design.length) : undefined
    const { value } = this.branching.local.evaluate(density, derivative)
    if (derivative) this.chainToDesign(derivative)
    return { value, gradient: derivative }
  }

  /** Orbit representative of every element (the element itself without symmetry). */
  get orbitRepresentatives() { return this.setup.representatives.slice() }

  private createAnalysis(parallel = false) {
    return new Analysis3D(this.problem, this.setup.fixed, this.setup.forces, this.backend,
      this.setup.directions, this.setup.gravity,
      this.adaptiveContinuation && 'voidEliminable' in this.setup && this.setup.voidEliminable ? this.setup.brickMasks.void : undefined,
      { parallel, mirrorLoadCases: parallel })
  }

  /** Trial projection for the volume corrections. Keep the analysis-point
   * derivatives intact while testing candidate steps. */
  private projectTrial(filtered: Float64Array, derivative: Float64Array) {
    projectDensity3D(filtered, derivative, this.beta, this.setup.solid, this.setup.voidMask, this.eta)
    return this.overhang ? this.overhang.apply(filtered, this.overhangBuffers!.printed, false) : filtered
  }

  /** Pull the candidate toward the lower move bound until the projected global
   * and, when present, local volume constraints hold. */
  private correctVolumeConstraints(buffers: { filtered: Float64Array; lower: Float64Array },
    local: LocalVolume3D | undefined, gradient: Float64Array, move: number) {
    const { candidate, design, scratch, freeElements, volumes } = this
    const { solid } = this.setup
    const { filtered, lower } = buffers
    const volFrac = this.problem.params.volFrac
    const tolerance = 1e-8
    this.filterDesign(candidate, filtered)
    scratch.set(filtered)
    const physical = this.projectTrial(scratch, gradient)
    const globalError = dot(physical, volumes) / this.totalVolume - volFrac
    const localError = local ? local.evaluate(physical).value : -Infinity
    const error = Math.max(globalError, localError)
    if (error <= tolerance) return

    // Both volume constraints are monotone along a segment to the lower move
    // bound. Filtering is linear so the two filtered endpoints suffice.
    scratch.set(solid)
    for (const e of freeElements) scratch[e] = Math.max(0, design[e] - move)
    this.filterDesign(scratch, lower)
    const residual = (fraction: number) => {
      for (let e = 0; e < scratch.length; e++) scratch[e] = filtered[e] + fraction * (lower[e] - filtered[e])
      const printed = this.projectTrial(scratch, gradient)
      const global = globalError > tolerance ? dot(printed, volumes) / this.totalVolume - volFrac : -Infinity
      const localValue = local && localError > tolerance ? local.evaluate(printed).value : -Infinity
      return Math.max(global, localValue)
    }
    let low = 0, high = 1, highError = residual(high), lowError = error
    if (highError < 0) {
      for (let i = 0; i < 28 && highError < -tolerance; i++) {
        const span = high - low
        const fraction = low + span * clamp(lowError / (lowError - highError), 0.1, 0.9)
        const value = residual(fraction)
        if (value > tolerance) {
          low = fraction
          lowError = value
        } else {
          high = fraction
          highError = value
        }
      }
    }
    for (const e of freeElements) candidate[e] += high * (Math.max(0, design[e] - move) - candidate[e])
  }

  private linearizedUpdate(volume: number, target: number, move: number) {
    const { candidate, design, dc, dv, freeOrbits, freeElements } = this
    const { representatives, solid } = this.setup
    const { anchor, filtered } = this.correction!
    // A steeper projection needs a smaller step in design space for the
    // same change in physical density.
    const exponent = this.beta >= 8 ? 2 / this.beta : 0.5
    // Hoist the OC factors and move bounds out of the multiplier search.
    for (const e of freeOrbits) {
      dc[e] = Math.max(design[e], 1e-9) * dc[e] ** exponent
      anchor[e] = Math.max(0, design[e] - move)
      filtered[e] = Math.min(1, design[e] + move)
    }
    // Warm up the bracket with a Newton step when the unclamped orbits
    // have a usable slope. Bisection handles move-bound plateaus.
    let low = 0, high = 1, multiplier = 0.5
    const tolerance = target * 1e-8
    for (let i = 0; i < 48; i++) {
      const factor = multiplier ** -exponent
      let error = volume - target, slope = 0
      for (const e of freeOrbits) {
        const proposed = dc[e] * factor
        const x = candidate[e] = clamp(proposed, anchor[e], filtered[e])
        error += dv[e] * (x - design[e])
        if (proposed > anchor[e] && proposed < filtered[e]) slope += dv[e] * x
      }
      if (Math.abs(error) <= target * 1e-5) break
      if (error > 0) low = multiplier
      else high = multiplier
      const next = multiplier * (1 + error / (exponent * slope))
      multiplier = next > low && next < high ? next : (low + high) / 2
    }
    for (const e of freeElements) candidate[e] = candidate[representatives[e]]
    for (let e = 0; e < solid.length; e++) if (!this.freeVolumes[e]) candidate[e] = solid[e]
    this.correctProjectedVolume(target, move, tolerance)
  }

  private correctProjectedVolume(target: number, move: number, tolerance: number) {
    const { candidate, design, scratch, freeElements, freeOrbits, freeVolumes, solidVolume, beta } = this
    const weights = this.orbitVolume ?? freeVolumes
    const { anchor, filtered } = this.correction!
    this.filterDesign(candidate, scratch)
    const overhangBuffers = this.overhangBuffers
    const left = Math.tanh(beta * this.eta)
    const span = left + Math.tanh(beta * (1 - this.eta))
    const residual = (fraction: number) => {
      if (overhangBuffers) {
        const { projected, derivative } = overhangBuffers
        for (let e = 0; e < scratch.length; e++) {
          projected[e] = fraction === 0 ? scratch[e] : scratch[e] + fraction * (filtered[e] - scratch[e])
        }
        return { error: dot(this.projectTrial(projected, derivative), this.volumes) - target }
      }
      let projected = 0, slope = 0
      for (const e of freeOrbits) {
        const delta = fraction ? filtered[e] - scratch[e] : 0
        const mid = Math.tanh(beta * (scratch[e] + fraction * delta - this.eta))
        projected += weights[e] * (left + mid)
        slope += weights[e] * (1 - mid * mid) * delta
      }
      return { error: solidVolume + projected / span - target, slope: slope * beta / span }
    }
    const { error } = residual(0)
    if (Math.abs(error) <= tolerance) return
    // Filter the move-bound endpoint once. Any blend with it is filtered
    // exactly by blending the two filtered fields before projection.
    anchor.set(this.setup.solid)
    for (const e of freeElements) anchor[e] = clamp(design[e] + (error > 0 ? -move : move), 0, 1)
    this.filterDesign(anchor, filtered)
    let low = 0, high = 1, fraction = 1
    for (let i = 0; i < (this.overhang ? 40 : 32); i++) {
      const current = residual(fraction)
      if (Math.abs(current.error) <= tolerance) break
      if (this.overhang && i === 0 && current.error * error > 0) break
      if (current.error * error > 0) low = fraction
      else high = fraction
      const next = current.slope ? fraction - current.error / current.slope : (low + high) / 2
      fraction = next > low && next < high ? next : (low + high) / 2
    }
    for (const e of freeElements) candidate[e] += fraction * (anchor[e] - candidate[e])
  }

  private acceptCandidate() {
    let change = 0
    for (let e = 0; e < this.design.length; e++) change = Math.max(change, Math.abs(this.candidate[e] - this.design[e]))
    this.design.set(this.candidate)
    return change
  }

  displayFrame(): Snapshot3D | undefined {
    let snapshot = this.liteSnapshot
    if (!snapshot) return
    if (!this.liteStressReady) this.analysis!.calculateStress()
    if (this.liteStressStatus) snapshot = this.withStressStatus(snapshot)
    this.liteSnapshot = undefined
    this.liteStressStatus = false
    return this.withStress({ ...snapshot, density: this.physical.slice() })
  }

  /** Measure the analyzed design's stress for the status of a frame that does not enforce the
   * constraint (warm-up, unavailable or non-advancing). */
  private measureStress(stress: NonNullable<Simp3D['stress']>) {
    stress.last = stress.constraint.evaluate(this.analysis!, this.physical, this.penal, undefined, this.tolerance,
      stress.active ? stress.normalization : undefined)
  }

  private withStressStatus(snapshot: Snapshot3D): Snapshot3D {
    this.measureStress(this.stress!)
    return { ...snapshot, stressConstraint: this.stressStatus() }
  }

  step(advance = true, display = false): Snapshot3D {
    const { params, grid, material, mesh } = this.problem
    this.liteSnapshot = undefined
    this.liteStressReady = this.liteStressStatus = false
    if (advance) this.iteration++
    const nextBeta = this.adaptiveContinuation
      ? advance && (this.stageIterations >= 25 || this.stageIterations >= 8 && this.lastChange < 0.02)
        ? Math.min(this.betaMax, 2 * this.beta) : this.beta
      : this.projectionBeta(Math.max(1, this.iteration))
    if (nextBeta !== this.beta) {
      const target = this.branching ? Math.min(params.volFrac * this.totalVolume, this.density(this.design, this.scratch)) : undefined
      this.beta = nextBeta
      this.stageIterations = 0
      this.matchVolume(target)
      this.mma?.reset()
    }
    const volume = this.density(this.design, this.physical)
    const analysis = this.analysis ??= this.createAnalysis(true)
    const stress = this.stress
    if (stress) this.activateStress(stress, analysis)
    const penalStart = params.penalStart ?? params.penal
    const penal = this.penal = penalStart + (params.penal - penalStart) * clamp((this.iteration - 1) / 19, 0, 1)
    const final = this.iteration >= params.maxIter
    const tolerance = this.tolerance = params.solveTolerance === 'adaptive'
      ? final ? 1e-6 : this.iteration <= 10 ? 1e-3 : 1e-4
      : this.iteration <= 10 ? 1e-5 : 1e-6
    let result = analysis.solve(this.physical, penal, tolerance, false)
    if (this.backend && analysis.engine === 'js') this.setBackend()
    const canConverge = (!params.heaviside || this.beta === this.betaMax) &&
      (!this.adaptiveContinuation || this.stageIterations >= 7) &&
      (penalStart === params.penal || this.iteration >= 20)
    const verify = advance && !final && canConverge && params.solveTolerance === 'adaptive'
    const before = verify ? this.design.slice() : undefined
    let change = advance ? this.update(analysis.gradient, volume) : 0
    if (before && change <= params.changeTol && this.constraintsFeasible) {
      this.design.set(before)
      // The update uses the projection derivative of the analyzed field.
      this.density(this.design, this.physical)
      result = analysis.solve(this.physical, penal, this.tolerance = 1e-6, false)
      if (this.backend && analysis.engine === 'js') this.setBackend()
      change = this.update(analysis.gradient, volume)
    }
    // An adjoint solve can also fall back to JS. Keep the reported engine in step.
    if (this.backend && analysis.engine === 'js') this.setBackend()
    if (advance) {
      this.mma?.accept()
      this.acceptStressNormalization()
      this.stageIterations++
      this.lastChange = change
    }
    const converged = advance && canConverge && change <= params.changeTol && this.constraintsFeasible
    const done = advance && (final || converged)
    // A converged compliance warm-up hands over to the stress phase on the next iteration.
    if (stress?.adaptiveStart && advance && !stress.active && canConverge && change <= params.changeTol) {
      this.stressStart = Math.min(this.stressStart, this.iteration)
    }
    const full = !params.liteFrames || display || !advance || done || this.iteration % 5 === 0
    // Frames that do not enforce the stress constraint still report the analyzed design's measured
    // stress. Like the stress field, a lite frame defers that measurement to displayFrame().
    const measure = !!stress && !(advance && stress.active)
    if (measure && full) this.measureStress(stress)
    const status = measure && !full ? undefined : this.stressStatus()
    const massPerCell = (mesh ? 1 : cellSize(grid).reduce((a, b) => a * b)) * material.densityKgM3 * 1e-6
    const mass = volume * massPerCell
    const initialMass = this.setup.allowed * massPerCell
    const snapshot: Snapshot3D = {
      iteration: this.iteration, density: this.physical.slice(), vonMises: new Float64Array(0), displacements: [],
      compliance: result.compliance, volFrac: volume / this.totalVolume, change, maxVonMises: 0, p95VonMises: 0,
      metrics: { mass, initialMass, saved: 100 * (1 - mass / initialMass), maxDeflection: result.maxDeflection },
      beta: this.beta || undefined, done, converged,
      ...(status && { stressConstraint: status }),
      ...(this.overhang && { overhang: this.overhang.status(this.physical) }),
    }
    if (full) {
      analysis.calculateStress()
      return this.withStress(snapshot)
    }
    this.liteSnapshot = { ...snapshot, density: new Float64Array(0) }
    this.liteStressStatus = measure
    return snapshot
  }

  private withStress(snapshot: Snapshot3D): Snapshot3D {
    const analysis = this.analysis!
    const { vonMises, displacements } = analysis
    const { maxVonMises, p95VonMises, ...metrics } = analysis.stressSummary(this.physical, this.setup.voidMask)
    return { ...snapshot, vonMises: vonMises.slice(), displacements: displacements.map(u => u.slice()),
      maxVonMises, p95VonMises, metrics: { ...snapshot.metrics, ...metrics } }
  }
}

/** In-place continuation of a SIMP run, for example with a new stress limit. */
export type Continuation3D = {
  /** Stress limit for the continued run. Omitted, the run continues as a compliance run. */
  stressConstraint?: StressConstraintParams3D
  /** At least this many further iterations: the budget grows to `iteration + extraIterations` when that exceeds `maxIter`. */
  extraIterations?: number
}

/** Default further iterations of a continuation (the A3 L-bracket continuation used +80). */
export const defaultContinuationIterations3D = 80

/**
 * A fresh `Simp3D` that continues `solver` from its current design, iteration, projection and
 * penalty schedule with a new stress limit (or none). There is no warm-up: the design is already
 * shaped, so the limit is in force from the current design on and a status frame published at
 * the current iteration already reports `active`. The new solver takes over `backend`; the caller
 * releases the previous one.
 */
export function continueSimp3D(solver: Simp3D, options: Continuation3D = {}, backend?: WasmBackend3D) {
  const extra = options.extraIterations ?? defaultContinuationIterations3D
  if (!Number.isSafeInteger(extra) || extra < 1) throw new ProblemError3D('settings3dError')
  const state = solver.continuationState(undefined, false)
  const { stressConstraint: _previous, ...base } = solver.problem.params
  const params: SimpParams3D = { ...base, maxIter: Math.max(base.maxIter, state.iteration + extra),
    ...(options.stressConstraint && { stressConstraint: { ...options.stressConstraint, warmupIterations: 0 } }) }
  // Stress continuation keeps its volume initialization, including the printed-volume path for overhang.
  return new Simp3D({ ...solver.problem, params },
    { ...state, preserveDesign: params.overhang !== undefined, stressStart: Math.max(0, state.iteration - 1) }, undefined, backend)
}
