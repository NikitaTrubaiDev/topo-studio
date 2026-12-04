import type { Sample } from '../components/ConvergenceChart'
import type { RenderQuality3D, ViewMode3D } from '../components/Viewport3D'
import { implicitFinishes3D, maxStressLimit3D, renderQualities3D, solverControlRanges3D, viewChoices3D } from '../components/workbenchOptions3d'
import type { ImplicitColorMode } from '../components/implicitShader'
import { dimensionBounds } from '../solver/lengthUnits'
import { materials } from '../solver/presets'
import type { MaterialId } from '../solver/project'
import { maxAdaptiveTetrahedra3D, type AdaptiveMesh3D, type AdaptiveOptions3D } from '../solver3d/adaptiveMesh3d'
import type { Boundary3D } from '../solver3d/design3d'
import { implicitExportResolutions, type ImplicitExportResolution } from '../solver3d/implicitExport'
import { implicitStyles, shellInfillLimits, tpmsTypes, type ImplicitSettings, type ImplicitStyle } from '../solver3d/implicitSdf'
import { maxSmoothingPasses3D } from '../solver3d/marchingCubes'
import { legacyPresetGrid3D, maxPresetAxisCount3D, presetMaxElements3D, presets3D, skeletalFilterRadius3D, studioTier3D, type Preset3D } from '../solver3d/presets3d'
import type { ContinuationState3D } from '../solver3d/simp3d'
import { maxMmaConstraints3D } from '../solver3d/mma3d'
import type { Surface3D } from '../solver3d/surface3d'
import { buildDirections3D, elementCount, nodeCount, symmetries3D, type BuildDirection3D, type ElementType3D,
  type Grid3D, type SimpParams3D, type Vector3D } from '../solver3d/types3d'
import type { VerificationResult3D } from '../solver3d/verify3d'
import type { MaskMode3D, ModelSize3D } from '../solver3d/voxelize3d'
import type { TimedSnapshot3D } from '../workers/protocol3d'
import { decodeValue, encodeValue } from './codec3d'
import { ProjectError3D } from './projectError3d'

export { ProjectError3D }

export const projectFormat3D = 'topostudio-project-3d'
export const projectSchemaVersion3D = 2
const supportedProjectSchemaVersions3D = [1, projectSchemaVersion3D] as const
export type ProjectSchemaVersion3D = typeof supportedProjectSchemaVersions3D[number]
export type ProjectMode3D = 'fem3d' | 'implicit3d'

type NamedSurface = { name: string; mesh: Surface3D }

export interface Project3D {
  format: typeof projectFormat3D
  schemaVersion: ProjectSchemaVersion3D
  savedAt: string
  appVersion: string
  mode: ProjectMode3D
  title: string
  model: { kind: 'preset'; preset: Preset3D; size: ModelSize3D; grid?: Pick<Grid3D, 'nelx' | 'nely' | 'nelz'> }
    | { kind: 'cad'; grid: Grid3D; origin: Vector3D; passiveVoid: Uint8Array
      source: NamedSurface; mask?: { mode: MaskMode3D; source: NamedSurface } }
  mesh: { elementType: ElementType3D; resolution: number; adaptive?: AdaptiveOptions3D }
  material: MaterialId
  params: SimpParams3D
  controls: { rminManual: boolean; branching: { enabled: boolean; strength: number }
    stressLimit: { enabled: boolean; manualMPa?: number }; overhang?: BuildDirection3D }
  implicit?: { settings: ImplicitSettings; latticeMemory: Partial<Record<ImplicitStyle, Partial<ImplicitSettings>>>
    surfaceTension: number; color: ImplicitColorMode; exportResolution: ImplicitExportResolution }
  view: { mode: ViewMode3D; sections: [number, number, number]; threshold: number; smoothing: number; renderQuality: RenderQuality3D }
  boundary?: Boundary3D
  solved?: Solved3D
}

export interface Solved3D {
  // Displacements are the largest frame arrays, unused in the 3D UI, and recomputed at the next analysis.
  frame: Omit<TimedSnapshot3D, 'displacements' | 'iterMs' | 'stage' | 'grid'> & { stage?: 'fine' }
  state: 'paused' | 'complete'
  samples: (Sample & { maxVonMises?: number; stressPeakMPa?: number })[]
  solver?: (Omit<ContinuationState3D, 'preserveDesign'> & { kind: 'simp'; maxIter: number })
    | { kind: 'levelSet'; phi: Float64Array; iteration: number }
  refinedMesh?: AdaptiveMesh3D
  runStressMPa?: number
  verification?: { threshold: number; result: VerificationResult3D }
}

type Check = (value: unknown, path: string) => void
type Fields = Record<string, Check>

function field(path: string): never { throw new ProjectError3D('field', path) }
function dimensions(path: string): never { throw new ProjectError3D('dimensions', path) }
function object(value: unknown, path: string): Record<string, unknown> {
  if (!value || Object.getPrototypeOf(value) !== Object.prototype) field(path)
  return value as Record<string, unknown>
}
function record(fields: Fields, optional: Fields = {}): Check {
  return (value, path) => {
    const obj = object(value, path)
    const child = (key: string) => path ? `${path}.${key}` : key
    for (const [key, check] of Object.entries(fields)) check(Object.hasOwn(obj, key) ? obj[key] : undefined, child(key))
    for (const key of Object.keys(obj)) {
      if (Object.hasOwn(optional, key)) optional[key](obj[key], child(key))
      else if (!Object.hasOwn(fields, key)) field(child(key))
    }
  }
}
function number(min = -Number.MAX_VALUE, max = Number.MAX_VALUE, integer = false): Check {
  return (value, path) => {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max ||
      (integer && !Number.isSafeInteger(value))) field(path)
  }
}
const finite = number()
const nonNegative = number(0)
const positive = number(Number.MIN_VALUE)
const index = number(0, Number.MAX_SAFE_INTEGER, true)
const count = number(1, Number.MAX_SAFE_INTEGER, true)
const fraction = number(0, 1)
const threshold = number(0.01, 0.99)
const limit = number(1e-6, 1e9)
const infinityChange: Check = (value, path) => { if (value !== Infinity) nonNegative(value, path) }
const bool: Check = (value, path) => { if (typeof value !== 'boolean') field(path) }
const string: Check = (value, path) => { if (typeof value !== 'string' || !value.trim()) field(path) }
function oneOf(...values: readonly (string | number)[]): Check {
  return (value, path) => { if (!values.includes(value as never)) field(path) }
}
function list(check: Check, size?: number, minimum = 0): Check {
  return (value, path) => {
    if (!Array.isArray(value) || value.length < minimum || (size !== undefined && value.length !== size)) field(path)
    value.forEach((entry, i) => check(entry, `${path}[${i}]`))
  }
}
const vector = list(finite, 3)
type Typed = Float64Array | Uint8Array | Uint32Array | Int32Array
function typed<T extends Typed>(value: unknown, Type: { new(): T }, path: string, length?: number,
  valid?: (entry: number) => boolean): T {
  if (!(value instanceof Type)) field(path)
  if (length !== undefined && value.length !== length) dimensions(path)
  if (valid && !value.every(valid)) field(path)
  return value
}
const unit = (value: number) => value >= 0 && value <= 1
const stress = (value: number) => value >= 0 && Number.isFinite(value)
const bit = (value: number) => value === 0 || value === 1
const direction = oneOf(...buildDirections3D)
const axes = ['x', 'y', 'z', 'normal'] as const
const presetSize = number(dimensionBounds.min, dimensionBounds.max)
const sizes = (check: Check) => ({ widthMm: check, heightMm: check, depthMm: check })
const adaptive = record({ refineLoads: bool, refineFeatures: bool, maxLevel: oneOf(1, 2) })
const surface: Check = (value, path) => {
  record({ vertices: () => {}, triangles: () => {} }, { pinned: () => {}, faceElements: () => {}, brepFaces: () => {} })(value, path)
  const mesh = value as Surface3D
  const vertices = typed(mesh.vertices, Float64Array, path + '.vertices', undefined, Number.isFinite)
  const triangles = typed(mesh.triangles, Uint32Array, path + '.triangles', undefined, n => n < vertices.length / 3)
  if (!vertices.length || vertices.length % 3 || !triangles.length || triangles.length % 3) dimensions(path)
  if (mesh.pinned !== undefined) typed(mesh.pinned, Uint8Array, path + '.pinned', vertices.length / 3, bit)
  if (mesh.faceElements !== undefined) typed(mesh.faceElements, Uint32Array, path + '.faceElements', triangles.length / 3)
  if (mesh.brepFaces !== undefined) typed(mesh.brepFaces, Int32Array, path + '.brepFaces', triangles.length / 3, n => n >= -1)
}
const named = record({ name: string, mesh: surface })
const model: Check = (value, path) => {
  const { kind } = object(value, path)
  if (kind === 'preset') {
    record({ kind: oneOf('preset'), preset: oneOf(...presets3D), size: record(sizes(presetSize)) },
      { grid: record({ nelx: count, nely: count, nelz: count }) })(value, path)
    const preset = value as Extract<Project3D['model'], { kind: 'preset' }>
    if (preset.grid) {
      const fullGrid: Grid3D = { ...preset.size, ...preset.grid }
      const elements = elementCount(fullGrid)
      if (Math.max(preset.grid.nelx, preset.grid.nely, preset.grid.nelz) > maxPresetAxisCount3D
        || !Number.isSafeInteger(elements) || elements > presetMaxElements3D(preset.preset)
        || !Number.isSafeInteger(nodeCount(fullGrid))) {
        dimensions(path + '.grid')
      }
    }
  } else if (kind === 'cad') {
    record({ kind: oneOf('cad'), grid: record({ ...sizes(positive), nelx: count, nely: count, nelz: count }),
      origin: vector, source: named, passiveVoid: () => {} }, { mask: record({ mode: oneOf('inside', 'outside'), source: named }) })(value, path)
    const cad = value as Extract<Project3D['model'], { kind: 'cad' }>
    if (!Number.isSafeInteger(nodeCount(cad.grid))) dimensions(path + '.grid')
    typed(cad.passiveVoid, Uint8Array, path + '.passiveVoid', elementCount(cad.grid), bit)
  } else field(path + '.kind')
}

function params(grid: Grid3D): Check {
  const ranges = solverControlRanges3D
  const range = ([min, max]: readonly number[], integer?: boolean) => number(min, max, integer)
  return record({ penal: range(ranges.penal), rmin: number(ranges.rmin[0], Math.max(ranges.rmin[1], skeletalFilterRadius3D(grid))),
    volFrac: range(ranges.volFrac), moveLimit: range(ranges.moveLimit), maxIter: range(ranges.maxIter, true), changeTol: range(ranges.changeTol) }, {
    heaviside: bool, betaMax: number(1, 32), continuation: oneOf('fixed', 'adaptive'), penalStart: number(1, 5),
    solveTolerance: oneOf('strict', 'adaptive'), sequencing: record({ coarseGrid: list(count, 3), iterations: count }),
    liteFrames: bool, branching: record({ radiusMm: positive, alphaMax: fraction }, { p: positive }),
    stressConstraint: record({ maxStressMPa: limit }, { p: number(1, 64), q: number(Number.MIN_VALUE, 1), warmupIterations: index }),
    symmetry: oneOf(...symmetries3D), overhang: direction, preserveBoundaryMaterial: bool,
  })
}

const implicitFields = {
  style: oneOf(...implicitStyles), lattice: oneOf(...tpmsTypes), driver: oneOf('density', 'stress', 'uniform'),
  composition: oneOf('gradedLattice', 'hybridCore', 'carvedLattice'),
  cellSizeMm: positive, minWallMm: positive, maxWallMm: positive, shellThicknessMm: nonNegative, blendMm: nonNegative,
  infillDensity: number(...shellInfillLimits.infill),
}
const { style, infillDensity, ...requiredImplicit } = implicitFields
const implicitShape = record({
  settings: record(requiredImplicit, { style, infillDensity }),
  latticeMemory: record({}, Object.fromEntries(implicitStyles.map(key => [key, record({}, implicitFields)]))),
  surfaceTension: number(0.02, 1.5),
  color: oneOf(...implicitFinishes3D.map(([value]) => value)),
  exportResolution: oneOf(...implicitExportResolutions),
})

const implicit: Check = (value, path) => {
  implicitShape(value, path)
  const { settings, latticeMemory } = value as NonNullable<Project3D['implicit']>
  function shell(values: Partial<ImplicitSettings>, key: string) {
    if (values.cellSizeMm !== undefined) number(...shellInfillLimits.cellMm)(values.cellSizeMm, key + '.cellSizeMm')
    if (values.shellThicknessMm !== undefined) number(...shellInfillLimits.skinMm)(values.shellThicknessMm, key + '.shellThicknessMm')
  }
  if (settings.style === 'shellInfill') shell(settings, path + '.settings')
  if (latticeMemory.shellInfill) shell(latticeMemory.shellInfill, path + '.latticeMemory.shellInfill')
}

function target(required?: 'face' | 'bore'): Check {
  return (value, path) => {
    const { kind } = object(value, path)
    if (required && kind !== required) field(path + '.kind')
    const center = { center: vector }
    const facets: Check = (entry, key) => {
      const values = typed(entry, Float64Array, key, undefined, Number.isFinite)
      if (!values.length || values.length % 9) field(key)
    }
    if (kind === 'point') record({ ...center, kind: oneOf(kind) }, { radiusMm: nonNegative })(value, path)
    else if (kind === 'face') record({ ...center, kind: oneOf(kind), normal: vector, areaMm2: positive, facets })(value, path)
    else if (kind === 'bore') record({ ...center, kind: oneOf(kind), axis: vector, radiusMm: positive, lengthMm: positive, facets })(value, path)
    else field(path + '.kind')
  }
}

function boundary(grid: Grid3D): Check {
  const cases = new Set<string>(), features = new Set<string>()
  const unique = (ids: Set<string>): Check => (value, path) => {
    string(value, path)
    const id = value as string
    if (ids.has(id)) field(path)
    ids.add(id)
  }
  const id = unique(features)
  const node = number(0, nodeCount(grid) - 1, true)
  const load: Check = (value, path) => {
    const { kind } = object(value, path)
    const common = { id, kind: oneOf(String(kind)) }
    switch (kind) {
      case 'force':
      case 'bearing': return record({ ...common, target: target(kind === 'bearing' ? 'bore' : undefined), vector })(value, path)
      case 'torque': return record({ ...common, target: target(), axis: oneOf(...axes, 'bore'), momentNm: finite })(value, path)
      case 'pressure': return record({ ...common, target: target('face'), pressureMPa: finite })(value, path)
      case 'gravity': return record({ ...common, acceleration: vector })(value, path)
      default: field(path + '.kind')
    }
  }
  const support: Check = (value, path) => {
    const { kind } = object(value, path)
    const common = { id, kind: oneOf(String(kind)), target: target(kind === 'pin' ? 'bore' : undefined) }
    switch (kind) {
      case 'fixed': return record(common)(value, path)
      case 'pin': return record({ ...common, restraint: oneOf('radial', 'xyz') })(value, path)
      case 'roller': return record({ ...common, axis: oneOf(...axes) })(value, path)
      default: field(path + '.kind')
    }
  }
  return record({
    supports: list(record({ node, fixX: bool, fixY: bool, fixZ: bool }, { directions: list(vector) })),
    loadCases: list(record({ id: unique(cases), forces: list(record({ node, fx: finite, fy: finite, fz: finite })) }, { loads: list(load) }), undefined, 1),
  }, { supportRegions: list(support), keepInRegions: list(record({ id, number: count, target: target() })) })
}

const overhang = record({ direction, violationPct: number(0, 100), unsupported: index, solidAbovePlate: index,
  passiveUnsupported: index, anglesDeg: list(number(0, 90), 2) })
const stressSummary = { safetyFactor: nonNegative, p95SafetyFactor: nonNegative, interiorMaxVonMises: nonNegative,
  interiorSafetyFactor: nonNegative }
const metrics = record({ initialMass: nonNegative, mass: nonNegative, saved: finite, maxDeflection: nonNegative },
  { ...stressSummary, peakNearBoundary: bool })
const stressStatus = record({ active: bool, coverage: index, peakMPa: nonNegative, pNormMPa: nonNegative, limitMPa: limit, satisfied: bool },
  { subproblemConverged: bool })
const sample = record({ iteration: index, compliance: finite, volFrac: nonNegative },
  { maxVonMises: nonNegative, stressPeakMPa: nonNegative })

function refinedMesh(value: unknown, path: string, grid: Grid3D) {
  record({ positions: () => {}, tetrahedra: () => {}, neighbors: () => {}, levels: () => {}, bricks: () => {},
    centroids: () => {}, volumes: () => {}, stats: record({ nodes: count, elements: count, levelCounts: list(index, 3),
      minEdgeMm: positive, maxEdgeMm: positive, minJacobian: positive, minQuality: positive }),
    leaves: list(record({ origin: list(index, 3), size: count, level: number(0, 2, true) })),
    leafOffsets: () => {}, owners: () => {}, dimensions: list(count, 3), pitch: list(positive, 3) })(value, path)
  const mesh = value as AdaptiveMesh3D
  const { nodes, elements, levelCounts } = mesh.stats
  if (elements > maxAdaptiveTetrahedra3D || levelCounts.reduce((sum, n) => sum + n, 0) !== elements || !mesh.leaves.length) dimensions(path)
  if (mesh.leaves.some(leaf => leaf.size !== 4 / 2 ** leaf.level ||
    leaf.origin.some((n, axis) => n % leaf.size !== 0 || n + leaf.size > mesh.dimensions[axis]))) dimensions(path + '.leaves')
  typed(mesh.positions, Float64Array, path + '.positions', nodes * 3, Number.isFinite)
  typed(mesh.tetrahedra, Uint32Array, path + '.tetrahedra', elements * 4, n => n < nodes)
  typed(mesh.neighbors, Int32Array, path + '.neighbors', elements * 4, n => n >= -1 && n < elements)
  typed(mesh.levels, Uint8Array, path + '.levels', elements, n => n <= 2)
  typed(mesh.bricks, Uint32Array, path + '.bricks', elements, n => n < elementCount(grid))
  typed(mesh.centroids, Float64Array, path + '.centroids', elements * 3, Number.isFinite)
  typed(mesh.volumes, Float64Array, path + '.volumes', elements, n => n > 0 && Number.isFinite(n))
  typed(mesh.leafOffsets, Uint32Array, path + '.leafOffsets', mesh.leaves.length + 1, n => n <= elements)
  if (mesh.leafOffsets[0] !== 0 || mesh.leafOffsets.at(-1) !== elements ||
    !mesh.leafOffsets.every((n, i) => i === 0 || n >= mesh.leafOffsets[i - 1])) dimensions(path + '.leafOffsets')
  typed(mesh.owners, Int32Array, path + '.owners', mesh.dimensions.reduce((a, b) => a * b), n => n >= -1 && n < mesh.leaves.length)
  return elements
}

function solved(value: unknown, path: string, grid: Grid3D, type: ElementType3D, liquid: boolean) {
  const frame = record({ iteration: index, done: bool, compliance: nonNegative, volFrac: fraction, change: infinityChange,
    maxVonMises: nonNegative, p95VonMises: nonNegative, metrics, density: () => {}, vonMises: () => {} },
    { converged: bool, stage: oneOf('fine'), beta: positive, stressConstraint: stressStatus, overhang,
      targetVolFrac: fraction, lambda: finite, phi: () => {} })
  record({ frame, state: oneOf('paused', 'complete'), samples: list(sample) },
    { solver: () => {}, refinedMesh: () => {}, runStressMPa: limit, verification: () => {} })(value, path)
  const data = value as Solved3D
  const density = typed(data.frame.density, Float64Array, path + '.frame.density', undefined, unit)
  let length = elementCount(grid, type)
  if (type === 'adaptiveTet4') {
    length = data.refinedMesh === undefined ? density.length : refinedMesh(data.refinedMesh, path + '.refinedMesh', grid)
    if (length < 1 || length > maxAdaptiveTetrahedra3D) dimensions(path + '.frame.density')
  } else if (data.refinedMesh !== undefined) field(path + '.refinedMesh')
  if (density.length !== length) dimensions(path + '.frame.density')
  const vm = typed(data.frame.vonMises, Float64Array, path + '.frame.vonMises', undefined, stress)
  if (vm.length !== 0 && vm.length !== length) dimensions(path + '.frame.vonMises')
  if (liquid || data.frame.phi !== undefined) typed(data.frame.phi, Float64Array, path + '.frame.phi', elementCount(grid), Number.isFinite)
  if (data.solver !== undefined) {
    const key = path + '.solver'
    const solver = object(data.solver, key)
    if (liquid) {
      record({ kind: oneOf('levelSet'), phi: () => {}, iteration: index })(solver, key)
      typed(solver.phi, Float64Array, key + '.phi', elementCount(grid), Number.isFinite)
    } else {
      record({ kind: oneOf('simp'), design: () => {}, iteration: index, maxIter: count },
        { beta: number(0, 32), eta: fraction, stageIterations: index, change: infinityChange, stressStart: index,
          optimizer: record({}, {
            stress: record({ active: bool, adaptiveStart: bool, move: positive }, { violation: nonNegative, normalization: positive }),
            mma: (value, path) => {
              record({ previous: () => {}, older: () => {}, distance: () => {}, history: index, y1: nonNegative,
                y2: nonNegative, y: () => {}, constraints: number(0, maxMmaConstraints3D, true) })(value, path)
              const mma = object(value, path)
              const previous = typed(mma.previous, Float64Array, path + '.previous', undefined, unit)
              if (previous.length > length) dimensions(path + '.previous')
              typed(mma.older, Float64Array, path + '.older', previous.length, unit)
              typed(mma.distance, Float64Array, path + '.distance', previous.length, stress)
              typed(mma.y, Float64Array, path + '.y', maxMmaConstraints3D, stress)
            },
          }),
        })(solver, key)
      typed(solver.design, Float64Array, key + '.design', length, unit)
    }
  }
  for (let i = 1; i < data.samples.length; i++) {
    if (data.samples[i].iteration < data.samples[i - 1].iteration) field(`${path}.samples[${i}].iteration`)
  }
  if (data.verification !== undefined) {
    const key = path + '.verification'
    record({ threshold, result: record({ density: () => {}, vonMises: () => {}, compliance: nonNegative, maxDeflection: nonNegative,
      relativeResidual: nonNegative, iterations: index, maxVonMises: nonNegative, p95VonMises: nonNegative, engine: oneOf('wasm', 'js'),
      solidFraction: fraction, mass: nonNegative, disconnectedRemoved: index, unstableRemoved: index, peakNearBoundary: bool },
    { ...stressSummary, overhang }) })(data.verification, key)
    typed(data.verification.result.density, Float64Array, key + '.result.density', length, bit)
    typed(data.verification.result.vonMises, Float64Array, key + '.result.vonMises', length, stress)
  }
}

/** Resolved grid for a loaded project: persisted counts when saved, else the legacy preset resolver. */
export function projectGrid3D({ model, mesh }: Pick<Project3D, 'model' | 'mesh'>): Grid3D {
  if (model.kind === 'cad') return model.grid
  if (model.grid) return { ...model.size, ...model.grid }
  return legacyPresetGrid3D(model.preset, mesh.resolution, mesh.elementType === 'adaptiveTet4', model.size).grid
}

export function serializeProject3D(project: Project3D): string {
  return JSON.stringify(encodeValue(project))
}

export function parseProject3D(text: string): Project3D {
  let json: unknown
  try { json = JSON.parse(text) } catch { throw new ProjectError3D('json') }
  const envelope = json as Partial<Project3D> | null
  if (envelope?.format !== projectFormat3D) throw new ProjectError3D('format')
  if (!supportedProjectSchemaVersions3D.includes(envelope.schemaVersion as ProjectSchemaVersion3D)) throw new ProjectError3D('version')
  if (envelope.mode !== 'fem3d' && envelope.mode !== 'implicit3d') throw new ProjectError3D('mode')
  let decoded: unknown
  try { decoded = decodeValue(json) } catch (error) {
    if (error instanceof ProjectError3D) throw error
    throw new ProjectError3D('field')
  }
  record({ format: oneOf(projectFormat3D), schemaVersion: oneOf(...supportedProjectSchemaVersions3D), mode: oneOf('fem3d', 'implicit3d'),
    savedAt: (value, path) => {
      if (typeof value !== 'string' || !/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{3})?Z$/.test(value) ||
        !Number.isFinite(Date.parse(value)) || new Date(value).toISOString() !== value.replace(/(?<!\.\d{3})Z$/, '.000Z')) field(path)
    },
    appVersion: string, title: string, model, material: oneOf(...Object.keys(materials)),
    mesh: record({ elementType: oneOf('hex8', 'tet4', 'adaptiveTet4'), resolution: number(0, studioTier3D, true) }, { adaptive }),
    params: () => {},
    controls: record({ rminManual: bool, branching: record({ enabled: bool, strength: fraction }),
      stressLimit: record({ enabled: bool }, { manualMPa: number(1, maxStressLimit3D) }) }, { overhang: direction }),
    view: record({ mode: oneOf(...viewChoices3D.map(([value]) => value)), sections: list(fraction, 3), threshold,
      smoothing: number(0, maxSmoothingPasses3D, true), renderQuality: oneOf(...renderQualities3D.map(([value]) => value)) }),
  }, { implicit, boundary: () => {}, solved: () => {} })(decoded, '')
  const project = decoded as Project3D
  if (project.schemaVersion === 1 && project.model.kind === 'preset' && project.model.grid !== undefined) field('model.grid')
  if ((project.implicit !== undefined) !== (project.mode === 'implicit3d')) field('implicit')
  const { mesh } = project
  const grid = projectGrid3D(project)
  params(grid)(project.params, 'params')
  if (project.params.penalStart !== undefined && project.params.penalStart > project.params.penal) field('params.penalStart')
  if (project.boundary !== undefined) boundary(grid)(project.boundary, 'boundary')
  if (project.solved !== undefined) solved(project.solved, 'solved', grid, mesh.elementType, project.implicit?.settings.style === 'organicBionic')
  return project
}
