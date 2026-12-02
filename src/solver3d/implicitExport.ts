import { export3mf3D, exportObj3D, exportStl3D } from './export3d'
import { analyticalFeatureDistance, createImplicitEvaluator, type ImplicitField, type ImplicitSettings, type Point3 } from './implicitSdf'
import { marchPaddedScalar3D } from './marchingCubes'
import { surfaceValidator3D, type SurfaceValidity3D } from './surfaceValidation3d'
import type { Surface3D } from './surface3d'

export const implicitExportResolutions = [64, 96, 128, 192, 256] as const
export type ImplicitExportResolution = typeof implicitExportResolutions[number]

/** The CadTriangleBudgetError guard rejects larger exports before they exhaust memory. */
export const implicitTriangleBudget = 2_000_000

/** Newton projection of the marching-cubes vertices onto the exact zero set. */
export const implicitProjection = { steps: 2, differenceVoxels: 0.25, clampVoxels: 0.5, featureToleranceMm: 1e-6 } as const

/** Extract the zero set on an approximately isotropic, air-padded grid in mm.
 * The shared evaluator supplies the complete composition, so the exposed
 * sheets of an open carved lattice have closed walls at the topology cut.
 * Vertices are then projected onto φ = 0 unless `project` is false. */
export function extractImplicitSurface(field: ImplicitField, settings: ImplicitSettings, resolution: ImplicitExportResolution,
  sectionMax = field.size, project = true): Surface3D {
  const { surface, projected } = extractProjectedSurface(field, settings, resolution, sectionMax, project)
  return projected ? { ...surface, vertices: projected } : surface
}

/** The marching-cubes surface and, when requested, its projected vertex positions. */
function extractProjectedSurface(field: ImplicitField, settings: ImplicitSettings, resolution: ImplicitExportResolution,
  sectionMax: readonly number[], project: boolean): { surface: Surface3D; projected?: Float64Array } {
  if (!implicitExportResolutions.includes(resolution)) throw new RangeError('Unsupported implicit voxel resolution')
  if (sectionMax.some(span => span <= 0)) return { surface: { vertices: new Float64Array(), triangles: new Uint32Array() } }
  const evaluate = createImplicitEvaluator(field, settings)
  const longest = Math.max(...field.size)
  const cells = sectionMax.map(span => Math.max(3, Math.ceil(resolution * (span / longest))))
  const pitch = sectionMax.map((span, axis) => span / cells[axis])
  const [nx, ny, nz] = cells.map(n => n + 2)
  const strides: Point3 = [1, nx, nx * ny]
  const samples = new Float32Array(nx * ny * nz)
  const coordinate = (axis: number, offset: number) =>
    offset - 0.5 === cells[axis] ? sectionMax[axis] : (offset - 0.5) * pitch[axis]
  const coordinates = [nx, ny, nz].map((length, axis) => Float64Array.from({ length }, (_, i) => coordinate(axis, i)))
  const sample = evaluate.grid(coordinates)
  const clipped = sectionMax !== field.size
  const epsilon = longest * 1e-8
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    let phi = sample(x, y, z)
    if (clipped) phi = Math.max(phi, coordinates[0][x] - sectionMax[0],
      coordinates[1][y] - sectionMax[1], coordinates[2][z] - sectionMax[2])
    if (!Number.isFinite(phi)) throw new RangeError('Non-finite implicit SDF')
    samples[i] = phi < 0 ? Math.max(epsilon, -phi) : -Math.max(epsilon, phi)
  }
  const surface = marchPaddedScalar3D(samples, nx, ny, nz, implicitTriangleBudget, coordinate, (lo, _hi, fraction, axis) => {
    const start = Math.floor(lo / strides[axis]) % (cells[axis] + 2)
    const low = start === 0, cap = low || start === cells[axis]
    if (!cap && !field.analyticalFeatures?.length) return fraction
    const point: Point3 = [coordinate(0, lo % nx), coordinate(1, Math.floor(lo / nx) % ny),
      coordinate(2, Math.floor(lo / strides[2]))]
    let inside = samples[lo] > 0 ? 0 : 1, outside = 1 - inside
    // Clip against the exact plane before searching the in-domain half.
    if (cap) {
      point[axis] = low ? 0 : sectionMax[axis]
      if (evaluate(...point) <= 0) return 0.5
      outside = 0.5
    }
    // Refine vertices against the analytical surface before tessellation.
    for (let step = 0; step < 12; step++) {
      const mid = (inside + outside) / 2
      point[axis] = coordinate(axis, start + mid)
      if (evaluate(...point) < 0) inside = mid
      else outside = mid
    }
    return (inside + outside) / 2
  }, undefined, true)
  if (!project || !surface.vertices.length) return { surface }
  const projected = surface.vertices.slice()
  projectOntoZeroSet(projected, evaluate, field, pitch as Point3, sectionMax)
  return { surface, projected }
}

/** Move each vertex up to two Newton steps v ← v − φ∇φ/|∇φ|² along central
 * differences of the shared evaluator, so facets follow the exact SDF rather
 * than its linear interpolation between samples. Vertices on the clip planes
 * and on analytical features (already exact by bisection) stay put, and every
 * step and the total move are clamped to half a voxel. */
function projectOntoZeroSet(vertices: Float64Array, evaluate: (x: number, y: number, z: number) => number,
  field: ImplicitField, pitch: Point3, sectionMax: readonly number[]) {
  const features = field.analyticalFeatures ?? []
  const { steps, differenceVoxels, clampVoxels, featureToleranceMm } = implicitProjection
  const h = pitch.map(p => differenceVoxels * p)
  const limit = clampVoxels * Math.min(...pitch)
  const point: Point3 = [0, 0, 0]
  for (let v = 0; v < vertices.length; v += 3) {
    const x0 = vertices[v], y0 = vertices[v + 1], z0 = vertices[v + 2]
    if (x0 === 0 || y0 === 0 || z0 === 0 || x0 === sectionMax[0] || y0 === sectionMax[1] || z0 === sectionMax[2]) continue
    if (features.some(feature => Math.abs(analyticalFeatureDistance(feature, x0, y0, z0)) <= featureToleranceMm)) continue
    point[0] = x0; point[1] = y0; point[2] = z0
    for (let step = 0; step < steps; step++) {
      const phi = evaluate(...point)
      if (phi === 0) break
      const gx = (evaluate(point[0] + h[0], point[1], point[2]) - evaluate(point[0] - h[0], point[1], point[2])) / (2 * h[0])
      const gy = (evaluate(point[0], point[1] + h[1], point[2]) - evaluate(point[0], point[1] - h[1], point[2])) / (2 * h[1])
      const gz = (evaluate(point[0], point[1], point[2] + h[2]) - evaluate(point[0], point[1], point[2] - h[2])) / (2 * h[2])
      const squared = gx * gx + gy * gy + gz * gz
      if (!(squared > 1e-12) || !Number.isFinite(phi)) break
      let dx = phi * gx / squared, dy = phi * gy / squared, dz = phi * gz / squared
      const length = Math.hypot(dx, dy, dz)
      if (length > limit) {
        dx *= limit / length; dy *= limit / length; dz *= limit / length
      }
      point[0] -= dx; point[1] -= dy; point[2] -= dz
      // The total displacement also stays within half a voxel of the sample.
      const ex = point[0] - x0, ey = point[1] - y0, ez = point[2] - z0, total = Math.hypot(ex, ey, ez)
      if (total > limit) {
        point[0] = x0 + ex * limit / total; point[1] = y0 + ey * limit / total; point[2] = z0 + ez * limit / total
      }
    }
    // Stay strictly inside the clip box so cap vertices remain the only ones on its planes.
    for (let axis = 0; axis < 3; axis++) {
      const value = point[axis], max = sectionMax[axis]
      vertices[v + axis] = value > 0 && value < max && Number.isFinite(value) ? value : [x0, y0, z0][axis]
    }
  }
}

export const implicitExportFormats = ['stl', 'obj', 'threeMf'] as const
export type ImplicitExportFormat = typeof implicitExportFormats[number]

export interface ImplicitExportResult {
  vertices: number
  triangles: number
  valid: SurfaceValidity3D
  /** Whether the export kept the Newton-projected vertices. */
  projected?: boolean
  /** Undefined when the format was not requested or its precision is not valid. */
  stl: ArrayBuffer | undefined
  obj: ArrayBuffer | undefined
  threeMf: ArrayBuffer | undefined
}

/** Extract, project and validate an export surface at both file precisions. */
export function prepareImplicitSurface(field: ImplicitField, settings: ImplicitSettings, resolution: ImplicitExportResolution) {
  const { surface: base, projected } = extractProjectedSurface(field, settings, resolution, field.size, true)
  const validate = surfaceValidator3D(base.triangles, base.vertices.length / 3)
  const check = (vertices: Float64Array, rejected?: Uint8Array, both = true): SurfaceValidity3D => {
    if (!validate) return { obj: false, stl: false }
    const obj = validate(vertices, rejected)
    return { obj, stl: obj || both ? validate(Float32Array.from(vertices), rejected) : false }
  }
  // Projection never trades away a manifold, watertight export: vertices of
  // rejected facets fall back to their marching-cubes positions, and if that
  // does not settle within a few rounds the whole surface does.
  if (validate && projected) {
    const candidate = projected.slice()
    for (let round = 0; round < 4; round++) {
      const rejected = new Uint8Array(candidate.length / 3)
      const valid = check(candidate, rejected, false)
      if (valid.obj && valid.stl) return { surface: { ...base, vertices: candidate }, valid, projected: true }
      let reverted = 0
      for (let v = 0; v < rejected.length; v++) {
        if (!rejected[v] || candidate[3 * v] === base.vertices[3 * v] && candidate[3 * v + 1] === base.vertices[3 * v + 1]
          && candidate[3 * v + 2] === base.vertices[3 * v + 2]) continue
        candidate.set(base.vertices.subarray(3 * v, 3 * v + 3), 3 * v)
        reverted++
      }
      if (!reverted) break
    }
  }
  return { surface: base, valid: check(base.vertices), projected: false }
}

/** Serialize the export surface. `formats` (default: all three) selects which
 * buffers are built; the others stay undefined, so a single-format export holds
 * one serialized file in memory instead of three. The surface and its validity
 * do not depend on `formats`, so every built buffer is byte-identical to the
 * same buffer of a full export. */
export function prepareImplicitExport(field: ImplicitField, settings: ImplicitSettings,
  resolution: ImplicitExportResolution, formats: readonly ImplicitExportFormat[] = implicitExportFormats): ImplicitExportResult {
  if (!formats.length || formats.some(format => !implicitExportFormats.includes(format))) {
    throw new RangeError('Unsupported implicit export format')
  }
  const { surface, valid, projected } = prepareImplicitSurface(field, settings, resolution)
  const stl = valid.stl && formats.includes('stl') ? exportStl3D(surface, true) : undefined
  const obj = valid.obj && formats.includes('obj') ? new TextEncoder().encode(exportObj3D(surface, true)).buffer : undefined
  const threeMf = valid.obj && formats.includes('threeMf') ? export3mf3D(surface, true) : undefined
  return { vertices: surface.vertices.length / 3, triangles: surface.triangles.length / 3, valid, projected, stl, obj, threeMf }
}
