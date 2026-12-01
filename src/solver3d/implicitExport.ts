import { export3mf3D, exportObj3D, exportStl3D } from './export3d'
import { createImplicitEvaluator, type ImplicitField, type ImplicitSettings, type Point3 } from './implicitSdf'
import { marchPaddedScalar3D } from './marchingCubes'
import { validateSurface3D } from './surfaceValidation3d'

export const implicitExportResolutions = [64, 96, 128] as const
export type ImplicitExportResolution = typeof implicitExportResolutions[number]

const triangleBudget = 600_000

/** Extract the zero set on an approximately isotropic, air-padded grid in mm.
 * The shared evaluator supplies the complete composition, so the exposed
 * sheets of an open carved lattice have closed walls at the topology cut. */
export function extractImplicitSurface(field: ImplicitField, settings: ImplicitSettings, resolution: ImplicitExportResolution,
  sectionMax = field.size) {
  if (!implicitExportResolutions.includes(resolution)) throw new RangeError('Unsupported implicit voxel resolution')
  if (sectionMax.some(span => span <= 0)) return { vertices: new Float64Array(), triangles: new Uint32Array() }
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
  return marchPaddedScalar3D(samples, nx, ny, nz, triangleBudget, coordinate, (lo, _hi, fraction, axis) => {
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
}

export function prepareImplicitExport(field: ImplicitField, settings: ImplicitSettings, resolution: ImplicitExportResolution) {
  const surface = extractImplicitSurface(field, settings, resolution)
  const valid = validateSurface3D(surface)
  const stl = valid.stl ? exportStl3D(surface, true) : undefined
  const obj = valid.obj ? new TextEncoder().encode(exportObj3D(surface, true)).buffer : undefined
  const threeMf = valid.obj ? export3mf3D(surface, true) : undefined
  return { vertices: surface.vertices.length / 3, triangles: surface.triangles.length / 3, valid, stl, obj, threeMf }
}
