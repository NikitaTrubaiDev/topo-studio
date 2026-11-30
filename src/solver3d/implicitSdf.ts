import { tetVolumeFraction } from './elementT4'
import { elementCount, type ElementType3D, type Grid3D } from './types3d'
import type { AdaptiveMesh3D } from './adaptiveMesh3d'
import type { PassiveMasks } from '../solver/types'

export const tpmsTypes = ['gyroid', 'schwarzP', 'diamond', 'lidinoid'] as const
export type TpmsType = typeof tpmsTypes[number]
export type Point3 = [number, number, number]

export interface ImplicitSettings {
  lattice: TpmsType
  composition: 'gradedLattice' | 'hybridCore'
  driver: 'density' | 'stress' | 'uniform'
  cellSizeMm: number
  minWallMm: number
  maxWallMm: number
  shellThicknessMm: number
  blendMm: number
}

export interface ImplicitField {
  size: Point3
  dimensions: Point3
  /** Cell-centered, X fastest, in RGBA order: density, stress, solid SDF, topology SDF. */
  rgba: Float32Array
  /** Independent void SDF so a cutout can border a solid boss. */
  voidSdf?: Float32Array
  hasSolid: boolean
  stressReference: number
}

export interface ImplicitFieldInput {
  grid: Grid3D
  elementType: ElementType3D
  mesh?: AdaptiveMesh3D
  density: ArrayLike<number>
  stress?: ArrayLike<number>
  stressReference?: number
  passive?: PassiveMasks
  threshold: number
}

export const defaultImplicitSettings: ImplicitSettings = {
  lattice: 'gyroid', composition: 'gradedLattice', driver: 'density',
  cellSizeMm: 24, minWallMm: 1.8, maxWallMm: 3.6, shellThicknessMm: 0, blendMm: 1,
}

const clamp01 = (value: number) => Math.min(1, Math.max(0, value))
const mix = (a: number, b: number, t: number) => a + (b - a) * t

/** Signed distance to [0, width] × [0, height] × [0, depth]. */
export function sdBox(x: number, y: number, z: number, size: Point3) {
  const a = Math.max(-x, x - size[0]), b = Math.max(-y, y - size[1]), c = Math.max(-z, z - size[2])
  return Math.sqrt(Math.max(a, 0) ** 2 + Math.max(b, 0) ** 2 + Math.max(c, 0) ** 2) + Math.min(Math.max(a, b, c), 0)
}

export function smin(a: number, b: number, k: number) {
  const h = k > 0 ? Math.max(k - Math.abs(a - b), 0) / k : 0
  return Math.min(a, b) - 0.25 * k * h * h
}

export const smax = (a: number, b: number, k: number) => -smin(-a, -b, k)

/** Evaluate the dimensionless function and its derivatives in phase coordinates. */
export function tpmsValueGradient(type: TpmsType, x: number, y: number, z: number, out: Float64Array) {
  const sx = Math.sin(x), sy = Math.sin(y), sz = Math.sin(z)
  const cx = Math.cos(x), cy = Math.cos(y), cz = Math.cos(z)
  switch (type) {
    case 'gyroid':
      out[0] = sx * cy + sy * cz + sz * cx
      out[1] = cx * cy - sz * sx
      out[2] = cy * cz - sx * sy
      out[3] = cz * cx - sy * sz
      break
    case 'schwarzP':
      out[0] = cx + cy + cz
      out[1] = -sx
      out[2] = -sy
      out[3] = -sz
      break
    case 'diamond':
      out[0] = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz
      out[1] = cx * sy * sz + cx * cy * cz - sx * sy * cz - sx * cy * sz
      out[2] = sx * cy * sz - sx * sy * cz + cx * cy * cz - cx * sy * sz
      out[3] = sx * sy * cz - sx * cy * sz - cx * sy * sz + cx * cy * cz
      break
    case 'lidinoid': {
      const s2x = 2 * sx * cx, s2y = 2 * sy * cy, s2z = 2 * sz * cz
      const c2x = cx * cx - sx * sx, c2y = cy * cy - sy * sy, c2z = cz * cz - sz * sz
      out[0] = 0.5 * (s2x * cy * sz + s2y * cz * sx + s2z * cx * sy - c2x * c2y - c2y * c2z - c2z * c2x) + 0.15
      out[1] = 0.5 * (2 * c2x * cy * sz + s2y * cz * cx - s2z * sx * sy) + s2x * (c2y + c2z)
      out[2] = 0.5 * (2 * c2y * cz * sx + s2z * cx * cy - s2x * sy * sz) + s2y * (c2z + c2x)
      out[3] = 0.5 * (2 * c2z * cx * sy + s2x * cy * cz - s2y * sz * sx) + s2z * (c2x + c2y)
      break
    }
  }
}

export const tpmsGradientFloor = 0.35

/** Hardware matches the same cell-centered, clamp-to-edge interpolation. */
export function sampleImplicitField(field: ImplicitField, x: number, y: number, z: number, out = new Float64Array(5)) {
  const [nx, ny, nz] = field.dimensions
  const cx = Math.max(0, Math.min(nx - 1, x * nx / field.size[0] - 0.5))
  const cy = Math.max(0, Math.min(ny - 1, y * ny / field.size[1] - 0.5))
  const cz = Math.max(0, Math.min(nz - 1, z * nz / field.size[2] - 0.5))
  const x0 = Math.floor(cx), y0 = Math.floor(cy), z0 = Math.floor(cz)
  const dx = Math.min(1, nx - 1 - x0), dy = Math.min(1, ny - 1 - y0) * nx
  const dz = Math.min(1, nz - 1 - z0) * nx * ny
  const base = (z0 * ny + y0) * nx + x0
  const tx = cx - x0, ty = cy - y0, tz = cz - z0
  for (let i = 0; i < 4; i++) out[i] = trilinear(field.rgba, 4 * base + i, 4 * dx, 4 * dy, 4 * dz, tx, ty, tz)
  out[4] = field.voidSdf ? trilinear(field.voidSdf, base, dx, dy, dz, tx, ty, tz) : 0
  return out
}

function trilinear(a: Float32Array, i: number, dx: number, dy: number, dz: number, tx: number, ty: number, tz: number) {
  return mix(
    mix(mix(a[i], a[i + dx], tx), mix(a[i + dy], a[i + dy + dx], tx), ty),
    mix(mix(a[i + dz], a[i + dz + dx], tx), mix(a[i + dz + dy], a[i + dz + dy + dx], tx), ty), tz)
}

/** Compile the field and controls into an allocation-free loop for meshing and picking. */
export function createImplicitEvaluator(field: ImplicitField, settings: ImplicitSettings) {
  const wave = 2 * Math.PI / settings.cellSizeMm
  const { lattice, driver, minWallMm, maxWallMm, composition, shellThicknessMm, blendMm } = settings
  const hybrid = composition === 'hybridCore'
  const sample = new Float64Array(5), tpms = new Float64Array(4)
  return (x: number, y: number, z: number) => {
    sampleImplicitField(field, x, y, z, sample)
    tpmsValueGradient(lattice, wave * x, wave * y, wave * z, tpms)
    const gx = tpms[1], gy = tpms[2], gz = tpms[3]
    const grade = driver === 'density' ? sample[0] : driver === 'stress' ? sample[1] : 0.5
    const norm = Math.max(Math.sqrt(gx * gx + gy * gy + gz * gz), tpmsGradientFloor)
    let phi = Math.abs(tpms[0]) / (wave * norm) - 0.5 * mix(minWallMm, maxWallMm, grade)
    const domain = sdBox(x, y, z, field.size)
    if (hybrid || shellThicknessMm > 0) {
      const envelope = hybrid ? sample[3] : domain
      const skin = shellThicknessMm > 0 ? shellThicknessMm : minWallMm
      phi = smin(phi, -envelope - skin, blendMm)
      if (hybrid) phi = Math.max(phi, envelope)
    }
    if (field.hasSolid) phi = smin(phi, sample[2], blendMm)
    if (field.voidSdf) phi = smax(phi, -sample[4], blendMm)
    return Math.max(domain, phi)
  }
}

export function evaluateImplicitSdf(field: ImplicitField, settings: ImplicitSettings, x: number, y: number, z: number) {
  return createImplicitEvaluator(field, settings)(x, y, z)
}

/** Keep CPU samples exactly representable in the linearly filterable GPU half-float textures. */
function halfFloat(value: number) {
  if (value === 0) return 0
  const quantum = 2 ** Math.max(-24, Math.floor(Math.log2(Math.abs(value))) - 10)
  return Math.round(value / quantum) * quantum
}

/** Nearest interface approximation in mm, with exact axial crossing fractions at adjoining centers. */
function signedField(values: Float32Array, levels: Point3, pitch: Point3, iso: number, far: number) {
  const count = values.length
  const inside = Uint8Array.from(values, value => Number(value >= iso))
  const output = new Float32Array(count)
  if (!inside.some(Boolean)) return output.fill(far)
  if (inside.every(Boolean)) return output.fill(-far)

  const distance = new Float64Array(count)
  const sites = new Int32Array(count)
  const length = Math.max(...levels)
  const parabola = new Int32Array(length), breaks = new Float64Array(length + 1)
  const line = new Float64Array(length), owners = new Int32Array(length)
  const [nx, ny, nz] = levels
  const strides: Point3 = [1, nx, nx * ny]

  // Separable lower envelope of squared distances to opposite cell centers.
  for (const target of [0, 1]) {
    for (let i = 0; i < count; i++) {
      distance[i] = inside[i] === target ? 0 : Infinity
      sites[i] = i
    }
    for (let axis = 0; axis < 3; axis++) {
      const stride = strides[axis], n = levels[axis], scale = pitch[axis] ** 2
      for (let block = 0; block < count; block += stride * n) for (let offset = 0; offset < stride; offset++) {
        const start = block + offset
        let last = -1
        for (let i = 0; i < n; i++) {
          const index = start + i * stride
          line[i] = distance[index]
          owners[i] = sites[index]
          if (!Number.isFinite(line[i])) continue
          let cross = -Infinity
          while (last >= 0) {
            const previous = parabola[last]
            cross = (line[i] - line[previous]) / (2 * scale * (i - previous)) + (i + previous) / 2
            if (cross > breaks[last]) break
            last--
          }
          parabola[++last] = i
          breaks[last] = last === 0 ? -Infinity : cross
        }
        if (last < 0) continue
        breaks[last + 1] = Infinity
        let best = 0
        for (let i = 0; i < n; i++) {
          while (breaks[best + 1] < i) best++
          const p = parabola[best], index = start + i * stride
          distance[index] = line[p] + scale * (i - p) ** 2
          sites[index] = owners[p]
        }
      }
    }
    for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
      if (inside[i] === target) continue
      const site = sites[i]
      const dx = Math.abs(x - site % nx), dy = Math.abs(y - (Math.floor(site / nx) % ny))
      const dz = Math.abs(z - Math.floor(site / (nx * ny)))
      let magnitude = Math.sqrt((Math.max(0, dx - 0.5) * pitch[0]) ** 2
        + (Math.max(0, dy - 0.5) * pitch[1]) ** 2 + (Math.max(0, dz - 0.5) * pitch[2]) ** 2)
      if (dx + dy + dz === 1) {
        magnitude = Math.sqrt(distance[i]) * Math.abs((values[i] - iso) / (values[i] - values[site]))
      }
      output[i] = halfFloat((target ? 1 : -1) * Math.max(far * 1e-7, magnitude))
    }
  }
  return output
}

export function buildImplicitField({ grid, elementType, mesh, density, stress, stressReference, passive, threshold }: ImplicitFieldInput): ImplicitField {
  const size: Point3 = [grid.widthMm, grid.heightMm, grid.depthMm]
  const bricks: Point3 = [grid.nelx, grid.nely, grid.nelz]
  if (elementType === 'adaptiveTet4' && !mesh) throw new RangeError('Adaptive Tet4 field requires its mesh')
  const adaptive = elementType === 'adaptiveTet4' ? mesh : undefined
  const dimensions = adaptive?.dimensions ?? bricks
  const expected = adaptive?.volumes.length ?? elementCount(grid, elementType)
  if (density.length !== expected || (stress && stress.length !== expected) || !(threshold > 0 && threshold < 1)
    || !size.every(value => Number.isFinite(value) && value > 0 && value <= 10000)
    || !dimensions.every(value => Number.isInteger(value) && value > 0)) throw new RangeError('Invalid implicit field input')
  const [nx, ny, nz] = dimensions
  const count = nx * ny * nz
  const pitch: Point3 = [size[0] / nx, size[1] / ny, size[2] / nz]
  let peak = stressReference && Number.isFinite(stressReference) && stressReference > 0 ? stressReference : 0
  if (!peak && stress) for (let i = 0; i < stress.length; i++) if (Number.isFinite(stress[i])) peak = Math.max(peak, stress[i])
  const rho = new Float32Array(count), normalizedStress = new Float32Array(count)
  const solid = new Float32Array(count), voidMask = new Float32Array(count)
  const stressAt = (i: number) => stress && peak && Number.isFinite(stress[i]) ? Math.max(0, stress[i]) / peak : 0
  function restrict(start: number, end: number) {
    let mass = 0, weightedStress = 0, total = 0
    for (let e = start; e < end; e++) {
      if (!Number.isFinite(density[e])) throw new RangeError('Non-finite implicit density')
      const weight = adaptive ? adaptive.volumes[e] : elementType === 'tet4' ? tetVolumeFraction(e - start) : 1
      mass += weight * clamp01(density[e])
      weightedStress += weight * stressAt(e)
      total += weight
    }
    return [clamp01(mass / total), clamp01(weightedStress / total)]
  }
  // Adaptive voxels use the volume average of their owning octree leaf,
  // preserving the refinement scale instead of averaging to the base bricks.
  const leaves = adaptive?.leaves.map((_, i) => restrict(adaptive.leafOffsets[i], adaptive.leafOffsets[i + 1]))
  const tets = elementType === 'tet4' ? 5 : 1
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    const brick = (Math.floor(z * bricks[2] / nz) * bricks[1] + Math.floor(y * bricks[1] / ny)) * bricks[0]
      + Math.floor(x * bricks[0] / nx)
    const [value, stressValue] = adaptive && leaves ? leaves[adaptive.owners[i]] : restrict(i * tets, (i + 1) * tets)
    const cut = Boolean(passive?.void?.[brick]), boss = !cut && Boolean(passive?.solid?.[brick])
    solid[i] = Number(boss)
    voidMask[i] = Number(cut)
    rho[i] = cut ? 0 : boss ? 1 : value
    normalizedStress[i] = cut ? 0 : stressValue
  }
  const far = halfFloat(Math.hypot(...size))
  const hasSolid = solid.some(Boolean)
  const bossSdf = signedField(solid, dimensions, pitch, 0.5, far)
  const voidSdf = voidMask.some(Boolean) ? signedField(voidMask, dimensions, pitch, 0.5, far) : undefined
  const topology = signedField(rho, dimensions, pitch, threshold, far)
  const rgba = new Float32Array(4 * count)
  for (let i = 0; i < count; i++) {
    rgba[4 * i] = halfFloat(rho[i])
    rgba[4 * i + 1] = halfFloat(normalizedStress[i])
    rgba[4 * i + 2] = bossSdf[i]
    rgba[4 * i + 3] = topology[i]
  }
  return { size, dimensions, rgba, voidSdf, hasSolid, stressReference: peak }
}

export function estimateImplicitFill(field: ImplicitField, settings: ImplicitSettings, samples = 8192) {
  const evaluate = createImplicitEvaluator(field, settings)
  // Low-discrepancy samples avoid periodically aligning with the lattice cells.
  const fract = (value: number) => value - Math.floor(value)
  let inside = 0
  for (let i = 1; i <= samples; i++) {
    const x = field.size[0] * fract(0.5 + i * 0.8191725133961645)
    const y = field.size[1] * fract(0.5 + i * 0.6710436067037893)
    const z = field.size[2] * fract(0.5 + i * 0.5497004779019703)
    if (evaluate(x, y, z) < 0) inside++
  }
  return inside / samples
}
