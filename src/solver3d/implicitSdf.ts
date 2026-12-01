import { tetVolumeFraction } from './elementT4'
import { elementCount, type AnalyticalFeature3D, type ElementType3D, type Grid3D, type Vector3D } from './types3d'
import type { AdaptiveMesh3D } from './adaptiveMesh3d'
import type { PassiveMasks } from '../solver/types'

export const tpmsTypes = ['gyroid', 'schwarzP', 'diamond', 'lidinoid'] as const
export type TpmsType = typeof tpmsTypes[number]
export type Point3 = [number, number, number]

export interface ImplicitSettings {
  style?: 'skeletalBionic' | 'organicBionic' | 'tpmsLattice'
  lattice: TpmsType
  composition: 'gradedLattice' | 'hybridCore' | 'carvedLattice'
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
  analyticalFeatures?: readonly AnalyticalFeature3D[]
  /** Per-axis slope bounds of the packed trilinear channels, in mm coordinates. */
  slopes: [Point3, Point3, Point3, Point3, Point3]
}

export interface ImplicitFieldInput {
  grid: Grid3D
  elementType: ElementType3D
  mesh?: Pick<AdaptiveMesh3D, 'dimensions' | 'volumes' | 'leafOffsets' | 'owners'>
  density: ArrayLike<number>
  phi?: ArrayLike<number>
  analyticalFeatures?: readonly AnalyticalFeature3D[]
  skeletalIteration?: number
  stress?: ArrayLike<number>
  stressReference?: number
  passive?: PassiveMasks
  threshold: number
}

export const defaultImplicitSettings: ImplicitSettings = {
  lattice: 'gyroid', composition: 'gradedLattice', driver: 'density',
  cellSizeMm: 24, minWallMm: 1.8, maxWallMm: 3.6, shellThicknessMm: 0, blendMm: 1,
}

// Below the starting free-material density of all four default presets.
export const defaultImplicitThreshold = 0.35
export const skeletalImplicitThreshold = 0.5
export const isSolidImplicit = (style: ImplicitSettings['style']) => style === 'skeletalBionic' || style === 'organicBionic'

export function implicitSkinThickness({ composition, shellThicknessMm, minWallMm }: ImplicitSettings) {
  return composition === 'hybridCore' && shellThicknessMm === 0 ? minWallMm : shellThicknessMm
}

const clamp01 = (value: number) => Math.min(1, Math.max(0, value))
const mix = (a: number, b: number, t: number) => a + (b - a) * t

/** Signed distance to [0, width] × [0, height] × [0, depth]. */
const boxOrigin = [0, 0, 0] as const
export function sdBox(x: number, y: number, z: number, max: Vector3D, min: Vector3D = boxOrigin) {
  const a = Math.max(min[0] - x, x - max[0]), b = Math.max(min[1] - y, y - max[1]), c = Math.max(min[2] - z, z - max[2])
  return Math.sqrt(Math.max(a, 0) ** 2 + Math.max(b, 0) ** 2 + Math.max(c, 0) ** 2) + Math.min(Math.max(a, b, c), 0)
}

/** Euclidean signed distance to a capped circular cylinder. */
export function sdCylinder(x: number, y: number, z: number, center: Vector3D, axis: 'x' | 'y' | 'z', radius: number, halfLength: number) {
  const dx = x - center[0], dy = y - center[1], dz = z - center[2]
  const axial = Math.abs(axis === 'x' ? dx : axis === 'y' ? dy : dz) - halfLength
  const radial = Math.sqrt(axis === 'x' ? dy * dy + dz * dz : axis === 'y' ? dx * dx + dz * dz : dx * dx + dy * dy) - radius
  return Math.sqrt(Math.max(radial, 0) ** 2 + Math.max(axial, 0) ** 2) + Math.min(Math.max(radial, axial), 0)
}

export function analyticalFeatureDistance(feature: AnalyticalFeature3D, x: number, y: number, z: number) {
  return feature.kind === 'box' ? sdBox(x, y, z, feature.max, feature.min)
    : sdCylinder(x, y, z, feature.center, feature.axis, feature.radius, feature.halfLength)
}

export function smin(a: number, b: number, k: number) {
  const h = k > 0 ? Math.max(k - Math.abs(a - b), 0) / k : 0
  return Math.min(a, b) - 0.25 * k * h * h
}

export const smax = (a: number, b: number, k: number) => -smin(-a, -b, k)

function composeAnalytical(features: readonly AnalyticalFeature3D[], phi: number, x: number, y: number, z: number, blendMm: number) {
  let solid = Infinity, cut = Infinity
  for (const feature of features) {
    const distance = analyticalFeatureDistance(feature, x, y, z)
    if (feature.role === 'solid') solid = Math.min(solid, distance)
    else cut = Math.min(cut, distance)
  }
  // The cut stays sharp at the nominal radius through the boss fillet.
  return Math.max(smin(phi, solid, blendMm), -cut)
}

/** Evaluate the dimensionless function and its derivatives in phase coordinates. */
export function tpmsValueGradient(type: TpmsType, x: number, y: number, z: number, out: Float64Array) {
  const sx = Math.sin(x), sy = Math.sin(y), sz = Math.sin(z)
  const cx = Math.cos(x), cy = Math.cos(y), cz = Math.cos(z)
  tpmsFromTrig(type, sx, sy, sz, cx, cy, cz, out)
}

function tpmsFromTrig(type: TpmsType, sx: number, sy: number, sz: number,
  cx: number, cy: number, cz: number, out: Float64Array) {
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

// Uniform bounds on the phase Hessian's spectral norm, by maximum absolute row
// sum. Diamond can be written sin(x) cos(y-z) + cos(x) sin(y+z), so each
// second partial is bounded by sqrt(2).
export const tpmsCurvature: Record<TpmsType, number> = {
  gyroid: 4, schwarzP: 1, diamond: 4.25, lidinoid: 16,
}

/** Cell-centered, clamp-to-edge interpolation shared with the WebGL shader. */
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
  if (isSolidImplicit(settings.style)) return createOrganicEvaluator(field, settings.blendMm)
  const wave = 2 * Math.PI / settings.cellSizeMm
  const { lattice, driver, minWallMm, maxWallMm, composition, shellThicknessMm, blendMm } = settings
  if (!Number.isFinite(wave) || wave <= 0 || ![minWallMm, maxWallMm, shellThicknessMm, blendMm].every(Number.isFinite) ||
    minWallMm <= 0 || maxWallMm < minWallMm || shellThicknessMm < 0 || blendMm < 0) {
    throw new RangeError('Invalid implicit lattice settings')
  }
  const usesTopology = composition !== 'gradedLattice'
  const sample = new Float64Array(5), tpms = new Float64Array(4)
  const gradeChannel = minWallMm === maxWallMm || driver === 'uniform' ? undefined : driver === 'density' ? 0 : 1
  const skin = implicitSkinThickness(settings)
  const features = field.analyticalFeatures ?? []
  const useField = gradeChannel !== undefined || usesTopology || field.hasSolid || !!field.voidSdf
  function compose(domain: number, phi: number, x: number, y: number, z: number) {
    if (skin > 0) phi = smin(phi, -(usesTopology ? Math.max(sample[3], domain) : domain) - skin, blendMm)
    if (usesTopology) phi = Math.max(phi, sample[3])
    if (field.hasSolid) phi = smin(phi, sample[2], blendMm)
    phi = composeAnalytical(features, phi, x, y, z, blendMm)
    return field.voidSdf ? smax(phi, -sample[4], blendMm) : phi
  }
  function sheet() {
    const gx = tpms[1], gy = tpms[2], gz = tpms[3]
    const norm = Math.max(Math.sqrt(gx * gx + gy * gy + gz * gz), tpmsGradientFloor)
    const distance = Math.abs(tpms[0]) / (wave * norm)
    const halfWall = 0.5 * mix(minWallMm, maxWallMm, gradeChannel === undefined ? 0.5 : sample[gradeChannel])
    return distance - halfWall
  }
  function evaluate(x: number, y: number, z: number) {
    if (useField) sampleImplicitField(field, x, y, z, sample)
    tpmsValueGradient(lattice, wave * x, wave * y, wave * z, tpms)
    const domain = sdBox(x, y, z, field.size)
    return Math.max(domain, compose(domain, sheet(), x, y, z))
  }
  return Object.assign(evaluate, {
    /** The march interval clips the box independently of the material. */
    ray(dx: number, dy: number, dz: number) {
      const absX = Math.abs(dx), absY = Math.abs(dy), absZ = Math.abs(dz)
      const slope = ([x, y, z]: Point3) => x * absX + y * absY + z * absZ
      const gradeSlope = gradeChannel === undefined ? 0 : 0.5 * (maxWallMm - minWallMm) * slope(field.slopes[gradeChannel])
      const solidSlope = field.hasSolid ? slope(field.slopes[2]) : 0
      const topologySlope = usesTopology ? slope(field.slopes[3]) : 0
      const voidSlope = field.voidSdf ? slope(field.slopes[4]) : 0
      const otherSlope = Math.max(solidSlope, topologySlope, voidSlope, features.length ? Math.hypot(dx, dy, dz) : 0,
        skin > 0 ? Math.max(absX, absY, absZ) : 0)
      const curvature = tpmsCurvature[lattice] * wave
      return (x: number, y: number, z: number, state: { phi: number; step: number }) => {
        if (useField) sampleImplicitField(field, x, y, z, sample)
        tpmsValueGradient(lattice, wave * x, wave * y, wave * z, tpms)
        const gx = tpms[1], gy = tpms[2], gz = tpms[3]
        const norm = Math.max(Math.sqrt(gx * gx + gy * gy + gz * gz), tpmsGradientFloor)
        const distance = Math.abs(tpms[0]) / (wave * norm)
        const halfWall = 0.5 * mix(minWallMm, maxWallMm, gradeChannel === undefined ? 0.5 : sample[gradeChannel])
        const domain = skin > 0
          ? Math.max(-x, x - field.size[0], -y, y - field.size[1], -z, z - field.size[2]) : 0
        const phi = compose(domain, distance - halfWall, x, y, z)
        const margin = Math.abs(phi)
        // Solve a*r² + b*r <= margin*norm. Taylor bounds the raw function
        // change, and the Hessian bounds the change in its clamped gradient
        // norm. Monotone smooth Booleans preserve the largest one-sided
        // variation. In air only a decrease in the sheet can cause a hit.
        const b = Math.abs(gx * dx + gy * dy + gz * dz) + curvature * Math.max(0, distance - phi) + gradeSlope * norm
        const c = margin * norm
        const twiceA = curvature * (phi > 0 ? 1 + 2 * gradeSlope : 1)
        const sheetStep = c === 0 ? 0 : 2 * c / (b + Math.sqrt(b * b + 2 * twiceA * c))
        let step = Math.min(sheetStep, margin / Math.max(otherSlope, 1e-20))
        // These hard inequalities independently certify empty space.
        if (!features.length && usesTopology && phi > 0) {
          // Outside the envelope, only a boss or its blend can add material.
          const clearance = field.hasSolid ? blendMm / 4 : 0
          const outside = (sample[3] - clearance) / Math.max(topologySlope, 1e-20)
          const awayFromBoss = field.hasSolid ? (sample[2] - clearance) / Math.max(solidSlope, 1e-20) : Infinity
          step = Math.max(step, Math.min(outside, awayFromBoss))
        }
        if (field.voidSdf && sample[4] < 0) step = Math.max(step, -sample[4] / Math.max(voidSlope, 1e-20))
        if (!features.length && field.hasSolid && phi < 0) {
          // A boss is solid independently of the sheet or skin. Smooth
          // subtraction can add at most blend/4 to the larger input.
          const clearance = field.voidSdf ? blendMm / 4 : 0
          const bossStep = (-sample[2] - clearance) / Math.max(solidSlope, 1e-20)
          const cutStep = field.voidSdf ? (sample[4] - clearance) / Math.max(voidSlope, 1e-20) : Infinity
          step = Math.max(step, Math.min(bossStep, cutStep))
        }
        state.phi = phi
        state.step = step * 0.98
      }
    },
    grid(coordinates: readonly Float64Array[]) {
      const [nx, ny] = field.dimensions
      const strides = [1, nx, nx * ny]
      const [tx, ty, tz] = coordinates.map((points, axis) => {
        const n = field.dimensions[axis], stride = strides[axis], size = field.size[axis]
        return Array.from(points, mm => {
          const coord = Math.max(0, Math.min(n - 1, mm * n / size - 0.5))
          const lo = Math.floor(coord)
          return { sin: Math.sin(wave * mm), cos: Math.cos(wave * mm), lo: lo * stride,
            step: lo < n - 1 ? stride : 0, fraction: coord - lo }
        })
      })
      const [xs, ys, zs] = coordinates
      return (x: number, y: number, z: number) => {
        const px = xs[x], py = ys[y], pz = zs[z], a = tx[x], b = ty[y], c = tz[z]
        const lo = a.lo + b.lo + c.lo
        const dx = a.step, dy = b.step, dz = c.step
        const fx = a.fraction, fy = b.fraction, fz = c.fraction
        if (gradeChannel !== undefined) sample[gradeChannel] = trilinear(field.rgba, 4 * lo + gradeChannel, 4 * dx, 4 * dy, 4 * dz, fx, fy, fz)
        if (usesTopology) sample[3] = trilinear(field.rgba, 4 * lo + 3, 4 * dx, 4 * dy, 4 * dz, fx, fy, fz)
        if (field.hasSolid) sample[2] = trilinear(field.rgba, 4 * lo + 2, 4 * dx, 4 * dy, 4 * dz, fx, fy, fz)
        if (field.voidSdf) sample[4] = trilinear(field.voidSdf, lo, dx, dy, dz, fx, fy, fz)
        tpmsFromTrig(lattice, a.sin, b.sin, c.sin, a.cos, b.cos, c.cos, tpms)
        const domain = sdBox(px, py, pz, field.size)
        return Math.max(domain, compose(domain, sheet(), px, py, pz))
      }
    }
  })
}

export function organicBionicSdf(field: ImplicitField, blendMm: number) {
  const sample = new Float64Array(5)
  if (!Number.isFinite(blendMm) || blendMm < 0) throw new RangeError('Invalid organic fillet blend')
  return (x: number, y: number, z: number) => {
    sampleImplicitField(field, x, y, z, sample)
    const material = field.hasSolid ? smin(sample[3], sample[2], blendMm) : sample[3]
    // A hard subtraction preserves the bore diameter through the fillet.
    const hardware = composeAnalytical(field.analyticalFeatures ?? [], material, x, y, z, blendMm)
    return field.voidSdf ? Math.max(hardware, -sample[4]) : hardware
  }
}

function createOrganicEvaluator(field: ImplicitField, blendMm: number) {
  const material = organicBionicSdf(field, blendMm)
  const evaluate = (x: number, y: number, z: number) => Math.max(sdBox(x, y, z, field.size), material(x, y, z))
  return Object.assign(evaluate, {
    ray(dx: number, dy: number, dz: number) {
      const slope = ([x, y, z]: Point3) => x * Math.abs(dx) + y * Math.abs(dy) + z * Math.abs(dz)
      const bound = Math.max(1e-20, slope(field.slopes[3]), field.analyticalFeatures?.length ? Math.hypot(dx, dy, dz) : 0,
        field.hasSolid ? slope(field.slopes[2]) : 0, field.voidSdf ? slope(field.slopes[4]) : 0)
      return (x: number, y: number, z: number, state: { phi: number; step: number }) => {
        state.phi = material(x, y, z)
        state.step = 0.98 * Math.abs(state.phi) / bound
      }
    },
    grid([xs, ys, zs]: readonly Float64Array[]) {
      return (x: number, y: number, z: number) => evaluate(xs[x], ys[y], zs[z])
    },
  })
}

export function evaluateImplicitSdf(field: ImplicitField, settings: ImplicitSettings, x: number, y: number, z: number) {
  return createImplicitEvaluator(field, settings)(x, y, z)
}

/** Keep CPU samples exactly representable in the GPU half-float textures. */
function halfFloat(value: number) {
  if (value === 0) return 0
  const quantum = 2 ** Math.max(-24, Math.floor(Math.log2(Math.abs(value))) - 10)
  return Math.round(value / quantum) * quantum
}

/** Nearest interface approximation in mm, with exact axial crossing fractions at adjoining centers. */
function signedField(values: Float32Array, levels: Point3, pitch: Point3, iso: number, far: number) {
  const count = values.length
  const inside = new Uint8Array(count), output = new Float32Array(count)
  let occupied = 0
  for (let i = 0; i < count; i++) occupied += inside[i] = Number(values[i] >= iso)
  if (occupied === 0 || occupied === count) return output.fill(occupied ? -far : far)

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

type CachedImplicitMasks = {
  size: Point3; dimensions: Point3; bricks: Point3
  passive?: PassiveMasks
  bossSdf?: Float32Array
  voidSdf?: Float32Array
}
type ImplicitFieldCache = {
  masks?: CachedImplicitMasks
  hardware?: { key: string; input: PassiveMasks; passive: PassiveMasks; reconstruct: Uint8Array }
}

/** Retain the stable passive distance transforms between frames in one worker. */
export function createImplicitFieldBuilder() {
  const cache: ImplicitFieldCache = {}
  return (input: ImplicitFieldInput) => packImplicitField(input, cache)
}

function sameMask(a?: Uint8Array, b?: Uint8Array) {
  return a === b || !!a && !!b && a.length === b.length && a.every((value, i) => value === b[i])
}

/** Separable, monotone cubic reconstruction at twice the cell-center resolution.
 * Zero tangents at extrema prevent overshoot and preserve prescribed plateaus. */
function reconstructOrganic(values: ArrayLike<number>, bricks: Point3) {
  const dimensions = [...bricks]
  const tangent = (a: number, b: number) => a * b > 0 ? 2 * a * b / (a + b) : 0
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const length = dimensions[axis], block = length * stride
    const fine = new Float32Array(values.length * 2)
    for (let i = 0; i < 2 * length; i++) {
      const at = Math.max(0, Math.min(length - 1, (i - 0.5) / 2)), j = Math.floor(at)
      const t = at - j, u = 1 - t
      const previous = Math.max(0, j - 1), next = Math.min(length - 1, j + 1), last = Math.min(length - 1, j + 2)
      for (let start = 0; start < values.length; start += block) for (let offset = 0; offset < stride; offset++) {
        const base = start + offset
        const a = values[base + j * stride], b = values[base + next * stride]
        const m = tangent(a - values[base + previous * stride], b - a)
        const n = tangent(b - a, values[base + last * stride] - b)
        fine[2 * start + offset + i * stride] = u * u * ((1 + 2 * t) * a + t * m)
          + t * t * ((1 + 2 * u) * b - u * n)
      }
    }
    values = fine
    dimensions[axis] *= 2
    stride *= dimensions[axis]
  }
  return values as Float32Array
}

/** Relax distance-transform ripples. Use the same physical Gaussian width on
 * all three axes for skeletal fields, even when the cells are anisotropic. */
function smoothOrganicDistances(distance: Float32Array, dimensions: Point3, pitch?: Point3) {
  const sigma = pitch ? 1.5 * Math.min(...pitch) : 0
  let source = distance
  let target: Float32Array = new Float32Array(distance.length)
  const temporary = new Float32Array(distance.length)
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const length = dimensions[axis], block = length * stride
    const weight = pitch ? Math.exp(-0.5 * (pitch[axis] / sigma) ** 2) : 0.5
    const outer = pitch ? weight ** 4 : 0
    for (let start = 0; start < distance.length; start += block) {
      for (let i = start; i < start + block; i++) {
        const low = Math.max(start + i % stride, i - stride)
        const high = Math.min(start + block - stride + i % stride, i + stride)
        const lower = Math.max(start + i % stride, i - 2 * stride)
        const upper = Math.min(start + block - stride + i % stride, i + 2 * stride)
        target[i] = (source[i] + weight * (source[low] + source[high]) + outer * (source[lower] + source[upper]))
          / (1 + 2 * (weight + outer))
      }
    }
    const next = source === distance ? temporary : source
    source = target
    target = next
    stride *= length
  }
  for (let i = 0; i < distance.length; i++) {
    const original = distance[i], filtered = source[i]
    const sign = Math.sign(original)
    // A small outward offset compensates for Gaussian shrinkage of thin
    // struts. Liquid keeps its phase constraint from the level-set solver.
    distance[i] = halfFloat(pitch ? filtered - 0.18 * sigma : sign * Math.max(0.35 * Math.abs(original), sign * filtered))
  }
  return distance
}

function extendAcrossHardware(phi: ArrayLike<number>, bricks: Point3, mask: Uint8Array) {
  const [nx, ny, nz] = bricks, layer = nx * ny
  const out = Float32Array.from(phi), pending: number[] = []
  for (let e = 0; e < out.length; e++) if (mask[e]) {
    out[e] = NaN
    pending.push(e)
  }
  while (pending.length) {
    const resolved: [number, number][] = []
    for (const e of pending) {
      const x = e % nx, y = Math.floor(e / nx) % ny, z = Math.floor(e / layer)
      let sum = 0, count = 0
      for (const neighbor of [x > 0 && e - 1, x + 1 < nx && e + 1, y > 0 && e - nx, y + 1 < ny && e + nx,
        z > 0 && e - layer, z + 1 < nz && e + layer]) {
        if (typeof neighbor !== 'number' || !Number.isFinite(out[neighbor])) continue
        sum += out[neighbor]
        count++
      }
      if (count) resolved.push([e, sum / count])
    }
    if (!resolved.length) return out.fill(1)
    for (const [e, value] of resolved) out[e] = value
    let remaining = 0
    for (const e of pending) if (!Number.isFinite(out[e])) pending[remaining++] = e
    pending.length = remaining
  }
  return out
}

/** Remove the finite-element rasterization of hardware from the rendered field. */
function separateAnalyticalHardware(input: ImplicitFieldInput, cache?: ImplicitFieldCache) {
  const { grid, passive, analyticalFeatures: features } = input
  if (!features?.length || !passive) return { passive, reconstruct: undefined }
  const { nelx: nx, nely: ny, nelz: nz, widthMm, heightMm, depthMm } = grid
  const key = JSON.stringify([nx, ny, nz, widthMm, heightMm, depthMm, features])
  const previous = cache?.hardware
  if (previous?.key === key && sameMask(passive.solid, previous.input.solid) && sameMask(passive.void, previous.input.void)) return previous
  const solid = passive.solid?.slice(), cut = passive.void?.slice()
  const reconstruct = new Uint8Array(nx * ny * nz)
  const px = widthMm / nx, py = heightMm / ny, pz = depthMm / nz
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    if (!solid?.[i] && !cut?.[i]) continue
    for (const feature of features) {
      const mask = feature.role === 'solid' ? solid : cut
      if (mask?.[i] && analyticalFeatureDistance(feature, (x + 0.5) * px, (y + 0.5) * py, (z + 0.5) * pz) <= 1e-8) {
        reconstruct[i] = 1
        mask[i] = 0
      }
    }
  }
  const result = { key, input: passive, passive: { solid, void: cut }, reconstruct }
  if (cache) cache.hardware = result
  return result
}

function packOrganicField(input: ImplicitFieldInput, phi: ArrayLike<number>, cache?: ImplicitFieldCache) {
  const { grid, elementType, density, stress, stressReference, skeletalIteration, analyticalFeatures } = input
  const { passive, reconstruct } = separateAnalyticalHardware(input, cache)
  const size: Point3 = [grid.widthMm, grid.heightMm, grid.depthMm]
  const bricks: Point3 = [grid.nelx, grid.nely, grid.nelz]
  const count = elementCount(grid)
  if (elementType !== 'hex8' || phi.length !== count || density.length !== count || (stress && stress.length !== count)
    || !size.every(value => Number.isFinite(value) && value > 0 && value <= 10000)
    || !bricks.every(value => Number.isInteger(value) && value > 0)
    || !Array.prototype.every.call(phi, (value: number) => Number.isFinite(value) && Math.abs(value) <= 1)) {
    throw new RangeError('Invalid organic field input')
  }
  const dimensions: Point3 = [2 * bricks[0], 2 * bricks[1], 2 * bricks[2]]
  const pitch: Point3 = [size[0] / dimensions[0], size[1] / dimensions[1], size[2] / dimensions[2]]
  let peak = stressReference && Number.isFinite(stressReference) && stressReference > 0 ? stressReference : 0
  if (!peak && stress) for (let i = 0; i < stress.length; i++) if (Number.isFinite(stress[i])) peak = Math.max(peak, stress[i])
  const hasMasks = passive?.solid?.some(Boolean) || passive?.void?.some(Boolean)
  const rho = reconstructOrganic(hasMasks ? Float64Array.from(density, (value, e) =>
    passive?.void?.[e] ? 0 : passive?.solid?.[e] ? 1 : value) : density, bricks)
  const normalizedStress = stress && peak ? reconstructOrganic(Float32Array.from(stress, (value, e) =>
    passive?.void?.[e] || !Number.isFinite(value) ? 0 : clamp01(value / peak)), bricks) : new Float32Array(rho.length)
  const far = halfFloat(Math.hypot(...size))
  const cached = cache?.masks
  const sameGeometry = cached && size.every((mm, axis) => mm === cached.size[axis] &&
    dimensions[axis] === cached.dimensions[axis] && bricks[axis] === cached.bricks[axis])
  const reuseBoss = sameGeometry && sameMask(passive?.solid, cached?.passive?.solid)
  const reuseVoid = sameGeometry && sameMask(passive?.void, cached?.passive?.void)
  const maskSdf = (mask?: Uint8Array) => mask?.some(Boolean) ?
    signedField(reconstructOrganic(mask, bricks), dimensions, pitch, 0.5, far) : undefined
  const bossSdf = reuseBoss ? cached?.bossSdf : maskSdf(passive?.solid)
  const voidSdf = reuseVoid ? cached?.voidSdf : maskSdf(passive?.void)
  if (cache && (!reuseBoss || !reuseVoid)) cache.masks = { size, dimensions, bricks,
    passive: { solid: passive?.solid?.slice(), void: passive?.void?.slice() }, bossSdf, voidSdf }
  const fixedPhi = hasMasks ? Float64Array.from(phi, (value, e) =>
    passive?.void?.[e] ? -1 : passive?.solid?.[e] ? 1 : value) : phi
  const material = reconstruct ? extendAcrossHardware(fixedPhi, bricks, reconstruct) : fixedPhi
  const smooth = reconstructOrganic(material, bricks)
  // Reinitialize to millimetres using subcell zero crossings in the smooth field.
  const topology = smoothOrganicDistances(signedField(smooth, dimensions, pitch, 0, far), dimensions,
    skeletalIteration === undefined ? undefined : pitch)
  return packChannels(size, dimensions, pitch, rho, normalizedStress, topology, peak, bossSdf, voidSdf, analyticalFeatures)
}

export function buildImplicitField(input: ImplicitFieldInput): ImplicitField {
  return packImplicitField(input)
}

function packImplicitField(input: ImplicitFieldInput, cache?: ImplicitFieldCache): ImplicitField {
  if (input.phi) return packOrganicField(input, input.phi, cache)
  const { grid, elementType, mesh, density, stress, stressReference, threshold, skeletalIteration, analyticalFeatures } = input
  if (skeletalIteration !== undefined) {
    const fade = Math.min(1, Math.max(0, (skeletalIteration - 1) / 8))
    const iso = mix(0.01, threshold, fade)
    const phi = Float64Array.from(density, value => skeletalIteration === 0 ? 1 : value - iso)
    return packOrganicField(input, phi, cache)
  }
  const { passive, reconstruct } = separateAnalyticalHardware(input, cache)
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
  const cached = cache?.masks
  const sameGeometry = cached && size.every((mm, axis) => mm === cached.size[axis] &&
    dimensions[axis] === cached.dimensions[axis] && bricks[axis] === cached.bricks[axis])
  const reuseBoss = sameGeometry && sameMask(passive?.solid, cached?.passive?.solid) && sameMask(passive?.void, cached?.passive?.void)
  const reuseVoid = sameGeometry && sameMask(passive?.void, cached?.passive?.void)
  const solid = !reuseBoss && passive?.solid?.some(Boolean) ? new Float32Array(count) : undefined
  const voidMask = !reuseVoid && passive?.void?.some(Boolean) ? new Float32Array(count) : undefined
  const stressAt = (i: number) => stress && peak && Number.isFinite(stress[i]) ? Math.max(0, stress[i]) / peak : 0
  const tets = elementType === 'tet4' ? 5 : 1
  const restricted = adaptive ? new Float64Array(2 * (adaptive.leafOffsets.length - 1)) : undefined
  function restrict(start: number, end: number, values: Float64Array | Float32Array, stressValues: Float64Array | Float32Array,
    index: number, stressIndex: number) {
    let mass = 0, weightedStress = 0, total = 0
    for (let e = start; e < end; e++) {
      if (!Number.isFinite(density[e])) throw new RangeError('Non-finite implicit density')
      const weight = adaptive ? adaptive.volumes[e] : elementType === 'tet4' ? tetVolumeFraction(e - start) : 1
      mass += weight * clamp01(density[e])
      weightedStress += weight * stressAt(e)
      total += weight
    }
    values[index] = clamp01(mass / total)
    stressValues[stressIndex] = clamp01(weightedStress / total)
  }
  // Adaptive voxels use the volume average of their owning octree leaf,
  // preserving the refinement scale instead of averaging to the base bricks.
  if (adaptive && restricted) for (let i = 0; i < adaptive.leafOffsets.length - 1; i++) {
    restrict(adaptive.leafOffsets[i], adaptive.leafOffsets[i + 1], restricted, restricted, 2 * i, 2 * i + 1)
  }
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    const brick = adaptive ? (Math.floor(z * bricks[2] / nz) * bricks[1] + Math.floor(y * bricks[1] / ny)) * bricks[0]
      + Math.floor(x * bricks[0] / nx) : i
    if (adaptive && restricted) {
      const leaf = adaptive.owners[i]
      rho[i] = restricted[2 * leaf]
      normalizedStress[i] = restricted[2 * leaf + 1]
    } else {
      restrict(i * tets, (i + 1) * tets, rho, normalizedStress, i, i)
    }
    const cut = Boolean(passive?.void?.[brick]), boss = !cut && Boolean(passive?.solid?.[brick])
    if (solid) solid[i] = Number(boss)
    if (voidMask) voidMask[i] = Number(cut)
    if (cut || boss) rho[i] = Number(boss)
    if (cut) normalizedStress[i] = 0
  }
  const far = halfFloat(Math.hypot(...size))
  const bossSdf = reuseBoss ? cached?.bossSdf : solid?.some(Boolean) ? signedField(solid, dimensions, pitch, 0.5, far) : undefined
  const voidSdf = reuseVoid ? cached?.voidSdf : voidMask ? signedField(voidMask, dimensions, pitch, 0.5, far) : undefined
  if (cache && (!reuseBoss || !reuseVoid)) {
    cache.masks = { size, dimensions, bricks, passive: { solid: passive?.solid?.slice(),
      void: passive?.void?.slice() }, bossSdf, voidSdf }
  }
  const material = reconstruct && elementType === 'hex8' ? extendAcrossHardware(rho, bricks, reconstruct) : rho
  const topology = signedField(material, dimensions, pitch, threshold, far)
  return packChannels(size, dimensions, pitch, rho, normalizedStress, topology, peak, bossSdf, voidSdf, analyticalFeatures)
}

function packChannels(size: Point3, dimensions: Point3, pitch: Point3, rho: Float32Array, normalizedStress: Float32Array,
  topology: Float32Array, peak: number, bossSdf?: Float32Array, voidSdf?: Float32Array,
  analyticalFeatures?: readonly AnalyticalFeature3D[]): ImplicitField {
  const [nx, ny] = dimensions, count = rho.length, far = halfFloat(Math.hypot(...size))
  const rgba = new Float32Array(4 * count)
  for (let i = 0; i < count; i++) {
    rgba[4 * i] = halfFloat(rho[i])
    rgba[4 * i + 1] = halfFloat(normalizedStress[i])
    rgba[4 * i + 2] = bossSdf?.[i] ?? far
    rgba[4 * i + 3] = topology[i]
  }
  const slopes: ImplicitField['slopes'] = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
  const strides = [1, nx, nx * ny]
  for (let axis = 0; axis < 3; axis++) {
    const stride = strides[axis], length = dimensions[axis], block = stride * length
    for (let start = 0; start < count; start += block) {
      for (let i = start; i < start + block - stride; i++) {
        const a = 4 * i, b = a + 4 * stride
        for (let channel = 0; channel < 4; channel++) {
          slopes[channel][axis] = Math.max(slopes[channel][axis], Math.abs(rgba[b + channel] - rgba[a + channel]))
        }
        if (voidSdf) slopes[4][axis] = Math.max(slopes[4][axis], Math.abs(voidSdf[i + stride] - voidSdf[i]))
      }
    }
    for (const slope of slopes) slope[axis] /= pitch[axis]
  }
  return { size, dimensions, rgba, voidSdf: voidSdf?.slice(), hasSolid: !!bossSdf, stressReference: peak, slopes, analyticalFeatures }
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
