import { tetVolumeFraction } from './elementT4'
import { elementCount, type AnalyticalFeature3D, type ElementType3D, type Grid3D, type Vector3D } from './types3d'
import type { AdaptiveMesh3D } from './adaptiveMesh3d'
import type { PassiveMasks } from '../solver/types'

export const tpmsTypes = ['gyroid', 'schwarzP', 'diamond', 'lidinoid'] as const
export type TpmsType = typeof tpmsTypes[number]
export type Point3 = [number, number, number]

export const implicitStyles = ['skeletalBionic', 'organicBionic', 'tpmsLattice', 'shellInfill'] as const
/** `shellInfill` reuses the converged skeletal SIMP field: a closed bionic skin around a stress-graded TPMS core. */
export type ImplicitStyle = typeof implicitStyles[number]

export interface ImplicitSettings {
  style?: ImplicitStyle
  lattice: TpmsType
  composition: 'gradedLattice' | 'hybridCore' | 'carvedLattice'
  /** Shell + TPMS reads `stress` as stress-graded infill and anything else as uniform infill. */
  driver: 'density' | 'stress' | 'uniform'
  cellSizeMm: number
  minWallMm: number
  maxWallMm: number
  /** TPMS lattice: rim inside the silhouette (0 = open). Shell + TPMS: skin thickness, 0.8–6 mm. */
  shellThicknessMm: number
  blendMm: number
  /** Shell + TPMS: baseline solid fraction of the lattice core, 0.15–0.65 (default 0.30). */
  infillDensity?: number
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
  /** Organic fields pack 2× bricks for previews. Final builds use the finest 2–4× reconstruction within budget. */
  quality?: 'preview' | 'final'
  /** The renderer's MAX_3D_TEXTURE_SIZE. Final builds never exceed min(this, 256) texels per axis. */
  maxTextureSize?: number
}

/** Conservative WebGL2 3D texture edge (the guaranteed minimum) and the final-field texel budget. */
export const implicitTextureLimit = 256
export const implicitFinalTexelBudget = 8_000_000

/** Reconstruction factor per brick: 2 for previews, the largest of 4 and 3 that fits for final builds. */
export function implicitFieldFactor(bricks: readonly number[], quality: ImplicitFieldInput['quality'] = 'preview',
  maxTextureSize?: number) {
  if (quality !== 'final') return 2
  const limit = Math.min(implicitTextureLimit, maxTextureSize !== undefined && maxTextureSize >= 1 ? Math.floor(maxTextureSize) : Infinity)
  const count = bricks.reduce((product, n) => product * n, 1)
  for (const factor of [4, 3]) {
    if (bricks.every(n => factor * n <= limit) && factor ** 3 * count <= implicitFinalTexelBudget) return factor
  }
  return 2
}

export const defaultImplicitSettings: ImplicitSettings = {
  lattice: 'gyroid', composition: 'gradedLattice', driver: 'density',
  // A 2.5 mm fillet lets organic legs flow into the analytical bosses. Bores
  // and clearance cuts are subtracted after the blend, so they stay sharp.
  cellSizeMm: 24, minWallMm: 1.8, maxWallMm: 3.6, shellThicknessMm: 0, blendMm: 2.5,
}

// Below the starting free-material density of all four default presets.
export const defaultImplicitThreshold = 0.35
export const skeletalImplicitThreshold = 0.5
export const isSolidImplicit = (style: ImplicitSettings['style']) => style === 'skeletalBionic' || style === 'organicBionic'
/** Styles driven by the skeletal SIMP solve. Switching between them keeps the solved field. */
export const usesSkeletalSolver = (style: ImplicitSettings['style']) => style === 'skeletalBionic' || style === 'shellInfill'

/** Shell + TPMS defaults: a 2.2 mm skin around a 30 % gyroid core of 10 mm cells, graded by von Mises stress. */
export const shellInfillDefaults = {
  lattice: 'gyroid', driver: 'stress', cellSizeMm: 10, shellThicknessMm: 2.2, infillDensity: 0.3,
} as const satisfies Partial<ImplicitSettings>
/** Settings ranges: skin 0.8–6 mm, baseline infill 15–65 %. */
export const shellInfillLimits = { skinMm: [0.8, 6], infill: [0.15, 0.65], cellMm: [6, 24] } as const
/** Stress grading spans 0.6× (unloaded) to 2× (at the reference stress) the baseline solid fraction, within
 * [5 %, 72 %], so the core never vanishes and its pores never close. */
export const shellInfillGrading = { low: 0.6, high: 2, floor: 0.05, ceiling: 0.72, minWallMm: 0.3 } as const

// Normalized sheet distance |f| / (2π max(|∇f|, floor)) at 32³ cell centres of one period, sorted, per type.
const sheetQuantiles = new Map<TpmsType, Float64Array>()
function sheetDistances(type: TpmsType) {
  let sorted = sheetQuantiles.get(type)
  if (sorted) return sorted
  const n = 32, values = new Float64Array(n * n * n), out = new Float64Array(4)
  for (let z = 0, i = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
    const scale = 2 * Math.PI / n
    tpmsValueGradient(type, (x + 0.5) * scale, (y + 0.5) * scale, (z + 0.5) * scale, out)
    values[i] = Math.abs(out[0]) / (2 * Math.PI * Math.max(Math.hypot(out[1], out[2], out[3]), tpmsGradientFloor))
  }
  sorted = values.sort()
  sheetQuantiles.set(type, sorted)
  return sorted
}

/** Sheet half-thickness, in cell sizes, whose solid fraction of the unit cell is `fraction` (0 < fraction < 1). */
export function tpmsHalfWallForFraction(type: TpmsType, fraction: number) {
  const sorted = sheetDistances(type)
  const at = Math.min(sorted.length - 1, Math.max(0, fraction * sorted.length - 0.5))
  const lo = Math.floor(at), hi = Math.min(sorted.length - 1, lo + 1)
  return mix(sorted[lo], sorted[hi], at - lo)
}

/** Solid fraction of the unit cell for a sheet half-thickness in cell sizes (the inverse of `tpmsHalfWallForFraction`). */
export function tpmsFractionForHalfWall(type: TpmsType, halfWall: number) {
  const sorted = sheetDistances(type)
  let lo = 0, hi = sorted.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (sorted[mid] < halfWall) lo = mid + 1
    else hi = mid
  }
  return lo / sorted.length
}

/** Derived geometry of the Shell + TPMS style. Walls are full sheet thicknesses in mm at zero and at the
 * reference stress; `graded` is false for uniform infill (equal walls). */
export function shellInfillWalls(settings: ImplicitSettings) {
  const { lattice, cellSizeMm, shellThicknessMm } = settings
  const base = Math.min(shellInfillLimits.infill[1], Math.max(shellInfillLimits.infill[0],
    settings.infillDensity ?? shellInfillDefaults.infillDensity))
  const graded = settings.driver === 'stress'
  const { low, high, floor, ceiling, minWallMm } = shellInfillGrading
  const clampFraction = (value: number) => Math.min(ceiling, Math.max(floor, value))
  const wall = (fraction: number) => Math.max(minWallMm, 2 * cellSizeMm * tpmsHalfWallForFraction(lattice, clampFraction(fraction)))
  const minWall = wall(graded ? low * base : base)
  const maxWall = Math.max(minWall, wall(graded ? high * base : base))
  const skinMm = Math.min(shellInfillLimits.skinMm[1], Math.max(shellInfillLimits.skinMm[0], shellThicknessMm))
  return { minWallMm: minWall, maxWallMm: maxWall, skinMm, graded: graded && maxWall > minWall, baseFraction: base }
}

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

/** Nearest solid and cut analytical feature distances (Infinity when absent), in `out[0]` and `out[1]`. */
function analyticalPair(features: readonly AnalyticalFeature3D[], x: number, y: number, z: number, out: Float64Array) {
  let solid = Infinity, cut = Infinity
  for (const feature of features) {
    const distance = analyticalFeatureDistance(feature, x, y, z)
    if (feature.role === 'solid') solid = Math.min(solid, distance)
    else cut = Math.min(cut, distance)
  }
  out[0] = solid
  out[1] = cut
  return out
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
  if (settings.style === 'shellInfill') return createShellInfillEvaluator(field, settings)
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

/**
 * Shell + TPMS infill on the skeletal field. With φ the bionic topology SDF (`field.a`, negative inside),
 * s the stress-graded sheet SDF, t the skin and Ω = max(φ, d, −cut, cutout) the outer boundary of the
 * finished part (d the box interior, cut the analytical bores, cutout the voxel cutouts):
 *
 *   body = max(φ, smin(−Ω − t, s, blend))
 *
 * which is min(skin, core) with skin = max(φ, −Ω − t) and core = max(φ, s), the union filleted by the
 * smooth minimum. body ≥ φ, so the silhouette is exactly that of the skeletal part, and every point within
 * t of the outer surface, a domain face, a bore or a cutout is solid. Passive bosses (`field.b`) and
 * analytical solids are then blended in, and analytical bores and cutouts are subtracted with hard maxima,
 * so hardware stays solid and bores keep their nominal radius inside a closed wall. The GLSL `materialSdf`
 * evaluates the identical expression.
 */
function createShellInfillEvaluator(field: ImplicitField, settings: ImplicitSettings) {
  const wave = 2 * Math.PI / settings.cellSizeMm
  const { lattice, blendMm } = settings
  const { minWallMm, maxWallMm, skinMm, graded } = shellInfillWalls(settings)
  if (!Number.isFinite(wave) || wave <= 0 || ![minWallMm, maxWallMm, skinMm, blendMm].every(Number.isFinite)
    || minWallMm <= 0 || maxWallMm < minWallMm || skinMm <= 0 || blendMm < 0) {
    throw new RangeError('Invalid shell infill settings')
  }
  const sample = new Float64Array(5), tpms = new Float64Array(4), hardware = new Float64Array(2)
  const features = field.analyticalFeatures ?? []
  let distance = 0, norm = 1
  /** Sheet SDF in mm from `tpms` and the normalized stress in `sample[1]`. */
  function sheet() {
    const gx = tpms[1], gy = tpms[2], gz = tpms[3]
    norm = Math.max(Math.sqrt(gx * gx + gy * gy + gz * gz), tpmsGradientFloor)
    distance = Math.abs(tpms[0]) / (wave * norm)
    return distance - 0.5 * mix(minWallMm, maxWallMm, graded ? sample[1] : 0.5)
  }
  /** Needs the analytical distances in `hardware`. */
  function body(domain: number) {
    const topology = sample[3]
    let outer = Math.max(topology, domain, -hardware[1])
    if (field.voidSdf) outer = Math.max(outer, -sample[4])
    return Math.max(topology, smin(-outer - skinMm, sheet(), blendMm))
  }
  /** Passive bosses, analytical hardware (distances in `hardware`) and voxel cutouts around a material value.
   * Monotone in `material` and 1-Lipschitz in the sup norm of all its inputs. */
  function finish(material: number) {
    if (field.hasSolid) material = smin(material, sample[2], blendMm)
    material = Math.max(smin(material, hardware[0], blendMm), -hardware[1])
    return field.voidSdf ? Math.max(material, -sample[4]) : material
  }
  function evaluate(x: number, y: number, z: number) {
    sampleImplicitField(field, x, y, z, sample)
    tpmsValueGradient(lattice, wave * x, wave * y, wave * z, tpms)
    analyticalPair(features, x, y, z, hardware)
    const domain = sdBox(x, y, z, field.size)
    return Math.max(domain, finish(body(domain)))
  }
  return Object.assign(evaluate, {
    /** Certified march step along a unit direction; `state.phi` excludes the box, which the march interval clips. */
    ray(dx: number, dy: number, dz: number) {
      const absX = Math.abs(dx), absY = Math.abs(dy), absZ = Math.abs(dz)
      const slope = ([x, y, z]: Point3) => x * absX + y * absY + z * absZ
      const gradeSlope = graded ? 0.5 * (maxWallMm - minWallMm) * slope(field.slopes[1]) : 0
      const voidSlope = field.voidSdf ? slope(field.slopes[4]) : 0
      // Every input except the sheet: topology, Chebyshev box, bosses, analytical features and cutouts.
      const otherSlope = Math.max(slope(field.slopes[3]), Math.max(absX, absY, absZ), field.hasSolid ? slope(field.slopes[2]) : 0,
        voidSlope, features.length ? Math.hypot(dx, dy, dz) : 0)
      const curvature = tpmsCurvature[lattice] * wave
      return (x: number, y: number, z: number, state: { phi: number; step: number }) => {
        sampleImplicitField(field, x, y, z, sample)
        tpmsValueGradient(lattice, wave * x, wave * y, wave * z, tpms)
        analyticalPair(features, x, y, z, hardware)
        const domain = Math.max(-x, x - field.size[0], -y, y - field.size[1], -z, z - field.size[2])
        const phi = finish(body(domain))
        const margin = Math.abs(phi)
        // The sheet's one-sided Taylor bound (see the TPMS evaluator); finish ∘ body is monotone in the sheet.
        const b = Math.abs(tpms[1] * dx + tpms[2] * dy + tpms[3] * dz) + curvature * Math.max(0, distance - phi) + gradeSlope * norm
        const c = margin * norm
        const twiceA = curvature * (phi > 0 ? 1 + 2 * gradeSlope : 1)
        const sheetStep = c === 0 ? 0 : 2 * c / (b + Math.sqrt(b * b + 2 * twiceA * c))
        let step = Math.min(sheetStep, margin / otherSlope)
        if (phi > 0) {
          // body ≥ φ: the composition with the topology in place of the body bounds the material from below.
          step = Math.max(step, finish(sample[3]) / otherSlope)
          if (field.voidSdf && sample[4] < 0) step = Math.max(step, -sample[4] / Math.max(voidSlope, 1e-20))
        } else {
          // body ≤ 1e20: solid hardware alone bounds the material from above.
          step = Math.max(step, -finish(1e20) / otherSlope)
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
        for (let channel = graded ? 1 : 2; channel < 4; channel++) {
          if (channel === 2 && !field.hasSolid) continue
          sample[channel] = trilinear(field.rgba, 4 * lo + channel, 4 * dx, 4 * dy, 4 * dz, fx, fy, fz)
        }
        if (field.voidSdf) sample[4] = trilinear(field.voidSdf, lo, dx, dy, dz, fx, fy, fz)
        tpmsFromTrig(lattice, a.sin, b.sin, c.sin, a.cos, b.cos, c.cos, tpms)
        analyticalPair(features, px, py, pz, hardware)
        const domain = sdBox(px, py, pz, field.size)
        return Math.max(domain, finish(body(domain)))
      }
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
  /** Passive transforms per packed resolution, so preview and final builds do not evict each other. */
  masks: CachedImplicitMasks[]
  hardware?: { key: string; input: PassiveMasks; passive: PassiveMasks; reconstruct: Uint8Array }
}

/** Retain the stable passive distance transforms between frames in one worker. */
export function createImplicitFieldBuilder() {
  const cache: ImplicitFieldCache = { masks: [] }
  return (input: ImplicitFieldInput) => packImplicitField(input, cache)
}

function sameMask(a?: Uint8Array, b?: Uint8Array) {
  return a === b || !!a && !!b && a.length === b.length && a.every((value, i) => value === b[i])
}

function cachedMasks(cache: ImplicitFieldCache | undefined, size: Point3, dimensions: Point3, bricks: Point3) {
  return cache?.masks.find(entry => size.every((mm, axis) => mm === entry.size[axis] &&
    dimensions[axis] === entry.dimensions[axis] && bricks[axis] === entry.bricks[axis]))
}

function storeMasks(cache: ImplicitFieldCache, entry: CachedImplicitMasks) {
  const masks = cache.masks.filter(prior => !prior.dimensions.every((n, axis) => n === entry.dimensions[axis]))
  masks.push(entry)
  cache.masks = masks.slice(-3)
}

/** Separable, monotone cubic reconstruction at `factor / divisor` times the
 * cell-center resolution. Zero tangents at extrema prevent overshoot and
 * preserve prescribed plateaus. Fine center i lies at
 * (divisor (2i + 1) - factor) / (2 factor) source centers. Integer remainders
 * give exact rational weights, so mirror images stay bitwise symmetric. */
function reconstructOrganic(values: ArrayLike<number>, bricks: Point3, factor = 2, divisor = 1) {
  const dimensions = [...bricks]
  if (dimensions.some(n => n * factor % divisor)) throw new RangeError('Non-integer reconstruction size')
  const tangent = (a: number, b: number) => a * b > 0 ? 2 * a * b / (a + b) : 0
  const scale = 2 * factor
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const length = dimensions[axis], block = length * stride, fineLength = length * factor / divisor
    const fine = new Float32Array(values.length / length * fineLength)
    for (let i = 0; i < fineLength; i++) {
      const numerator = divisor * (2 * i + 1) - factor
      let j = numerator <= 0 ? 0 : Math.floor(numerator / scale), remainder = numerator - j * scale
      if (numerator <= 0 || j >= length - 1) {
        j = Math.min(j, length - 1)
        remainder = 0
      }
      const t = remainder / scale, u = (scale - remainder) / scale
      const previous = Math.max(0, j - 1), next = Math.min(length - 1, j + 1), last = Math.min(length - 1, j + 2)
      for (let start = 0; start < values.length; start += block) for (let offset = 0; offset < stride; offset++) {
        const base = start + offset
        const a = values[base + j * stride], b = values[base + next * stride]
        const m = tangent(a - values[base + previous * stride], b - a)
        const n = tangent(b - a, values[base + last * stride] - b)
        fine[start / length * fineLength + offset + i * stride] = u * u * ((1 + 2 * t) * a + t * m)
          + t * t * ((1 + 2 * u) * b - u * n)
      }
    }
    values = fine
    dimensions[axis] = fineLength
    stride *= fineLength
  }
  return values as Float32Array
}

/** Separable uniform cubic B-spline (C2, approximating) at `factor / divisor`
 * times the cell-center resolution, with clamp-to-edge samples. It never
 * reproduces a voxel plateau, so a converged 0/1 field leaves no staircase.
 * The fine center positions are those of `reconstructOrganic`; the weights
 * use t and 1 - t from the same integer remainder and sum in mirror pairs, so
 * mirror images stay bitwise symmetric. Its per-axis variance is 1/3 cell². */
function bSplineOrganic(values: ArrayLike<number>, bricks: Point3, factor = 2, divisor = 1) {
  const dimensions = [...bricks]
  if (dimensions.some(n => n * factor % divisor)) throw new RangeError('Non-integer reconstruction size')
  const scale = 2 * factor
  const outer = (s: number) => s * s * s / 6
  const inner = (s: number) => (3 * s * s * s - 6 * s * s + 4) / 6
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const length = dimensions[axis], block = length * stride, fineLength = length * factor / divisor
    const fine = new Float32Array(values.length / length * fineLength)
    const at = (k: number) => Math.min(length - 1, Math.max(0, k)) * stride
    for (let i = 0; i < fineLength; i++) {
      const numerator = divisor * (2 * i + 1) - factor
      const j = Math.floor(numerator / scale), remainder = numerator - j * scale
      const t = remainder / scale, u = (scale - remainder) / scale
      const w0 = outer(u), w1 = inner(t), w2 = inner(u), w3 = outer(t)
      const ia = at(j - 1), ib = at(j), ic = at(j + 1), id = at(j + 2)
      for (let start = 0; start < values.length; start += block) for (let offset = 0; offset < stride; offset++) {
        const base = start + offset
        fine[start / length * fineLength + offset + i * stride] = (w0 * values[base + ia] + w3 * values[base + id])
          + (w1 * values[base + ib] + w2 * values[base + ic])
      }
    }
    values = fine
    dimensions[axis] = fineLength
    stride *= fineLength
  }
  return values as Float32Array
}

/** Smooth cubic B-spline upsampling of a cell-centered scalar grid by an integer factor (X fastest). */
export function upsampleBSpline3D(values: ArrayLike<number>, dimensions: Point3, factor: number) {
  if (!Number.isInteger(factor) || factor < 1 || !dimensions.every(n => Number.isInteger(n) && n > 0)
    || values.length !== dimensions[0] * dimensions[1] * dimensions[2]) throw new RangeError('Invalid upsampling input')
  return bSplineOrganic(values, dimensions, factor)
}

/** Monotone cubic upsampling of a cell-centered scalar grid by an integer factor (X fastest). */
export function upsampleMonotone3D(values: ArrayLike<number>, dimensions: Point3, factor: number) {
  if (!Number.isInteger(factor) || factor < 1 || !dimensions.every(n => Number.isInteger(n) && n > 0)
    || values.length !== dimensions[0] * dimensions[1] * dimensions[2]) throw new RangeError('Invalid upsampling input')
  return reconstructOrganic(values, dimensions, factor)
}

/** Replace masked cells by the mean of their resolved neighbors, front by front. */
export function extendAcrossMask3D(values: ArrayLike<number>, dimensions: Point3, mask: Uint8Array) {
  return extendAcrossHardware(values, dimensions, mask)
}

/** Relax distance-transform ripples of the liquid level set without changing
 * the sign of any texel, preserving the phase found by the level-set solver. */
function smoothLiquidDistances(distance: Float32Array, dimensions: Point3) {
  let source = distance
  let target: Float32Array = new Float32Array(distance.length)
  const temporary = new Float32Array(distance.length)
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const length = dimensions[axis], block = length * stride
    for (let start = 0; start < distance.length; start += block) {
      for (let i = start; i < start + block; i++) {
        const low = Math.max(start + i % stride, i - stride)
        const high = Math.min(start + block - stride + i % stride, i + stride)
        target[i] = (source[i] + 0.5 * (source[low] + source[high])) / 2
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
    distance[i] = halfFloat(sign * Math.max(0.35 * Math.abs(original), sign * filtered))
  }
  return distance
}

/** Skeletal fairing: a Gaussian of σ coarse cells per axis on the 2× preview
 * distance field, then the curvature compensation (1 - D + α D²/2) with
 * D = (σ² + σ_B²)/2 Δ for the total Gaussian and B-spline variance. With x =
 * σ²k²/2 the response is (1 + x + α x²/2) e^(-x): monotone, so it never
 * rings, and the mean-curvature offset that erodes thin struts cancels to
 * fourth (α = 0) or sixth (α = 1) order.
 *
 * A converged 0/1 design (binary) needs σ = 1.2 to flatten the voxel facets
 * (wavelength up to ~4 cells; 1-2 cell staircases drop below 1%), and the
 * second-order form, which never beads a thin strut. A grey density ramp
 * already carries a smooth interface and keeps its exact radius with the
 * lighter sixth-order form. Intermediate fields blend the two by their
 * interface greyness (`greyLow` .. `greyHigh`). */
export const skeletalFairing = {
  sigmaBinary: 1.2, sigmaGrey: 0.9, alphaBinary: 0, alphaGrey: 1, greyLow: 0.1, greyHigh: 0.5,
} as const

/** Share of interface cells (6-neighbors across the zero level) whose level
 * lies within 0.35 of it: about 0 for a converged 0/1 design, 0.75 for a
 * density ramp over two cells. Mapped to 1 (binary) .. 0 (grey). */
function binaryWeight(material: ArrayLike<number>, bricks: Point3) {
  const [nx, ny, nz] = bricks, layer = nx * ny
  let edges = 0, grey = 0
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    const solid = material[i] >= 0
    if ((x > 0 && material[i - 1] >= 0 !== solid) || (x + 1 < nx && material[i + 1] >= 0 !== solid)
      || (y > 0 && material[i - nx] >= 0 !== solid) || (y + 1 < ny && material[i + nx] >= 0 !== solid)
      || (z > 0 && material[i - layer] >= 0 !== solid) || (z + 1 < nz && material[i + layer] >= 0 !== solid)) {
      edges++
      grey += Number(Math.abs(material[i]) < 0.35)
    }
  }
  const fraction = edges ? grey / edges : 0
  return clamp01((skeletalFairing.greyHigh - fraction) / (skeletalFairing.greyHigh - skeletalFairing.greyLow))
}

/** Accurate signed distance in mm (negative inside) to the zero set of a field
 * that is non-positive inside. Every interface texel estimates its subcell
 * distance and tangent plane. Texels within `radius` measure to the plane of
 * the nearest of these closest points, the rest to the nearest interface
 * texel, and an axial Lipschitz relaxation keeps the certified march slopes
 * near one. Each step depends only on values and integer offsets, so
 * mirror-symmetric input stays exactly symmetric. */
function redistance(phi: Float32Array, dimensions: Point3, pitch: Point3, far: number, radius = 2) {
  const [nx, ny, nz] = dimensions, count = phi.length, layer = nx * ny
  const strides: Point3 = [1, nx, layer]
  const output = new Float32Array(count)
  let inside = 0
  for (let i = 0; i < count; i++) if (phi[i] <= 0) inside++
  if (inside === 0 || inside === count) return output.fill(inside ? -far : far)

  // Subcell distance of each interface texel (Russo & Smereka 2000) and its
  // tangent plane from the central-difference normal.
  const sites: number[] = [], frames: number[] = []
  const coordinates = [0, 0, 0], central = [0, 0, 0]
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    const value = phi[i], solid = value <= 0
    if ((x === 0 || (phi[i - 1] <= 0) === solid) && (x + 1 === nx || (phi[i + 1] <= 0) === solid)
      && (y === 0 || (phi[i - nx] <= 0) === solid) && (y + 1 === ny || (phi[i + nx] <= 0) === solid)
      && (z === 0 || (phi[i - layer] <= 0) === solid) && (z + 1 === nz || (phi[i + layer] <= 0) === solid)) continue
    coordinates[0] = x; coordinates[1] = y; coordinates[2] = z
    let steepest = 0, gradient = 0
    for (let axis = 0; axis < 3; axis++) {
      const stride = strides[axis], at = coordinates[axis], n = dimensions[axis]
      const below = at > 0 ? value - phi[i - stride] : undefined
      const above = at + 1 < n ? phi[i + stride] - value : undefined
      const mean = below === undefined ? above ?? 0 : above === undefined ? below : (above + below) / 2
      // The largest one-sided slope keeps the estimate below both axial crossings.
      const largest = Math.max(Math.abs(mean), Math.abs(below ?? 0), Math.abs(above ?? 0)) / pitch[axis]
      central[axis] = mean / pitch[axis]
      steepest += largest * largest
      gradient += central[axis] * central[axis]
    }
    const distance = Math.abs(value) / Math.sqrt(steepest)
    // Opposing one-sided slopes mark a sheet thinner than two texels: no reliable plane.
    const planar = distance > 0 && gradient >= 0.25 * steepest
    const toward = (solid ? 1 : -1) * distance / Math.sqrt(gradient)
    sites.push(i)
    for (let axis = 0; axis < 3; axis++) frames.push(planar ? toward * central[axis] : 0)
    for (let axis = 0; axis < 3; axis++) frames.push(planar ? central[axis] / Math.sqrt(gradient) : 0)
    frames.push(distance)
  }

  // Each texel takes the nearest closest point, measured to its tangent plane.
  // Ties keep the smaller plane distance, independent of the visiting order.
  const nearest = new Float64Array(count).fill(Infinity)
  const magnitude = new Float64Array(count).fill(Infinity)
  const [px, py, pz] = pitch
  for (let s = 0; s < sites.length; s++) {
    const site = sites[s], sx = site % nx, sy = Math.floor(site / nx) % ny, sz = Math.floor(site / layer)
    const f = 7 * s
    const dx = frames[f], dy = frames[f + 1], dz = frames[f + 2]
    const nxs = frames[f + 3], nys = frames[f + 4], nzs = frames[f + 5], own = frames[f + 6]
    const planar = nxs !== 0 || nys !== 0 || nzs !== 0
    const x0 = Math.max(0, sx - radius), x1 = Math.min(nx - 1, sx + radius)
    const y0 = Math.max(0, sy - radius), y1 = Math.min(ny - 1, sy + radius)
    const z0 = Math.max(0, sz - radius), z1 = Math.min(nz - 1, sz + radius)
    for (let z = z0; z <= z1; z++) {
      const ez = (z - sz) * pz - dz, ez2 = ez * ez, nez = nzs * ez
      for (let y = y0; y <= y1; y++) {
        const ey = (y - sy) * py - dy, eyz = ey * ey + ez2
        let k = (z * ny + y) * nx + x0
        for (let x = x0; x <= x1; x++, k++) {
          const ex = (x - sx) * px - dx
          const squared = ex * ex + eyz
          if (squared > nearest[k]) continue
          const plane = planar ? Math.abs(nxs * ex + nys * ey + nez) : squared === 0 ? own : Math.sqrt(squared)
          if (squared < nearest[k]) {
            nearest[k] = squared
            magnitude[k] = plane
          } else if (plane < magnitude[k]) magnitude[k] = plane
        }
      }
    }
  }
  let unreached = 0
  for (let i = 0; i < count; i++) if (magnitude[i] === Infinity) unreached++
  if (unreached) {
    // Exact distance to the nearest interface texel center elsewhere.
    const squared = new Float64Array(count).fill(Infinity)
    for (const site of sites) squared[site] = 0
    squaredDistanceTransform(squared, dimensions, pitch)
    for (let i = 0; i < count; i++) if (magnitude[i] === Infinity) magnitude[i] = Math.sqrt(squared[i])
  }

  // Reduce-only relaxation to the largest axially 1-Lipschitz minorant. The
  // fixed point is unique, so the sweep order cannot break mirror symmetry.
  const solid = new Uint8Array(count)
  for (let i = 0; i < count; i++) solid[i] = Number(phi[i] <= 0)
  // One full pass finds every violation; a worklist then propagates decreases.
  let queue = new Int32Array(1024), head = 0, tail = 0
  const queued = new Uint8Array(count)
  const push = (i: number) => {
    if (queued[i]) return
    if (tail === queue.length) {
      const grown = new Int32Array(2 * queue.length)
      grown.set(queue.subarray(head, tail))
      tail -= head
      head = 0
      queue = grown
    }
    queued[i] = 1
    queue[tail++] = i
  }
  const relax = (i: number) => {
    const x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / layer)
    let best = magnitude[i]
    const side = solid[i]
    if (x > 0 && solid[i - 1] === side && magnitude[i - 1] + px < best) best = magnitude[i - 1] + px
    if (x + 1 < nx && solid[i + 1] === side && magnitude[i + 1] + px < best) best = magnitude[i + 1] + px
    if (y > 0 && solid[i - nx] === side && magnitude[i - nx] + py < best) best = magnitude[i - nx] + py
    if (y + 1 < ny && solid[i + nx] === side && magnitude[i + nx] + py < best) best = magnitude[i + nx] + py
    if (z > 0 && solid[i - layer] === side && magnitude[i - layer] + pz < best) best = magnitude[i - layer] + pz
    if (z + 1 < nz && solid[i + layer] === side && magnitude[i + layer] + pz < best) best = magnitude[i + layer] + pz
    if (best >= magnitude[i]) return
    magnitude[i] = best
    if (x > 0) push(i - 1)
    if (x + 1 < nx) push(i + 1)
    if (y > 0) push(i - nx)
    if (y + 1 < ny) push(i + nx)
    if (z > 0) push(i - layer)
    if (z + 1 < nz) push(i + layer)
  }
  for (let i = 0; i < count; i++) relax(i)
  while (head < tail) {
    const i = queue[head++]
    queued[i] = 0
    relax(i)
  }
  const floor = far * 1e-7
  for (let i = 0; i < count; i++) {
    const value = Math.min(far, Math.max(floor, magnitude[i]))
    output[i] = solid[i] ? -value : value
  }
  return output
}

/** Felzenszwalb–Huttenlocher squared Euclidean transform in mm², in place. */
function squaredDistanceTransform(values: Float64Array, dimensions: Point3, pitch: Point3) {
  const count = values.length, length = Math.max(...dimensions)
  const parabola = new Int32Array(length), breaks = new Float64Array(length + 1), line = new Float64Array(length)
  const strides = [1, dimensions[0], dimensions[0] * dimensions[1]]
  for (let axis = 0; axis < 3; axis++) {
    const stride = strides[axis], n = dimensions[axis], scale = pitch[axis] ** 2
    for (let block = 0; block < count; block += stride * n) for (let offset = 0; offset < stride; offset++) {
      const start = block + offset
      let last = -1
      for (let i = 0; i < n; i++) {
        line[i] = values[start + i * stride]
        if (line[i] === Infinity) continue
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
        const p = parabola[best]
        values[start + i * stride] = line[p] + scale * (i - p) ** 2
      }
    }
  }
  return values
}

/** Half-sample symmetric index: the grid reflected about its boundary planes. */
function reflectIndex(k: number, n: number) {
  for (;;) {
    if (k < 0) k = -k - 1
    else if (k >= n) k = 2 * n - 1 - k
    else return k
  }
}

/** Curvature-compensated Gaussian fairing of a distance field (see
 * `skeletalFairing`). `coarse` is the solver cell pitch in mm and `pitch` the
 * field texel pitch. The boundary planes reflect the field, so a member that
 * meets a domain face keeps meeting it squarely and no texels need locking.
 * Every tap sums mirror pairs f[i-k] + f[i+k] first, so mirror-symmetric
 * input stays bitwise symmetric. */
function fairSkeletalDistances(distance: Float32Array, dimensions: Point3, pitch: Point3, coarse: Point3,
  sigmaCells: number, alpha: number) {
  const count = distance.length, [nx, ny] = dimensions
  const strides: Point3 = [1, nx, nx * ny]
  let source = Float64Array.from(distance), target = new Float64Array(count)
  const compensation: number[] = []
  for (let axis = 0; axis < 3; axis++) {
    const n = dimensions[axis], stride = strides[axis], block = n * stride
    const sigma = sigmaCells * coarse[axis] / pitch[axis]
    const reach = Math.max(1, Math.ceil(3 * sigma))
    const weights = Array.from({ length: reach + 1 }, (_, k) => Math.exp(-0.5 * (k / sigma) ** 2))
    const total = weights.reduce((sum, w, k) => sum + (k ? 2 * w : w), 0)
    for (let k = 0; k <= reach; k++) weights[k] /= total
    // Line offsets of each tap, reflected at the two ends.
    const below = Array.from({ length: n }, (_, i) => Int32Array.from({ length: reach + 1 }, (_, k) => reflectIndex(i - k, n) * stride))
    const above = Array.from({ length: n }, (_, i) => Int32Array.from({ length: reach + 1 }, (_, k) => reflectIndex(i + k, n) * stride))
    for (let start = 0; start < count; start += block) for (let offset = 0; offset < stride; offset++) {
      const base = start + offset
      for (let i = 0; i < n; i++) {
        const lo = below[i], hi = above[i]
        let sum = weights[0] * source[base + i * stride]
        for (let k = 1; k <= reach; k++) sum += weights[k] * (source[base + lo[k]] + source[base + hi[k]])
        target[base + i * stride] = sum
      }
    }
    ;[source, target] = [target, source]
    // Total variance in mm² of this Gaussian and the B-spline (1/3 cell²), over 2, per texel².
    compensation.push(((sigmaCells * coarse[axis]) ** 2 + coarse[axis] ** 2 / 3) / 2 / pitch[axis] ** 2)
  }
  // D = Σ c_a ∂²_a with reflected ends; the output is (1 - D + α D²/2) G f.
  const apply = (values: Float64Array, out: Float64Array) => {
    for (let z = 0, i = 0; z < dimensions[2]; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
      const g = values[i]
      let sum = 0
      for (let axis = 0; axis < 3; axis++) {
        const stride = strides[axis], q = axis === 0 ? x : axis === 1 ? y : z, n = dimensions[axis]
        const lo = q > 0 ? values[i - stride] : g, hi = q + 1 < n ? values[i + stride] : g
        sum += compensation[axis] * ((lo + hi) - 2 * g)
      }
      out[i] = sum
    }
    return out
  }
  const first = apply(source, target)
  const second = alpha ? apply(first, new Float64Array(count)) : undefined
  const output = new Float32Array(count)
  for (let i = 0; i < count; i++) output[i] = source[i] - first[i] + (second ? 0.5 * alpha * second[i] : 0)
  return output
}

/** Enclosed volume, in dual cells, of the non-positive region of a trilinear
 * field, with each cut cell bounded by its tangent plane. */
function enclosedVolume(values: Float32Array, dimensions: Point3) {
  const [nx, ny, nz] = dimensions, layer = nx * ny
  const cells: number[] = []
  let solid = 0
  for (let z = 0; z + 1 < nz; z++) for (let y = 0; y + 1 < ny; y++) for (let x = 0; x + 1 < nx; x++) {
    const i = (z * ny + y) * nx + x
    let inside = 0
    for (const corner of [0, 1, nx, nx + 1, layer, layer + 1, layer + nx, layer + nx + 1]) inside += Number(values[i + corner] <= 0)
    if (inside === 8) solid++
    else if (inside) cells.push(i)
  }
  return solid + planeVolume(cellPlanes(values, dimensions, cells), 0)
}

/** Keep only the solid regions that hold together: 6-connected components of
 * negative texels (each is connected in the trilinear field) that touch
 * hardware, or, without hardware, those at least half the largest one, so
 * mirror-image twins survive together. Detached beads flip to the outside.
 * The decision is per component, so mirror symmetry is preserved. Returns
 * the number of texels removed. */
function pruneDetached(sdf: Float32Array, dimensions: Point3, hardware?: (i: number) => boolean) {
  const [nx, ny, nz] = dimensions, layer = nx * ny, count = sdf.length
  const labels = new Int32Array(count).fill(-1)
  const queue = new Int32Array(count)
  const sizes: number[] = [], anchored: boolean[] = []
  for (let seed = 0; seed < count; seed++) {
    if (!(sdf[seed] < 0) || labels[seed] >= 0) continue
    const label = sizes.length
    let head = 0, tail = 0, touches = false
    labels[seed] = label
    queue[tail++] = seed
    while (head < tail) {
      const i = queue[head++]
      if (!touches && hardware?.(i)) touches = true
      const x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / layer)
      if (x > 0 && labels[i - 1] < 0 && sdf[i - 1] < 0) { labels[i - 1] = label; queue[tail++] = i - 1 }
      if (x + 1 < nx && labels[i + 1] < 0 && sdf[i + 1] < 0) { labels[i + 1] = label; queue[tail++] = i + 1 }
      if (y > 0 && labels[i - nx] < 0 && sdf[i - nx] < 0) { labels[i - nx] = label; queue[tail++] = i - nx }
      if (y + 1 < ny && labels[i + nx] < 0 && sdf[i + nx] < 0) { labels[i + nx] = label; queue[tail++] = i + nx }
      if (z > 0 && labels[i - layer] < 0 && sdf[i - layer] < 0) { labels[i - layer] = label; queue[tail++] = i - layer }
      if (z + 1 < nz && labels[i + layer] < 0 && sdf[i + layer] < 0) { labels[i + layer] = label; queue[tail++] = i + layer }
    }
    sizes.push(tail)
    anchored.push(touches)
  }
  if (sizes.length <= 1) return 0
  const largest = Math.max(...sizes)
  const keep = anchored.some(Boolean) ? anchored : sizes.map(size => 2 * size >= largest)
  let removed = 0
  for (let i = 0; i < count; i++) {
    const label = labels[i]
    if (label < 0 || keep[label]) continue
    sdf[i] = -sdf[i]
    removed++
  }
  return removed
}

/** Texels that belong to, or touch within a quarter fillet, solid hardware:
 * an analytical solid feature or a remaining passive solid brick. */
function hardwareTest(dimensions: Point3, size: Point3, bricks: Point3, features?: readonly AnalyticalFeature3D[],
  passiveSolid?: Uint8Array) {
  const solids = features?.filter(feature => feature.role === 'solid') ?? []
  const masked = !!passiveSolid?.some(Boolean)
  if (!solids.length && !masked) return undefined
  const [nx, ny] = dimensions, layer = nx * ny
  const pitch = size.map((mm, axis) => mm / dimensions[axis])
  const reach = Math.hypot(...pitch) / 2 + defaultImplicitSettings.blendMm / 4
  return (i: number) => {
    const x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / layer)
    if (masked) {
      const brick = (Math.floor(z * bricks[2] / dimensions[2]) * bricks[1] + Math.floor(y * bricks[1] / ny)) * bricks[0]
        + Math.floor(x * bricks[0] / nx)
      if (passiveSolid![brick]) return true
    }
    const px = (x + 0.5) * pitch[0], py = (y + 0.5) * pitch[1], pz = (z + 0.5) * pitch[2]
    return solids.some(feature => analyticalFeatureDistance(feature, px, py, pz) <= reach)
  }
}

/** Volume fraction of the unit cube below the plane m · u = alpha, m >= 0
 * (Scardovelli & Zaleski 2000). */
function cubeFraction(m1: number, m2: number, m3: number, alpha: number) {
  const total = m1 + m2 + m3
  if (alpha <= 0) return 0
  if (alpha >= total) return 1
  const floor = 1e-3 * total
  m1 = Math.max(m1, floor); m2 = Math.max(m2, floor); m3 = Math.max(m3, floor)
  const cube = (x: number) => x > 0 ? x * x * x : 0
  const volume = (cube(alpha) - cube(alpha - m1) - cube(alpha - m2) - cube(alpha - m3)
    + cube(alpha - m1 - m2) + cube(alpha - m2 - m3) + cube(alpha - m1 - m3) - cube(alpha - m1 - m2 - m3)) / (6 * m1 * m2 * m3)
  return Math.min(1, Math.max(0, volume))
}

/** Tangent plane of each trilinear cell: center value and |mean gradient| times pitch per axis. */
function cellPlanes(values: Float32Array, dimensions: Point3, cells: ArrayLike<number>) {
  const [nx, ny] = dimensions, layer = nx * ny
  const planes = new Float64Array(4 * cells.length)
  for (let c = 0; c < cells.length; c++) {
    const i = cells[c]
    const c000 = values[i], c100 = values[i + 1], c010 = values[i + nx], c110 = values[i + nx + 1]
    const c001 = values[i + layer], c101 = values[i + layer + 1], c011 = values[i + layer + nx], c111 = values[i + layer + nx + 1]
    planes[4 * c] = (c000 + c100 + c010 + c110 + c001 + c101 + c011 + c111) / 8
    planes[4 * c + 1] = Math.abs(c100 + c110 + c101 + c111 - c000 - c010 - c001 - c011) / 4
    planes[4 * c + 2] = Math.abs(c010 + c110 + c011 + c111 - c000 - c100 - c001 - c101) / 4
    planes[4 * c + 3] = Math.abs(c001 + c101 + c011 + c111 - c000 - c100 - c010 - c110) / 4
  }
  return planes
}

/** Enclosed volume in cells, with each cut cell bounded by its tangent plane. */
function planeVolume(planes: Float64Array, offset: number) {
  let total = 0
  for (let c = 0; c < planes.length; c += 4) {
    const gx = planes[c + 1], gy = planes[c + 2], gz = planes[c + 3]
    total += cubeFraction(gx, gy, gz, (gx + gy + gz) / 2 - planes[c] - offset)
  }
  return total
}

/** The residual fairing bias is a small, nearly uniform normal offset. Shift
 * the faired distance uniformly so that it encloses `target` dual cells, the
 * volume of the interpolating (step-preserving) reconstruction. A constant
 * shift moves a distance field along its normals and keeps mirror symmetry
 * exact. */
function conserveVolume(target: number, faired: Float32Array, dimensions: Point3, pitch: Point3, weight = 1) {
  if (!(weight > 0)) return
  const [nx, ny, nz] = dimensions
  const h = Math.min(...pitch), reach = Math.hypot(...pitch) + h
  // Cells that the field, or a shift of up to one texel, can cut. The others
  // are entirely inside or outside.
  const cells: number[] = []
  let solidFaired = 0
  for (let z = 0; z + 1 < nz; z++) for (let y = 0; y + 1 < ny; y++) for (let x = 0; x + 1 < nx; x++) {
    const i = (z * ny + y) * nx + x
    const b = faired[i]
    if (Math.abs(b) < reach) cells.push(i)
    else solidFaired += Number(b < 0)
  }
  if (!cells.length) return
  const fairedPlanes = cellPlanes(faired, dimensions, cells)
  const residual = (offset: number) => solidFaired + planeVolume(fairedPlanes, offset) - target
  // Illinois false position on the monotone decreasing residual.
  let low = -0.5 * h, high = 0.5 * h, fLow = residual(low), fHigh = residual(high)
  if (!(fLow >= 0 && fHigh <= 0)) return
  let offset = 0, side = 0
  for (let iteration = 0; iteration < 24 && high - low > 1e-7 * h; iteration++) {
    offset = (low * fHigh - high * fLow) / (fHigh - fLow)
    const value = residual(offset)
    if (value === 0) break
    if (value > 0) {
      low = offset
      fLow = value
      if (side === 1) fHigh /= 2
      side = 1
    } else {
      high = offset
      fHigh = value
      if (side === -1) fLow /= 2
      side = -1
    }
  }
  for (let i = 0; i < faired.length; i++) faired[i] += weight * offset
}

/** Skeletal topology channel. A converged SIMP field is nearly 0/1, so the
 * interface is reconstructed with the smooth cubic B-spline (C2) instead of
 * the plateau-preserving monotone cubic, distanced and faired on the 2×
 * preview grid, re-distanced and shifted to the volume of the interpolating
 * reconstruction. Detached beads are pruned before any final build resamples
 * the faired distance with the monotone cubic and re-distances it on the
 * finer grid, where the pruning repeats. */
function skeletalTopology(material: ArrayLike<number>, bricks: Point3, size: Point3, factor: number, far: number,
  features?: readonly AnalyticalFeature3D[], passiveSolid?: Uint8Array) {
  const preview: Point3 = [2 * bricks[0], 2 * bricks[1], 2 * bricks[2]]
  const pitch: Point3 = [size[0] / preview[0], size[1] / preview[1], size[2] / preview[2]]
  const coarse: Point3 = [size[0] / bricks[0], size[1] / bricks[1], size[2] / bricks[2]]
  const reference = reconstructOrganic(material, bricks, 2)
  for (let i = 0; i < reference.length; i++) reference[i] = -reference[i]
  const referenceSdf = redistance(reference, preview, pitch, far)
  const target = enclosedVolume(referenceSdf, preview)
  const smooth = bSplineOrganic(material, bricks, 2)
  for (let i = 0; i < smooth.length; i++) smooth[i] = -smooth[i]
  const binary = binaryWeight(material, bricks)
  const { sigmaBinary, sigmaGrey, alphaBinary, alphaGrey } = skeletalFairing
  const faired = fairSkeletalDistances(redistance(smooth, preview, pitch, far), preview, pitch, coarse,
    mix(sigmaGrey, sigmaBinary, binary), mix(alphaGrey, alphaBinary, binary))
  let topology: Float32Array = redistance(faired, preview, pitch, far)
  conserveVolume(target, topology, preview, pitch, binary)
  const attached = (values: Float32Array, dimensions: Point3, spacing: Point3): Float32Array =>
    pruneDetached(values, dimensions, hardwareTest(dimensions, size, bricks, features, passiveSolid))
      ? redistance(values, dimensions, spacing, far) : values
  topology = attached(topology, preview, pitch)
  if (factor !== 2) {
    const dimensions: Point3 = [factor * bricks[0], factor * bricks[1], factor * bricks[2]]
    const fine: Point3 = [size[0] / dimensions[0], size[1] / dimensions[1], size[2] / dimensions[2]]
    topology = attached(redistance(reconstructOrganic(topology, preview, factor, 2), dimensions, fine, far), dimensions, fine)
  }
  for (let i = 0; i < topology.length; i++) topology[i] = halfFloat(topology[i])
  return topology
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
  const factor = implicitFieldFactor(bricks, input.quality, input.maxTextureSize)
  const dimensions: Point3 = [factor * bricks[0], factor * bricks[1], factor * bricks[2]]
  const pitch: Point3 = [size[0] / dimensions[0], size[1] / dimensions[1], size[2] / dimensions[2]]
  let peak = stressReference && Number.isFinite(stressReference) && stressReference > 0 ? stressReference : 0
  if (!peak && stress) for (let i = 0; i < stress.length; i++) if (Number.isFinite(stress[i])) peak = Math.max(peak, stress[i])
  const hasMasks = passive?.solid?.some(Boolean) || passive?.void?.some(Boolean)
  const rho = reconstructOrganic(hasMasks ? Float64Array.from(density, (value, e) =>
    passive?.void?.[e] ? 0 : passive?.solid?.[e] ? 1 : value) : density, bricks, factor)
  const normalizedStress = stress && peak ? reconstructOrganic(Float32Array.from(stress, (value, e) =>
    passive?.void?.[e] || !Number.isFinite(value) ? 0 : clamp01(value / peak)), bricks, factor) : new Float32Array(rho.length)
  const far = halfFloat(Math.hypot(...size))
  const cached = cachedMasks(cache, size, dimensions, bricks)
  const reuseBoss = !!cached && sameMask(passive?.solid, cached.passive?.solid)
  const reuseVoid = !!cached && sameMask(passive?.void, cached.passive?.void)
  const maskSdf = (mask?: Uint8Array) => mask?.some(Boolean) ?
    signedField(reconstructOrganic(mask, bricks, factor), dimensions, pitch, 0.5, far) : undefined
  const bossSdf = reuseBoss ? cached?.bossSdf : maskSdf(passive?.solid)
  const voidSdf = reuseVoid ? cached?.voidSdf : maskSdf(passive?.void)
  if (cache && (!reuseBoss || !reuseVoid)) storeMasks(cache, { size, dimensions, bricks,
    passive: { solid: passive?.solid?.slice(), void: passive?.void?.slice() }, bossSdf, voidSdf })
  const fixedPhi = hasMasks ? Float64Array.from(phi, (value, e) =>
    passive?.void?.[e] ? -1 : passive?.solid?.[e] ? 1 : value) : phi
  const material = reconstruct ? extendAcrossHardware(fixedPhi, bricks, reconstruct) : fixedPhi
  let topology: Float32Array
  if (skeletalIteration === undefined) {
    // Reinitialize to millimetres using subcell zero crossings in the smooth field.
    const smooth = reconstructOrganic(material, bricks, factor)
    topology = smoothLiquidDistances(signedField(smooth, dimensions, pitch, 0, far), dimensions)
  } else {
    topology = skeletalTopology(material, bricks, size, factor, far, analyticalFeatures, passive?.solid)
  }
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
  const cached = cachedMasks(cache, size, dimensions, bricks)
  const reuseBoss = !!cached && sameMask(passive?.solid, cached.passive?.solid) && sameMask(passive?.void, cached.passive?.void)
  const reuseVoid = !!cached && sameMask(passive?.void, cached.passive?.void)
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
    storeMasks(cache, { size, dimensions, bricks, passive: { solid: passive?.solid?.slice(),
      void: passive?.void?.slice() }, bossSdf, voidSdf })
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
