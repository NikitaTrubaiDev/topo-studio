import { materials } from '../solver/presets'
import type { Material } from '../solver/types'
import { defaultAdaptiveOptions3D, type AdaptiveOptions3D } from './adaptiveMesh3d'
import { analyticalFeatureDistance } from './implicitSdf'
import { proportionalGrid3D, type ModelSize3D } from './voxelize3d'
import {
  cellSize, elementCount, elementIndex, nodeIndex3D,
  type AnalyticalFeature3D, type BoreTarget3D, type ElementType3D, type FaceTarget3D, type Force3D, type Grid3D,
  type LoadRegion3D, type SimpParams3D, type SimpProblem3D, type Support3D, type SupportRegion3D, type Symmetry3D, type Vector3D,
} from './types3d'

// Phase 16 nested multigrid tiers: every count >= 16 is a multiple of 8 and every
// smaller count a multiple of 4, so three 2:1 Galerkin levels stay nested.
export const resolutions3D = [[32, 16, 16], [48, 24, 16], [64, 32, 24], [96, 48, 32]] as const
export const qualityLabels3D = ['implicitFast3d', 'implicitBalanced3d', 'implicitHigh3d', 'implicitUltra3d'] as const
/** Index of the opt-in Studio tier for `resolvePresetGrid3D`. The four labelled tiers stay 0-3. */
export const studioTier3D = 4
export const adaptiveResolutions3D = [[24, 12, 8], [32, 16, 12], [40, 20, 16], [44, 22, 18]] as const
// Symmetry-conforming faces around dense fixture interfaces can use
// 24 tetrahedra per fine brick. These budgets leave room for their faces.
const adaptiveEngineeringResolutions3D = [[24, 12, 8], [28, 14, 10], [30, 16, 10], [34, 16, 12]] as const
// Steel mass is volFrac x the box volume x 7.85 g/cm3. The drone's 0.082 keeps
// the frame at 2.0 kg (220 x 64 x 220 mm box) and leaves every Balanced and
// High diagonal truss member at least two cells thick: at 0.052 they thinned
// to corner-touching single-cell chains that pinched apart into floating beads
// in the SDF. The aero bracket's 0.12 keeps its legs in one connected piece.
const engineeringPresets = {
  droneFrame: { widthMm: 220, heightMm: 64, depthMm: 220, defaultVolFrac: 0.082 },
  suspensionUpright: { widthMm: 110, heightMm: 150, depthMm: 48, defaultVolFrac: 0.14 },
  aeroBracket: { widthMm: 140, heightMm: 96, depthMm: 92, defaultVolFrac: 0.12 },
} as const
type EngineeringPreset3D = keyof typeof engineeringPresets
export const presets3D = ['cantilever3d', 'boltBracket3d', 'archBridge3d', 'lBracket3d',
  'droneFrame', 'suspensionUpright', 'aeroBracket'] as const
export type Preset3D = typeof presets3D[number]
export const defaultLiquidVolume3D = 0.26
export const defaultParams3D: SimpParams3D = {
  penal: 3, rmin: 1.8, volFrac: 0.45, moveLimit: 0.15, maxIter: 100, changeTol: 0.01, symmetry: 'none', preserveBoundaryMaterial: true,
}
/** Converged skeletal SIMP (Phase 16 C1): penal 1.5 -> 3, adaptive beta 1 -> 32 and adaptive PCG tolerances.
 * `rmin` is the coarse-tier default; use `skeletalFilterRadius3D(grid)` for the per-tier radius. */
export const skeletalParams3D = {
  penal: 3, penalStart: 1.5, rmin: 1.55, heaviside: true, continuation: 'adaptive', betaMax: 32,
  solveTolerance: 'adaptive', liteFrames: true, maxIter: 140, changeTol: 0.003, moveLimit: 0.15,
} satisfies Partial<SimpParams3D>
/** Smallest printable strut x 1.2: the skeletal filter never shrinks below this cone radius. */
export const skeletalMinFilterMm3D = 2.4

/** Skeletal cone-filter radius in cells (`rmin`): 1.55 cells, floored at 2.4 mm on fine grids.
 * Grids with fewer than 40 cells along the longest span (the Fast tiers) use 2 cells:
 * there a one-cell member is a diagonal chain of edge-connected bricks that the SDF
 * cannot keep connected, and its links flip at high beta. */
export function skeletalFilterRadius3D(grid: Grid3D) {
  const cells = Math.max(grid.nelx, grid.nely, grid.nelz) < 40 ? 2 : skeletalParams3D.rmin
  return Math.max(cells, skeletalMinFilterMm3D / Math.min(...cellSize(grid)))
}

const defaultSize3D = { widthMm: 120, heightMm: 60, depthMm: 40 }

export function isEngineeringPreset3D(id: Preset3D): id is EngineeringPreset3D {
  return Object.hasOwn(engineeringPresets, id)
}

export function presetSize3D(id: Preset3D): ModelSize3D {
  if (!isEngineeringPreset3D(id)) return defaultSize3D
  const { widthMm, heightMm, depthMm } = engineeringPresets[id]
  return { widthMm, heightMm, depthMm }
}

export function presetVolumeFraction3D(id: Preset3D, implicit = false) {
  if (isEngineeringPreset3D(id)) return engineeringPresets[id].defaultVolFrac
  return implicit ? { cantilever3d: 0.20, boltBracket3d: 0.18, archBridge3d: 0.20, lBracket3d: 0.22 }[id] : defaultParams3D.volFrac
}

export function presetSymmetry3D(id: Preset3D, implicit = false): Symmetry3D {
  if (id === 'droneFrame') return 'xzDiag'
  if (id === 'aeroBracket') return 'xz'
  return id === 'suspensionUpright' || implicit && id !== 'lBracket3d' ? 'z' : 'none'
}

export function presetGrid3D(resolution: readonly [number, number, number]): Grid3D {
  const [nelx, nely, nelz] = resolution
  return { nelx, nely, nelz, ...defaultSize3D }
}

const engineeringResolutions3D = {
  droneFrame: [[32, 8, 32], [48, 16, 48], [64, 16, 64], [72, 24, 72]],
  suspensionUpright: [[24, 32, 16], [32, 48, 16], [40, 56, 24], [56, 72, 24]],
  aeroBracket: [[32, 24, 24], [40, 32, 24], [56, 40, 32], [72, 48, 48]],
} as const

/** Opt-in Studio tiers (about 220k-400k bricks, nested 2:1 down to the Fast tier). */
export const studioResolutions3D = {
  generic: [128, 64, 40],
  droneFrame: [112, 32, 112],
  suspensionUpright: [72, 96, 32],
  aeroBracket: [96, 64, 64],
} as const

function structuredTier3D(id: Preset3D, resolution: number): readonly [number, number, number] {
  const engineering = isEngineeringPreset3D(id)
  if (resolution === studioTier3D) return studioResolutions3D[engineering ? id : 'generic']
  const tiers = engineering ? engineeringResolutions3D[id] : resolutions3D
  return tiers[resolution] ?? tiers[0]
}

/** The Studio grid at the preset's natural size. */
export function presetStudioGrid3D(id: Preset3D, size = presetSize3D(id)): Grid3D {
  return resolvePresetGrid3D(id, studioTier3D, false, size).grid
}

/** Grid-sequencing stage for Ultra and Studio: the 2:1 coarsened grid for the first
 * iterations. Returns undefined when a count is odd or the coarse grid would be tiny. */
export function presetCoarseSequencingGrid3D(_id: Preset3D, grid: Grid3D, iterations = 40): SimpParams3D['sequencing'] {
  const counts = [grid.nelx, grid.nely, grid.nelz]
  if (elementCount(grid) < 90_000 || counts.some(n => n % 2 || n < 8)) return undefined
  return { coarseGrid: [grid.nelx / 2, grid.nely / 2, grid.nelz / 2], iterations }
}

/** Number of load cases a preset defines (new user cases continue after it). */
export function presetLoadCaseCount3D(id: Preset3D) {
  return { droneFrame: 7, aeroBracket: 6, suspensionUpright: 3 }[id as EngineeringPreset3D] ?? 1
}

export function resolvePresetGrid3D(id: Preset3D, resolution: number, adaptive = false, size = presetSize3D(id)) {
  const engineering = isEngineeringPreset3D(id)
  const level = adaptive ? Math.min(resolution, 3) : resolution
  const tiers = adaptive ? (engineering ? adaptiveEngineeringResolutions3D : adaptiveResolutions3D) : undefined
  const tier = tiers ? tiers[level] ?? tiers[0] : structuredTier3D(id, level)
  const reference = adaptive ? adaptivePresetGrid3D(level, size) : { ...size, nelx: tier[0], nely: tier[1], nelz: tier[2] }
  const pitch = cellSize(reference)
  const useReference = Math.max(...pitch) / Math.min(...pitch) <= 3
    && elementCount(reference) <= tier[0] * tier[1] * tier[2]
  const proportional = useReference ? undefined : proportionalGrid3D(size, tier, adaptive)
  return { grid: proportional ?? reference, adjusted: !!proportional || isEngineeringPreset3D(id),
    impossible: !useReference && !proportional }
}

export function presetAdaptiveOptions3D(id: Preset3D, grid: Grid3D): AdaptiveOptions3D {
  // Dense feature interfaces can exhaust the tetrahedron budget with two
  // levels. A single level still resolves every reference-grid mask.
  const [[x, y, z]] = adaptiveResolutions3D
  return isEngineeringPreset3D(id) || (id !== 'cantilever3d' && elementCount(grid) > x * y * z)
    ? { ...defaultAdaptiveOptions3D, maxLevel: 1 } : defaultAdaptiveOptions3D
}

export function adaptivePresetGrid3D(resolution: number, size: Pick<Grid3D, 'widthMm' | 'heightMm' | 'depthMm'>) {
  const base = adaptiveResolutions3D[resolution] ?? adaptiveResolutions3D[0]
  const longest = Math.max(size.widthMm, size.heightMm, size.depthMm)
  const count = Math.max(...base) / 2
  const steps = [size.widthMm, size.heightMm, size.depthMm].map(span => 2 * Math.max(2, Math.round(count * span / longest)))
  return { ...size, nelx: steps[0], nely: steps[1], nelz: steps[2] }
}

export function boltBracketBores3D(grid: Grid3D) {
  if (grid.nely < 3 || grid.nelz < 3) return []
  const radius = 4.75 * Math.min(grid.heightMm / 60, grid.depthMm / 40)
  return [0.25, 0.75].flatMap(y => [0.25, 0.75].map(z => ({
    y: y * grid.heightMm, z: z * grid.depthMm, ry: radius, rz: radius, depth: grid.widthMm * 0.1,
  })))
}

type Axis = 0 | 1 | 2
const axes = [0, 1, 2] as const
type Ring3D = {
  axis: Axis
  center: Vector3D
  radius: number
  start: number
  end: number
}

/** Rasterize the hardware in the preset's nominal millimeters, then use the
 * actual brick faces for loads and supports on the resulting grid. */
function presetHardware3D(id: EngineeringPreset3D, grid: Grid3D) {
  const { widthMm, heightMm, depthMm } = engineeringPresets[id]
  const count = [grid.nelx, grid.nely, grid.nelz]
  const nominalPitch = [widthMm, heightMm, depthMm].map((span, d) => span / count[d])
  const pitch = cellSize(grid)
  const solid = new Uint8Array(elementCount(grid))
  const cut = new Uint8Array(solid.length)
  const analyticalFeatures: AnalyticalFeature3D[] = []
  const index = ([x, y, z]: Vector3D) => elementIndex(grid, x, y, z)
  const physical = ([x, y, z]: Vector3D): Vector3D => [x * pitch[0], y * pitch[1], z * pitch[2]]
  const scaled = ([x, y, z]: Vector3D): Vector3D => [x * grid.widthMm / widthMm, y * grid.heightMm / heightMm, z * grid.depthMm / depthMm]
  const scale = scaled([1, 1, 1])

  function visit(select: (point: Vector3D) => boolean, accept: (cell: Vector3D) => void) {
    for (let z = 0; z < count[2]; z++) for (let y = 0; y < count[1]; y++) for (let x = 0; x < count[0]; x++) {
      if (select([(x + 0.5) * nominalPitch[0], (y + 0.5) * nominalPitch[1], (z + 0.5) * nominalPitch[2]])) accept([x, y, z])
    }
  }

  function axiallyInside({ axis, start, end }: Ring3D, point: Vector3D) {
    return point[axis] >= start && point[axis] <= end
  }

  function cylinder({ axis, center, start, end }: Ring3D, radius: number, role: AnalyticalFeature3D['role']): AnalyticalFeature3D {
    const position: [number, number, number] = [...center]
    position[axis] = (start + end) / 2
    return { kind: 'cylinder', role, axis: (['x', 'y', 'z'] as const)[axis], center: scaled(position),
      radius: radius * Math.min(scale[(axis + 1) % 3], scale[(axis + 2) % 3]),
      halfLength: (end - start) * scale[axis] / 2 }
  }

  function add(feature: AnalyticalFeature3D) {
    analyticalFeatures.push(feature)
    visit(point => analyticalFeatureDistance(feature, ...scaled(point)) <= 0, cell => {
      const e = index(cell)
      if (feature.role === 'void') cut[e] = 1
      solid[e] = Number(!cut[e])
    })
  }

  function ring(feature: Ring3D, outerRadius: number) {
    add(cylinder(feature, outerRadius, 'solid'))
  }

  function drill(feature: Ring3D) {
    add(cylinder(feature, feature.radius, 'void'))
  }

  function box(min: Vector3D, max: Vector3D, role: AnalyticalFeature3D['role']) {
    add({ kind: 'box', role, min: scaled(min), max: scaled(max) })
  }

  function appendFace(facets: number[], cell: Vector3D, axis: number, sign: -1 | 1) {
    const corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => {
      const point: [number, number, number] = [...cell]
      point[axis] += Number(sign > 0)
      point[(axis + 1) % 3] += u
      point[(axis + 2) % 3] += v
      return physical(point)
    })
    const middle: Vector3D = [
      (corners[0][0] + corners[2][0]) / 2,
      (corners[0][1] + corners[2][1]) / 2,
      (corners[0][2] + corners[2][2]) / 2,
    ]
    const ring = sign > 0 ? [0, 1, 2, 3] : [0, 3, 2, 1]
    for (let i = 0; i < 4; i++) facets.push(...corners[ring[i]], ...corners[ring[(i + 1) % 4]], ...middle)
  }

  function face(axis: Axis, center: Vector3D, axial: number, sign: -1 | 1,
    select: (point: Vector3D) => boolean): FaceTarget3D {
    const facets: number[] = []
    const boundary = Math.ceil(axial / nominalPitch[axis] - 0.5)
    const plane = sign > 0 ? boundary - 1 : boundary
    visit(select, cell => {
      if (cell[axis] === plane && solid[index(cell)]) appendFace(facets, cell, axis, sign)
    })
    const normal: [number, number, number] = [0, 0, 0]
    const position: [number, number, number] = [...scaled(center)]
    normal[axis] = sign
    position[axis] = boundary * pitch[axis]
    return { kind: 'face', normal, center: position, facets: Float64Array.from(facets),
      areaMm2: (facets.length / 36) * pitch[(axis + 1) % 3] * pitch[(axis + 2) % 3] }
  }

  function pad(feature: Ring3D, outerRadius: number, sign: -1 | 1) {
    const surface = cylinder(feature, outerRadius, 'solid')
    return face(feature.axis, feature.center, sign > 0 ? feature.end : feature.start, sign,
      point => analyticalFeatureDistance(surface, ...scaled(point)) <= 0)
  }

  function bore(features: readonly Ring3D[]): BoreTarget3D {
    const [{ axis, center, radius, start }] = features
    const end = features[features.length - 1].end
    const facets: number[] = []
    for (const feature of features) {
      const surface = cylinder(feature, feature.radius, 'void')
      visit(point => axiallyInside(feature, point) && analyticalFeatureDistance(surface, ...scaled(point)) <= 0, cell => {
        for (const d of axes) if (d !== axis) for (const sign of [-1, 1] as const) {
          const wall: [number, number, number] = [...cell]
          wall[d] += sign
          if (wall[d] >= 0 && wall[d] < count[d] && solid[index(wall)]) appendFace(facets, wall, d, sign > 0 ? -1 : 1)
        }
      })
    }
    const direction: [number, number, number] = [0, 0, 0]
    const position: [number, number, number] = [...center]
    direction[axis] = 1
    position[axis] = (start + end) / 2
    return { kind: 'bore', axis: direction, center: scaled(position),
      radiusMm: radius * Math.min(scale[(axis + 1) % 3], scale[(axis + 2) % 3]),
      lengthMm: (end - start) * scale[axis], facets: Float64Array.from(facets) }
  }
  return { passive: { solid, void: cut }, analyticalFeatures, ring, drill, box, face, pad, bore }
}

function engineeringBoundary3D(id: EngineeringPreset3D, grid: Grid3D) {
  const hardware = presetHardware3D(id, grid)
  const supportRegions: SupportRegion3D[] = []
  const cases: LoadRegion3D[][] = []
  const loadCase = () => {
    const loads: LoadRegion3D[] = []
    cases.push(loads)
    return loads
  }

  if (id === 'droneFrame') {
    // 14 analytical features: stack plate, wiring clearance, four service bays,
    // four motor rings and four motor bores.
    // Thin flight-stack plate on top with a central wiring clearance. The space
    // below the plate stays open, so the arms can root at full depth.
    hardware.box([84, 56, 84], [136, 64, 136], 'solid')
    hardware.drill({ axis: 1, center: [110, 0, 110], radius: 14, start: -2, end: 66 })
    // Four large service bays centred beyond the domain edges carve the box into
    // a tapered X. Each arm is 54 mm wide at the motor and widens towards the hub.
    for (const [x, z] of [[110, -40], [110, 260], [-40, 110], [260, 110]]) {
      hardware.drill({ axis: 1, center: [x, 0, z], radius: 79, start: -2, end: 66 })
    }
    supportRegions.push({ id: 'stack', kind: 'fixed',
      target: hardware.face(1, [110, 64, 110], 64, 1, ([x, , z]) => Math.max(Math.abs(x - 110), Math.abs(z - 110)) <= 26) })

    const motors = [32, 188].flatMap(x => [32, 188].map(z =>
      ({ axis: 1, center: [x, 56, z], radius: 7.5, start: 48, end: 64 }) satisfies Ring3D))
    const [hover, roll, pitch, sideX, sideZ, landing, hoverReverse] = Array.from({ length: 7 }, loadCase)
    motors.forEach((motor, i) => {
      hardware.ring(motor, 14)
      hardware.drill({ ...motor, start: -2, end: 66 })
      // Motors mount on the top face. Landing legs plug into the motor-pod bores.
      const mount = hardware.pad(motor, 14, 1), leg = hardware.bore([motor])
      const left = i < 2 ? 1 : -1, front = i % 2 === 0 ? 1 : -1
      const name = `motor-${i + 1}`
      // The load set is closed under the square's eight symmetries (D4): x -> W - x,
      // z -> D - z and the diagonal swap x <-> z. Each case maps onto itself or onto
      // another case, up to sign, which leaves the von Mises envelope unchanged. Lift,
      // landing and the in-plane side loads map onto themselves or their negatives; roll
      // swaps with pitch and side-x with side-z under the diagonal. Yaw is an axial
      // vector: a reflection reverses it. Counter-rotation keeps the hover case invariant
      // under x and z, but the two diagonal motors map onto themselves under the swap,
      // so it turns hover into its reversed-yaw twin, the last case.
      hover.push({ id: `${name}-lift`, kind: 'force', target: mount, vector: [0, 25, 0] },
        { id: `${name}-yaw`, kind: 'torque', target: mount, axis: 'y', momentNm: 0.32 * left * front })
      hoverReverse.push({ id: `${name}-lift-reverse`, kind: 'force', target: mount, vector: [0, 25, 0] },
        { id: `${name}-yaw-reverse`, kind: 'torque', target: mount, axis: 'y', momentNm: -0.32 * left * front })
      roll.push({ id: `${name}-roll`, kind: 'force', target: mount, vector: [0, 18 * left, 0] })
      pitch.push({ id: `${name}-pitch`, kind: 'force', target: mount, vector: [0, 18 * front, 0] })
      sideX.push({ id: `${name}-side-x`, kind: 'force', target: mount, vector: [15, 0, 0] })
      sideZ.push({ id: `${name}-side-z`, kind: 'force', target: mount, vector: [0, 0, 15] })
      // Splayed legs push up and towards the hub on touchdown.
      landing.push({ id: `${name}-landing`, kind: 'force', target: leg, vector: [8 * left, 30, 8 * front] })
    })
  } else if (id === 'suspensionUpright') {
    // 14 analytical features: hub, two ball joints, steering arm and two caliper
    // lugs (ring and bore each), plus two tool-access bores.
    const bore = (x: number, y: number, radius: number, halfLength: number): Ring3D =>
      ({ axis: 2, center: [x, y, 24], radius, start: 24 - halfLength, end: 24 + halfLength })
    const hub = bore(51, 75, 18, 19)
    const upper = bore(36, 135, 6, 12), lower = bore(71, 16, 6, 12)
    const steering = bore(94, 77, 5.5, 10)
    // Axial brake-caliper lugs (M8) behind the hub, 46 mm apart along the disc tangent.
    const calipers = [bore(12, 52, 4.25, 9), bore(12, 98, 4.25, 9)]
    // An 8 mm bearing-seat wall and slim 5 mm lug walls leave most of the 14 % budget to the design.
    for (const [feature, radius] of [[hub, 26], [upper, 11], [lower, 11], [steering, 9.5],
      [calipers[0], 8], [calipers[1], 8]] as const) {
      hardware.ring(feature, radius)
      hardware.drill({ ...feature, start: -2, end: 50 })
    }
    // Tool access between the bearing seat and the two ball-joint lugs.
    for (const [x, y] of [[39, 110], [67, 39]]) {
      hardware.drill({ ...bore(x, y, 8, 24), start: -2, end: 50 })
    }
    supportRegions.push({ id: 'upper-ball-joint', kind: 'fixed', target: hardware.bore([upper]) },
      { id: 'lower-ball-joint', kind: 'pin', restraint: 'xyz', target: hardware.bore([lower]) })
    const target = hardware.bore([hub])
    // Bump and braking are mirror-symmetric about the mid-plane z = 24. Cornering
    // (lateral force plus the overturning moment about x) is antisymmetric, so
    // its mirror image is its negative and the stress envelope stays symmetric.
    loadCase().push({ id: 'bump', kind: 'bearing', target, vector: [0, 1800, 0] })
    loadCase().push({ id: 'braking', kind: 'bearing', target, vector: [-1500, 0, 0] },
      ...calipers.map((lug, i) => ({ id: `caliper-${i + 1}`, kind: 'bearing', target: hardware.bore([lug]),
        vector: [0, 900, 0] }) satisfies LoadRegion3D),
      { id: 'steering', kind: 'bearing', target: hardware.bore([steering]), vector: [0, -450, 0] })
    loadCase().push({ id: 'cornering', kind: 'force', target, vector: [0, 0, 1200] },
      { id: 'overturning', kind: 'torque', target, axis: 'x', momentNm: -150 })
  } else {
    // 16 analytical features: four bolt bosses (ring, bore, socket clearance),
    // two clevis ears, the clevis bore and the slot between the ears.
    const bosses = [19, 121].flatMap(x => [17, 75].map(z =>
      ({ axis: 1, center: [x, 8, z], radius: 6.5, start: 0, end: 16 }) satisfies Ring3D))
    for (const boss of bosses) {
      hardware.ring(boss, 13.5)
      hardware.drill({ ...boss, start: -2, end: 98 })
      // Keep socket access clear down to the seating face. The leg can
      // still blend into the outside and the side wall below the seat.
      hardware.drill({ ...boss, radius: 13.5, start: boss.end, end: 98 })
    }
    bosses.forEach((boss, i) => supportRegions.push({ id: `base-bolt-${i + 1}`, kind: 'fixed', target: hardware.pad(boss, 13.5, -1) }))

    const front: Ring3D = { axis: 2, center: [70, 77, 46], radius: 9.5, start: 18, end: 36 }
    const rear: Ring3D = { ...front, start: 56, end: 74 }
    hardware.ring(front, 18)
    hardware.ring(rear, 18)
    hardware.drill({ ...front, start: -2, end: 94 })
    hardware.box([-2, 57, 36], [142, 98, 56], 'void')
    // GE bracket challenge load set scaled by 1 lbf -> 0.0125 N and 1 in -> 19.8 mm:
    // vertical 8000 lbf, horizontal 8500 lbf and 9500 lbf at 42 deg from vertical. The
    // torsion is an opposing vertical couple on the two ears (65 N x 38 mm = 2.5 Nm),
    // twice the scaled 5000 lbf in, which splits the legs into crossed slender members.
    // A bearing load presses on the half of the bore facing its direction, so a
    // reversed bearing load is not the negated case. Horizontal and 42 deg pulls
    // therefore come as explicit +x / -x pairs. The couple is a linear pin force,
    // and its mirror image is its negative. The stress envelope is exactly XZ-symmetric.
    const angle = 42 * Math.PI / 180
    const [vertical, ...pulls] = Array.from({ length: 5 }, loadCase)
    const torsion = loadCase()
    for (const [name, feature, side] of [['front', front, 1], ['rear', rear, -1]] as const) {
      const target = hardware.bore([feature])
      vertical.push({ id: `vertical-${name}`, kind: 'bearing', target, vector: [0, 50, 0] })
      for (const [sign, cases] of [[1, pulls.slice(0, 2)], [-1, pulls.slice(2)]] as const) {
        const direction = sign > 0 ? 'right' : 'left'
        cases[0].push({ id: `horizontal-${direction}-${name}`, kind: 'bearing', target, vector: [53.125 * sign, 0, 0] })
        cases[1].push({ id: `angled-${direction}-${name}`, kind: 'bearing', target,
          vector: [59.375 * Math.sin(angle) * sign, 59.375 * Math.cos(angle), 0] })
      }
      torsion.push({ id: `torsion-${name}`, kind: 'force', target, vector: [0, 65 * side, 0] })
    }
  }

  return { passive: hardware.passive, analyticalFeatures: hardware.analyticalFeatures, supports: [], supportRegions,
    loadCases: cases.map((loads, i) => ({ id: `case-${i + 1}`, forces: [], loads })) }
}

export function makePreset3D(
  id: Preset3D, grid: Grid3D, params: SimpParams3D = {
    ...defaultParams3D, volFrac: presetVolumeFraction3D(id), symmetry: presetSymmetry3D(id),
  },
  material: Material = materials.steel, elementType: ElementType3D = 'hex8',
): SimpProblem3D {
  const settings = { grid, params, material, elementType, ...(elementType === 'adaptiveTet4' && { adaptive: presetAdaptiveOptions3D(id, grid) }) }
  if (isEngineeringPreset3D(id)) return { ...settings, ...engineeringBoundary3D(id, grid) }
  const { nelx: nx, nely: ny, nelz: nz } = grid
  const supports: Support3D[] = []
  const forces: Force3D[] = []
  const solid = new Uint8Array(elementCount(grid))
  const voidMask = new Uint8Array(solid.length)
  const analyticalFeatures: AnalyticalFeature3D[] = []
  const fix = (x: number, y: number, z: number, fixX = true) =>
    supports.push({ node: nodeIndex3D(grid, x, y, z), fixX, fixY: true, fixZ: fixX })
  const load = (x: number, y: number, z: number, fy: number, fz = 0) =>
    forces.push({ node: nodeIndex3D(grid, x, y, z), fx: 0, fy, fz })
  const front = nx - 1
  const midY = Math.round(ny / 2)
  const midZ = Math.round(nz / 2)
  const pad = Math.max(1, Math.round(nx * 0.09))

  if (id === 'cantilever3d' || id === 'lBracket3d') {
    for (let z = 0; z <= nz; z++) for (let y = 0; y <= ny; y++) fix(0, y, z)
    if (id === 'cantilever3d') load(nx, midY, midZ, -100)
    else load(nx, Math.round(ny * 0.28), Math.round(nz * 0.68), -100, 25)
  } else if (id === 'archBridge3d') {
    for (let z = 0; z <= nz; z++) for (let x = 0; x <= nx; x++) {
      if (x <= pad || x >= nx - pad) fix(x, 0, z, x <= pad)
    }
    const start = Math.min(Math.floor(nx / 2), Math.ceil(nx * 0.15)), end = nx - start
    for (let z = 0; z <= nz; z++) for (let x = start; x <= end; x++) {
      load(x, ny, z, -100 / ((end - start + 1) * (nz + 1)))
    }
  } else if (ny < 3 || nz < 3) {
    // At low transverse resolution there are too few cells for distinct bolt bores.
    for (let z = 0; z <= nz; z++) for (let y = 0; y <= ny; y++) fix(0, y, z)
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) solid[elementIndex(grid, 0, y, z)] = 1
    load(nx, midY, midZ, -100)
  } else {
    const [hx, hy, hz] = cellSize(grid)
    const bores = boltBracketBores3D(grid)
    const padNodes = new Set<number>()
    for (const { y: cy, z: cz, ry: radius, depth } of bores) {
      const boss: AnalyticalFeature3D = { kind: 'cylinder', role: 'solid', axis: 'x',
        center: [depth / 2, cy, cz], radius: radius * 2, halfLength: depth / 2 }
      const bore: AnalyticalFeature3D = { kind: 'cylinder', role: 'void', axis: 'x',
        center: [depth * 0.45, cy, cz], radius, halfLength: depth * 0.55 }
      analyticalFeatures.push(boss, bore)
      for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx && (x + 0.5) * hx <= depth; x++) {
        const px = (x + 0.5) * hx, py = (y + 0.5) * hy, pz = (z + 0.5) * hz
        const e = elementIndex(grid, x, y, z)
        if (analyticalFeatureDistance(bore, px, py, pz) <= 0) voidMask[e] = 1
        else if (analyticalFeatureDistance(boss, px, py, pz) <= 0) {
          solid[e] = 1
          if (x === 0) for (let dz = 0; dz <= 1; dz++) for (let dy = 0; dy <= 1; dy++) {
            padNodes.add(nodeIndex3D(grid, 0, y + dy, z + dz))
          }
        }
      }
    }
    for (const node of padNodes) supports.push({ node, fixX: true, fixY: true, fixZ: true })
    if (!supports.length) for (let z = 0; z <= nz; z++) for (let y = 0; y <= ny; y++) fix(0, y, z)
    load(nx, midY, midZ, -100)
  }

  if (id === 'lBracket3d') analyticalFeatures.push({ kind: 'box', role: 'void',
    min: [0.36 * grid.widthMm, 0.60 * grid.heightMm, -grid.depthMm],
    max: [2 * grid.widthMm, 2 * grid.heightMm, 2 * grid.depthMm] })
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const e = elementIndex(grid, x, y, z)
    if (id === 'archBridge3d') {
      if ((y === 0 && (x < pad || x >= nx - pad)) || (y === ny - 1 && x >= nx * 0.15 && x < nx * 0.85)) solid[e] = 1
    } else if (id === 'lBracket3d' && x + 0.5 >= nx * 0.36 && y + 0.5 >= ny * 0.60) {
      voidMask[e] = 1
    } else if (id === 'boltBracket3d' && x > front - pad && Math.hypot(y + 0.5 - midY, z + 0.5 - midZ) <= 1.6) {
      solid[e] = 1
    }
  }
  return { ...settings, supports, loadCases: [{ id, forces }], passive: { solid, void: voidMask },
    ...(analyticalFeatures.length > 0 && { analyticalFeatures }) }
}
