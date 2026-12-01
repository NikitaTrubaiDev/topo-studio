import { materials } from '../solver/presets'
import type { Material } from '../solver/types'
import { defaultAdaptiveOptions3D, type AdaptiveOptions3D } from './adaptiveMesh3d'
import { proportionalGrid3D, type ModelSize3D } from './voxelize3d'
import {
  cellSize, elementCount, elementIndex, maxCellAspectRatio3D, nodeIndex3D,
  type BoreTarget3D, type ElementType3D, type FaceTarget3D, type Force3D, type Grid3D,
  type LoadRegion3D, type SimpParams3D, type SimpProblem3D, type Support3D, type SupportRegion3D, type Vector3D,
} from './types3d'

export const resolutions3D = [[24, 12, 8], [36, 18, 12], [48, 24, 16], [64, 32, 20], [80, 40, 24]] as const
export const adaptiveResolutions3D = [[24, 12, 8], [32, 16, 12], [40, 20, 16]] as const
const engineeringPresets = {
  droneFrame: { widthMm: 220, heightMm: 28, depthMm: 220, defaultVolFrac: 0.40 },
  suspensionUpright: { widthMm: 110, heightMm: 150, depthMm: 44, defaultVolFrac: 0.40 },
  aeroBracket: { widthMm: 140, heightMm: 84, depthMm: 92, defaultVolFrac: 0.38 },
} as const
type EngineeringPreset3D = keyof typeof engineeringPresets
export const presets3D = ['cantilever3d', 'boltBracket3d', 'archBridge3d', 'lBracket3d',
  'droneFrame', 'suspensionUpright', 'aeroBracket'] as const
export type Preset3D = typeof presets3D[number]
export const defaultImplicitVolFrac3D = 0.26
export const defaultParams3D: SimpParams3D = {
  penal: 3, rmin: 1.8, volFrac: 0.45, moveLimit: 0.15, maxIter: 100, changeTol: 0.01, symmetry: 'none', preserveBoundaryMaterial: true,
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
  if (implicit) return defaultImplicitVolFrac3D
  return isEngineeringPreset3D(id) ? engineeringPresets[id].defaultVolFrac : defaultParams3D.volFrac
}

export function presetGrid3D(resolution: readonly [number, number, number]): Grid3D {
  const [nelx, nely, nelz] = resolution
  return { nelx, nely, nelz, ...defaultSize3D }
}

const droneResolutions3D = [[28, 6, 28], [36, 8, 36], [48, 10, 48], [56, 10, 56], [64, 12, 64]] as const

export function resolvePresetGrid3D(id: Preset3D, resolution: number, adaptive = false, size = presetSize3D(id)) {
  const tiers = adaptive ? adaptiveResolutions3D : id === 'droneFrame' ? droneResolutions3D : resolutions3D
  const tier = tiers[resolution] ?? tiers[0]
  const reference = adaptive ? adaptivePresetGrid3D(resolution, size) : { ...size, nelx: tier[0], nely: tier[1], nelz: tier[2] }
  const pitch = cellSize(reference)
  const useReference = (adaptive || !isEngineeringPreset3D(id) || id === 'droneFrame')
    && Math.max(...pitch) / Math.min(...pitch) <= (id === 'droneFrame' ? 2 : maxCellAspectRatio3D)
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

function boltPattern3D({ nelx, nely, nelz }: Grid3D) {
  const y = Math.round(nely * 0.25), z = Math.round(nelz * 0.25)
  const radius = Math.max(0.8, Math.min(nely, nelz) * 0.105)
  return { y, z, radius, flange: Math.max(1, Math.round(nelx * 0.1)) }
}

export function boltBracketBores3D(grid: Grid3D) {
  if (grid.nely < 3 || grid.nelz < 3) return []
  const { y, z, radius, flange } = boltPattern3D(grid)
  const hx = grid.widthMm / grid.nelx, hy = grid.heightMm / grid.nely, hz = grid.depthMm / grid.nelz
  return [y, grid.nely - y].flatMap(cy => [z, grid.nelz - z].map(cz => ({
    y: cy * hy, z: cz * hz, ry: radius * hy, rz: radius * hz, depth: flange * hx,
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
  const index = ([x, y, z]: Vector3D) => elementIndex(grid, x, y, z)
  const physical = ([x, y, z]: Vector3D): Vector3D => [x * pitch[0], y * pitch[1], z * pitch[2]]
  const scaled = ([x, y, z]: Vector3D): Vector3D => [x * grid.widthMm / widthMm, y * grid.heightMm / heightMm, z * grid.depthMm / depthMm]

  function visit(select: (point: Vector3D) => boolean, accept: (cell: Vector3D) => void) {
    for (let z = 0; z < count[2]; z++) for (let y = 0; y < count[1]; y++) for (let x = 0; x < count[0]; x++) {
      if (select([(x + 0.5) * nominalPitch[0], (y + 0.5) * nominalPitch[1], (z + 0.5) * nominalPitch[2]])) accept([x, y, z])
    }
  }

  function axiallyInside({ axis, start, end }: Ring3D, point: Vector3D) {
    return point[axis] >= start && point[axis] < end
  }

  function radialDistance({ axis, center }: Ring3D, point: Vector3D) {
    const u = (axis + 1) % 3, v = (axis + 2) % 3
    return Math.hypot(point[u] - center[u], point[v] - center[v])
  }

  function ring(feature: Ring3D, outerRadius: number) {
    visit(point => axiallyInside(feature, point) && radialDistance(feature, point) <= outerRadius, cell => {
      solid[index(cell)] = 1
    })
  }

  function subtract(select: (point: Vector3D) => boolean) {
    visit(select, cell => {
      const e = index(cell)
      cut[e] = 1
      solid[e] = 0
    })
  }

  function drill(feature: Ring3D) {
    subtract(point => axiallyInside(feature, point) && radialDistance(feature, point) <= feature.radius)
  }

  function appendFace(facets: number[], cell: Vector3D, axis: number, sign: -1 | 1) {
    const corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => {
      const point: [number, number, number] = [...cell]
      point[axis] += Number(sign > 0)
      point[(axis + 1) % 3] += u
      point[(axis + 2) % 3] += v
      return physical(point)
    })
    for (const corner of sign > 0 ? [0, 1, 2, 0, 2, 3] : [0, 2, 1, 0, 3, 2]) facets.push(...corners[corner])
  }

  function pad(feature: Ring3D, outerRadius: number, sign: -1 | 1): FaceTarget3D {
    const { axis, center } = feature
    const facets: number[] = []
    const plane = sign > 0 ? count[axis] - 1 : 0
    visit(point => radialDistance(feature, point) <= outerRadius, cell => {
      if (cell[axis] === plane && solid[index(cell)]) appendFace(facets, cell, axis, sign)
    })
    const normal: [number, number, number] = [0, 0, 0]
    const position: [number, number, number] = [...scaled(center)]
    normal[axis] = sign
    position[axis] = sign > 0 ? count[axis] * pitch[axis] : 0
    return { kind: 'face', normal, center: position, facets: Float64Array.from(facets),
      areaMm2: (facets.length / 18) * pitch[(axis + 1) % 3] * pitch[(axis + 2) % 3] }
  }

  function bore(features: readonly Ring3D[]): BoreTarget3D {
    const [{ axis, center, radius, start }] = features
    const end = features[features.length - 1].end
    const facets: number[] = []
    for (const feature of features) {
      visit(point => axiallyInside(feature, point) && radialDistance(feature, point) <= feature.radius, cell => {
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
    const scale = pitch.map((value, d) => value / nominalPitch[d])
    return { kind: 'bore', axis: direction, center: scaled(position),
      radiusMm: radius * Math.sqrt(scale[(axis + 1) % 3] * scale[(axis + 2) % 3]),
      lengthMm: (end - start) * scale[axis], facets: Float64Array.from(facets) }
  }
  return { passive: { solid, void: cut }, ring, drill, subtract, pad, bore }
}

function engineeringBoundary3D(id: EngineeringPreset3D, grid: Grid3D) {
  const hardware = presetHardware3D(id, grid)
  const supportRegions: SupportRegion3D[] = []
  const lift: LoadRegion3D[] = [], maneuver: LoadRegion3D[] = []

  if (id === 'droneFrame') {
    // Leave access beside the flight stack and room for wiring between arms.
    // The thin perimeter outside these openings is still designable stock.
    hardware.subtract(([x, , z]) => {
      const dx = Math.abs(x - 110), dz = Math.abs(z - 110)
      return Math.hypot((dx - 62) / 37, dz / 38) < 1 || Math.hypot((dz - 62) / 37, dx / 38) < 1
    })
    const mount = (x: number, z: number, radius: number): Ring3D =>
      ({ axis: 1, center: [x, 14, z], radius, start: 0, end: 28 })
    const hub = mount(110, 110, 8)
    hardware.ring(hub, 23)
    hardware.drill(hub)
    supportRegions.push({ id: 'stack', kind: 'fixed', target: hardware.pad(hub, 23, -1) })

    const motors = [32, 188].flatMap(x => [32, 188].map(z => mount(x, z, 8.5)))
    motors.forEach((motor, i) => {
      hardware.ring(motor, 19.5)
      hardware.drill(motor)
      const target = hardware.pad(motor, 19.5, 1)
      lift.push({ id: `motor-${i + 1}-thrust`, kind: 'force', target, vector: [0, 25, 0] },
        { id: `motor-${i + 1}-yaw`, kind: 'torque', target, axis: 'y', momentNm: i === 0 || i === 3 ? 0.32 : -0.32 })
      maneuver.push({ id: `motor-${i + 1}-thrust`, kind: 'force', target, vector: [0, [40, 23, 28, 9][i], 0] })
    })
  } else if (id === 'suspensionUpright') {
    const bore = (x: number, y: number, radius: number): Ring3D =>
      ({ axis: 2, center: [x, y, 22], radius, start: 0, end: 44 })
    const hub = bore(55, 75, 18)
    const upper = bore(55, 132, 6), lower = bore(55, 18, 6)
    const steering = bore(94, 75, 5.5)
    for (const [feature, radius] of [[hub, 28], [upper, 13], [lower, 13], [steering, 11]] as const) {
      hardware.ring(feature, radius)
      hardware.drill(feature)
    }
    supportRegions.push({ id: 'upper-ball-joint', kind: 'fixed', target: hardware.bore([upper]) },
      { id: 'lower-ball-joint', kind: 'pin', restraint: 'xyz', target: hardware.bore([lower]) })
    const target = hardware.bore([hub])
    lift.push({ id: 'bump', kind: 'bearing', target, vector: [0, 1800, 0] },
      { id: 'cornering', kind: 'force', target, vector: [0, 0, 1200] })
    maneuver.push({ id: 'braking', kind: 'bearing', target, vector: [-1500, 0, 0] },
      { id: 'braking-moment', kind: 'torque', target, axis: 'bore', momentNm: 180 })
  } else {
    const bosses = [19, 121].flatMap(x => [17, 75].map(z =>
      ({ axis: 1, center: [x, 0, z], radius: 6.5, start: 0, end: 13 }) satisfies Ring3D))
    for (const boss of bosses) {
      hardware.ring(boss, 13.5)
      hardware.drill({ ...boss, end: 84 })
    }
    bosses.forEach((boss, i) => supportRegions.push({ id: `base-bolt-${i + 1}`, kind: 'fixed', target: hardware.pad(boss, 13.5, -1) }))

    const left: Ring3D = { axis: 0, center: [70, 64, 46], radius: 9.5, start: 38, end: 57 }
    const right: Ring3D = { ...left, start: 83, end: 102 }
    hardware.ring(left, 18)
    hardware.ring(right, 18)
    hardware.drill({ ...left, start: 0, end: 140 })
    hardware.subtract(([x, y]) => x >= left.end && x < right.start && y >= 32)
    for (const [name, feature] of [['left', left], ['right', right]] as const) {
      const target = hardware.bore([feature])
      lift.push({ id: `pull-${name}`, kind: 'bearing', target, vector: [0, 1600, 750] })
      maneuver.push({ id: `side-${name}`, kind: 'bearing', target, vector: [0, 0, -900] })
    }
    maneuver.push({ id: 'clevis-twist', kind: 'torque', target: hardware.bore([left, right]), axis: 'y', momentNm: 80 })
  }

  return { passive: hardware.passive, supports: [], supportRegions,
    loadCases: [{ id: 'case-1', forces: [], loads: lift }, { id: 'case-2', forces: [], loads: maneuver }] }
}

export function makePreset3D(
  id: Preset3D, grid: Grid3D, params = { ...defaultParams3D, volFrac: presetVolumeFraction3D(id) },
  material: Material = materials.steel, elementType: ElementType3D = 'hex8',
): SimpProblem3D {
  const settings = { grid, params, material, elementType, ...(elementType === 'adaptiveTet4' && { adaptive: presetAdaptiveOptions3D(id, grid) }) }
  if (isEngineeringPreset3D(id)) return { ...settings, ...engineeringBoundary3D(id, grid) }
  const { nelx: nx, nely: ny, nelz: nz } = grid
  const supports: Support3D[] = []
  const forces: Force3D[] = []
  const solid = new Uint8Array(elementCount(grid))
  const voidMask = new Uint8Array(solid.length)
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
    const { y: boltY, z: boltZ, radius: hole, flange } = boltPattern3D(grid)
    const boss = hole + Math.max(1, nz * 0.07)
    const boltDistance = (y: number, z: number) =>
      Math.hypot(Math.min(y, ny - y) - boltY, Math.min(z, nz - z) - boltZ)
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) {
      const distance = boltDistance(y + 0.5, z + 0.5)
      for (let x = 0; x < flange; x++) {
        const e = elementIndex(grid, x, y, z)
        if (distance <= hole) voidMask[e] = 1
        else if (distance <= boss) solid[e] = 1
      }
    }
    for (let z = 0; z <= nz; z++) for (let y = 0; y <= ny; y++) {
      const distance = boltDistance(y, z)
      if (distance < hole || distance > boss + 0.5) continue
      let attached = false
      for (let dz = -1; dz <= 0; dz++) for (let dy = -1; dy <= 0; dy++) {
        if (z + dz >= 0 && z + dz < nz && y + dy >= 0 && y + dy < ny) {
          attached ||= !!solid[elementIndex(grid, 0, y + dy, z + dz)]
        }
      }
      if (attached) fix(0, y, z)
    }
    load(nx, midY, midZ, -100)
  }

  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const e = elementIndex(grid, x, y, z)
    if (id === 'archBridge3d') {
      if ((y === 0 && (x < pad || x >= nx - pad)) || (y === ny - 1 && x >= nx * 0.15 && x < nx * 0.85)) solid[e] = 1
    } else if (id === 'lBracket3d' && x >= Math.ceil(nx * 0.36) && y >= Math.ceil(ny * 0.60)) {
      voidMask[e] = 1
    } else if (id === 'boltBracket3d' && x > front - pad && Math.hypot(y + 0.5 - midY, z + 0.5 - midZ) <= 1.6) {
      solid[e] = 1
    }
  }
  return { ...settings, supports, loadCases: [{ id, forces }], passive: { solid, void: voidMask } }
}
