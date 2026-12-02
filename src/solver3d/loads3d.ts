import type { LengthUnit } from '../solver/lengthUnits'
import { toMillimeters } from '../solver/lengthUnits'
import type { AdaptiveMesh3D } from './adaptiveMesh3d'
import { brickMasks3D, bricksAtNode3D, pointTouchesMaterial3D, validForceMagnitude3D } from './design3d'
import { tetVolumeFraction } from './elementT4'
import { visitActiveCells3D } from './mesh3d'
import {
  cellSize, elementIndex, nodeCount, nodePosition, ProblemError3D, type Axis3D, type BoundaryTarget3D, type Force3D,
  type Grid3D, type LoadRegion3D, type SimpProblem3D, type Support3D, type SupportRegion3D, type Vector3D,
} from './types3d'
import { add3D, basis3D, cross3D, dot3D, norm3D, perpendicular3D, scale3D, solveSymmetric3D, sub3D, unit3D, xyz3D } from './vectors3d'

export const standardGravity3D = 9.80665

export interface RegionNode3D {
  node: number
  position: Vector3D
  weight: number
}

export function coordinatesMm3D(point: Vector3D, radius: number, unit: LengthUnit, grid: Grid3D) {
  const center = xyz3D(point.map(value => toMillimeters(value, unit)))
  const radiusMm = toMillimeters(radius, unit)
  const limits = [grid.widthMm, grid.heightMm, grid.depthMm]
  const maxRadius = Math.hypot(...limits)
  // A coordinate at a bound can round up by an ulp on conversion from cm or m.
  const inRange = (value: number, limit: number) => value >= 0 && value <= limit * (1 + 4 * Number.EPSILON)
  if (!center.every((value, i) => inRange(value, limits[i])) || !inRange(radiusMm, maxRadius)) {
    throw new ProblemError3D('coordinate3dError')
  }
  return { kind: 'point' as const, center: xyz3D(center.map((value, i) => Math.min(value, limits[i]))),
    radiusMm: Math.min(radiusMm, maxRadius) }
}

export function targetAxis3D(target: BoundaryTarget3D, axis: Axis3D): Vector3D {
  if (axis === 'x' || axis === 'y' || axis === 'z') return basis3D['xyz'.indexOf(axis)]
  const direction = axis === 'normal' && target.kind === 'face' ? target.normal
    : axis === 'bore' && target.kind === 'bore' ? target.axis : undefined
  const magnitude = direction && norm3D(direction)
  if (!direction || !magnitude || !Number.isFinite(magnitude) || magnitude < 1e-12) throw new ProblemError3D('direction3dError')
  return unit3D(direction)
}

function checkedMagnitude(value: number) {
  if (!validForceMagnitude3D(Math.abs(value))) throw new ProblemError3D('forceMagnitude3dError')
}

export function acceleration3D(loads: readonly LoadRegion3D[] = []) {
  let total: Vector3D = [0, 0, 0]
  for (const load of loads) if (load.kind === 'gravity') {
    checkedMagnitude(norm3D(load.acceleration))
    total = add3D(total, load.acceleration)
  }
  return total
}

function nodalForce(node: number, [fx, fy, fz]: Vector3D): Force3D {
  return { node, fx, fy, fz }
}

function distributedForce(nodes: readonly RegionNode3D[], force: Vector3D) {
  const positive = nodes.filter(({ weight }) => weight > 0)
  const sum = positive.reduce((total, { weight }) => total + weight, 0)
  if (!(sum > 0) || !force.every(Number.isFinite)) throw new ProblemError3D('region3dError')
  let assigned = basisZero()
  return positive.map(({ node, weight }, i) => {
    const vector = i === positive.length - 1 ? sub3D(force, assigned) : scale3D(force, weight / sum)
    assigned = add3D(assigned, vector)
    return nodalForce(node, vector)
  })
}

/** Weighted minimum-norm force couple. Centering cancels translation. The
 * rotational inertia tensor maps the couple to its full three-axis moment. */
function torqueForces(nodes: readonly RegionNode3D[], moment: Vector3D) {
  const total = nodes.reduce((sum, { weight }) => sum + weight, 0)
  const origin = nodes[0].position
  const offset = nodes.reduce((sum, part) => add3D(sum, scale3D(sub3D(part.position, origin), part.weight / total)), basisZero())
  const offsets = nodes.map(({ position }) => sub3D(sub3D(position, origin), offset))
  const inertia = basis3D.map((_, i) => basis3D.map((__, j) => offsets.reduce((sum, r, k) =>
    sum + nodes[k].weight / total * ((i === j ? dot3D(r, r) : 0) - r[i] * r[j]), 0)))
  const spin = solveSymmetric3D(inertia, moment)
  const result = offsets.map((r, i) => scale3D(cross3D(spin, r), nodes[i].weight / total))
  const last = result.length - 1
  result[last] = scale3D(result.slice(0, last).reduce(add3D, basisZero()), -1)
  const actual = result.reduce((sum, force, i) => add3D(sum, cross3D(offsets[i], force)), basisZero())
  if (norm3D(sub3D(actual, moment)) > 1e-8 * norm3D(moment) || !actual.every(Number.isFinite)) {
    throw new ProblemError3D('direction3dError')
  }
  return result.map((force, i) => nodalForce(nodes[i].node, force))
}

function basisZero(): Vector3D { return [0, 0, 0] }

export function compileSurfaceLoad3D(load: Exclude<LoadRegion3D, { kind: 'gravity' }>, nodes: readonly RegionNode3D[]) {
  if (!nodes.length) throw new ProblemError3D('region3dError')
  switch (load.kind) {
    case 'force':
      checkedMagnitude(norm3D(load.vector))
      return distributedForce(nodes, load.vector)
    case 'torque':
      checkedMagnitude(load.momentNm)
      return torqueForces(nodes, scale3D(targetAxis3D(load.target, load.axis), 1000 * load.momentNm))
    case 'pressure':
      if (load.target.kind !== 'face' || !(load.target.areaMm2 > 0) || !Number.isFinite(load.target.areaMm2)) {
        throw new ProblemError3D('region3dError')
      }
      checkedMagnitude(load.pressureMPa)
      return distributedForce(nodes, scale3D(targetAxis3D(load.target, 'normal'), -load.pressureMPa * load.target.areaMm2))
    case 'bearing': {
      checkedMagnitude(norm3D(load.vector))
      const bore = targetAxis3D(load.target, 'bore'), direction = unit3D(load.vector)
      if (Math.abs(dot3D(bore, direction)) > 1e-8) throw new ProblemError3D('direction3dError')
      return distributedForce(nodes.map(part => {
        const radial = unit3D(perpendicular3D(sub3D(part.position, load.target.center), bore))
        const cosine = dot3D(radial, direction)
        return { ...part, weight: cosine > 1e-12 ? part.weight * cosine : 0 }
      }), load.vector)
    }
  }
}

export function compileSupportRegion3D(support: SupportRegion3D, nodes: readonly RegionNode3D[]): Support3D[] {
  if (support.kind === 'pin' && support.target.kind !== 'bore') throw new ProblemError3D('region3dError')
  const fixed = support.kind === 'fixed' || (support.kind === 'pin' && support.restraint === 'xyz')
  const axis = support.kind === 'roller' ? targetAxis3D(support.target, support.axis)
    : support.kind === 'pin' ? targetAxis3D(support.target, 'bore') : undefined
  const result: Support3D[] = []
  for (const { node, position } of nodes) {
    if (fixed) {
      result.push({ node, fixX: true, fixY: true, fixZ: true })
      continue
    }
    const direction = support.kind === 'pin'
      ? unit3D(perpendicular3D(sub3D(position, support.target.center), axis!)) : axis!
    if (norm3D(direction) < 1e-12) continue
    const aligned = direction.findIndex((value, i) => Math.abs(value) > 0.99
      && direction.every((component, d) => d === i || Math.abs(component) < 1e-13))
    result.push({ node, fixX: aligned === 0, fixY: aligned === 1, fixZ: aligned === 2,
      ...(aligned < 0 && { directions: [direction] }) })
  }
  if (!result.length) throw new ProblemError3D('region3dError')
  return result
}

export type DirectionalConstraints3D = ReadonlyMap<number, readonly Vector3D[]>

/** Orthonormal constrained directions remaining after Cartesian clamping. */
export function directionalConstraints3D(supports: readonly Support3D[], fixed: Uint8Array): DirectionalConstraints3D {
  const result = new Map<number, Vector3D[]>()
  for (const { node, directions } of supports) for (const normal of directions ?? []) {
    const magnitude = norm3D(normal)
    if (!Number.isFinite(magnitude) || magnitude < 1e-12) throw new ProblemError3D('direction3dError')
    const vectors = result.get(node) ?? []
    const offset = 3 * node
    const candidate: Vector3D = [fixed[offset] ? 0 : normal[0] / magnitude, fixed[offset + 1] ? 0 : normal[1] / magnitude,
      fixed[offset + 2] ? 0 : normal[2] / magnitude]
    const orthogonal = vectors.reduce(perpendicular3D, candidate)
    if (norm3D(orthogonal) > 1e-10) {
      vectors.push(unit3D(orthogonal))
      result.set(node, vectors)
    }
  }
  return result
}

export function projectDirections3D(values: Float64Array, directions?: DirectionalConstraints3D) {
  if (!directions) return
  for (const [node, vectors] of directions) for (const [x, y, z] of vectors) {
    const offset = 3 * node
    const projection = values[offset] * x + values[offset + 1] * y + values[offset + 2] * z
    values[offset] -= projection * x
    values[offset + 1] -= projection * y
    values[offset + 2] -= projection * z
  }
}

function pickSpacing(grid: Grid3D) { return Math.min(...cellSize(grid)) }

function surfaceSides(normal: ArrayLike<number>, excluded?: Vector3D) {
  let sides = 0
  for (let d = 0; d < 3; d++) {
    if (Math.abs(normal[d]) > 0.18 && (!excluded || Math.abs(excluded[d]) < 0.89)) {
      sides |= 1 << (2 * d + Number(normal[d] < 0))
    }
  }
  return sides
}

export function boundaryDomain3D(problem: Pick<SimpProblem3D, 'grid' | 'params' | 'passive'>, mesh?: AdaptiveMesh3D) {
  const { grid } = problem
  const { voidMask } = brickMasks3D(problem)
  const density = mesh ? Uint8Array.from(mesh.bricks, brick => 1 - voidMask[brick]) : Uint8Array.from(voidMask, bit => 1 - bit)
  const count = mesh?.stats.nodes ?? nodeCount(grid)
  const position = (node: number) => mesh ? xyz3D(mesh.positions, 3 * node) : nodePosition(grid, node)
  const live = new Uint8Array(count), boundary = new Uint8Array(count)
  visitActiveCells3D(grid, mesh ? 'adaptiveTet4' : 'hex8', density, 0.5, (nodes, faces, corners) => {
    for (const c of corners) live[nodes[c]] = 1
    for (const { corners, offset } of faces) {
      const a = position(nodes[corners[0]])
      const normal = offset.length ? offset : unit3D(cross3D(sub3D(position(nodes[corners[1]]), a),
        sub3D(position(nodes[corners[2]]), a)))
      const sides = surfaceSides(normal)
      for (const c of corners) boundary[nodes[c]] |= sides
    }
  }, false, mesh)
  const spacing = pickSpacing(grid)
  const cell = Math.max(...cellSize(grid))
  const bins = new Map<string, number[]>()
  const binOf = (point: Vector3D) => point.map(value => Math.floor(value / cell))
  for (let node = 0; node < count; node++) if (live[node]) {
    const key = binOf(position(node)).join(',')
    const bin = bins.get(key)
    if (bin) bin.push(node)
    else bins.set(key, [node])
  }

  function visit(center: Vector3D, radius: number, sides: number, match: (node: number, point: Vector3D, square: number) => void) {
    const low = binOf(xyz3D(center.map(value => value - radius)))
    const high = binOf(xyz3D(center.map(value => value + radius)))
    const maxSquare = radius * radius * (1 + 1e-12)
    const consider = (node: number) => {
      if (sides && !(boundary[node] & sides)) return
      const point = position(node)
      const delta = sub3D(point, center)
      const square = dot3D(delta, delta)
      if (square <= maxSquare) match(node, point, square)
    }
    if (high.reduce((size, value, i) => size * (value - low[i] + 1), 1) > bins.size) {
      for (const bin of bins.values()) for (const node of bin) consider(node)
      return
    }
    for (let z = low[2]; z <= high[2]; z++) for (let y = low[1]; y <= high[1]; y++) {
      for (let x = low[0]; x <= high[0]; x++) for (const node of bins.get([x, y, z].join(',')) ?? []) consider(node)
    }
  }

  function nearestNodes(point: Vector3D, radius: number, sides = 0) {
    const tie = radius * radius * 1e-10
    const best: number[] = []
    let distance = Infinity
    visit(point, radius, sides, (node, _, square) => {
      if (square + tie < distance) {
        best.length = 0
        best.push(node)
        distance = square
      } else if (square <= distance + tie) {
        best.push(node)
        if (square < distance) distance = square
      }
    })
    return best
  }

  function nearest(point: Vector3D, radius: number, sides = 0) {
    let best = -1, distance = Infinity
    visit(point, radius, sides, (node, _, square) => {
      if (square < distance || (square === distance && node < best)) {
        best = node
        distance = square
      }
    })
    return best
  }

  return (target: BoundaryTarget3D): RegionNode3D[] => {
    const weights = new Map<number, number>()
    const gridDiagonal = Math.hypot(...cellSize(grid))
    if (target.kind === 'point') {
      const radius = target.radiusMm ?? 0
      coordinatesMm3D(target.center, radius, 'mm', grid)
      if (!pointTouchesMaterial3D(grid, target.center, voidMask)) throw new ProblemError3D('attachment3dError')
      const anchor = nearest(target.center, gridDiagonal * (mesh ? 1.01 : 0.500001))
      if (anchor < 0) throw new ProblemError3D('attachment3dError')
      if (radius) visit(target.center, radius, 0, node => weights.set(node, 1))
      if (!weights.size && (!radius || norm3D(sub3D(position(anchor), target.center)) <= radius)) weights.set(anchor, 1)
    } else {
      const { facets } = target
      if (!facets.length || facets.length % 9 || !facets.every(Number.isFinite)) throw new ProblemError3D('region3dError')
      const axis = targetAxis3D(target, target.kind === 'face' ? 'normal' : 'bore')
      const planarSides = surfaceSides(axis)
      let area = 0, mappedArea = 0
      // Area-weighted triangular lattice quadrature. Each sample transfers to
      // an exposed FEA node within one reference brick of the CAD surface.
      for (let i = 0; i < facets.length; i += 9) {
        const a = xyz3D(facets, i), b = xyz3D(facets, i + 3), c = xyz3D(facets, i + 6)
        const ab = sub3D(b, a), ac = sub3D(c, a)
        const facetArea = norm3D(cross3D(ab, ac)) / 2
        if (!facetArea) continue
        area += facetArea
        const n = Math.max(1, Math.ceil(Math.max(norm3D(ab), norm3D(ac), norm3D(sub3D(c, b))) / spacing * (mesh ? 2 : 1)))
        const share = facetArea / (3 * n * n)
        for (let u = 0; u <= n; u++) for (let v = 0; v <= n - u; v++) {
          const edges = Number(!u) + Number(!v) + Number(u + v === n)
          const weight = share * (edges === 2 ? 1 : edges === 1 ? 3 : 6)
          const point = add3D(a, add3D(scale3D(ab, u / n), scale3D(ac, v / n)))
          // A CAD bore must attach to exposed, inward-facing walls in the
          // analysis mesh. A hole lost during voxelization has no such nodes.
          const sides = target.kind === 'face' ? planarSides
            : surfaceSides(unit3D(perpendicular3D(sub3D(target.center, point), axis)), axis)
          if (!sides) continue
          const nodes = nearestNodes(point, gridDiagonal * (mesh ? 1.01 : 0.75), sides)
          if (!nodes.length) continue
          const split = weight / nodes.length
          for (const node of nodes) weights.set(node, (weights.get(node) ?? 0) + split)
          mappedArea += weight
        }
      }
      if (!(area > 0)) throw new ProblemError3D('region3dError')
      if (mappedArea < 0.95 * area) throw new ProblemError3D('attachment3dError')
    }
    if (!weights.size) throw new ProblemError3D('region3dError')
    return [...weights].sort(([a], [b]) => a - b).map(([node, weight]) => ({ node, position: position(node), weight }))
  }
}

export function compileBoundaryRegions3D(problem: SimpProblem3D, mesh?: AdaptiveMesh3D) {
  if (!problem.supportRegions?.length && !problem.loadCases.some(load => load.loads?.some(region => region.kind !== 'gravity'))) {
    return { supports: [] as Support3D[], cases: problem.loadCases.map(() => [] as Force3D[]) }
  }
  const resolve = boundaryDomain3D(problem, mesh)
  return {
    supports: (problem.supportRegions ?? []).flatMap(support => compileSupportRegion3D(support, resolve(support.target))),
    cases: problem.loadCases.map(load => (load.loads ?? []).flatMap(region =>
      region.kind === 'gravity' ? [] : compileSurfaceLoad3D(region, resolve(region.target)))),
  }
}

const halfBrickDepth = 0.5 + 1e-9

/** Clip a facet against a brick face's prism and test its projected area. */
function overlapsBrickFace3D(facet: Vector3D[], cell: number[], axis: number, plane: number) {
  let polygon = facet
  for (let d = 0; d < 3; d++) for (const sign of [-1, 1]) {
    const edge = d === axis ? plane + sign * halfBrickDepth : cell[d] + Number(sign > 0)
    const next: Vector3D[] = []
    for (let i = 0; i < polygon.length; i++) {
      const a = polygon[i], b = polygon[(i + 1) % polygon.length]
      const da = sign * (a[d] - edge), db = sign * (b[d] - edge)
      if (da <= 0) next.push(a)
      if ((da < 0 && db > 0) || (da > 0 && db < 0)) next.push(add3D(a, scale3D(sub3D(b, a), da / (da - db))))
    }
    if (next.length < 3) return false
    polygon = next
  }
  const origin = polygon[0]
  let area = 0
  for (let i = 1; i + 1 < polygon.length; i++) area += cross3D(sub3D(polygon[i], origin), sub3D(polygon[i + 1], origin))[axis]
  return Math.abs(area) > 1e-12
}

/** Map the selected geometry to exposed reference brick faces. Tet4 meshes
 * inherit this same physical layer, independent of subsequent refinement. */
function surfaceSkin3D(grid: Grid3D, voidMask: Uint8Array, target: Exclude<BoundaryTarget3D, { kind: 'point' }>) {
  const pitch = cellSize(grid), counts = [grid.nelx, grid.nely, grid.nelz]
  const result = new Set<number>()
  const { facets } = target
  if (!facets.length || facets.length % 9 || !facets.every(Number.isFinite)) throw new ProblemError3D('region3dError')
  const direction = targetAxis3D(target, target.kind === 'face' ? 'normal' : 'bore')
  for (let i = 0; i < facets.length; i += 9) {
    const a = xyz3D(facets, i), b = xyz3D(facets, i + 3), c = xyz3D(facets, i + 6)
    const normal = target.kind === 'face' ? direction
      : unit3D(perpendicular3D(sub3D(target.center, scale3D(add3D(a, add3D(b, c)), 1 / 3)), direction))
    const sides = surfaceSides(normal, target.kind === 'bore' ? direction : undefined)
    const facet = [a, b, c].map(p => xyz3D(p.map((value, d) => value / pitch[d])))
    const low = counts.map((_, d) => Math.min(...facet.map(p => p[d])))
    const high = counts.map((_, d) => Math.max(...facet.map(p => p[d])))
    for (let axis = 0; axis < 3; axis++) {
      const sign = Math.sign(normal[axis]), offset = Number(sign > 0)
      if (!(sides & (1 << (2 * axis + Number(sign < 0))))) continue
      const start = low.map((value, d) => Math.max(0, d === axis ? Math.ceil(value - halfBrickDepth) - offset : Math.floor(value)))
      const end = high.map((value, d) => Math.min(counts[d] - 1, d === axis ? Math.floor(value + halfBrickDepth) - offset : Math.ceil(value) - 1))
      for (let z = start[2]; z <= end[2]; z++) for (let y = start[1]; y <= end[1]; y++) for (let x = start[0]; x <= end[0]; x++) {
        const e = elementIndex(grid, x, y, z)
        if (voidMask[e] || result.has(e)) continue
        const cell = [x, y, z], neighbor = cell.slice()
        neighbor[axis] += sign
        if (neighbor[axis] >= 0 && neighbor[axis] < counts[axis]
          && !voidMask[elementIndex(grid, neighbor[0], neighbor[1], neighbor[2])]) continue
        if (overlapsBrickFace3D(facet, cell, axis, cell[axis] + offset)) result.add(e)
      }
    }
  }
  return result
}

export function boundaryMaterialTargets3D(problem: SimpProblem3D) {
  const targets = (problem.keepInRegions ?? []).map(region => region.target)
  if (problem.params.preserveBoundaryMaterial !== false) {
    const regional = (target: BoundaryTarget3D) => target.kind !== 'point' || !!target.radiusMm
    for (const support of problem.supportRegions ?? []) if (regional(support.target)) targets.push(support.target)
    for (const loadCase of problem.loadCases) for (const load of loadCase.loads ?? []) {
      if (load.kind !== 'gravity' && regional(load.target)) targets.push(load.target)
    }
  }
  return targets
}

export function effectiveBrickMasks3D(problem: SimpProblem3D) {
  const masks = brickMasks3D(problem)
  const { solid, voidMask, representatives } = masks
  if (solid.some((bit, e) => bit && voidMask[e])) throw new ProblemError3D('mask3dError')
  const targets = boundaryMaterialTargets3D(problem)
  if (!targets.length) return masks
  let resolve: ReturnType<typeof boundaryDomain3D> | undefined
  const preserve = (e: number) => { if (!voidMask[e]) solid[representatives[e]] = 1 }
  for (const target of new Set(targets)) {
    const skin = target.kind === 'point' ? undefined : surfaceSkin3D(problem.grid, voidMask, target)
    if (skin?.size) {
      for (const e of skin) preserve(e)
    } else {
      // Coordinate patches use the incident cells of the snapped nodes. This
      // also handles a sub-cell CAD feature that only maps by nodal projection.
      resolve ??= boundaryDomain3D(problem)
      for (const { node } of resolve(target)) for (const e of bricksAtNode3D(problem.grid, node)) preserve(e)
    }
  }
  for (let e = 0; e < solid.length; e++) solid[e] = solid[representatives[e]]
  return masks
}

export function gravityIntegration3D(problem: SimpProblem3D, voidMask: Uint8Array, mesh?: AdaptiveMesh3D) {
  const accelerations = problem.loadCases.map(({ loads }) => acceleration3D(loads))
  if (!accelerations.some(vector => norm3D(vector))) return
  const type = mesh ? 'adaptiveTet4' : problem.elementType ?? 'hex8'
  const corners = type === 'hex8' ? 8 : 4
  const masses = new Float64Array(voidMask.length)
  const vertices = new Int32Array(masses.length * corners)
  const cellMass = cellSize(problem.grid).reduce((volume, step) => volume * step, problem.material.densityKgM3 * 1e-9)
  visitActiveCells3D(problem.grid, type, voidMask, 0.5, (nodes, _, indices, e) => {
    const mass = mesh ? mesh.volumes[e] * problem.material.densityKgM3 * 1e-9
      : cellMass * (type === 'tet4' ? tetVolumeFraction(e % 5) : 1)
    masses[e] = mass / corners
    indices.forEach((corner, j) => { vertices[e * corners + j] = 3 * nodes[corner] })
  }, false, mesh, true)

  function addForce(caseIndex: number, rhs: Float64Array, density?: Float64Array) {
    const [ax, ay, az] = accelerations[caseIndex]
    if (!(ax || ay || az)) return
    for (let e = 0; e < masses.length; e++) {
      const mass = masses[e] * (density?.[e] ?? 1)
      if (!mass) continue
      for (let j = 0; j < corners; j++) {
        const d = vertices[e * corners + j]
        rhs[d] += mass * ax
        rhs[d + 1] += mass * ay
        rhs[d + 2] += mass * az
      }
    }
  }

  /** Adds factor * displacement^T df/drho_e. Compliance uses factor 2; an adjoint term uses 1. */
  function addGradient(caseIndex: number, gradient: Float64Array, displacement: Float64Array, factor = 2) {
    const [ax, ay, az] = accelerations[caseIndex]
    if (!(ax || ay || az)) return
    for (let e = 0; e < masses.length; e++) {
      if (!masses[e]) continue
      let work = 0
      for (let j = 0; j < corners; j++) {
        const d = vertices[e * corners + j]
        work += ax * displacement[d] + ay * displacement[d + 1] + az * displacement[d + 2]
      }
      gradient[e] += factor * masses[e] * work
    }
  }

  return { addForce, addGradient }
}

export type GravityIntegration3D = ReturnType<typeof gravityIntegration3D>

export function assembleBoundaryRhs3D(problem: SimpProblem3D, fixed: Uint8Array, supports: readonly Support3D[],
  cases: readonly (readonly Force3D[])[], gravity: GravityIntegration3D, attached: (node: number) => boolean) {
  const directions = directionalConstraints3D(supports, fixed)
  const loaded = new Uint8Array(fixed.length / 3)
  const forces = cases.map(nodal => {
    const rhs = new Float64Array(fixed.length)
    for (const { node, fx, fy, fz } of nodal) {
      if (!(fx || fy || fz)) continue
      if (!attached(node)) throw new ProblemError3D('attachment3dError')
      loaded[node] = 1
      rhs[3 * node] += fx
      rhs[3 * node + 1] += fy
      rhs[3 * node + 2] += fz
    }
    return rhs
  })
  const project = (rhs: Float64Array) => {
    let peak = 0
    for (const value of rhs) peak = Math.max(peak, Math.abs(value))
    for (let d = 0; d < fixed.length; d++) if (fixed[d]) rhs[d] = 0
    projectDirections3D(rhs, directions)
    if (rhs.some(value => !Number.isFinite(value))) throw new ProblemError3D('load3dError')
    return rhs.some(value => Math.abs(value) > (directions.size ? peak * 1e-14 : 0))
  }
  const hasLoad = forces.map((rhs, index) => {
    if (!gravity) return project(rhs)
    const full = rhs.slice()
    gravity.addForce(index, full)
    for (let i = 0; i < full.length; i++) if (full[i]) loaded[Math.floor(i / 3)] = 1
    project(rhs)
    return project(full)
  }).some(Boolean)
  if (!hasLoad || !problem.loadCases.length) throw new ProblemError3D('load3dError')
  return { directions, loaded, forces, gravity, supports }
}
