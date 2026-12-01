import { elementSurface3D } from './mesh3d'
import { signedTriangleVolume6, type Surface3D } from './surface3d'
import { cellSize, nodePosition, type AnalyticalFeature3D, type BoreTarget3D, type FaceTarget3D, type Grid3D, type Vector3D } from './types3d'
import { add3D, basis3D, cross3D, dot3D, norm3D, perpendicular3D, scale3D, solveSymmetric3D, sub3D,
  symmetricEigen3D, unit3D, xyz3D } from './vectors3d'

type Facet = { ids: readonly number[]; points: readonly Vector3D[]; normal: Vector3D; area: number }
const zero: Vector3D = [0, 0, 0]
const planarCosine = Math.cos(12 * Math.PI / 180)
const smoothCosine = Math.cos(52 * Math.PI / 180)

/** An axis-aligned cut through a concentric boss defines a preset bore.
 * Use the shared axial span to distinguish adjacent ears and counterbores. */
function presetBores(features: readonly AnalyticalFeature3D[]) {
  const cylinders = features.filter(feature => feature.kind === 'cylinder')
  return cylinders.flatMap(boss => {
    if (boss.role !== 'solid') return []
    const index = 'xyz'.indexOf(boss.axis)
    return cylinders.flatMap(cut => {
      if (cut.role !== 'void' || cut.axis !== boss.axis || cut.radius >= boss.radius ||
        !cut.center.every((value, i) => i === index || value === boss.center[i])) return []
      const start = Math.max(boss.center[index] - boss.halfLength, cut.center[index] - cut.halfLength)
      const end = Math.min(boss.center[index] + boss.halfLength, cut.center[index] + cut.halfLength)
      if (end <= start) return []
      const center: [number, number, number] = [...boss.center]
      center[index] = (start + end) / 2
      return [{ center, axis: basis3D[index], radiusMm: cut.radius, lengthMm: end - start, index, start, end }]
    })
  })
}

export function stockSurface3D(grid: Grid3D, voidMask: Uint8Array): Surface3D {
  const { positions, triangles } = elementSurface3D(grid, 'hex8', voidMask.map(bit => 1 - bit), 0.5, false)
  const vertices = new Float64Array(positions.length)
  for (let i = 0; i < vertices.length; i += 3) vertices.set(nodePosition(grid, i / 3), i)
  return { vertices, triangles }
}

export function translatedSurface3D(surface: Surface3D, origin: Vector3D): Surface3D {
  return { ...surface, vertices: surface.vertices.map((value, i) => value - origin[i % 3]) }
}

function triangleAreaVector(a: Vector3D, b: Vector3D, c: Vector3D) {
  return cross3D(sub3D(b, a), sub3D(c, a))
}

function faceTarget(facets: Float64Array, normal: Vector3D): FaceTarget3D | undefined {
  let area = 0, weighted = zero
  for (let i = 0; i < facets.length; i += 9) {
    const a = xyz3D(facets, i), b = xyz3D(facets, i + 3), c = xyz3D(facets, i + 6)
    const share = norm3D(triangleAreaVector(a, b, c)) / 2
    weighted = add3D(weighted, scale3D(add3D(a, add3D(b, c)), share / 3))
    area += share
  }
  if (!(area > 0)) return
  return { kind: 'face', normal, center: scale3D(weighted, 1 / area), areaMm2: area, facets }
}

function inPlaneBasis(normal: Vector3D) {
  const reference = basis3D.reduce((best, axis) => Math.abs(dot3D(axis, normal)) < Math.abs(dot3D(best, normal)) ? axis : best)
  const u = unit3D(cross3D(normal, reference))
  return [u, cross3D(normal, u)] as const
}

function closestPointOnFacet(point: Vector3D, { points, normal }: Facet) {
  const a = points[0]
  const plane = sub3D(point, scale3D(normal, dot3D(sub3D(point, a), normal)))
  const edges = points.map((start, i) => sub3D(points[(i + 1) % 3], start))
  const sides = points.map((start, i) => dot3D(cross3D(edges[i], sub3D(plane, start)), normal))
  if (sides.every(value => value >= 0) || sides.every(value => value <= 0)) return plane
  let nearest = a, distance = Infinity
  points.forEach((start, i) => {
    const edge = edges[i]
    const fraction = Math.max(0, Math.min(1, dot3D(sub3D(point, start), edge) / dot3D(edge, edge)))
    const candidate = add3D(start, scale3D(edge, fraction))
    const gap = norm3D(sub3D(candidate, point))
    if (gap < distance) { nearest = candidate; distance = gap }
  })
  return nearest
}

function clipFacets(facets: Float64Array, center: Vector3D, planes: readonly { normal: Vector3D; offset: number }[]) {
  const clipped: number[] = []
  for (let i = 0; i < facets.length; i += 9) {
    let polygon = [xyz3D(facets, i), xyz3D(facets, i + 3), xyz3D(facets, i + 6)]
    for (const { normal, offset } of planes) {
      if (!polygon.length) break
      const next: Vector3D[] = []
      for (let j = 0; j < polygon.length; j++) {
        const a = polygon[j], b = polygon[(j + 1) % polygon.length]
        const da = dot3D(sub3D(a, center), normal) - offset, db = dot3D(sub3D(b, center), normal) - offset
        if (da <= 0) next.push(a)
        if ((da < 0 && db > 0) || (da > 0 && db < 0)) next.push(add3D(a, scale3D(sub3D(b, a), da / (da - db))))
      }
      polygon = next
    }
    for (let j = 1; j + 1 < polygon.length; j++) clipped.push(...polygon[0], ...polygon[j], ...polygon[j + 1])
  }
  return Float64Array.from(clipped)
}

/** Intersect the coordinate patch with the selected face, including its holes. */
function planarPatch3D(face: FaceTarget3D, point: Vector3D, radius: number) {
  if (!radius) return face
  const center = sub3D(point, scale3D(face.normal, dot3D(sub3D(point, face.center), face.normal)))
  const [u, v] = inPlaneBasis(face.normal)
  const sides = 64
  const offset = radius * Math.cos(Math.PI / sides)
  const planes = Array.from({ length: sides }, (_, i) => {
    const angle = 2 * Math.PI * i / sides
    return { normal: add3D(scale3D(u, Math.cos(angle)), scale3D(v, Math.sin(angle))), offset }
  })
  return faceTarget(clipFacets(face.facets, center, planes), face.normal)
}

export class SurfacePicking3D {
  private readonly facets: Facet[] = []
  private readonly neighbors: number[][]
  private readonly faceCache = new Map<number, FaceTarget3D | null>()
  private readonly groups = new Map<number, number[]>()
  private readonly tolerance: number
  private readonly pitch: number
  private readonly faceSnap: number
  private readonly features
  private readonly axisByFacet = new Map<number, BoreTarget3D>()
  private bores?: BoreTarget3D[]

  constructor(readonly surface: Surface3D, grid: Grid3D, features: readonly AnalyticalFeature3D[] = []) {
    const { vertices, triangles, brepFaces } = surface
    this.tolerance = Math.max(grid.widthMm, grid.heightMm, grid.depthMm) * 2e-6
    this.pitch = Math.hypot(...cellSize(grid))
    this.faceSnap = Math.min(...cellSize(grid)) / 2 + this.tolerance
    this.features = presetBores(features)
    const count = triangles.length / 3, stride = vertices.length / 3
    this.neighbors = Array.from({ length: count }, () => [])
    let signedVolume = 0
    for (let i = 0; i < triangles.length; i += 3) {
      signedVolume += signedTriangleVolume6(vertices, triangles[i], triangles[i + 1], triangles[i + 2], triangles[0])
    }
    const orientation = signedVolume < 0 ? -1 : 1
    const edges = new Map<number, number>()
    for (let face = 0; face < count; face++) {
      const ids = Array.from(triangles.subarray(3 * face, 3 * face + 3))
      const points = ids.map(id => xyz3D(vertices, 3 * id))
      const vector = triangleAreaVector(points[0], points[1], points[2])
      this.facets.push({ ids, points, normal: scale3D(unit3D(vector), orientation), area: norm3D(vector) / 2 })
      const group = brepFaces?.[face] ?? -1
      if (group >= 0) {
        const trianglesInFace = this.groups.get(group)
        if (trianglesInFace) trianglesInFace.push(face)
        else this.groups.set(group, [face])
      }
      ids.forEach((a, i) => {
        const b = ids[(i + 1) % 3]
        const key = stride * Math.min(a, b) + Math.max(a, b)
        const other = edges.get(key)
        if (other === undefined) edges.set(key, face)
        else {
          this.neighbors[face].push(other)
          this.neighbors[other].push(face)
        }
      })
    }
  }

  private flood(seed: number, includes: (face: number, previous: number) => boolean, visited = new Set<number>()) {
    const connected = [seed]
    visited.add(seed)
    for (let i = 0; i < connected.length; i++) {
      const face = connected[i]
      for (const next of this.neighbors[face]) {
        if (visited.has(next) || !includes(next, face)) continue
        visited.add(next)
        connected.push(next)
      }
    }
    return connected
  }

  private pack(ids: readonly number[]) {
    const facets = new Float64Array(9 * ids.length)
    ids.forEach((id, i) => this.facets[id].points.forEach((point, j) => facets.set(point, 9 * i + 3 * j)))
    return facets
  }

  face(triangle: number) {
    const cached = this.faceCache.get(triangle)
    if (cached !== undefined) return cached ?? undefined
    const seed = this.facets[triangle]
    if (!seed?.area) return
    // Tessellated bores can have individually coplanar strips (including on
    // the voxelized bracket). The same rule applies to pointer and XYZ picks.
    if (this.bore(triangle)) return
    const group = this.surface.brepFaces?.[triangle] ?? -1
    const coplanar = (id: number) => {
      const { points, normal } = this.facets[id]
      return !this.axisByFacet.has(id) && dot3D(seed.normal, normal) >= planarCosine
        && points.every(point => Math.abs(dot3D(seed.normal, sub3D(point, seed.points[0]))) <= this.tolerance)
    }
    const groupIds = this.groups.get(group)
    if (groupIds && !groupIds.every(coplanar)) {
      for (const id of groupIds) this.faceCache.set(id, null)
      return
    }
    const connected = groupIds ?? this.flood(triangle, coplanar)
    const face = faceTarget(this.pack(connected), seed.normal)
    if (face) for (const id of connected) this.faceCache.set(id, face)
    return face
  }

  faceNear(point: Vector3D, radius = 0) {
    let best = -1, distance = Infinity
    this.facets.forEach((facet, i) => {
      const gap = norm3D(sub3D(point, closestPointOnFacet(point, facet)))
      if (gap < distance) { best = i; distance = gap }
    })
    if (best < 0 || distance > this.faceSnap) return
    const face = this.face(best)
    return face && planarPatch3D(face, point, radius)
  }

  private fitBore(ids: readonly number[]): BoreTarget3D | undefined {
    if (ids.length < 6) return
    const covariance = basis3D.map((_, i) => basis3D.map((__, j) => ids.reduce((sum, id) => {
      const { normal, area } = this.facets[id]
      return sum + area * normal[i] * normal[j]
    }, 0)))
    const eigen = symmetricEigen3D(covariance)
    if (!(eigen[1].value > 0.02 * eigen[2].value) || eigen[0].value > 0.003 * eigen[1].value) return
    let axis = eigen[0].vector
    const dominant = axis.reduce((best, value, i) => Math.abs(value) > Math.abs(axis[best]) ? i : best, 0)
    if (axis[dominant] < 0) axis = scale3D(axis, -1)
    const [u, v] = inPlaneBasis(axis)
    const vertices = [...new Set(ids.flatMap(id => this.facets[id].ids))]
      .map(id => xyz3D(this.surface.vertices, 3 * id))
    const origin = scale3D(vertices.reduce(add3D, zero), 1 / vertices.length)
    const local = vertices.map(point => {
      const delta = sub3D(point, origin)
      return [dot3D(delta, u), dot3D(delta, v), dot3D(delta, axis)] as const
    })
    const maxRadius = local.reduce((max, [x, y]) => Math.max(max, Math.hypot(x, y)), 0)
    if (!(maxRadius > this.tolerance)) return
    const rows = local.map(([x, y]) => [x / maxRadius, y / maxRadius, 1])
    const q = rows.map(([x, y]) => x * x + y * y)
    const matrix = basis3D.map((_, i) => basis3D.map((__, j) => rows.reduce((sum, row) => sum + row[i] * row[j], 0)))
    const rhs = xyz3D(basis3D.map((_, i) => rows.reduce((sum, row, k) => sum + row[i] * q[k], 0)))
    const [cx, cy, c] = solveSymmetric3D(matrix, rhs)
    const radius = Math.sqrt(c + (cx * cx + cy * cy) / 4) * maxRadius
    if (!(radius > this.tolerance)) return
    let lo = Infinity, hi = -Infinity, error = 0
    for (const [x, y, z] of local) {
      lo = Math.min(lo, z)
      hi = Math.max(hi, z)
      error = Math.max(error, Math.abs(Math.hypot(x - cx * maxRadius / 2, y - cy * maxRadius / 2) - radius))
    }
    if (error > radius * 0.055 || !(hi - lo > this.tolerance)) return
    const center = add3D(origin, add3D(scale3D(axis, (hi + lo) / 2),
      scale3D(add3D(scale3D(u, cx), scale3D(v, cy)), maxRadius / 2)))
    const inward = ids.filter(id => {
      const { normal, points } = this.facets[id]
      const middle = scale3D(points.reduce(add3D, zero), 1 / 3)
      return dot3D(normal, unit3D(perpendicular3D(sub3D(center, middle), axis))) > 0.82
    }).length
    if (inward < ids.length * 0.9) return
    return { kind: 'bore', axis, radiusMm: radius, center, lengthMm: hi - lo, facets: this.pack(ids) }
  }

  private detectBores() {
    if (this.bores) return this.bores
    const bores: BoreTarget3D[] = []
    const accept = (target: BoreTarget3D, ids: readonly number[]) => {
      bores.push(target)
      for (const id of ids) this.axisByFacet.set(id, target)
    }
    for (const { center, axis, radiusMm, lengthMm, index, start, end } of this.features) {
      const ids = this.facets.flatMap(({ points, normal }, id) => {
        if (Math.abs(normal[index]) > 0.3) return []
        const middle = scale3D(points.reduce(add3D, zero), 1 / 3)
        if (middle[index] < start - this.tolerance || middle[index] > end + this.tolerance) return []
        const radial = perpendicular3D(sub3D(center, middle), axis)
        return norm3D(radial) < 1.8 * radiusMm && dot3D(unit3D(radial), normal) > 0.55 ? [id] : []
      })
      if (ids.length) accept({ kind: 'bore', axis, center, radiusMm, lengthMm, facets: this.pack(ids) }, ids)
    }
    const candidates: { target: BoreTarget3D; ids: number[] }[] = []
    const track = (ids: number[]) => {
      const target = this.fitBore(ids)
      if (target) candidates.push({ target, ids })
    }
    if (this.groups.size) {
      for (const group of this.groups.values()) track(group)
    }
    const visited = new Set<number>(this.axisByFacet.keys())
    for (const { ids } of candidates) for (const id of ids) visited.add(id)
    for (let id = 0; id < this.facets.length; id++) {
      if (!visited.has(id)) track(this.flood(id, (next, previous) =>
        dot3D(this.facets[next].normal, this.facets[previous].normal) >= smoothCosine, visited))
    }
    // A CAD system can split a geometric bore at a seam or an axial station.
    const taken = new Set<number>()
    candidates.forEach(({ target, ids }, i) => {
      if (taken.has(i)) return
      const related = ids.slice()
      const seams: number[] = []
      for (let j = i + 1; j < candidates.length; j++) {
        if (taken.has(j)) continue
        const other = candidates[j].target
        const gap = sub3D(other.center, target.center)
        const tolerance = target.radiusMm * 0.035
        if (Math.abs(dot3D(target.axis, other.axis)) < 0.999 || Math.abs(target.radiusMm - other.radiusMm) > tolerance
          || norm3D(perpendicular3D(gap, target.axis)) > tolerance
          || Math.abs(dot3D(gap, target.axis)) > (target.lengthMm + other.lengthMm) / 2 + this.tolerance) continue
        for (const id of candidates[j].ids) related.push(id)
        seams.push(j)
      }
      const merged = seams.length ? this.fitBore(related) : undefined
      const selected = merged ?? target
      const walls = merged ? related : ids
      // Check coverage after merging CAD seams. Concave cylindrical
      // fillets can fit a circle well while leaving most of it open.
      const [u, v] = inPlaneBasis(selected.axis)
      const angles = walls.map(id => {
        const { normal } = this.facets[id]
        return Math.atan2(dot3D(normal, v), dot3D(normal, u))
      }).sort((a, b) => a - b)
      let previous = angles.at(-1)! - 2 * Math.PI
      for (const angle of angles) {
        if (angle - previous > Math.PI / 2 + 1e-8) return
        previous = angle
      }
      if (merged) for (const seam of seams) taken.add(seam)
      accept(selected, walls)
    })
    this.bores = bores
    return bores
  }

  bore(triangle: number) {
    this.detectBores()
    return this.axisByFacet.get(triangle)
  }

  boreNear(point: Vector3D, patchRadius = 0) {
    let best: BoreTarget3D | undefined, distance = Infinity
    for (const bore of this.detectBores()) {
      const delta = sub3D(point, bore.center), axial = Math.abs(dot3D(delta, bore.axis))
      const radial = norm3D(perpendicular3D(delta, bore.axis))
      if (axial > bore.lengthMm / 2 + this.pitch * 0.4 || radial > bore.radiusMm * 1.35) continue
      const score = Math.hypot(radial, Math.max(0, axial - bore.lengthMm / 2))
      if (score < distance) { best = bore; distance = score }
    }
    if (!best || !patchRadius) return best
    const { center, axis, lengthMm, facets } = best
    const station = dot3D(sub3D(point, center), axis)
    const start = Math.max(-lengthMm / 2, station - patchRadius)
    const end = Math.min(lengthMm / 2, station + patchRadius)
    if (!(end > start)) return
    if (end - start >= lengthMm - this.tolerance) return best
    const section = clipFacets(facets, center, [{ normal: axis, offset: end }, { normal: scale3D(axis, -1), offset: -start }])
    if (!section.length) return
    return { ...best, center: add3D(center, scale3D(axis, (start + end) / 2)), lengthMm: end - start, facets: section }
  }

  boreAlongRay(origin: Vector3D, direction: Vector3D, maxDistance: number, visible: (point: Vector3D) => boolean) {
    let best: BoreTarget3D | undefined, distance = maxDistance + this.tolerance
    for (const bore of this.detectBores()) {
      const speed = dot3D(direction, bore.axis)
      if (Math.abs(speed) < 1e-8) continue
      for (const sign of [-1, 1]) {
        const end = add3D(bore.center, scale3D(bore.axis, sign * bore.lengthMm / 2))
        const t = dot3D(sub3D(end, origin), bore.axis) / speed
        if (t <= 0 || t >= distance) continue
        const point = add3D(origin, scale3D(direction, t))
        if (norm3D(sub3D(point, end)) > bore.radiusMm || !visible(point)) continue
        best = bore
        distance = t
      }
    }
    return best
  }
}
