import { proportionalCounts } from '../solver/proportionalGrid'
import { triangleNormal, type Surface3D } from './surface3d'
import { cellSize, elementCount, maxCellAspectRatio3D, type Grid3D } from './types3d'

type Point = [number, number, number]
export type ModelSize3D = Pick<Grid3D, 'widthMm' | 'heightMm' | 'depthMm'>
export type GridTier3D = readonly [number, number, number]
export type MaskMode3D = 'inside' | 'outside'

const coarseSequencingMinElements3D = 90_000
const coarseSequencingMinCells3D = 8

export function isSequencingGrid3D(counts: readonly number[]) {
  return counts[0] * counts[1] * counts[2] >= coarseSequencingMinElements3D
    && counts.every(n => n % 2 === 0 && n >= coarseSequencingMinCells3D)
}

function pitchAspect(spans: readonly number[], counts: readonly number[]) {
  const pitch = spans.map((span, axis) => span / counts[axis])
  return Math.max(...pitch) / Math.min(...pitch)
}

/** Baseline (multiple = 1) proportional selector. CAD import always uses this grid. */
export function proportionalGrid3D(size: ModelSize3D, tier: GridTier3D, adaptive = false) {
  const { widthMm, heightMm, depthMm } = size
  const counts = proportionalCounts([widthMm, heightMm, depthMm], tier[0] * tier[1] * tier[2], maxCellAspectRatio3D, adaptive ? 2 : 1)
  if (counts) return { ...size, nelx: counts[0], nely: counts[1], nelz: counts[2] }
}

/** Preset-only multigrid-preferring selector; never used by CAD import (see voxelizePrepared3D). */
export function proportionalGridCandidates3D(size: ModelSize3D, tier: GridTier3D, adaptive = false, preferSequencing = false) {
  const spans = [size.widthMm, size.heightMm, size.depthMm]
  const budget = tier[0] * tier[1] * tier[2]
  const base = proportionalCounts(spans, budget, maxCellAspectRatio3D, adaptive ? 2 : 1)
  if (!base) return undefined
  const toGrid = (counts: readonly number[]): Grid3D => ({ ...size, nelx: counts[0], nely: counts[1], nelz: counts[2] })
  const baseGrid = toGrid(base)
  if (adaptive) return { base: baseGrid, candidates: [baseGrid] }
  // Prefer 8 -> 4 -> 2 multiples for nested Galerkin multigrid and 2:1 sequencing;
  // keep >= 75% of the baseline bricks and <= 1.6x its pitch aspect (matches natural tiers).
  const minCells = 0.75 * base[0] * base[1] * base[2]
  const maxAspect = 1.6 * pitchAspect(spans, base)
  const accepted: number[][] = []
  const same = (a: readonly number[], b: readonly number[]) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2]
  for (const multiple of [8, 4, 2]) {
    const candidate = proportionalCounts(spans, budget, maxCellAspectRatio3D, multiple)
    if (candidate && candidate[0] * candidate[1] * candidate[2] >= minCells && pitchAspect(spans, candidate) <= maxAspect
      && !accepted.some(seen => same(seen, candidate))) {
      accepted.push(candidate)
    }
  }
  const ordered = preferSequencing
    ? [...accepted.filter(isSequencingGrid3D), ...accepted.filter(candidate => !isSequencingGrid3D(candidate))]
    : accepted
  if (!ordered.some(seen => same(seen, base))) ordered.push(base)
  return { base: baseGrid, candidates: ordered.map(toGrid) }
}

/** Weld coincident CAD face and STL facet vertices, then check closed edge connectivity. */
export function prepareMesh3D(mesh: Surface3D): Surface3D {
  const { vertices, triangles } = mesh
  if (!triangles.length || triangles.length % 3 || vertices.length % 3) throw new RangeError('Empty triangle mesh')
  const used = new Uint8Array(vertices.length / 3)
  const nondegenerate = new Uint8Array(triangles.length / 3)
  let validTriangles = 0
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2]
    if (Math.max(a, b, c) >= used.length) throw new RangeError('Triangle index outside mesh')
    const normal = triangleNormal(vertices, a, b, c)
    if (!normal.every(Number.isFinite)) throw new RangeError('Invalid mesh geometry')
    if (!normal.some(Boolean)) continue
    used[a] = used[b] = used[c] = 1
    nondegenerate[i / 3] = 1
    validTriangles++
  }
  if (!validTriangles) throw new RangeError('Empty solid')
  const { origin, spans } = bounds3D(vertices, used)
  const tolerance = Math.max(...spans) * 1e-10
  if (!(tolerance > 0) || !Number.isFinite(tolerance)) throw new RangeError('Degenerate mesh')
  const welded: number[] = [], indices = new Uint32Array(used.length)
  const buckets = new Map<string, number[]>()
  function weld(point: Point) {
    const [x, y, z] = point.map((value, d) => Math.floor((value - origin[d]) / tolerance))
    const key = `${x},${y},${z}`
    const near = (index: number) => point.every((value, d) => Math.abs(value - welded[3 * index + d]) <= tolerance)
    const center = buckets.get(key)?.find(near)
    if (center !== undefined) return center
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy && !dz) continue
      const match = buckets.get(`${x + dx},${y + dy},${z + dz}`)?.find(near)
      if (match !== undefined) return match
    }
    const index = welded.length / 3
    welded.push(...point)
    const bucket = buckets.get(key)
    if (bucket) bucket.push(index)
    else buckets.set(key, [index])
    return index
  }
  for (let i = 0; i < used.length; i++) {
    if (used[i]) indices[i] = weld([vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]])
  }
  const edges = new Map<number, number>()
  const faces: number[] = []
  const groups: number[] = []
  const stride = welded.length / 3
  for (let i = 0; i < triangles.length; i += 3) {
    if (!nondegenerate[i / 3]) continue
    const a = indices[triangles[i]], b = indices[triangles[i + 1]], c = indices[triangles[i + 2]]
    // A STEP face at a pole may contain zero-area triangles after welding.
    if (!triangleNormal(welded, a, b, c).some(Boolean)) continue
    faces.push(a, b, c)
    if (mesh.brepFaces) groups.push(mesh.brepFaces[i / 3])
    for (const [from, to] of [[a, b], [b, c], [c, a]]) {
      const key = Math.min(from, to) * stride + Math.max(from, to)
      edges.set(key, (edges.get(key) ?? 0) + 1)
    }
  }
  if (!faces.length) throw new RangeError('Empty solid')
  for (const count of edges.values()) {
    if (count !== 2) throw new RangeError('The triangle mesh is not closed')
  }
  const metadata = mesh.brepFaces && { brepFaces: Int32Array.from(groups) }
  if (faces.length === 3 * validTriangles) return { ...metadata, vertices: Float64Array.from(welded), triangles: Uint32Array.from(faces) }
  // Welding can collapse tiny isolated facets. Exclude their unused vertices from the domain bounds.
  const remap = new Int32Array(stride).fill(-1)
  const surviving: number[] = []
  for (const index of faces) {
    if (remap[index] >= 0) continue
    remap[index] = surviving.length / 3
    surviving.push(welded[3 * index], welded[3 * index + 1], welded[3 * index + 2])
  }
  return { ...metadata, vertices: Float64Array.from(surviving), triangles: Uint32Array.from(faces, index => remap[index]) }
}

function bounds3D(vertices: Float64Array, used?: Uint8Array) {
  const origin: Point = [Infinity, Infinity, Infinity], maximum: Point = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < vertices.length; i++) {
    if (used && !used[Math.floor(i / 3)]) continue
    const axis = i % 3, value = vertices[i]
    if (!Number.isFinite(value)) throw new RangeError('Non-finite mesh coordinate')
    origin[axis] = Math.min(origin[axis], value)
    maximum[axis] = Math.max(maximum[axis], value)
  }
  const spans: Point = [maximum[0] - origin[0], maximum[1] - origin[1], maximum[2] - origin[2]]
  return { origin, spans }
}

/** Sweep rays through brick centers along the longest grid axis. Each projected
 * triangle visits only its bounding rows. Half-open edges give shared edges one
 * owner at a crossing and zero or two hits at a tangency. */
function insideMask(mesh: Surface3D, grid: Grid3D, origin: Point) {
  const { triangles } = mesh
  const counts = [grid.nelx, grid.nely, grid.nelz]
  const axis = counts.indexOf(Math.max(...counts)), u = (axis + 1) % 3, v = (axis + 2) % 3
  const pitch = cellSize(grid)
  const stride = [1, grid.nelx, grid.nelx * grid.nely]
  const vertices = mesh.vertices.map((value, index) => {
    const d = index % 3
    return (value - origin[d]) / pitch[d]
  })
  const hits: (number[] | undefined)[] = new Array(counts[u] * counts[v])
  function edge(a: number, b: number, x: number, y: number) {
    // Shared edges evaluate to exactly opposite values under floating point arithmetic.
    const first = Math.min(a, b), last = Math.max(a, b)
    const dx = vertices[last + u] - vertices[first + u], dy = vertices[last + v] - vertices[first + v]
    return (a < b ? 1 : -1) * (dx * (y - vertices[first + v]) - dy * (x - vertices[first + u]))
  }
  const ownsEdge = (a: number, b: number) => vertices[a + v] < vertices[b + v]
    || (vertices[a + v] === vertices[b + v] && vertices[a + u] > vertices[b + u])
  for (let i = 0; i < triangles.length; i += 3) {
    const a = 3 * triangles[i]
    let b = 3 * triangles[i + 1], c = 3 * triangles[i + 2]
    let area = edge(a, b, vertices[c + u], vertices[c + v])
    if (area === 0) continue
    if (area < 0) { [b, c] = [c, b]; area = -area }
    const right = Math.min(counts[u] - 1, Math.floor(Math.max(vertices[a + u], vertices[b + u], vertices[c + u]) - 0.5))
    const left = Math.max(0, Math.ceil(Math.min(vertices[a + u], vertices[b + u], vertices[c + u]) - 0.5))
    const top = Math.min(counts[v] - 1, Math.floor(Math.max(vertices[a + v], vertices[b + v], vertices[c + v]) - 0.5))
    const bottom = Math.max(0, Math.ceil(Math.min(vertices[a + v], vertices[b + v], vertices[c + v]) - 0.5))
    const ab = ownsEdge(a, b), bc = ownsEdge(b, c), ca = ownsEdge(c, a)
    for (let y = bottom; y <= top; y++) for (let x = left; x <= right; x++) {
      const wa = edge(b, c, x + 0.5, y + 0.5)
      const wb = edge(c, a, x + 0.5, y + 0.5)
      const wc = edge(a, b, x + 0.5, y + 0.5)
      if (wa < 0 || (wa === 0 && !bc) || wb < 0 || (wb === 0 && !ca) || wc < 0 || (wc === 0 && !ab)) continue
      const ray = y * counts[u] + x
      const depth = (wa * vertices[a + axis] + wb * vertices[b + axis] + wc * vertices[c + axis]) / area
      const crossings = hits[ray] ??= []
      crossings.push(depth)
    }
  }
  const inside = new Uint8Array(elementCount(grid))
  for (let y = 0; y < counts[v]; y++) for (let x = 0; x < counts[u]; x++) {
    const depths = hits[y * counts[u] + x]
    if (!depths) continue
    depths.sort((a, b) => a - b)
    const offset = y * stride[v] + x * stride[u]
    for (let i = 0; i + 1 < depths.length; i += 2) {
      const start = Math.max(0, Math.ceil(depths[i] - 0.5))
      const end = Math.min(counts[axis], Math.ceil(depths[i + 1] - 0.5))
      for (let z = start; z < end; z++) inside[offset + z * stride[axis]] = 1
    }
  }
  return inside
}

export class GridBudgetError extends RangeError {}

export function voxelize3D(mesh: Surface3D, tier: GridTier3D, adaptive = false,
  mask?: { mesh: Surface3D; mode: MaskMode3D }) {
  return voxelizePrepared3D(prepareMesh3D(mesh), tier, adaptive, mask && { ...mask, mesh: prepareMesh3D(mask.mesh) })
}

/** Models and masks share the original CAD coordinates. Only the solve grid is translated to zero. */
export function voxelizePrepared3D(mesh: Surface3D, tier: GridTier3D, adaptive: boolean,
  mask?: { mesh: Surface3D; mode: MaskMode3D }) {
  const { origin, spans: [widthMm, heightMm, depthMm] } = bounds3D(mesh.vertices)
  // Imports keep the baseline grid: a multigrid-aligned grid can erase thin ribs/gaps, so it
  // needs a topology-preserving check first (follow-up phase, together with CAD sequencing).
  const grid = proportionalGrid3D({ widthMm, heightMm, depthMm }, tier, adaptive)
  if (!grid) throw new GridBudgetError('No proportional grid fits the selected quality')
  const inside = insideMask(mesh, grid, origin)
  const region = mask && insideMask(mask.mesh, grid, origin)
  const passiveVoid = inside.map((bit, i) => Number(!bit || (!!region && !!region[i] !== (mask?.mode === 'inside'))))
  if (passiveVoid.every(Boolean)) throw new RangeError('No solid cells at the selected resolution')
  return { grid, passiveVoid, origin }
}
