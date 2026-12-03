import { InstancedMesh, MathUtils, Matrix4, type Group, type Object3D } from 'three'
import { nodePosition, type SimpProblem3D, type Vector3D } from '../solver3d/types3d'
import type { BoundaryEntry3D } from './LoadsConstraints3D'

export type EraseTarget3D = 'all' | 'supports' | 'loads'

export function eraseCandidates3D(problem: SimpProblem3D, target: EraseTarget3D) {
  const entries: BoundaryEntry3D[] = []
  const points: number[] = []
  function add(entry: BoundaryEntry3D, point: Vector3D) {
    entries.push(entry)
    points.push(...point)
  }
  if (target !== 'loads') {
    for (const { node } of problem.supports) add({ kind: 'nodalSupport', node }, nodePosition(problem.grid, node))
    for (const support of problem.supportRegions ?? []) add({ kind: 'support', id: support.id }, support.target.center)
  }
  if (target !== 'supports') {
    for (const loadCase of problem.loadCases) {
      loadCase.forces.forEach((force, index) => add({ kind: 'nodalLoad', caseId: loadCase.id, index }, nodePosition(problem.grid, force.node)))
      for (const load of loadCase.loads ?? []) {
        if (load.kind !== 'gravity') add({ kind: 'load', id: load.id, caseId: loadCase.id }, load.target.center)
      }
    }
  }
  if (target === 'all') {
    for (const region of problem.keepInRegions ?? []) add({ kind: 'keepIn', id: region.id }, region.target.center)
  }
  return { entries, points: Float64Array.from(points) }
}

export function eraseSegmentContinuous3D(segmentMm: number, pixelDelta: number, hitDistanceMm: number, fovDeg: number,
  viewportHeightPx: number, radiusMm: number) {
  if (viewportHeightPx <= 0) return false
  const expected = pixelDelta * 2 * hitDistanceMm * Math.tan(MathUtils.degToRad(fovDeg / 2)) / viewportHeightPx
  return segmentMm <= 3 * expected + 2 * radiusMm
}

type Point = { x: number; y: number; z: number }
export function touchEraseCapsule3D({ entries, points }: ReturnType<typeof eraseCandidates3D>, touched: Set<BoundaryEntry3D>,
  start: Point, end: Point, radius: number, hide: (entry: BoundaryEntry3D) => void) {
  const dx = end.x - start.x, dy = end.y - start.y, dz = end.z - start.z
  const lengthSquared = dx * dx + dy * dy + dz * dz
  const inverse = lengthSquared ? 1 / lengthSquared : 0
  const radiusSquared = radius * radius
  for (let i = 0, xyz = 0; i < entries.length; i++, xyz += 3) {
    const entry = entries[i]
    if (touched.has(entry)) continue
    const x = points[xyz] - start.x, y = points[xyz + 1] - start.y, z = points[xyz + 2] - start.z
    const t = Math.max(0, Math.min(1, (x * dx + y * dy + z * dz) * inverse))
    const px = x - dx * t, py = y - dy * t, pz = z - dz * t
    if (px * px + py * py + pz * pz > radiusSquared) continue
    touched.add(entry)
    hide(entry)
  }
}

function entryKey(entry: BoundaryEntry3D) {
  switch (entry.kind) {
    case 'nodalSupport': return `nodalSupport:${entry.node}`
    case 'nodalLoad': return `nodalLoad:${entry.caseId}:${entry.index}`
    case 'load': return `load:${entry.caseId.length}:${entry.caseId}${entry.id}`
    default: return `${entry.kind}:${entry.id}`
  }
}

export function createEraseGlyphs3D(layers: readonly Group[]) {
  const glyphs = new Map<string, { object: Object3D; index?: number }[]>()
  const restore: (() => void)[] = []
  const zero = new Matrix4().makeScale(0, 0, 0)
  function add(entry: BoundaryEntry3D, object: Object3D, index?: number) {
    const key = entryKey(entry)
    const matches = glyphs.get(key)
    const glyph = { object, index }
    if (matches) matches.push(glyph)
    else glyphs.set(key, [glyph])
  }
  for (const layer of layers) layer.traverse(object => {
    const { boundary, boundaries } = object.userData
    if (boundary) add(boundary, object)
    if (object instanceof InstancedMesh) (boundaries as BoundaryEntry3D[] | undefined)?.forEach((entry, i) => add(entry, object, i))
  })
  return {
    hide(entry: BoundaryEntry3D) {
      for (const { object, index } of glyphs.get(entryKey(entry)) ?? []) {
        if (index !== undefined && object instanceof InstancedMesh) {
          const matrix = new Matrix4()
          object.getMatrixAt(index, matrix)
          object.setMatrixAt(index, zero)
          object.instanceMatrix.needsUpdate = true
          restore.push(() => {
            object.setMatrixAt(index, matrix)
            object.instanceMatrix.needsUpdate = true
          })
        } else {
          const visible = object.visible
          object.visible = false
          restore.push(() => { object.visible = visible })
        }
      }
    },
    restore() { restore.splice(0).forEach(show => show()) },
  }
}
