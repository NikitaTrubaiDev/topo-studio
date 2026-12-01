import {
  BoxGeometry, BufferAttribute, BufferGeometry, ConeGeometry, CylinderGeometry, DoubleSide, Group, Mesh,
  MeshBasicMaterial, Plane, SphereGeometry, TorusGeometry, Vector3,
} from 'three'
import { targetAxis3D } from '../solver3d/loads3d'
import { cellSize, type BoundaryTarget3D, type SimpProblem3D } from '../solver3d/types3d'
import type { BoundaryEntry3D } from './LoadsConstraints3D'

const up = new Vector3(0, 1, 0)
const z = new Vector3(0, 0, 1)
const loadColors = { force: '#ffc276', torque: '#f1a3ff', pressure: '#79c9ff', bearing: '#ff9a79', gravity: '#d9ee9a' }
const supportColors = { fixed: '#56e1c4', pin: '#67aefc', roller: '#d2a0ff' }

export function targetHighlight3D(target: BoundaryTarget3D, color: string, size: number, planes: Plane[]) {
  const radius = target.kind === 'point' ? Math.max(0, target.radiusMm || 0) || size * .32 : 0
  const mesh = new Mesh(target.kind === 'point' ? new SphereGeometry(radius, 18, 12) : new BufferGeometry(),
    new MeshBasicMaterial({ color, side: DoubleSide, clippingPlanes: planes, toneMapped: false,
      transparent: true, opacity: target.kind === 'point' ? target.radiusMm ? .22 : .92 : .47, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4 }))
  if (target.kind === 'point') mesh.position.fromArray(target.center)
  else {
    mesh.geometry.setAttribute('position', new BufferAttribute(Float32Array.from(target.facets), 3))
    // The software viewport uses painter sorting. This subpixel bias also
    // separates the triangles from coincident stock when it draws the overlay.
    mesh.geometry.computeVertexNormals()
    const pos = mesh.geometry.getAttribute('position'), normals = mesh.geometry.getAttribute('normal')
    for (let i = 0; i < pos.count; i++) pos.setXYZ(i, pos.getX(i) + normals.getX(i) * size * .001,
      pos.getY(i) + normals.getY(i) * size * .001, pos.getZ(i) + normals.getZ(i) * size * .001)
  }
  mesh.renderOrder = 7
  return mesh
}

export function addKeepInGlyphs3D(problem: SimpProblem3D, layer: Group, planes: Plane[], highlighted?: string) {
  const cell = Math.min(...cellSize(problem.grid))
  for (const { id, target } of problem.keepInRegions ?? []) {
    const active = id === highlighted
    const mesh = targetHighlight3D(target, active ? '#8fffe0' : '#2ad7a2', cell, planes)
    mesh.material.opacity = active ? .62 : target.kind === 'point' ? .48 : .27
    mesh.userData.boundary = { kind: 'keepIn', id } satisfies BoundaryEntry3D
    layer.add(mesh)
  }
}

function examplePoints(target: BoundaryTarget3D, limit: number, include: (point: Vector3) => boolean = () => true) {
  if (target.kind === 'point') return [new Vector3(...target.center)]
  const { facets } = target
  const points: Vector3[] = []
  const a = new Vector3(), b = new Vector3(), c = new Vector3()
  for (let i = 0; i < facets.length; i += 9) {
    a.fromArray(facets, i)
    b.fromArray(facets, i + 3)
    c.fromArray(facets, i + 6)
    const middle = a.clone().add(b).add(c).multiplyScalar(1 / 3)
    const samples = facets.length < 9 * limit ? [a.clone().lerp(middle, .38), b.clone().lerp(middle, .38),
      c.clone().lerp(middle, .38), middle] : [middle]
    points.push(...samples.filter(include))
  }
  if (points.length <= limit) return points
  const chosen = [points[Math.floor(points.length / 2)]]
  const distance = new Float64Array(points.length).fill(Infinity)
  while (chosen.length < limit) {
    let farthest = 0, max = 0
    const latest = chosen.at(-1)!
    points.forEach((point, i) => {
      distance[i] = Math.min(distance[i], point.distanceToSquared(latest))
      if (distance[i] > max) { farthest = i; max = distance[i] }
    })
    if (!max) break
    chosen.push(points[farthest])
  }
  return chosen
}

export function addRegionGlyphs3D(problem: SimpProblem3D, supportLayer: Group, loadLayer: Group, caseId: string, planes: Plane[],
  hoveredLoad?: string) {
  const { grid } = problem
  const cell = Math.min(...cellSize(grid))
  const span = Math.max(grid.widthMm, grid.heightMm, grid.depthMm)

  function add(layer: Group, geometry: BufferGeometry, material: MeshBasicMaterial, point: Vector3, entry: BoundaryEntry3D) {
    const mesh = new Mesh(geometry, material)
    mesh.position.copy(point)
    mesh.userData.boundary = entry
    layer.add(mesh)
    return mesh
  }

  function arrow(tip: Vector3, direction: Vector3, magnitude: number, material: MeshBasicMaterial, entry: BoundaryEntry3D) {
    if (!direction.lengthSq()) return
    const head = magnitude * .29, radius = Math.max(head * .30, cell * .09)
    const shaft = add(loadLayer, new CylinderGeometry(radius * .35, radius * .35, magnitude - head, 7), material,
      tip.clone().addScaledVector(direction, -(magnitude + head) / 2), entry)
    const cone = add(loadLayer, new ConeGeometry(radius, head, 10), material, tip.clone().addScaledVector(direction, -head / 2), entry)
    for (const mesh of [shaft, cone]) mesh.quaternion.setFromUnitVectors(up, direction)
  }

  function material(color: string, inactive = false) {
    const surface = new MeshBasicMaterial({ clippingPlanes: planes, color, toneMapped: false })
    if (inactive) surface.color.multiplyScalar(.63)
    return surface
  }

  let gravityIndex = 0
  for (const loadCase of problem.loadCases) for (const load of loadCase.loads ?? []) {
    const entry: BoundaryEntry3D = { kind: 'load', id: load.id, caseId: loadCase.id }
    const hover = hoveredLoad === load.id
    const shade = material(hover ? '#fff1be' : loadColors[load.kind], !hover && loadCase.id !== caseId)
    if (load.kind === 'gravity') {
      const point = new Vector3(grid.widthMm * (.66 + .11 * (gravityIndex++ % 4)), grid.heightMm + span * .10, grid.depthMm * .67)
      arrow(point, new Vector3(...load.acceleration).normalize(), span * .08, shade, entry)
    } else if (load.kind === 'torque') {
      const center = new Vector3(...load.target.center)
      const axis = new Vector3(...targetAxis3D(load.target, load.axis)).multiplyScalar(Math.sign(load.momentNm))
      const radius = Math.max(span * .033, load.target.kind === 'bore' ? load.target.radiusMm * .80
        : load.target.kind === 'face' ? Math.min(span * .11, Math.sqrt(load.target.areaMm2) * .23) : load.target.radiusMm ?? cell * 1.4)
      const tube = Math.max(radius * .045, span * .0012), sweep = 5.12
      const ring = add(loadLayer, new TorusGeometry(radius, tube, 7, 42, sweep), shade, center, entry)
      ring.quaternion.setFromUnitVectors(z, axis)
      const point = new Vector3(radius * Math.cos(sweep), radius * Math.sin(sweep), 0).applyQuaternion(ring.quaternion).add(center)
      const tangent = new Vector3(-Math.sin(sweep), Math.cos(sweep), 0).applyQuaternion(ring.quaternion)
      const head = add(loadLayer, new ConeGeometry(tube * 2.8, tube * 7.5, 10), shade, point.addScaledVector(tangent, tube * 2), entry)
      head.quaternion.setFromUnitVectors(up, tangent)
    } else {
      const direction = load.kind === 'pressure'
        ? new Vector3(...load.target.normal).multiplyScalar(-Math.sign(load.pressureMPa))
        : new Vector3(...load.vector).normalize()
      const origin = new Vector3(...load.target.center)
      const boreAxis = load.target.kind === 'bore' ? new Vector3(...load.target.axis) : z
      const accept = (point: Vector3) => load.kind !== 'bearing' || point.clone().sub(origin).projectOnPlane(boreAxis).dot(direction) > 0
      const points = examplePoints(load.target, load.kind === 'pressure' ? 10 : 7, accept)
      for (const point of points) {
        const outward = load.target.kind === 'face' ? new Vector3(...load.target.normal)
          : load.target.kind === 'bore' ? origin.clone().sub(point).projectOnPlane(boreAxis).normalize() : new Vector3()
        if (load.target.kind !== 'face' || problem.params.preserveBoundaryMaterial === false) point.addScaledVector(outward, cell * .11)
        const length = span * (points.length <= 1 ? .092 : .063)
        if (outward.dot(direction) > .3) point.addScaledVector(direction, length)
        arrow(point, direction, length, shade, entry)
      }
    }
  }

  for (const support of problem.supportRegions ?? []) {
    const entry: BoundaryEntry3D = { kind: 'support', id: support.id }
    const shade = material(supportColors[support.kind])
    for (const point of examplePoints(support.target, 12)) {
      const size = Math.max(cell * .34, span * .006)
      if (support.target.kind === 'face') point.addScaledVector(new Vector3(...support.target.normal), size * .31)
      const geometry = support.kind === 'fixed' ? new BoxGeometry(size, size, size) : support.kind === 'pin'
        ? new TorusGeometry(size * .52, size * .20, 7, 13) : new CylinderGeometry(size * .58, size * .58, size * .35, 10)
      const mesh = add(supportLayer, geometry, shade, point, entry)
      if (support.kind === 'pin') mesh.quaternion.setFromUnitVectors(z, new Vector3(...support.target.axis))
      if (support.kind === 'roller') mesh.quaternion.setFromUnitVectors(up, new Vector3(...targetAxis3D(support.target, support.axis)))
    }
  }
}
