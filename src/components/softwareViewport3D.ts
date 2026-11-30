import {
  BackSide, Color, FrontSide, InstancedMesh, Line, LineSegments, Matrix4, Mesh, Vector3, Vector4,
  type BufferGeometry, type Material, type PerspectiveCamera, type Plane, type Scene,
} from 'three'

type Projected = { x: number; y: number; depth: number }
type DrawItem = { points: Projected[]; color: string; depth: number; line?: boolean; opacity: number; order: number }
type ColoredMaterial = Material & { color?: Color; vertexColors?: boolean; clippingPlanes?: Plane[] | null }

/** Canvas raster fallback for browsers which cannot create a WebGL2 context. */
export function createSoftwareViewport3D(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const context = ctx
  const viewProjection = new Matrix4(), instance = new Matrix4(), model = new Matrix4()
  const clip = new Vector4(), shade = new Color(), tint = new Color()
  const normal = new Vector3(), edge = new Vector3()
  const light = new Vector3(0.55, 0.85, 0.65).normalize()

  function project(point: Vector3): Projected {
    clip.set(point.x, point.y, point.z, 1).applyMatrix4(viewProjection)
    return { x: (1 + clip.x / clip.w) * canvas.width / 2, y: (1 - clip.y / clip.w) * canvas.height / 2, depth: clip.w }
  }

  function clipPolygon(points: Vector3[], distance: (point: Vector3) => number) {
    const output: Vector3[] = []
    let a = points[points.length - 1], da = distance(a)
    for (const b of points) {
      const db = distance(b)
      if ((da < 0) !== (db < 0)) output.push(a.clone().lerp(b, da / (da - db)))
      if (db >= 0) output.push(b)
      a = b
      da = db
    }
    return output
  }

  return {
    resize(w: number, h: number) { canvas.width = w; canvas.height = h },
    render(scene: Scene, camera: PerspectiveCamera) {
      scene.updateMatrixWorld()
      camera.updateMatrixWorld()
      viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
      context.globalAlpha = 1
      context.fillStyle = scene.background instanceof Color ? scene.background.getStyle() : '#141d27'
      context.fillRect(0, 0, canvas.width, canvas.height)
      const draw: DrawItem[] = []
      const forward = camera.getWorldDirection(new Vector3())
      const near = (point: Vector3) => forward.dot(point) - forward.dot(camera.position) - camera.near
      const color = new Color()

      function mesh(geometry: BufferGeometry, material: ColoredMaterial, matrix: Matrix4, base: Color, order: number) {
        const position = geometry.getAttribute('position'), index = geometry.index
        if (!position || !material.visible) return
        const colors = material.vertexColors && geometry.getAttribute('color')
        const points = Array.from({ length: position.count }, (_, i) => new Vector3().fromBufferAttribute(position, i).applyMatrix4(matrix))
        const projected = points.map(project)
        const section = material.clippingPlanes ?? []
        const limit = index?.count ?? position.count
        for (let i = 0; i < limit; i += 3) {
          const ia = index ? index.getX(i) : i, ib = index ? index.getX(i + 1) : i + 1, ic = index ? index.getX(i + 2) : i + 2
          const a = points[ia], b = points[ib], c = points[ic]
          normal.subVectors(b, a).cross(edge.subVectors(c, a))
          const facing = normal.dot(edge.subVectors(camera.position, a)) > 0
          if ((material.side === FrontSide && !facing) || (material.side === BackSide && facing)) continue
          let polygon = [a, b, c]
          if (section.length) {
            for (const plane of section) {
              polygon = clipPolygon(polygon, point => plane.distanceToPoint(point))
              if (!polygon.length) break
            }
          }
          if (polygon.length && polygon.some(point => near(point) < 0)) polygon = clipPolygon(polygon, near)
          if (polygon.length < 3) continue
          const screen = polygon[0] === a && polygon[1] === b && polygon[2] === c && polygon.length === 3
            ? [projected[ia], projected[ib], projected[ic]] : polygon.map(project)
          shade.copy(base)
          if (colors) {
            tint.setRGB((colors.getX(ia) + colors.getX(ib) + colors.getX(ic)) / 3,
              (colors.getY(ia) + colors.getY(ib) + colors.getY(ic)) / 3,
              (colors.getZ(ia) + colors.getZ(ib) + colors.getZ(ic)) / 3)
            shade.multiply(tint)
          }
          const brightness = Math.max(0, normal.normalize().dot(light) * (facing ? 1 : -1))
          shade.multiplyScalar(0.32 + 0.82 * brightness)
          draw.push({ points: screen, color: shade.getStyle(), depth: (screen[0].depth + screen[1].depth + screen[2].depth) / 3,
            opacity: material.opacity, order })
        }
      }

      scene.traverseVisible(object => {
        if (!(object instanceof Mesh || object instanceof Line) || Array.isArray(object.material)) return
        const material: ColoredMaterial = object.material
        const order = material.depthTest ? 0 : object.renderOrder
        color.copy(material.color ?? tint.set(0x8ba0af))
        if (object instanceof InstancedMesh) {
          for (let i = 0; i < object.count; i++) {
            object.getMatrixAt(i, instance)
            model.multiplyMatrices(object.matrixWorld, instance)
            if (object.instanceColor) object.getColorAt(i, color)
            mesh(object.geometry, material, model, color, order)
          }
        } else if (object instanceof Mesh) {
          mesh(object.geometry, material, object.matrixWorld, color, order)
        } else {
          const position = object.geometry.getAttribute('position'), index = object.geometry.index
          const point = new Vector3()
          for (let i = 1; i < (index?.count ?? position.count); i += object instanceof LineSegments ? 2 : 1) {
            const a = project(point.fromBufferAttribute(position, index ? index.getX(i - 1) : i - 1).applyMatrix4(object.matrixWorld))
            const b = project(point.fromBufferAttribute(position, index ? index.getX(i) : i).applyMatrix4(object.matrixWorld))
            if (Math.min(a.depth, b.depth) <= camera.near) continue
            draw.push({ points: [a, b], color: color.getStyle(), depth: (a.depth + b.depth) / 2, line: true, opacity: material.opacity, order })
          }
        }
      })
      draw.sort((a, b) => a.order - b.order || b.depth - a.depth)
      for (const item of draw) {
        const [first, ...rest] = item.points
        context.globalAlpha = item.opacity
        context.beginPath()
        context.moveTo(first.x, first.y)
        for (const point of rest) context.lineTo(point.x, point.y)
        if (item.line) {
          context.strokeStyle = item.color
          context.stroke()
        } else {
          context.closePath()
          context.fillStyle = item.color
          context.fill()
        }
      }
    },
  }
}
