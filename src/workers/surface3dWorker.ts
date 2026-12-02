/// <reference lib="webworker" />

import { creaseGeometry3D } from '../solver3d/surface3d'
import { CadTriangleBudgetError, prepareCadSurface3D, prepareSurface3D } from '../solver3d/marchingCubes'
import { elementSurface3D } from '../solver3d/mesh3d'
import { createImplicitFieldBuilder } from '../solver3d/implicitSdf'
import { extractImplicitSurface, prepareImplicitExport } from '../solver3d/implicitExport'
import type {
  FemGeometry3D, FemRequest3D, ImplicitExportRequest3D, ImplicitFieldRequest3D, ImplicitWorkerEvent3D, SurfaceEvent3D, SurfaceRequest3D,
} from './protocol3d'

const scope = self as unknown as DedicatedWorkerGlobalScope
const buildImplicitField = createImplicitFieldBuilder()

scope.onmessage = ({ data }: MessageEvent<SurfaceRequest3D | FemRequest3D | ImplicitFieldRequest3D | ImplicitExportRequest3D>) => {
  if ('type' in data && data.type !== 'fem') {
    const send = (event: ImplicitWorkerEvent3D, transfer: Transferable[] = []) => scope.postMessage(event, transfer)
    try {
      if (data.type === 'implicit-field') {
        const field = buildImplicitField(data.input)
        send({ type: data.type, field }, [field.rgba.buffer, ...(field.voidSdf ? [field.voidSdf.buffer] : [])])
      } else if (data.type === 'implicit-mesh') {
        const surface = extractImplicitSurface(data.field, data.settings, data.resolution, data.sectionMax)
        send({ type: data.type, surface }, [surface.vertices.buffer, surface.triangles.buffer])
      } else {
        const result = prepareImplicitExport(data.field, data.settings, data.resolution, data.formats)
        send({ type: data.type, result }, [result.stl, result.obj, result.threeMf].filter(buffer => buffer !== undefined))
      }
    } catch (error) {
      send({ type: 'error', ...(error instanceof CadTriangleBudgetError && { reason: 'triangle-budget' }) })
    }
    return
  }
  if ('type' in data) {
    const { grid, density, threshold, elementType, wireframe, mesh, ghostThreshold } = data
    const fem = elementSurface3D(grid, elementType, density, threshold, wireframe, mesh)
    const ghost = ghostThreshold === undefined ? undefined : elementSurface3D(grid, elementType, density, ghostThreshold, true, mesh, true, fem.edges)
    const transfers = (g: FemGeometry3D) => [g.positions.buffer, g.triangles.buffer, g.edges.buffer, g.faceElements.buffer]
    scope.postMessage({ ...fem, ...(ghost && { ghost }) }, [...transfers(fem), ...(ghost ? transfers(ghost) : [])])
    return
  }
  const { requestId, density, grid, threshold, smoothing, passive, elementType, cad, mesh } = data
  const send = (event: SurfaceEvent3D, transfer: Transferable[] = []) => scope.postMessage(event, transfer)
  try {
    const { surface, valid } = (cad ? prepareCadSurface3D : prepareSurface3D)(density, grid, threshold, smoothing, passive, elementType, mesh)
    const transfer = [surface.vertices.buffer, surface.triangles.buffer]
    if (surface.faceElements) transfer.push(surface.faceElements.buffer)
    if (surface.pinned) transfer.push(surface.pinned.buffer)
    // Organic regions blend at 65°; domain planes and passive faces stay crisp.
    const render = cad && valid.stl ? creaseGeometry3D(surface, 65, { size: [grid.widthMm, grid.heightMm, grid.depthMm] }) : undefined
    if (render) transfer.push(render.positions.buffer, render.normals.buffer)
    send({ type: 'surface', requestId, surface, valid, render }, transfer)
  } catch (error) {
    send({ type: 'error', requestId, ...(error instanceof CadTriangleBudgetError && { reason: 'triangle-budget' }) })
  }
}
