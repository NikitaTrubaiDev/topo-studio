/// <reference lib="webworker" />

import { importModel3D } from '../solver3d/import3d'
import type { ImportLengthUnit } from '../solver/lengthUnits'
import type { Surface3D } from '../solver3d/surface3d'
import { GridBudgetError, prepareMesh3D, voxelizePrepared3D, type GridTier3D, type MaskMode3D } from '../solver3d/voxelize3d'

export type NamedMesh = { name: string; mesh: Surface3D }
type MeshSource = NamedMesh | { name: string; file: File; unit: ImportLengthUnit }
export type ImportRequest3D = {
  source: MeshSource
  mask?: { source: MeshSource; mode: MaskMode3D }
  tier: GridTier3D
  adaptive: boolean
}

export type ImportResult3D = {
  source: NamedMesh
  mask?: { source: NamedMesh; mode: MaskMode3D }
} & ReturnType<typeof voxelizePrepared3D>
export type ImportEvent3D = { type: 'result'; result: ImportResult3D } | { type: 'error'; budget: boolean }

async function read(source: MeshSource): Promise<NamedMesh> {
  if ('mesh' in source) return source
  return { name: source.name, mesh: prepareMesh3D(await importModel3D(source.name, await source.file.arrayBuffer(), source.unit)) }
}

const scope = self as unknown as DedicatedWorkerGlobalScope

scope.onmessage = async ({ data }: MessageEvent<ImportRequest3D>) => {
  const send = (event: ImportEvent3D, transfer: Transferable[] = []) => scope.postMessage(event, transfer)
  try {
    const source = await read(data.source)
    const mask = data.mask && { source: await read(data.mask.source), mode: data.mask.mode }
    const voxel = voxelizePrepared3D(source.mesh, data.tier, data.adaptive, mask && { mesh: mask.source.mesh, mode: mask.mode })
    send({ type: 'result', result: { source, mask, ...voxel } }, [
      source.mesh.vertices.buffer, source.mesh.triangles.buffer, voxel.passiveVoid.buffer,
      ...(source.mesh.brepFaces ? [source.mesh.brepFaces.buffer] : []),
      ...(mask ? [mask.source.mesh.vertices.buffer, mask.source.mesh.triangles.buffer] : []),
      ...(mask?.source.mesh.brepFaces ? [mask.source.mesh.brepFaces.buffer] : []),
    ])
  } catch (error) {
    send({ type: 'error', budget: error instanceof GridBudgetError })
  }
}
