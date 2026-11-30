import { vertexNormals } from './marchingCubes'
import { creaseGeometry3D, triangleNormal, type Surface3D } from './surface3d'
import { storeZip } from './storeZip'
import { isWatertight } from './surfaceValidation3d'

export { isWatertight } from './surfaceValidation3d'

/** Skip validation only for a mesh already checked at binary STL precision. */
export function exportStl3D(mesh: Surface3D, skipValidation = false) {
  if (!skipValidation && !isWatertight(mesh, true)) throw new RangeError('STL requires a watertight surface')
  const vertices = Float32Array.from(mesh.vertices)
  const { triangles } = mesh
  const triangleCount = triangles.length / 3
  const data = new ArrayBuffer(84 + 50 * triangleCount)
  const view = new DataView(data)
  const label = 'TopoStudio 3D | millimetres'
  for (let i = 0; i < label.length; i++) view.setUint8(i, label.charCodeAt(i))
  view.setUint32(80, triangleCount, true)
  for (let i = 0, offset = 84; i < triangles.length; i += 3, offset += 50) {
    const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2]
    const normal = triangleNormal(vertices, a, b, c)
    const length = Math.hypot(...normal)
    for (let d = 0; d < 3; d++) {
      view.setFloat32(offset + d * 4, normal[d] / length, true)
      view.setFloat32(offset + 12 + d * 4, vertices[3 * a + d], true)
      view.setFloat32(offset + 24 + d * 4, vertices[3 * b + d], true)
      view.setFloat32(offset + 36 + d * 4, vertices[3 * c + d], true)
    }
  }
  return data
}

/** Skip validation only for a mesh already checked at OBJ precision. */
export function exportObj3D(mesh: Surface3D, skipValidation = false, creaseDegrees?: number) {
  if (!skipValidation && !isWatertight(mesh)) throw new RangeError('OBJ requires a watertight surface')
  const { vertices, triangles } = mesh
  const separateNormals = creaseDegrees !== undefined
  const normals = separateNormals ? creaseGeometry3D(mesh, creaseDegrees).normals : vertexNormals(mesh)
  const lines = ['# TopoStudio 3D | millimetres', 'o TopoStudio']
  for (let i = 0; i < vertices.length; i += 3) lines.push(`v ${vertices[i]} ${vertices[i + 1]} ${vertices[i + 2]}`)
  for (let i = 0; i < normals.length; i += 3) lines.push(`vn ${normals[i]} ${normals[i + 1]} ${normals[i + 2]}`)
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i] + 1, b = triangles[i + 1] + 1, c = triangles[i + 2] + 1
    lines.push(separateNormals ? `f ${a}//${i + 1} ${b}//${i + 2} ${c}//${i + 3}` : `f ${a}//${a} ${b}//${b} ${c}//${c}`)
  }
  return lines.join('\n') + '\n'
}

/** OBJ and 3MF share an outward, watertight surface at full coordinate precision. */
export function export3mf3D(mesh: Surface3D, skipValidation = false) {
  if (!skipValidation && !isWatertight(mesh)) throw new RangeError('3MF requires a watertight surface')
  const { vertices, triangles } = mesh
  const xml = '<?xml version="1.0" encoding="UTF-8"?>'
  const model = [xml, '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
    '<resources><object id="1" type="model"><mesh><vertices>']
  for (let i = 0; i < vertices.length; i += 3) {
    model.push(`<vertex x="${vertices[i]}" y="${vertices[i + 1]}" z="${vertices[i + 2]}"/>`)
  }
  model.push('</vertices><triangles>')
  for (let i = 0; i < triangles.length; i += 3) {
    model.push(`<triangle v1="${triangles[i]}" v2="${triangles[i + 1]}" v3="${triangles[i + 2]}"/>`)
  }
  model.push('</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
  return storeZip([
    ['[Content_Types].xml', xml + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
      '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'],
    ['_rels/.rels', xml + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
      '<Relationship Target="/3D/3dmodel.model" Id="model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'],
    ['3D/3dmodel.model', model.join('\n')],
  ])
}
