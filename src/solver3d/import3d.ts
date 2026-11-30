import earcut from 'earcut'
import { toMillimeters, type ImportLengthUnit } from '../solver/lengthUnits'
import { triangleNormal, type Surface3D } from './surface3d'

const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i
const cadNumber = (raw: string) => decimal.test(raw) ? Number(raw) : NaN

function mesh(vertices: number[], triangles: number[], unit: ImportLengthUnit): Surface3D {
  if (!triangles.length || triangles.length % 3 || vertices.length % 3
    || vertices.some(value => !Number.isFinite(toMillimeters(value, unit)))
    || triangles.some(index => !Number.isInteger(index) || index < 0 || index >= vertices.length / 3)) {
    throw new RangeError('Invalid or empty triangle mesh')
  }
  return { vertices: Float64Array.from(vertices, value => toMillimeters(value, unit)), triangles: Uint32Array.from(triangles) }
}

export function parseStl3D(data: ArrayBuffer, unit: ImportLengthUnit = 'mm'): Surface3D {
  const view = new DataView(data)
  const vertices: number[] = []
  const count = view.byteLength >= 84 ? view.getUint32(80, true) : 0
  // A binary STL can start with the word "solid". Use its record layout first.
  if (count > 0 && 84 + 50 * count === view.byteLength) {
    for (let start = 84; start < view.byteLength; start += 50) {
      for (let i = 0; i < 9; i++) vertices.push(view.getFloat32(start + 12 + i * 4, true))
    }
  } else {
    const source = new TextDecoder('utf-8', { fatal: true }).decode(data).trim()
    const solids = /^[^\S\r\n]*solid(?:[^\S\r\n]+[^\r\n]*)?\r?\n([\s\S]*?)^[^\S\r\n]*endsolid(?:[^\S\r\n]+[^\r\n]*)?\r?$/gim
    const facets = /\s*facet\s+normal\s+(\S+)\s+(\S+)\s+(\S+)\s+outer\s+loop((?:\s+vertex\s+\S+\s+\S+\s+\S+){3})\s+endloop\s+endfacet/igy
    let end = 0
    for (const solid of source.matchAll(solids)) {
      if (source.slice(end, solid.index).trim()) throw new RangeError('Invalid STL')
      end = solid.index + solid[0].length
      const body = solid[1]
      let offset = 0
      for (;;) {
        facets.lastIndex = offset
        const facet = facets.exec(body)
        if (!facet) {
          if (body.slice(offset).trim()) throw new RangeError('Invalid STL facet')
          break
        }
        if (!facet.slice(1, 4).every(value => Number.isFinite(cadNumber(value)))) throw new RangeError('Invalid STL normal')
        const fields = facet[4].trim().split(/\s+/)
        for (let i = 0; i < fields.length; i += 4) {
          vertices.push(cadNumber(fields[i + 1]), cadNumber(fields[i + 2]), cadNumber(fields[i + 3]))
        }
        offset = facets.lastIndex
      }
    }
    if (source.slice(end).trim()) throw new RangeError('Invalid STL')
  }
  return mesh(vertices, Array.from({ length: vertices.length / 3 }, (_, i) => i), unit)
}

export function parseObj3D(source: string, unit: ImportLengthUnit = 'mm'): Surface3D {
  const vertices: number[] = [], triangles: number[] = []
  for (const line of source.replace(/\\\r?\n/g, ' ').split(/\r?\n/)) {
    const [kind, ...values] = line.split('#', 1)[0].trim().split(/\s+/)
    if (kind === 'v') {
      if (values.length < 3) throw new RangeError('Incomplete OBJ vertex')
      const coordinates = values.slice(0, 3).map(cadNumber)
      if (!coordinates.every(Number.isFinite)) throw new RangeError('Invalid OBJ vertex')
      vertices.push(...coordinates)
    }
    if (kind !== 'f') continue
    const face = values.map(value => {
      if (!/^[+-]?\d+(?:\/[+-]?\d+|\/\/[+-]?\d+|\/[+-]?\d+\/[+-]?\d+)?$/.test(value)) {
        throw new RangeError('Invalid OBJ face reference')
      }
      const raw = Number(value.split('/', 1)[0])
      const index = raw < 0 ? vertices.length / 3 + raw : raw - 1
      if (!Number.isInteger(index) || index < 0 || 3 * index >= vertices.length) throw new RangeError('Invalid OBJ index')
      return index
    })
    if (face.length < 3) throw new RangeError('Incomplete OBJ face')
    if (face.length === 3) {
      triangles.push(...face)
      continue
    }
    const normal = [0, 0, 0]
    for (let i = 1; i < face.length - 1; i++) {
      triangleNormal(vertices, face[0], face[i], face[i + 1]).forEach((value, axis) => { normal[axis] += value })
    }
    const drop = normal.map(Math.abs).indexOf(Math.max(...normal.map(Math.abs)))
    if (!normal[drop]) throw new RangeError('Degenerate OBJ polygon')
    const axes = [(drop + 1) % 3, (drop + 2) % 3]
    const projected = face.flatMap(index => axes.map(axis => vertices[3 * index + axis]))
    const indices = earcut(projected)
    if (!indices.length) throw new RangeError('Invalid OBJ polygon')
    for (let i = 0; i < indices.length; i += 3) {
      const a = face[indices[i]], b = face[indices[i + 1]], c = face[indices[i + 2]]
      triangles.push(a, ...(normal[drop] > 0 ? [b, c] : [c, b]))
    }
  }
  return mesh(vertices, triangles, unit)
}

async function loadStepImporter() {
  const { default: createOcct } = await import('occt-import-js')
  const quiet = { print: () => {}, printErr: () => {} }
  if (typeof process !== 'undefined' && process.versions?.node) return createOcct(quiet)
  const { default: url } = await import('occt-import-js/dist/occt-import-js.wasm?url')
  // Supplying the bytes also supports browsers that cannot stream WASM in a module worker.
  const response = await fetch(url)
  if (!response.ok) throw new Error('Could not load the STEP importer')
  return createOcct({ ...quiet, locateFile: () => url, wasmBinary: await response.arrayBuffer() })
}

let stepImporter: ReturnType<typeof loadStepImporter> | undefined

export async function parseStep3D(data: ArrayBuffer): Promise<Surface3D> {
  const prefix = new TextDecoder().decode(data.slice(0, 256)).trimStart()
  if (!prefix.startsWith('ISO-10303-21;')) throw new RangeError('Invalid STEP header')
  stepImporter ??= loadStepImporter().catch(error => {
    stepImporter = undefined
    throw error
  })
  const importer = await stepImporter
  const result = importer.ReadStepFile(new Uint8Array(data), {
    linearUnit: 'millimeter', linearDeflectionType: 'bounding_box_ratio', linearDeflection: 0.0001, angularDeflection: 0.12,
  })
  if (!result.success || !result.meshes?.length) throw new RangeError('Invalid or empty STEP model')
  const vertices: number[] = [], triangles: number[] = []
  const faces: number[] = []
  let faceId = 0
  for (const part of result.meshes) {
    const offset = vertices.length / 3
    const positions = part.attributes.position.array, indices = part.index.array
    if (positions.length % 3 || indices.length % 3) throw new RangeError('Invalid STEP tessellation')
    const groups = new Int32Array(indices.length / 3).fill(-1)
    for (const { first, last } of part.brep_faces ?? []) {
      if (Number.isInteger(first) && Number.isInteger(last) && first >= 0 && last >= first && last < groups.length) {
        groups.fill(faceId, first, last + 1)
      }
      faceId++
    }
    for (const face of groups) faces.push(face)
    for (const value of positions) vertices.push(value)
    for (const index of indices) {
      if (!Number.isInteger(index) || index < 0 || index >= positions.length / 3) throw new RangeError('Invalid STEP triangle')
      triangles.push(offset + index)
    }
  }
  return { ...mesh(vertices, triangles, 'mm'), brepFaces: Int32Array.from(faces) }
}

export async function importModel3D(name: string, data: ArrayBuffer, unit: ImportLengthUnit = 'mm') {
  switch (name.split('.').at(-1)?.toLowerCase()) {
    case 'stl': return parseStl3D(data, unit)
    case 'obj': return parseObj3D(new TextDecoder().decode(data), unit)
    case 'step':
    case 'stp': return parseStep3D(data)
    default: throw new RangeError('Unsupported 3D file format')
  }
}
