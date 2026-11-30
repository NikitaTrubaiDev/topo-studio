import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { ContourLoop, Point2 } from '../../solver/contour'
import { exportStl } from '../../solver/export'
import { fromMillimeters, lengthUnits, toMillimeters } from '../../solver/lengthUnits'
import { export3mf3D, exportObj3D, isWatertight } from '../export3d'
import { importModel3D, parseObj3D, parseStep3D, parseStl3D } from '../import3d'
import { adaptiveResolutions3D, resolutions3D } from '../presets3d'
import type { Surface3D } from '../surface3d'
import { cellSize, elementCount, elementIndex, type Grid3D } from '../types3d'
import { GridBudgetError, prepareMesh3D, proportionalGrid3D, voxelize3D } from '../voxelize3d'

const ring = (points: Point2[], hole = false): ContourLoop => ({ points, hole, parent: hole ? 0 : -1 })
const square: Point2[] = [[0, 0], [8, 0], [8, 8], [0, 8]]
const bracket: Point2[] = [[0, 0], [8, 0], [8, 3], [3, 3], [3, 8], [0, 8]]
const hole: Point2[] = [[2, 2], [2, 6], [6, 6], [6, 2]]
const grid2d = { nelx: 8, nely: 8, cellSizeMm: 10 }
const tier = resolutions3D[0]

function extrude(profile: Point2[], withHole = false) {
  const loops = [ring(profile), ...(withHole ? [ring(hole, true)] : [])]
  return exportStl(loops, grid2d, 20).data
}

function keepAt({ grid, passiveVoid }: ReturnType<typeof voxelize3D>, x: number, y: number, z: number) {
  const [hx, hy, hz] = cellSize(grid)
  return !passiveVoid[elementIndex(grid, Math.floor(x / hx), Math.floor(y / hy), Math.floor(z / hz))]
}

function stlText(mesh: Surface3D, offset = 0) {
  const lines = ['solid topostudio']
  for (let face = 0; face < mesh.triangles.length; face += 3) {
    lines.push('facet normal 0 0 0', 'outer loop')
    for (let i = 0; i < 3; i++) {
      const start = 3 * mesh.triangles[face + i]
      lines.push('vertex ' + Array.from(mesh.vertices.slice(start, start + 3), v => (v + offset) / 10).join(' '))
    }
    lines.push('endloop', 'endfacet')
  }
  return new TextEncoder().encode([...lines, 'endsolid topostudio'].join('\r\n')).buffer
}

describe('3D CAD import and voxelization', () => {
  it('uses the binary layout even if the STL header starts with solid', () => {
    const data = extrude(square)
    new Uint8Array(data).set(new TextEncoder().encode('solid binary'))
    const mesh = parseStl3D(data)
    const result = voxelize3D(mesh, tier)
    expect(result.grid).toMatchObject({ widthMm: 80, heightMm: 80, depthMm: 20 })
    expect(result.passiveVoid.every(value => !value)).toBe(true)
  })

  it('imports a translated ASCII STL in centimetres and preserves an L-shaped recess', () => {
    const ascii = stlText(parseStl3D(extrude(bracket)), 120)
    const result = voxelize3D(parseStl3D(ascii, 'cm'), tier)
    expect(result.grid).toMatchObject({ widthMm: 80, heightMm: 80, depthMm: 20 })
    expect(keepAt(result, 10, 70, 10)).toBe(true)
    expect(keepAt(result, 70, 10, 10)).toBe(true)
    expect(keepAt(result, 70, 70, 10)).toBe(false)
  })

  it('round-trips an OBJ and keeps a through-hole open from either side', () => {
    const mesh = prepareMesh3D(parseStl3D(extrude(square, true)))
    const result = voxelize3D(parseObj3D(exportObj3D(mesh)), tier)
    expect(result.grid).toMatchObject({ widthMm: 80, heightMm: 80, depthMm: 20 })
    for (const z of [1, 10, 19]) {
      expect(keepAt(result, 40, 40, z)).toBe(false)
      expect(keepAt(result, 9, 40, z)).toBe(true)
    }
  })

  it('triangulates concave OBJ polygons and supports negative indices and inches', () => {
    const mesh = parseObj3D('v 0 0 0\nv 2 0 0\nv 1 1 0\nv 2 2 0\nv 0 2 0\nf -5 -4 -3 -2 -1', 'in')
    expect(mesh.vertices[3]).toBe(50.8)
    expect(mesh.triangles.length).toBe(9)
  })

  it('combines keep-in and keep-out shells in the original coordinates', () => {
    const source = parseStl3D(extrude(square))
    const mask = parseStl3D(extrude([[0, 0], [4, 0], [4, 8], [0, 8]]))
    source.vertices = source.vertices.map((value, i) => value + [75, -100, 145][i % 3])
    mask.vertices = mask.vertices.map((value, i) => value + [95, -100, 145][i % 3])
    const kept = voxelize3D(source, tier, false, { mesh: mask, mode: 'inside' })
    const removed = voxelize3D(source, tier, false, { mesh: mask, mode: 'outside' })
    expect(keepAt(kept, 10, 40, 10)).toBe(false)
    expect(keepAt(kept, 35, 40, 10)).toBe(true)
    expect(keepAt(kept, 70, 40, 10)).toBe(false)
    expect(Array.from(kept.passiveVoid)).toEqual(Array.from(removed.passiveVoid, bit => 1 - bit))
  })

  it('fails cleanly for corrupt STL or STEP and open OBJ geometry', async () => {
    expect(() => parseStl3D(new ArrayBuffer(84))).toThrow()
    expect(() => voxelize3D(parseObj3D('v 0 0 0\nv 1 0 0\nv 0 1 1\nf 1 2 3'), tier)).toThrow('not closed')
    await expect(parseStep3D(new TextEncoder().encode('broken STEP').buffer)).rejects.toThrow('STEP')
    await expect(parseStep3D(new TextEncoder().encode('ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;').buffer))
      .rejects.toThrow('STEP')
  })

  it('rejects misplaced STL delimiters and malformed OBJ numbers or indices', () => {
    const text = new TextDecoder().decode(stlText(parseStl3D(extrude(square))))
    const encode = (source: string) => new TextEncoder().encode(source).buffer
    expect(() => parseStl3D(encode(text.replace('solid topostudio', 'solid endsolid')))).not.toThrow()
    expect(() => parseStl3D(encode(text.replace(/\r\nendsolid topostudio$/, '').replace('solid topostudio', 'solid endsolid'))))
      .toThrow()
    expect(() => parseStl3D(encode(text + '\nfacet normal 0 0 0'))).toThrow()
    expect(parseStl3D(encode(text + '\n' + text)).triangles.length).toBe(2 * parseStl3D(encode(text)).triangles.length)
    expect(() => parseObj3D('v 0x0 0 0\nv 1 0 0\nv 1 2 0\nf 1 2 3')).toThrow('vertex')
    expect(() => parseObj3D('v 0 0 0\nv 1 0 0\nv 1 2 0\nf 1 2 3/')).toThrow('face reference')
  })

  it('excludes detached zero-area CAD facets from the physical grid bounds', () => {
    const mesh = parseStl3D(extrude(square))
    const a = mesh.vertices.length / 3
    const vertices = new Float64Array(mesh.vertices.length + 9)
    vertices.set(mesh.vertices)
    vertices.set([1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15, 1e15], mesh.vertices.length)
    const triangles = Uint32Array.from([...mesh.triangles, a, a + 1, a + 2])
    const result = voxelize3D({ vertices, triangles }, tier)
    expect(result.grid).toMatchObject({ widthMm: 80, heightMm: 80, depthMm: 20 })
    expect(result.passiveVoid.every(value => !value)).toBe(true)
  })

  it('loads the real NX STEP cube distributed with occt-import-js in millimetres', async () => {
    const require = createRequire(import.meta.url)
    const directory = require.resolve('occt-import-js/package.json')
    const bytes = await readFile(join(directory, '..', 'test/testfiles/simple-basic-cube/cube.stp'))
    const mesh = prepareMesh3D(await importModel3D('sample.STP', Uint8Array.from(bytes).buffer, 'in'))
    expect(mesh.vertices.length).toBe(8 * 3)
    expect(mesh.triangles.length).toBe(12 * 3)
    expect(isWatertight(mesh)).toBe(true)
    const result = voxelize3D(mesh, tier)
    expect(result.grid.widthMm).toBeCloseTo(300, 9)
    expect(result.grid.heightMm).toBeCloseTo(300, 9)
    expect(result.grid.depthMm).toBeCloseTo(300, 9)
    expect(result.passiveVoid.every(value => value === 0)).toBe(true)
  })

  it.each(['mm', 'm', 'in'])('honors embedded %s units in STEP even when a mesh file unit is selected', async unit => {
    const require = createRequire(import.meta.url)
    const directory = require.resolve('occt-import-js/package.json')
    const bytes = await readFile(join(directory, '..', `test/testfiles/cube-units/cube-${unit}.step`))
    const { grid } = voxelize3D(await importModel3D(`cube-${unit}.step`, Uint8Array.from(bytes).buffer, 'cm'), tier)
    for (const span of [grid.widthMm, grid.heightMm, grid.depthMm]) expect(span).toBeCloseTo(1000, 9)
  })

  it('reports an impossible element budget before allocating the mask', () => {
    expect(proportionalGrid3D({ widthMm: 10000, heightMm: 10000, depthMm: 1 }, tier)).toBeUndefined()
    const thin = parseStl3D(extrude(square))
    thin.vertices = thin.vertices.map((value, i) => i % 3 === 2 ? value / 2 : value)
    expect(() => voxelize3D(thin, [1, 1, 1])).toThrow(GridBudgetError)
  })
})

function unzipStored(zip: ArrayBuffer) {
  const view = new DataView(zip), bytes = new Uint8Array(zip), decoder = new TextDecoder()
  const u16 = (offset: number) => view.getUint16(offset, true)
  const u32 = (offset: number) => view.getUint32(offset, true)
  const end = zip.byteLength - 22
  expect(u32(0)).toBe(0x04034b50)
  expect(u32(end)).toBe(0x06054b50)
  expect(u16(end + 10)).toBe(3)
  let entry = u32(end + 16)
  const files = new Map<string, string>()
  for (let i = 0; i < 3; i++) {
    expect(u32(entry)).toBe(0x02014b50)
    const local = u32(entry + 42)
    expect(u32(local)).toBe(0x04034b50)
    expect(u16(local + 8)).toBe(0)
    const nameSize = u16(local + 26)
    const size = u32(local + 18)
    expect(size).toBe(u32(entry + 20))
    const name = decoder.decode(bytes.subarray(local + 30, local + 30 + nameSize))
    expect(decoder.decode(bytes.subarray(entry + 46, entry + 46 + nameSize))).toBe(name)
    const data = bytes.subarray(local + 30 + nameSize, local + 30 + nameSize + size)
    let crc = ~0
    for (const byte of data) for (let bit = 0; bit < 8; bit++) {
      const carry = ((crc ^ (byte >>> bit)) & 1) !== 0
      crc = (crc >>> 1) ^ (carry ? 0xedb88320 : 0)
    }
    expect(u32(local + 14)).toBe(~crc >>> 0)
    expect(u32(entry + 16)).toBe(~crc >>> 0)
    files.set(name, decoder.decode(data))
    entry += 46 + u16(entry + 28) + u16(entry + 30) + u16(entry + 32)
  }
  expect(entry).toBe(end)
  return files
}

it('exports 3MF with valid ZIP directory and checksums, millimetres and exact watertight geometry', () => {
  const mesh = prepareMesh3D(parseStl3D(extrude(square, true)))
  mesh.vertices = mesh.vertices.map((value, i) => value + [0.123456789012345, 0, 0][i % 3])
  const entries = unzipStored(export3mf3D(mesh))
  expect([...entries.keys()]).toEqual(['[Content_Types].xml', '_rels/.rels', '3D/3dmodel.model'])
  expect(entries.get('[Content_Types].xml')).toContain('application/vnd.ms-package.3dmanufacturing-3dmodel+xml')
  expect(entries.get('_rels/.rels')).toContain('Target="/3D/3dmodel.model"')
  const model = entries.get('3D/3dmodel.model')!
  expect(model).toContain('unit="millimeter"')
  expect(model).toContain('<build><item objectid="1"/></build>')
  const vertices = Float64Array.from(Array.from(model.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"/g)).flatMap(match => match.slice(1).map(Number)))
  const triangles = Uint32Array.from(Array.from(model.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"/g)).flatMap(match => match.slice(1).map(Number)))
  expect(vertices).toEqual(mesh.vertices)
  expect(triangles).toEqual(mesh.triangles)
  expect(isWatertight({ vertices, triangles })).toBe(true)
  expect(() => export3mf3D({ vertices, triangles: triangles.subarray(3) })).toThrow(RangeError)
})

it.each([[1000, 100, 80], [1200, 100, 80], [5000, 500, 400]])('fits %i × %i × %i mm into each quality budget', (widthMm, heightMm, depthMm) => {
  for (const [tiers, adaptive] of [[resolutions3D, false], [adaptiveResolutions3D, true]] as const) {
    for (const tier of tiers) {
      const grid: Grid3D = proportionalGrid3D({ widthMm, heightMm, depthMm }, tier, adaptive)!
      const pitch = cellSize(grid)
      expect(Math.max(...pitch) / Math.min(...pitch)).toBeLessThanOrEqual(4)
      expect(elementCount(grid)).toBeLessThanOrEqual(tier[0] * tier[1] * tier[2])
      expect(grid.nelx).toBeGreaterThan(grid.nely)
    }
  }
})

it('round-trips mm, cm and m at the real-world dimension bounds', () => {
  expect(lengthUnits.map(unit => fromMillimeters(10_000, unit))).toEqual([10_000, 1000, 10])
  expect(lengthUnits.map(unit => fromMillimeters(1, unit))).toEqual([1, 0.1, 0.001])
  for (const unit of lengthUnits) {
    expect(toMillimeters(fromMillimeters(1234.5, unit), unit)).toBeCloseTo(1234.5, 12)
  }
})
