import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { ContourLoop, Point2 } from '../../solver/contour'
import { exportStl } from '../../solver/export'
import { fromMillimeters, lengthUnits, toMillimeters } from '../../solver/lengthUnits'
import { export3mf3D, exportObj3D, isWatertight } from '../export3d'
import { importModel3D, parseObj3D, parseStep3D, parseStl3D } from '../import3d'
import { adaptiveResolutions3D, resolutions3D, studioResolutions3D } from '../presets3d'
import type { Surface3D } from '../surface3d'
import { cellSize, elementCount, elementIndex, maxCellAspectRatio3D, type Grid3D } from '../types3d'
import { GridBudgetError, prepareMesh3D, proportionalGrid3D, proportionalGridCandidates3D, voxelize3D } from '../voxelize3d'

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

const presetGrid = (size: Parameters<typeof proportionalGridCandidates3D>[0], tier: Parameters<typeof proportionalGridCandidates3D>[1], adaptive = false) =>
  proportionalGridCandidates3D(size, tier, adaptive)?.candidates[0]

it('prefers multigrid-friendly multiples for preset proportional 3D grids', () => {
  const structuredTiers = [...resolutions3D, studioResolutions3D.generic] as const
  for (const [widthMm, heightMm, depthMm] of [[120, 60, 120], [1000, 100, 80], [200, 200, 5], [300, 300, 300]] as const) {
    let previous = 0
    for (const [index, tier] of structuredTiers.entries()) {
      const grid = presetGrid({ widthMm, heightMm, depthMm }, tier)!
      const counts = [grid.nelx, grid.nely, grid.nelz]
      const pitch = cellSize(grid)
      expect(elementCount(grid)).toBeLessThanOrEqual(tier[0] * tier[1] * tier[2])
      expect(Math.max(...pitch) / Math.min(...pitch)).toBeLessThanOrEqual(maxCellAspectRatio3D)
      expect(elementCount(grid)).toBeGreaterThan(previous)
      previous = elementCount(grid)
      if (index >= 3) {
        const expectedMultiple = depthMm === 5 && index === 3 ? 4 : 8
        for (const n of counts) expect(n % expectedMultiple).toBe(0)
      }
    }
    for (const tier of adaptiveResolutions3D) {
      const grid = presetGrid({ widthMm, heightMm, depthMm }, tier, true)
      if (!grid) continue
      for (const n of [grid.nelx, grid.nely, grid.nelz]) expect(n % 2).toBe(0)
    }
  }
  const sheet = presetGrid({ widthMm: 200, heightMm: 200, depthMm: 2 }, resolutions3D[0])!
  expect(sheet.nelz).toBe(1)
  expect(elementCount(sheet)).toBeLessThanOrEqual(resolutions3D[0][0] * resolutions3D[0][1] * resolutions3D[0][2])
})

type Box3D = readonly [number, number, number, number, number, number]

/** Closed mesh from solid boxes plus enclosed pockets (inverted boxes nested in a solid box). */
function boxesMesh(solids: readonly Box3D[], pockets: readonly Box3D[] = []): Surface3D {
  const vertices: number[] = [], triangles: number[] = []
  for (const [index, [x0, y0, z0, x1, y1, z1]] of [...solids, ...pockets].entries()) {
    const invert = index >= solids.length, offset = vertices.length / 3
    vertices.push(x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1)
    for (const [a, b, c] of [
      [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
      [2, 3, 7], [2, 7, 6], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ]) triangles.push(...(invert ? [a, c, b] : [a, b, c]).map(i => i + offset))
  }
  return { vertices: Float64Array.from(vertices), triangles: Uint32Array.from(triangles) }
}

function hollowBox(width: number, height: number, depth: number, wall: number | readonly number[]) {
  const [xNeg, yNeg, zNeg, xPos, yPos, zPos] = typeof wall === 'number' ? Array(6).fill(wall) : wall
  return {
    solids: [[0, 0, 0, width, height, depth]] as Box3D[],
    pockets: [[xNeg, yNeg, zNeg, width - xPos, height - yPos, depth - zPos]] as Box3D[],
  }
}

const inBox = ([x0, y0, z0, x1, y1, z1]: Box3D, x: number, y: number, z: number) =>
  x > x0 && x < x1 && y > y0 && y < y1 && z > z0 && z < z1

/** Grid counts produced by the pre-Phase-18.5 (HEAD d2974ba) CAD selector, keyed by tier then model size. */
const headCadGrids: Record<string, Record<string, readonly [number, number, number]>> = {
  '32x16x16': { '120x60x120': [25, 13, 25], '1000x100x80': [102, 10, 8] },
  '48x24x16': { '120x60x120': [33, 16, 33], '1000x100x80': [131, 13, 10] },
}

/** Independent reference: the fixed HEAD grid sampled at cell centres (meshes start at the origin).
 * Centres lying exactly on a face plane are ambiguous for ray parity and marked 2 (not compared). */
function referenceVoxels(solids: readonly Box3D[], pockets: readonly Box3D[], voxelTier: readonly [number, number, number],
  keepOut?: Box3D) {
  const max = [0, 1, 2].map(axis => Math.max(...solids.map(box => box[axis + 3])))
  const [nelx, nely, nelz] = headCadGrids[voxelTier.join('x')][max.join('x')]
  const grid: Grid3D = { widthMm: max[0], heightMm: max[1], depthMm: max[2], nelx, nely, nelz }
  const [hx, hy, hz] = cellSize(grid)
  const passiveVoid = new Uint8Array(elementCount(grid))
  for (let z = 0; z < grid.nelz; z++) for (let y = 0; y < grid.nely; y++) for (let x = 0; x < grid.nelx; x++) {
    const [px, py, pz] = [(x + 0.5) * hx, (y + 0.5) * hy, (z + 0.5) * hz]
    const solid = solids.some(box => inBox(box, px, py, pz)) && !pockets.some(box => inBox(box, px, py, pz))
      && !(keepOut && inBox(keepOut, px, py, pz))
    const tie = [...solids, ...pockets, ...(keepOut ? [keepOut] : [])]
      .some(box => box.some((face, k) => Math.abs([px, py, pz][k % 3] - face) < 1e-9))
    passiveVoid[elementIndex(grid, x, y, z)] = tie ? 2 : Number(!solid)
  }
  return { grid, passiveVoid }
}

const solidCount = (passiveVoid: ArrayLike<number>) => Array.from(passiveVoid).reduce((sum, empty) => sum + (1 - empty), 0)

describe('CAD import keeps the baseline (multiple = 1) proportional grid', () => {
  it('resolves 2.45 mm shell walls in every unit, as before Phase 18.5', () => {
    const thin = hollowBox(120, 60, 120, 2.45)
    const thinBox = boxesMesh(thin.solids, thin.pockets)
    const scale = { mm: 1, m: 1000, in: 25.4 } as const
    for (const unit of ['mm', 'm', 'in'] as const) {
      const lines = ['solid thin']
      for (let i = 0; i < thinBox.triangles.length; i += 3) {
        lines.push('facet normal 0 0 0', 'outer loop')
        for (let k = 0; k < 3; k++) {
          const start = 3 * thinBox.triangles[i + k]
          lines.push('vertex ' + Array.from(thinBox.vertices.slice(start, start + 3), v => v / scale[unit]).join(' '))
        }
        lines.push('endloop', 'endfacet')
      }
      const stl = new TextEncoder().encode([...lines, 'endsolid thin'].join('\n')).buffer
      const result = voxelize3D(parseStl3D(stl, unit), resolutions3D[0])
      expect([result.grid.nelx, result.grid.nely, result.grid.nelz], unit).toEqual([25, 13, 25])
      expect(solidCount(result.passiveVoid), unit).toBe(2306)
    }
  })

  it.each([
    ['asymmetric 2.45/3 mm', [2.45, 2.45, 2.45, 3, 3, 3]],
    ['single 2.45 mm wall', [2.45, 3, 3, 3, 3, 3]],
    ['uniform 3 mm', [3, 3, 3, 3, 3, 3]],
  ] as const)('keeps all six walls of a %s shell on 25×13×25', (_name, wall) => {
    const shell = hollowBox(120, 60, 120, wall)
    const result = voxelize3D(boxesMesh(shell.solids, shell.pockets), resolutions3D[0])
    expect([result.grid.nelx, result.grid.nely, result.grid.nelz]).toEqual([25, 13, 25])
    expect(solidCount(result.passiveVoid)).toBe(2306)
    for (const [x, y, z] of [[1, 30, 60], [119, 30, 60], [60, 1, 60], [60, 59, 60], [60, 30, 1], [60, 30, 119]] as const) {
      expect(keepAt(result, x, y, z)).toBe(true)
    }
    expect(keepAt(result, 60, 30, 60)).toBe(false)
  })

  it('keeps a 1.1 mm interior rib between two enclosed pockets at Fast', () => {
    const pockets: Box3D[] = [[18, 9, 19, 49.8, 51, 101], [50.9, 9, 19, 100, 51, 101]]
    const result = voxelize3D(boxesMesh([[0, 0, 0, 120, 60, 120]], pockets), resolutions3D[0])
    expect([result.grid.nelx, result.grid.nely, result.grid.nelz]).toEqual([25, 13, 25])
    const rib = (y: number, z: number) => keepAt(result, 50.4, y, z)
    for (const [y, z] of [[12, 24], [30, 60], [48, 96]] as const) expect(rib(y, z)).toBe(true)
    expect(keepAt(result, 30, 30, 60)).toBe(false)
    expect(keepAt(result, 75, 30, 60)).toBe(false)
  })

  it('keeps the 1.1 mm void plane between two separate boxes and a keep-out slab at Fast', () => {
    const twoBoxes = voxelize3D(boxesMesh([[0, 0, 0, 49.8, 60, 120], [50.9, 0, 0, 120, 60, 120]]), resolutions3D[0])
    const block = boxesMesh([[0, 0, 0, 120, 60, 120]])
    const keepOut = voxelize3D(block, resolutions3D[0], false,
      { mesh: boxesMesh([[49.8, -1, -1, 50.9, 61, 121]]), mode: 'outside' })
    for (const result of [twoBoxes, keepOut]) {
      const { grid, passiveVoid } = result
      expect([grid.nelx, grid.nely, grid.nelz]).toEqual([25, 13, 25])
      const plane = Math.floor(50.4 / cellSize(grid)[0])
      for (let z = 0; z < grid.nelz; z++) for (let y = 0; y < grid.nely; y++) {
        expect(passiveVoid[elementIndex(grid, plane, y, z)]).toBe(1)
      }
      expect(solidCount(passiveVoid)).toBe(24 * 13 * 25)
    }
  })

  it('matches the fixed HEAD grid and cell-centre mask exactly', () => {
    const shell = hollowBox(120, 60, 120, 2.45)
    const asym = hollowBox(120, 60, 120, [2.45, 2.45, 2.45, 3, 3, 3])
    const cases: [string, Box3D[], Box3D[], Box3D?][] = [
      ['solid block', [[0, 0, 0, 120, 60, 120]], []],
      ['thin shell', shell.solids, shell.pockets],
      ['asymmetric shell', asym.solids, asym.pockets],
      ['ribbed pockets', [[0, 0, 0, 120, 60, 120]], [[18, 9, 19, 49.8, 51, 101], [50.9, 9, 19, 100, 51, 101]]],
      ['two boxes', [[0, 0, 0, 49.8, 60, 120], [50.9, 0, 0, 120, 60, 120]], []],
      ['keep-out slab', [[0, 0, 0, 120, 60, 120]], [], [49.8, -1, -1, 50.9, 61, 121]],
      ['long beam', [[0, 0, 0, 1000, 100, 80]], [[10, 10, 10, 990, 90, 70]]],
    ]
    for (const voxelTier of [resolutions3D[0], resolutions3D[1]]) {
      for (const [name, solids, pockets, keepOut] of cases) {
        const result = voxelize3D(boxesMesh(solids, pockets), voxelTier, false,
          keepOut && { mesh: boxesMesh([keepOut]), mode: 'outside' })
        const expected = referenceVoxels(solids, pockets, voxelTier, keepOut)
        expect(result.grid, name).toEqual(expected.grid)
        expect(Array.from(result.passiveVoid, (v, i) => expected.passiveVoid[i] === 2 ? 2 : v), name)
          .toEqual(Array.from(expected.passiveVoid))
        expect(expected.passiveVoid.filter(v => v === 2).length, name).toBeLessThan(0.05 * expected.passiveVoid.length)
      }
    }
  })
})

it('round-trips mm, cm and m at the real-world dimension bounds', () => {
  expect(lengthUnits.map(unit => fromMillimeters(10_000, unit))).toEqual([10_000, 1000, 10])
  expect(lengthUnits.map(unit => fromMillimeters(1, unit))).toEqual([1, 0.1, 0.001])
  for (const unit of lengthUnits) {
    expect(toMillimeters(fromMillimeters(1234.5, unit), unit)).toBeCloseTo(1234.5, 12)
  }
})
