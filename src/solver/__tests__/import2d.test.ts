import { describe, expect, it } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import type { ContourLoop, Point2 } from '../contour'
import { DrawingBudgetError, maxDrawingFileBytes, maxDrawingPoints } from '../drawingLimits'
import { elementStiffness, strainDisplacement } from '../elementQ4'
import { exportDxf, exportStl, exportSvg } from '../export'
import { importDrawing2D, parseDxf2D, parseSvg2D, proportionalGrid2D, rasterizeDrawing2D } from '../import2d'
import { defaultParams } from '../presets'
import { loadProject, projectGrid, saveProject, type Settings } from '../project'

const tier = { nelx: 48, nely: 16 }
const profile = (cx: number, cy: number, w: number, h: number): Point2[] =>
  [[cx, cy], [cx + w, cy], [cx + w, cy + h], [cx, cy + h]]
const drawing = (inside: (string | number)[], units = 4) => [
  0, 'SECTION', 2, 'HEADER', 9, '$INSUNITS', 70, units, 0, 'ENDSEC',
  0, 'SECTION', 2, 'ENTITIES', ...inside, 0, 'ENDSEC', 0, 'EOF',
].join('\r\n')
const line = (a: Point2, b: Point2) => [0, 'LINE', 10, a[0], 20, a[1], 11, b[0], 21, b[1]]
const cell = ({ grid, passiveVoid }: ReturnType<typeof rasterizeDrawing2D>, x: number, y: number) =>
  passiveVoid[Math.floor(y / grid.cellHeightMm) * grid.nelx + Math.floor(x / grid.cellSizeMm)]

describe('DXF import', () => {
  it('joins unordered and reversed LINE chains around CIRCLE holes and converts the drawing units', () => {
    const source = drawing([
      ...line([0, 0], [12, 0]), ...line([0, 6], [12, 6]), ...line([0, 0], [0, 6]), ...line([12, 6], [12, 0]),
      0, 'CIRCLE', 10, 4, 20, 3, 40, 1,
    ], 5)
    const shape = parseDxf2D(source)
    expect(shape).toMatchObject({ widthMm: 120, heightMm: 60 })
    const result = rasterizeDrawing2D(shape, tier)
    expect(cell(result, 10, 30)).toBe(0)
    expect(cell(result, 40, 30)).toBe(1)
    expect(cell(result, 105, 50)).toBe(0)
  })

  it('decodes legacy POLYLINE vertices and chains ARC entities into a closed hole', () => {
    const source = drawing([
      0, 'POLYLINE', 70, 1, ...profile(-50, -10, 120, 80).flatMap(([x, y]) => [0, 'VERTEX', 10, x, 20, y]), 0, 'SEQEND',
      0, 'ARC', 10, 0, 20, 20, 40, 12, 50, 0, 51, 180,
      0, 'ARC', 10, 0, 20, 20, 40, 12, 50, 180, 51, 360,
    ])
    const shape = parseDxf2D(source)
    expect(shape).toMatchObject({ widthMm: 120, heightMm: 80 })
    const result = rasterizeDrawing2D(shape, tier)
    expect(cell(result, 50, 30)).toBe(1)
    expect(cell(result, 95, 30)).toBe(0)
  })

  it('keeps bulged closed polyline edges and ignores open construction geometry', () => {
    const source = drawing([
      0, 'LWPOLYLINE', 70, 1, 10, -10, 20, 0, 42, 1, 10, 10, 20, 0, 42, 1,
      ...line([-100, 200], [-50, 100]),
    ])
    const shape = parseDxf2D(source)
    expect(shape).toMatchObject({ widthMm: 20, heightMm: 20 })
    const result = rasterizeDrawing2D(shape, tier)
    expect(cell(result, 10, 10)).toBe(0)
    expect(cell(result, 1, 1)).toBe(1)
  })
})

describe('SVG import', () => {
  it('reads physical viewBox scale, repeated path commands, relative coordinates and quadratic/cubic segments', () => {
    const shape = parseSvg2D(`<svg width="12cm" height="8cm" viewBox="0 0 120 80">
      <path d="M0 0 h120 v80 H0 z M30 20 q0 -10 15 -10 c15 0 20 0 30 10 l0 30 -45 0 Z"/>
    </svg>`)
    expect(shape).toMatchObject({ widthMm: 120, heightMm: 80 })
    const result = rasterizeDrawing2D(shape, tier)
    expect(cell(result, 50, 45)).toBe(1)
    expect(cell(result, 100, 45)).toBe(0)
  })

  it('keeps holes made from circle, ellipse, polygon and polyline with nested transformations', () => {
    const shape = parseSvg2D(`<svg width="100mm" height="70mm" viewBox="0 0 100 70">
      <defs><rect width="1000" height="1000"/></defs>
      <rect width="100" height="70"/>
      <g transform="translate(2 5)">
        <circle cx="18" cy="15" r="8"/>
        <ellipse cx="70" cy="15" rx="8" ry="5"/>
        <polygon points="15,40 30,40 30,55 15,55"/>
        <polyline fill="none" points="60,40 80,40 80,55 60,55 60,40"/>
      </g>
    </svg>`)
    expect(shape).toMatchObject({ widthMm: 100, heightMm: 70 })
    const result = rasterizeDrawing2D(shape, tier)
    for (const [x, y] of [[20, 50], [72, 50], [25, 16], [72, 16]]) expect(cell(result, x, y)).toBe(1)
    expect(cell(result, 45, 50)).toBe(0)
  })

  it('uses the SVG standard 96 px per inch without physical viewport dimensions', () => {
    const shape = parseSvg2D('<svg><rect width="96" height="192"/></svg>')
    expect(shape.widthMm).toBeCloseTo(25.4, 10)
    expect(shape.heightMm).toBeCloseTo(50.8, 10)
  })

  it('scales explicitly measured shapes with their group transform', () => {
    const shape = parseSvg2D('<svg><g transform="scale(2 3)"><rect width="1cm" height="2cm"/></g></svg>')
    expect(shape.widthMm).toBeCloseTo(20)
    expect(shape.heightMm).toBeCloseTo(60)
  })

  it('keeps an elliptical path hole with compact arc flags and both sweep directions', () => {
    for (const sweep of [0, 1]) {
      const shape = parseSvg2D(`<svg width="100mm" height="80mm" viewBox="0 0 100 80">
        <path fill-rule="evenodd" d="M0 0h100v80H0z M30 40a20 10 0 0${sweep}40 0a20 10 0 0${sweep}-40 0z"/>
      </svg>`)
      const result = rasterizeDrawing2D(shape, tier)
      expect(shape.loops).toHaveLength(2)
      expect(cell(result, 50, 40)).toBe(1)
      expect(cell(result, 50, 25)).toBe(0)
      expect(cell(result, 68, 40)).toBe(1)
    }
  })

  it('reflects the previous control for shorthand cubic and quadratic path segments', () => {
    const parse = (d: string) => parseSvg2D(`<svg><path d="${d}"/></svg>`)
    expect(parse('M0 0 C0 5 5 10 10 10 S20 5 20 0 Q15 -5 10 -5 T0 0 Z'))
      .toEqual(parse('M0 0 C0 5 5 10 10 10 C15 10 20 5 20 0 Q15 -5 10 -5 Q5 -5 0 0 Z'))
  })
})

const loops: ContourLoop[] = [
  { hole: false, parent: -1, points: [[0, 0], [8, 0], [8, 2], [4, 2], [4, 6], [0, 6]] },
  { hole: true, parent: 0, points: [[1, 0.5], [1, 3], [3, 3], [3, 0.5]] },
]
const exportGrid = { nelx: 8, nely: 6, cellSizeMm: 9, cellHeightMm: 5, thicknessMm: 4 }

it.each([['svg', exportSvg], ['dxf', exportDxf]] as const)('round-trips the native %s exporter with a hole, a recess, and rectangular cells', (extension, encode) => {
  const shape = importDrawing2D(`example.${extension}`, encode(loops, exportGrid))
  expect(shape).toMatchObject({ widthMm: 72, heightMm: 30 })
  const result = rasterizeDrawing2D(shape, tier)
  expect(cell(result, 20, 10)).toBe(1)
  expect(cell(result, 60, 25)).toBe(1)
  expect(cell(result, 30, 25)).toBe(0)
  const stl = exportStl(loops, exportGrid).data
  const view = new DataView(stl)
  let right = -Infinity, top = -Infinity, back = -Infinity
  for (let offset = 84; offset < stl.byteLength; offset += 50) for (const vertex of [12, 24, 36]) {
    right = Math.max(right, view.getFloat32(offset + vertex, true))
    top = Math.max(top, view.getFloat32(offset + vertex + 4, true))
    back = Math.max(back, view.getFloat32(offset + vertex + 8, true))
  }
  expect([right, top, back]).toEqual([72, 30, 4])
})

it('preserves imported outlines and their selected quality after project serialization', () => {
  const drawing = { name: 'profile.svg', ...parseSvg2D(exportSvg(loops, exportGrid)) }
  const settings: Settings = { preset: 'mbb', resolution: '48 × 16', material: 'steel',
    widthMm: drawing.widthMm, heightMm: drawing.heightMm, thicknessMm: 4, drawing, params: defaultParams }
  const design = { supports: [], loadCases: [{ id: 'case-1', name: 'First load case', forces: [] }],
    passive: { void: rasterizeDrawing2D(drawing, tier).passiveVoid } }
  expect(loadProject(saveProject(settings, design))).toEqual({ settings, design: { ...design, passive: { void: design.passive.void, solid: undefined } } })
})

it('fits long and tall drawings and preserves exact axis lengths within the selected element budget', () => {
  for (const [width, height] of [[5000, 80], [80, 5000], [10000, 1], [1, 10000]]) {
    const grid = proportionalGrid2D(width, height, tier)!
    expect(grid.nelx * grid.nely).toBeLessThanOrEqual(tier.nelx * tier.nely)
    expect(grid.cellSizeMm * grid.nelx).toBeCloseTo(width, 10)
    expect(grid.cellHeightMm * grid.nely).toBeCloseTo(height, 10)
    expect(grid.nelx > grid.nely).toBe(width > height)
  }
  expect(projectGrid({ resolution: '48 × 16', widthMm: 10000, heightMm: 1, thicknessMm: 1 }).cellHeightMm).toBe(1)
})

it('uses independent rectangular Q4 Jacobian scales for strain and stiffness', () => {
  const B = strainDisplacement(0, 0, 8, 2)
  expect(B[0]).toBe(-1 / 16)
  expect(B[9]).toBe(-1 / 4)
  expect(elementStiffness(100, 0.3, 8, 2)).toEqual(elementStiffness(100, 0.3, 4, 1))
})

it('rejects malformed or empty drawings', () => {
  expect(() => parseDxf2D(drawing(line([0, 0], [3, 0])))).toThrow('closed')
  expect(() => parseSvg2D('<svg><path d="M 0 0 L 10 5 0 z"/></svg>')).toThrow()
  expect(() => parseSvg2D('<svg><rect width="1" height="2"/>')).toThrow()
  expect(() => parseSvg2D('<svg><rect width="5" height="7"/><g data-x=5/></svg>')).toThrow('attributes')
  expect(() => parseSvg2D('<svg><rect width="5" height="7"/><polygon points="0,0 3,bad4 5,0"/></svg>')).toThrow('numbers')
  expect(() => parseSvg2D('<svg><rect width="5" height="7"/></svg> stray')).toThrow()
  const rectangle = drawing([0, 'LWPOLYLINE', 90, 4, 70, 1,
    ...profile(0, 0, 5, 7).flatMap(([x, y]) => [10, x, 20, y])])
  expect(() => parseDxf2D(rectangle.replace(/\r\n0\r\nEOF$/, ''))).toThrow('Incomplete DXF')
  expect(() => parseDxf2D(rectangle.replace('90\r\n4', '90\r\n5'))).toThrow('Invalid DXF vertex')
})

it('guards original text size and the contour expansion budget for both drawing formats', () => {
  const huge = ' '.repeat(maxDrawingFileBytes + 1)
  for (const parse of [parseDxf2D, parseSvg2D]) expect(() => parse(huge)).toThrow(DrawingBudgetError)
  const circles = Math.ceil(maxDrawingPoints / 200)
  expect(() => parseDxf2D(drawing(Array.from({ length: circles }, () => [0, 'CIRCLE', 10, 0, 20, 0, 40, 4]).flat())))
    .toThrow(DrawingBudgetError)
  expect(() => parseSvg2D(`<svg><circle r="4"/>${'<circle r="4"/>'.repeat(circles)}</svg>`)).toThrow(DrawingBudgetError)
})

it('bounds rasterization when many segments span the full height of a tall drawing', () => {
  const loops = Array.from({ length: 1_500 }, (_, i) => profile(i / 1_500, 0, 0.5 / 1_500, 10_000))
  expect(() => rasterizeDrawing2D({ widthMm: 1, heightMm: 10_000, loops }, tier)).toThrow(DrawingBudgetError)
})

it('provides complete localized CAD controls, units and tooltips in all supported dictionaries', () => {
  const keys = Object.keys(dictionaries.en).sort()
  for (const language of languages) {
    expect(Object.keys(dictionaries[language]).sort()).toEqual(keys)
    for (const key of ['import3d', 'import2d', 'tipImport3d', 'tipImport2d', 'tipExport3mf', 'tipExportDxf', 'tipExportSvg',
      'tipExportStl2d', 'cadFileUnit', 'tipCadMask', 'cadPlace2d', 'cadPlace3d', 'lengthUnit', 'tipLengthUnit',
      'proportionalGrid', 'tipProportionalGrid', 'cadGridBudget'] as const) {
      expect(dictionaries[language][key]).toBeTruthy()
      if (language !== 'en') expect(dictionaries[language][key]).not.toBe(dictionaries.en[key])
    }
  }
})
