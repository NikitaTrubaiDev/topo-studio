import type { Point2 } from './contour'
import { DrawingBudgetError, drawingPointBudget, maxDrawingCrossings, maxDrawingFileBytes } from './drawingLimits'
import { proportionalCounts } from './proportionalGrid'
import { parseSvgContours } from './svgContours'
import type { Grid } from './types'

export type Drawing2D = { widthMm: number; heightMm: number; loops: Point2[][] }

function fromLoops(loops: Point2[][]): Drawing2D {
  let left = Infinity, bottom = Infinity, right = -Infinity, top = -Infinity
  for (const loop of loops) for (const [x, y] of loop) {
    left = Math.min(left, x)
    bottom = Math.min(bottom, y)
    right = Math.max(right, x)
    top = Math.max(top, y)
  }
  const widthMm = right - left, heightMm = top - bottom
  if (!(widthMm > 0 && heightMm > 0 && Number.isFinite(widthMm + heightMm))) throw new RangeError('No closed contours')
  return { widthMm, heightMm, loops: loops.map(loop => loop.map(([x, y]) => [x - left, y - bottom])) }
}

type Group = [number, string]
const surveyFoot = 1200 / 3937 * 1000
const units = new Map([[0, 1], [1, 25.4], [2, 304.8], [3, 1_609_344], [4, 1], [5, 10], [6, 1000], [7, 1e6], [8, 0.0000254],
  [9, 0.0254], [10, 914.4], [11, 1e-7], [12, 1e-6], [13, 0.001], [14, 100], [15, 10_000], [16, 100_000],
  [17, 1e12], [18, 149_597_870_700_000], [19, 9.4607304725808e18], [20, 3.0856775814913673e19],
  [21, surveyFoot], [22, surveyFoot / 12], [23, surveyFoot * 3], [24, surveyFoot * 5280]])
const turn = 2 * Math.PI
const dxfNumber = (raw: string) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw) ? Number(raw) : NaN

function arc(center: Point2, radius: number, start: number, sweep: number): Point2[] {
  const count = Math.max(2, Math.ceil(Math.abs(sweep) * 32))
  // Include all cardinal extrema so standalone curves have consistent physical bounds.
  const parameters = new Set(Array.from({ length: count + 1 }, (_, i) => i / count))
  for (let quarter = Math.ceil(Math.min(start, start + sweep) / (Math.PI / 2));
    quarter * Math.PI / 2 < Math.max(start, start + sweep); quarter++) {
    const t = (quarter * Math.PI / 2 - start) / sweep
    if (t > 0 && t < 1) parameters.add(t)
  }
  return [...parameters].sort((a, b) => a - b).map(t => [
    center[0] + radius * Math.cos(start + t * sweep),
    center[1] + radius * Math.sin(start + t * sweep),
  ])
}

type DxfVertex = { point: Point2; bulge: number }

function polyline(vertices: DxfVertex[], closed: boolean, spend: (count: number) => void) {
  const points: Point2[] = []
  spend(vertices.length)
  for (let i = 0; i < vertices.length; i++) {
    const { point, bulge } = vertices[i]
    points.push(point)
    if (!bulge || (!closed && i === vertices.length - 1)) continue
    const end = vertices[(i + 1) % vertices.length].point
    const dx = end[0] - point[0], dy = end[1] - point[1]
    if (!dx && !dy) continue
    const offset = (1 / bulge - bulge) / 4
    const center: Point2 = [(point[0] + end[0]) / 2 - dy * offset, (point[1] + end[1]) / 2 + dx * offset]
    const start = Math.atan2(point[1] - center[1], point[0] - center[0])
    const samples = arc(center, Math.hypot(point[0] - center[0], point[1] - center[1]), start, 4 * Math.atan(bulge)).slice(1, -1)
    spend(samples.length)
    points.push(...samples)
  }
  return points
}

function joinClosed(chains: Point2[][]) {
  let magnitude = 1
  for (const chain of chains) for (const [x, y] of chain) magnitude = Math.max(magnitude, Math.abs(x), Math.abs(y))
  const tolerance = Math.max(1e-8, magnitude * 32 * Number.EPSILON)
  const near = (a: Point2, b: Point2) => Math.hypot(a[0] - b[0], a[1] - b[1]) <= tolerance
  type End = { index: number; reverse: boolean; point: Point2 }
  const bins = new Map<string, Set<End>>()
  function bin([x, y]: Point2) { return [Math.floor(x / tolerance), Math.floor(y / tolerance)] }
  const ends = chains.map((chain, index) =>
    [false, true].map(reverse => {
      const point = reverse ? chain.at(-1)! : chain[0]
      const key = bin(point).join(',')
      const items = bins.get(key) ?? new Set<End>()
      const end = { index, reverse, point }
      items.add(end)
      bins.set(key, items)
      return { end, items }
    }))
  const used = new Uint8Array(chains.length)
  function remove(index: number) {
    used[index] = 1
    for (const { end, items } of ends[index]) items.delete(end)
  }
  function find(point: Point2) {
    const [x, y] = bin(point)
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const items = bins.get(`${x + dx},${y + dy}`)
      if (items) for (const end of items) if (near(end.point, point)) return end
    }
  }
  const loops: Point2[][] = []
  chains.forEach((chain, index) => {
    if (used[index]) return
    remove(index)
    const points = [...chain]
    while (!near(points[0], points.at(-1)!)) {
      const link = find(points.at(-1)!)
      if (!link) return
      remove(link.index)
      const next = chains[link.index]
      if (link.reverse) for (let i = next.length - 2; i >= 0; i--) points.push(next[i])
      else for (let i = 1; i < next.length; i++) points.push(next[i])
    }
    if (points.length > 3) loops.push(points.slice(0, -1))
  })
  return loops
}

/** Read top-level DXF entities, ignoring dimensions, text, block definitions and other annotations. */
export function parseDxf2D(source: string) {
  if (source.length > maxDrawingFileBytes) throw new DrawingBudgetError()
  const spend = drawingPointBudget()
  const lines = source.trim().split(/\r?\n/)
  if (lines.length % 2 !== 0) throw new RangeError('Incomplete DXF group')
  const groups: Group[] = []
  for (let i = 0; i < lines.length; i += 2) {
    const code = lines[i].trim()
    if (!/^-?\d{1,4}$/.test(code)) throw new RangeError('Invalid DXF group code')
    groups.push([Number(code), lines[i + 1].trim()])
  }
  const value = (body: Group[], code: number, fallback = NaN) => {
    const item = body.find(([group]) => group === code)
    const number = item ? dxfNumber(item[1]) : fallback
    if (!Number.isFinite(number)) throw new RangeError('Invalid DXF coordinate')
    return number
  }
  const loops: Point2[][] = [], chains: Point2[][] = []
  let section = '', scale = 1
  let eof = false
  let legacy: { closed: boolean; vertices: DxfVertex[] } | undefined
  function add(points: Point2[], closed: boolean) {
    if (points.some(point => !point.every(Number.isFinite))) throw new RangeError('Invalid DXF coordinate')
    if (closed && points.length >= 3) loops.push(points)
    else if (!closed && points.length >= 2) chains.push(points)
  }
  for (let i = 0; i < groups.length;) {
    const [code, type] = groups[i++]
    if (code !== 0) continue
    const start = i
    while (i < groups.length && groups[i][0] !== 0) i++
    const body = groups.slice(start, i)
    if (type === 'SECTION') {
      if (section || body[0]?.[0] !== 2 || !body[0][1]) throw new RangeError('Invalid DXF section')
      section = body[0][1]
      if (section === 'HEADER') {
        const unitIndex = body.findIndex(([code, value]) => code === 9 && value === '$INSUNITS')
        if (unitIndex >= 0) {
          const unit = dxfNumber(body[unitIndex + 1]?.[1] ?? '')
          if (body[unitIndex + 1]?.[0] !== 70 || !units.has(unit)) throw new RangeError('Unsupported DXF drawing units')
          scale = units.get(unit)!
        }
      }
      continue
    }
    if (type === 'ENDSEC') {
      if (!section || legacy) throw new RangeError('Incomplete DXF section')
      section = ''
      continue
    }
    if (type === 'EOF') {
      if (section || start !== groups.length) throw new RangeError('Invalid DXF end of file')
      eof = true
      break
    }
    if (section !== 'ENTITIES') continue
    const point = (code = 10): Point2 => [value(body, code), value(body, code + 10)]
    switch (type) {
      case 'LWPOLYLINE': {
        const vertices: DxfVertex[] = []
        let vertex: DxfVertex | undefined
        for (const [code, raw] of body) {
          if (code === 10) {
            vertex = { point: [dxfNumber(raw), NaN], bulge: 0 }
            vertices.push(vertex)
          } else if (vertex && code === 20) vertex.point[1] = dxfNumber(raw)
          else if (vertex && code === 42) vertex.bulge = dxfNumber(raw)
        }
        const closed = !!(value(body, 70, 0) & 1)
        if (value(body, 90, vertices.length) !== vertices.length
          || vertices.some(({ point, bulge }) => ![...point, bulge].every(Number.isFinite))) throw new RangeError('Invalid DXF vertex')
        add(polyline(vertices, closed, spend), closed)
        break
      }
      case 'POLYLINE':
        if (legacy) throw new RangeError('Incomplete DXF polyline')
        legacy = { closed: !!(value(body, 70, 0) & 1), vertices: [] }
        break
      case 'VERTEX':
        legacy?.vertices.push({ point: point(), bulge: value(body, 42, 0) })
        break
      case 'SEQEND':
        if (legacy) add(polyline(legacy.vertices, legacy.closed, spend), legacy.closed)
        legacy = undefined
        break
      case 'LINE':
        spend(2)
        add([point(), point(11)], false)
        break
      case 'CIRCLE':
      case 'ARC': {
        const radius = value(body, 40)
        if (!(radius > 0)) throw new RangeError('Invalid DXF radius')
        const start = type === 'ARC' ? value(body, 50) * Math.PI / 180 % turn : 0
        const end = type === 'ARC' ? value(body, 51) * Math.PI / 180 % turn : turn
        const sweep = (end - start + turn) % turn || turn
        const curve = arc(point(), radius, start, sweep)
        spend(curve.length)
        add(type === 'CIRCLE' ? curve.slice(0, -1) : curve, type === 'CIRCLE')
        break
      }
    }
  }
  if (!eof) throw new RangeError('Incomplete DXF')
  loops.push(...joinClosed(chains))
  return fromLoops(loops.map(loop => loop.map(([x, y]) => [x * scale, y * scale])))
}

export function parseSvg2D(source: string) {
  return fromLoops(parseSvgContours(source))
}

export function importDrawing2D(name: string, source: string) {
  switch (name.split('.').at(-1)?.toLowerCase()) {
    case 'dxf': return parseDxf2D(source)
    case 'svg': return parseSvg2D(source)
    default: throw new RangeError('Unsupported drawing file format')
  }
}

export function proportionalGrid2D(widthMm: number, heightMm: number, tier: Grid) {
  const counts = proportionalCounts([widthMm, heightMm], tier.nelx * tier.nely, Infinity)
  if (counts) return { nelx: counts[0], nely: counts[1], cellSizeMm: widthMm / counts[0], cellHeightMm: heightMm / counts[1] }
}

export function rasterizeDrawing2D(drawing: Drawing2D, tier: Grid) {
  const grid = proportionalGrid2D(drawing.widthMm, drawing.heightMm, tier)
  if (!grid) throw new RangeError('No proportional grid fits the selected quality')
  const { nelx, nely, cellSizeMm, cellHeightMm } = grid
  const crossings: number[][] = Array.from({ length: nely }, () => [])
  let remainingCrossings = maxDrawingCrossings
  for (const loop of drawing.loops) for (let i = 0; i < loop.length; i++) {
    const [ax, ay] = loop[i], [bx, by] = loop[(i + 1) % loop.length]
    if (ay === by) continue
    const first = Math.max(0, Math.ceil(Math.min(ay, by) / cellHeightMm - 0.5))
    const last = Math.min(nely, Math.ceil(Math.max(ay, by) / cellHeightMm - 0.5))
    remainingCrossings -= Math.max(0, last - first)
    if (remainingCrossings < 0) throw new DrawingBudgetError()
    for (let y = first; y < last; y++) crossings[y].push(ax + ((y + 0.5) * cellHeightMm - ay) * (bx - ax) / (by - ay))
  }
  const passiveVoid = new Uint8Array(nelx * nely).fill(1)
  crossings.forEach((row, y) => {
    row.sort((a, b) => a - b)
    const offset = y * nelx
    for (let i = 0; i + 1 < row.length; i += 2) {
      const start = Math.max(0, Math.ceil(row[i] / cellSizeMm - 0.5))
      const end = Math.min(nelx, Math.ceil(row[i + 1] / cellSizeMm - 0.5))
      passiveVoid.fill(0, offset + start, offset + end)
    }
  })
  if (passiveVoid.every(Boolean)) throw new RangeError('No filled cells at the selected resolution')
  return { grid, passiveVoid }
}
