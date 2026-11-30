import type { Point2 } from './contour'
import { DrawingBudgetError, drawingPointBudget, maxDrawingFileBytes } from './drawingLimits'

const scalar = '[+-]?(?:\\d*\\.\\d+|\\d+\\.?)(?:e[+-]?\\d+)?'
const numberPattern = new RegExp(scalar, 'gi')
function numberList(raw: string) {
  const values = (raw.match(numberPattern) ?? []).map(Number)
  if (raw.replace(numberPattern, '').replace(/[\s,]/g, '') || !values.every(Number.isFinite)) {
    throw new RangeError('Invalid SVG numbers')
  }
  return values
}
type Matrix = [number, number, number, number, number, number]
const identity: Matrix = [1, 0, 0, 1, 0, 0]
type Attributes = Record<string, string>

function multiply([a, b, c, d, x, y]: Matrix, [e, f, g, h, u, v]: Matrix): Matrix {
  return [a * e + c * f, b * e + d * f, a * g + c * h, b * g + d * h, a * u + c * v + x, b * u + d * v + y]
}

function transform(raw = '') {
  let result = identity
  const functions = /([a-z]+)\s*\(([^()]*)\)/gi
  if (raw.replace(functions, '').replace(/[\s,]/g, '')) throw new RangeError('Invalid SVG transform')
  for (const [, name, text] of raw.matchAll(functions)) {
    const values = numberList(text)
    const [a, b = 0, c = 0] = values
    const angle = a * Math.PI / 180
    let matrix: Matrix
    switch (name.toLowerCase()) {
      case 'matrix': if (values.length !== 6) throw new RangeError('Invalid SVG matrix'); matrix = values as Matrix; break
      case 'translate':
      case 'scale':
        if (values.length < 1 || values.length > 2) throw new RangeError('Invalid SVG transform')
        matrix = name.toLowerCase() === 'translate' ? [1, 0, 0, 1, a, b] : [a, 0, 0, values[1] ?? a, 0, 0]
        break
      case 'rotate': {
        if (values.length !== 1 && values.length !== 3) throw new RangeError('Invalid SVG rotation')
        const cos = Math.cos(angle), sin = Math.sin(angle)
        matrix = [cos, sin, -sin, cos, b - b * cos + c * sin, c - b * sin - c * cos]
        break
      }
      case 'skewx':
      case 'skewy':
        if (values.length !== 1) throw new RangeError('Invalid SVG skew')
        matrix = name.toLowerCase() === 'skewx' ? [1, 0, Math.tan(angle), 1, 0, 0] : [1, Math.tan(angle), 0, 1, 0, 0]
        break
      default: throw new RangeError('Unsupported SVG transform')
    }
    result = multiply(result, matrix)
  }
  return result
}

const unitScale: Record<string, number> = { '': 25.4 / 96, px: 25.4 / 96, mm: 1, cm: 10, m: 1000, in: 25.4, pt: 25.4 / 72, pc: 25.4 / 6, q: 0.25 }

function length(raw: string | undefined, unitless: number, fallback: number) {
  if (raw === undefined) return fallback
  const match = raw.trim().match(new RegExp(`^(${scalar})\\s*([a-z]*)$`, 'i'))
  const unit = match?.[2].toLowerCase()
  if (!match || unit === undefined || !Object.hasOwn(unitScale, unit)) throw new RangeError('Unsupported SVG length')
  return Number(match[1]) * (unit ? unitScale[unit] : unitless)
}

function viewBoxMatrix(attributes: Attributes) {
  const box = numberList(attributes.viewbox ?? '')
  if (box.length && (box.length !== 4 || !(box[2] > 0 && box[3] > 0))) throw new RangeError('Invalid SVG viewBox')
  const px = unitScale.px
  const width = length(attributes.width, px, box[2] * px)
  const height = length(attributes.height, px, box[3] * px)
  if (!box.length) return [px, 0, 0, px, 0, 0] as Matrix
  let sx = width / box[2], sy = height / box[3]
  if (!attributes.width) sx = sy
  if (!attributes.height) sy = sx
  if (!attributes.width && !attributes.height) sx = sy = px
  const align = attributes.preserveaspectratio ?? 'xMidYMid meet'
  if (align !== 'none') sx = sy = align.includes('slice') ? Math.max(sx, sy) : Math.min(sx, sy)
  // Final drawing coordinates are relative to the contour's bounding box.
  return [sx, 0, 0, sy, -box[0] * sx, -box[1] * sy] as Matrix
}

function curveSamples(points: Point2[], [a, b, c, d]: Matrix) {
  const values = new Set(Array.from({ length: 63 }, (_, i) => (i + 1) / 64))
  const add = (t: number) => { if (t > 0 && t < 1) values.add(t) }
  for (const [x, y] of [[a, c], [b, d]]) {
    const [p, q, r, s] = points.map(([u, v]) => x * u + y * v)
    if (points.length === 3) {
      add((p - q) / (p - 2 * q + r))
      continue
    }
    const aa = -p + 3 * q - 3 * r + s, bb = 2 * (p - 2 * q + r), cc = q - p
    if (!aa) add(-cc / bb)
    else {
      const root = Math.sqrt(bb * bb - 4 * aa * cc)
      add((-bb - root) / (2 * aa))
      add((-bb + root) / (2 * aa))
    }
  }
  return [...values].sort((a, b) => a - b)
}

function pathLoops(data: string, closeFilled: boolean, matrix: Matrix, spend: (count: number) => void) {
  const number = new RegExp(scalar, 'iy')
  const separator = /[\s,]*/y
  const letter = /[a-z]/i
  const loops: Point2[][] = []
  let points: Point2[] = [], current: Point2 = [0, 0], start = current
  let command = '', i = 0, afterClose = false
  let cubic: Point2 | undefined, quadratic: Point2 | undefined
  function finish(close: boolean) {
    if (points.length > 2 && close) loops.push(points)
    points = []
  }
  function skipSeparators() {
    separator.lastIndex = i
    separator.exec(data)
    i = separator.lastIndex
  }
  function next() {
    skipSeparators()
    number.lastIndex = i
    const value = Number(number.exec(data)?.[0])
    if (!Number.isFinite(value)) throw new RangeError('Incomplete SVG path')
    i = number.lastIndex
    return value
  }
  function flag() {
    skipSeparators()
    const value = data[i++]
    if (value !== '0' && value !== '1') throw new RangeError('Invalid SVG arc flag')
    return value === '1'
  }
  const reflect = (control?: Point2): Point2 =>
    control ? [2 * current[0] - control[0], 2 * current[1] - control[1]] : current
  for (;;) {
    skipSeparators()
    if (i === data.length) break
    if (letter.test(data[i])) command = data[i++]
    const kind = command.toUpperCase()
    if (kind !== 'C' && kind !== 'S') cubic = undefined
    if (kind !== 'Q' && kind !== 'T') quadratic = undefined
    const relative = kind !== command
    const dx = relative ? current[0] : 0, dy = relative ? current[1] : 0
    const point = (): Point2 => [next() + dx, next() + dy]
    if (kind === 'M') {
      finish(closeFilled || physicallyClosed(points))
      start = current = point()
      spend(1)
      points = [current]
      afterClose = false
      command = relative ? 'l' : 'L'
    } else if (kind === 'Z' && (points.length || afterClose)) {
      finish(true)
      current = start
      afterClose = true
      command = ''
    } else {
      if (afterClose) { spend(1); points = [current]; afterClose = false }
      if (!points.length) throw new RangeError('SVG subpath must start with M')
      switch (kind) {
        case 'L': current = point(); break
        case 'H': current = [next() + dx, current[1]]; break
        case 'V': current = [current[0], next() + dy]; break
        case 'A': {
          const rx = next(), ry = next(), rotation = next(), large = flag(), forward = flag()
          const end = point()
          const samples = pathArc(current, end, rx, ry, rotation, large, forward, matrix)
          spend(samples.length)
          points.push(...samples)
          current = end
          break
        }
        case 'C':
        case 'S':
        case 'Q':
        case 'T': {
          const isCubic = kind === 'C' || kind === 'S'
          const first = kind === 'S' ? reflect(cubic) : kind === 'T' ? reflect(quadratic) : point()
          const second = isCubic ? point() : first
          const end = point()
          const controls = isCubic ? [current, first, second, end] : [current, first, end]
          const samples = curveSamples(controls, matrix)
          spend(samples.length)
          for (const t of samples) {
            const s = 1 - t
            points.push([0, 1].map(axis => isCubic
              ? s ** 3 * current[axis] + 3 * s * s * t * first[axis] + 3 * s * t * t * second[axis] + t ** 3 * end[axis]
              : s * s * current[axis] + 2 * s * t * first[axis] + t * t * end[axis]) as Point2)
          }
          if (isCubic) cubic = second
          else quadratic = first
          current = end
          break
        }
        default: throw new RangeError('Unsupported SVG path command')
      }
      spend(1)
      points.push(current)
    }
  }
  finish(closeFilled || physicallyClosed(points))
  return loops
}

function physicallyClosed(points: Point2[]) {
  return points.at(-1)?.every((value, d) => value === points[0][d]) ?? false
}

function ellipseArc(cx: number, cy: number, rx: number, ry: number, start: number, sweep: number, [a, b, c, d]: Matrix) {
  const steps = Math.max(1, Math.ceil(32 * Math.abs(sweep)))
  const lower = Math.min(start, start + sweep), upper = Math.max(start, start + sweep)
  const angles = new Set(Array.from({ length: steps + 1 }, (_, i) => start + sweep * i / steps))
  for (const [x, y] of [[a, c], [b, d]]) {
    const extremum = Math.atan2(y * ry, x * rx)
    for (let turn = Math.ceil((lower - extremum) / Math.PI); extremum + turn * Math.PI < upper; turn++) {
      angles.add(extremum + turn * Math.PI)
    }
  }
  return [...angles].sort((a, b) => sweep > 0 ? a - b : b - a).map((angle): Point2 => [
    cx + rx * Math.cos(angle), cy + ry * Math.sin(angle),
  ])
}

/** SVG endpoint-to-center conversion. Sample in ellipse coordinates, then rotate back. */
function pathArc(from: Point2, to: Point2, rx: number, ry: number, rotation: number,
  large: boolean, forward: boolean, matrix: Matrix): Point2[] {
  if (!rx || !ry || (from[0] === to[0] && from[1] === to[1])) return []
  const angle = rotation % 360 * Math.PI / 180
  const cos = Math.cos(angle), sin = Math.sin(angle)
  const dx = (from[0] - to[0]) / 2, dy = (from[1] - to[1]) / 2
  const x = cos * dx + sin * dy, y = -sin * dx + cos * dy
  rx = Math.abs(rx)
  ry = Math.abs(ry)
  const scale = Math.max(1, Math.hypot(x / rx, y / ry))
  rx *= scale
  ry *= scale
  const u = x / rx, v = y / ry, distance = Math.hypot(u, v)
  if (!(distance > 0) || !Number.isFinite(rx + ry)) throw new RangeError('Invalid SVG arc')
  const sign = large === forward ? -1 : 1
  const offset = sign * Math.sqrt(Math.max(0, 1 - distance * distance))
  const cx = offset * (v / distance), cy = -offset * (u / distance)
  const start = Math.atan2(v - cy, u - cx)
  const end = Math.atan2(-v - cy, -u - cx)
  const full = 2 * Math.PI
  const sweep = forward ? (end - start + full) % full : -((start - end + full) % full)
  const rotated: Matrix = [cos, sin, -sin, cos, 0, 0]
  const centerX = from[0] / 2 + to[0] / 2, centerY = from[1] / 2 + to[1] / 2
  return ellipseArc(cx * rx, cy * ry, rx, ry, start, sweep, multiply(matrix, rotated))
    .slice(1, -1).map(([x, y]) => [centerX + cos * x - sin * y, centerY + sin * x + cos * y])
}

function geometry(name: string, attributes: Attributes, matrix: Matrix, viewport: Matrix, fill: boolean,
  spend: (count: number) => void): Point2[][] {
  const horizontal = viewport[0], vertical = viewport[3]
  function dimension(key: string, axis: number) {
    const raw = attributes[key]
    return length(raw, axis, 0) / axis
  }
  switch (name) {
    case 'path': return pathLoops(attributes.d ?? '', fill, matrix, spend)
    case 'polygon':
    case 'polyline': {
      const values = numberList(attributes.points ?? '')
      if (values.length % 2) throw new RangeError('Incomplete SVG points')
      spend(values.length / 2)
      const points: Point2[] = []
      for (let i = 0; i < values.length; i += 2) points.push([values[i], values[i + 1]])
      return points.length > 2 && (name === 'polygon' || fill || physicallyClosed(points)) ? [points] : []
    }
    case 'rect': {
      const x = dimension('x', horizontal), y = dimension('y', vertical)
      const w = dimension('width', horizontal), h = dimension('height', vertical)
      if (!(w > 0 && h > 0)) return []
      const rx = Math.min(w / 2, attributes.rx === undefined ? dimension('ry', vertical) : dimension('rx', horizontal))
      const ry = Math.min(h / 2, attributes.ry === undefined ? dimension('rx', horizontal) : dimension('ry', vertical))
      if (!(rx > 0 && ry > 0)) { spend(4); return [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]] }
      const centers: Point2[] = [[x + w - rx, y + ry], [x + w - rx, y + h - ry], [x + rx, y + h - ry], [x + rx, y + ry]]
      const points = centers.flatMap(([cx, cy], i) => ellipseArc(cx, cy, rx, ry, (i - 1) * Math.PI / 2, Math.PI / 2, matrix))
      spend(points.length)
      return [points]
    }
    case 'ellipse':
    case 'circle': {
      const x = dimension('cx', horizontal), y = dimension('cy', vertical)
      const rx = dimension(name === 'circle' ? 'r' : 'rx', horizontal)
      const ry = dimension(name === 'circle' ? 'r' : 'ry', vertical)
      if (!(rx > 0 && ry > 0)) return []
      const points = ellipseArc(x, y, rx, ry, 0, 2 * Math.PI, matrix).slice(0, -1)
      spend(points.length)
      return [points]
    }
    default: return []
  }
}

// Read only the CAD geometry subset of SVG. No SVG markup is attached to the document.
export function parseSvgContours(source: string): Point2[][] {
  if (source.length > maxDrawingFileBytes) throw new DrawingBudgetError()
  const spend = drawingPointBudget()
  const stack: { name: string; matrix: Matrix; skip: boolean; fill: boolean }[] = []
  const loops: Point2[][] = []
  let seenRoot = false
  let viewport = identity, offset = 0
  const markup = source.replace(/<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>|<\?[\s\S]*?\?>/g, '')
  const attribute = /\s+([\w:-]+)\s*=\s*("[^"]*"|'[^']*')/g
  for (const match of markup.matchAll(/<(\/?)([\w:-]+)((?:[^<>"']|"[^"]*"|'[^']*')*)>/g)) {
    const [full, close, tag, body] = match
    const between = markup.slice(offset, match.index)
    if (between.includes('<') || (!stack.length && between.trim())) throw new RangeError('Invalid SVG markup')
    offset = match.index + full.length
    const name = tag.split(':').at(-1)!.toLowerCase()
    if (close) {
      if (body.trim() || stack.pop()?.name !== tag) throw new RangeError('Unbalanced SVG markup')
      continue
    }
    const parent = stack.at(-1)
    if (!parent && (name !== 'svg' || seenRoot)) throw new RangeError('Missing SVG root')
    seenRoot = true
    const attributes: Attributes = Object.create(null)
    const selfClosing = body.endsWith('/')
    const attributeText = selfClosing ? body.slice(0, -1) : body
    if (attributeText.replace(attribute, '').trim()) throw new RangeError('Invalid SVG attributes')
    for (const [, key, quoted] of attributeText.matchAll(attribute)) {
      const lower = key.toLowerCase()
      if (Object.hasOwn(attributes, lower)) throw new RangeError('Duplicate SVG attribute')
      attributes[lower] = quoted.slice(1, -1)
    }
    if (!parent) viewport = viewBoxMatrix(attributes)
    const matrix = multiply(parent?.matrix ?? viewport, transform(attributes.transform))
    if (!matrix.every(Number.isFinite)) throw new RangeError('Invalid SVG transform')
    const skip = !!parent?.skip || ['defs', 'symbol', 'clipPath', 'mask', 'pattern', 'metadata', 'script', 'foreignObject'].some(value => value.toLowerCase() === name)
      || attributes.display === 'none' || attributes.visibility === 'hidden'
    const fillValue = attributes.style?.match(/(?:^|;)\s*fill\s*:\s*([^;]+)/)?.[1].trim() ?? attributes.fill
    const fill = fillValue === undefined ? parent?.fill ?? true : fillValue !== 'none'
    if (!skip) for (const points of geometry(name, attributes, matrix, viewport, fill, spend)) {
      const [a, b, c, d, x, y] = matrix
      loops.push(points.map(([u, v]) => [a * u + c * v + x, -(b * u + d * v + y)]))
    }
    if (!selfClosing) stack.push({ name: tag, matrix, skip, fill })
  }
  if (!seenRoot || stack.length || markup.slice(offset).trim()) throw new RangeError('Incomplete SVG')
  return loops
}
