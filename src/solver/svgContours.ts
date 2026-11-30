import type { Point2 } from './contour'

const scalar = '[+-]?(?:\\d*\\.\\d+|\\d+\\.?)(?:e[+-]?\\d+)?'
const numberPattern = new RegExp(scalar, 'gi')
const pathPattern = new RegExp(`${scalar}|[a-z]`, 'gi')
const numberList = (raw: string) => (raw.match(numberPattern) ?? []).map(Number)
type Matrix = [number, number, number, number, number, number]
const identity: Matrix = [1, 0, 0, 1, 0, 0]
type Attributes = Record<string, string>

function multiply([a, b, c, d, x, y]: Matrix, [e, f, g, h, u, v]: Matrix): Matrix {
  return [a * e + c * f, b * e + d * f, a * g + c * h, b * g + d * h, a * u + c * v + x, b * u + d * v + y]
}

function transform(raw = '') {
  let result = identity
  for (const [, name, text] of raw.matchAll(/([a-z]+)\s*\(([^()]*)\)/gi)) {
    const values = numberList(text)
    const [a, b = 0, c = 0] = values
    const angle = a * Math.PI / 180
    let matrix: Matrix
    switch (name.toLowerCase()) {
      case 'matrix': if (values.length !== 6) throw new RangeError('Invalid SVG matrix'); matrix = values as Matrix; break
      case 'translate': matrix = [1, 0, 0, 1, a, b]; break
      case 'scale': matrix = [a, 0, 0, values[1] ?? a, 0, 0]; break
      case 'rotate': {
        const cos = Math.cos(angle), sin = Math.sin(angle)
        matrix = [cos, sin, -sin, cos, b - b * cos + c * sin, c - b * sin - c * cos]
        break
      }
      case 'skewx': matrix = [1, 0, Math.tan(angle), 1, 0, 0]; break
      case 'skewy': matrix = [1, Math.tan(angle), 0, 1, 0, 0]; break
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

function pathLoops(data: string, closeFilled: boolean, matrix: Matrix) {
  const tokens = data.match(pathPattern) ?? []
  if (data.replace(pathPattern, '').replace(/[\s,]/g, '')) throw new RangeError('Invalid SVG path data')
  const loops: Point2[][] = []
  let points: Point2[] = [], current: Point2 = [0, 0], start = current
  let command = '', i = 0, afterClose = false
  function finish(close: boolean) {
    if (points.length > 2 && close) loops.push(points)
    points = []
  }
  function next() {
    const value = Number(tokens[i++])
    if (!Number.isFinite(value)) throw new RangeError('Incomplete SVG path')
    return value
  }
  while (i < tokens.length) {
    if (/^[a-z]$/i.test(tokens[i])) command = tokens[i++]
    const kind = command.toUpperCase()
    const relative = kind !== command
    const dx = relative ? current[0] : 0, dy = relative ? current[1] : 0
    const point = (): Point2 => [next() + dx, next() + dy]
    if (kind === 'M') {
      finish(closeFilled || physicallyClosed(points))
      start = current = point()
      points = [current]
      afterClose = false
      command = relative ? 'l' : 'L'
    } else if (kind === 'Z' && (points.length || afterClose)) {
      finish(true)
      current = start
      afterClose = true
      command = ''
    } else {
      if (afterClose) { points = [current]; afterClose = false }
      if (!points.length) throw new RangeError('SVG subpath must start with M')
      switch (kind) {
        case 'L': current = point(); break
        case 'H': current = [next() + dx, current[1]]; break
        case 'V': current = [current[0], next() + dy]; break
        case 'C':
        case 'Q': {
          const first = point(), second = point()
          const end = kind === 'C' ? point() : second
          const controls = kind === 'C' ? [current, first, second, end] : [current, first, end]
          for (const t of curveSamples(controls, matrix)) {
            const s = 1 - t
            points.push([0, 1].map(axis => kind === 'C'
              ? s ** 3 * current[axis] + 3 * s * s * t * first[axis] + 3 * s * t * t * second[axis] + t ** 3 * end[axis]
              : s * s * current[axis] + 2 * s * t * first[axis] + t * t * end[axis]) as Point2)
          }
          current = end
          break
        }
        default: throw new RangeError('Unsupported SVG path command')
      }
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
  const steps = Math.ceil(32 * sweep)
  const angles = new Set(Array.from({ length: steps + 1 }, (_, i) => start + sweep * i / steps))
  for (const [x, y] of [[a, c], [b, d]]) {
    const extremum = Math.atan2(y * ry, x * rx)
    for (let turn = Math.ceil((start - extremum) / Math.PI); extremum + turn * Math.PI < start + sweep; turn++) {
      angles.add(extremum + turn * Math.PI)
    }
  }
  return [...angles].sort((a, b) => a - b).map((angle): Point2 => [
    cx + rx * Math.cos(angle), cy + ry * Math.sin(angle),
  ])
}

function geometry(name: string, attributes: Attributes, matrix: Matrix, fill: boolean): Point2[][] {
  const horizontal = Math.hypot(matrix[0], matrix[1]), vertical = Math.hypot(matrix[2], matrix[3])
  function dimension(key: string, axis: number) {
    const raw = attributes[key]
    return length(raw, 1, 0) / (raw && /[a-z]$/i.test(raw) ? axis : 1)
  }
  switch (name) {
    case 'path': return pathLoops(attributes.d ?? '', fill, matrix)
    case 'polygon':
    case 'polyline': {
      const values = numberList(attributes.points ?? '')
      if (values.length % 2) throw new RangeError('Incomplete SVG points')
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
      if (!(rx > 0 && ry > 0)) return [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]
      const centers: Point2[] = [[x + w - rx, y + ry], [x + w - rx, y + h - ry], [x + rx, y + h - ry], [x + rx, y + ry]]
      return [centers.flatMap(([cx, cy], i) => ellipseArc(cx, cy, rx, ry, (i - 1) * Math.PI / 2, Math.PI / 2, matrix))]
    }
    case 'ellipse':
    case 'circle': {
      const x = dimension('cx', horizontal), y = dimension('cy', vertical)
      const rx = dimension(name === 'circle' ? 'r' : 'rx', horizontal)
      const ry = dimension(name === 'circle' ? 'r' : 'ry', vertical)
      return rx > 0 && ry > 0 ? [ellipseArc(x, y, rx, ry, 0, 2 * Math.PI, matrix).slice(0, -1)] : []
    }
    default: return []
  }
}

// Read only the CAD geometry subset of SVG. No SVG markup is attached to the document.
export function parseSvgContours(source: string): Point2[][] {
  const stack: { name: string; matrix: Matrix; skip: boolean; fill: boolean }[] = []
  const loops: Point2[][] = []
  let seenRoot = false
  const markup = source.replace(/<!--[\s\S]*?-->|<!\[CDATA\[[\s\S]*?\]\]>/g, '')
  for (const [, close, tag, body] of markup.matchAll(/<(\/?)([\w:-]+)((?:[^<>"']|"[^"]*"|'[^']*')*)>/g)) {
    const name = tag.split(':').at(-1)!.toLowerCase()
    if (close) {
      if (stack.pop()?.name !== name) throw new RangeError('Unbalanced SVG markup')
      continue
    }
    const parent = stack.at(-1)
    if (!parent && (name !== 'svg' || seenRoot)) throw new RangeError('Missing SVG root')
    seenRoot = true
    const attributes: Attributes = Object.create(null)
    for (const [, key, quoted] of body.matchAll(/([\w:-]+)\s*=\s*("[^"]*"|'[^']*')/g)) attributes[key.toLowerCase()] = quoted.slice(1, -1)
    const matrix = multiply(parent?.matrix ?? viewBoxMatrix(attributes), transform(attributes.transform))
    const skip = !!parent?.skip || ['defs', 'symbol', 'clipPath', 'mask', 'pattern', 'metadata', 'script', 'foreignObject'].some(value => value.toLowerCase() === name)
      || attributes.display === 'none' || attributes.visibility === 'hidden'
    const fillValue = attributes.style?.match(/(?:^|;)\s*fill\s*:\s*([^;]+)/)?.[1].trim() ?? attributes.fill
    const fill = fillValue === undefined ? parent?.fill ?? true : fillValue !== 'none'
    if (!skip) for (const points of geometry(name, attributes, matrix, fill)) {
      const [a, b, c, d, x, y] = matrix
      loops.push(points.map(([u, v]) => [a * u + c * v + x, -(b * u + d * v + y)]))
    }
    if (!body.trimEnd().endsWith('/')) stack.push({ name, matrix, skip, fill })
  }
  if (!seenRoot || stack.length) throw new RangeError('Incomplete SVG')
  return loops
}
