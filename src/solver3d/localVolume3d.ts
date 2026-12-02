import { cellSize, elementCount, type Grid3D } from './types3d'

function boxOffsets(cells: number, radius: number, stride: number) {
  const low = new Int32Array(cells), high = new Int32Array(cells)
  for (let i = 0; i < cells; i++) {
    low[i] = Math.max(i - radius, 0) * stride
    high[i] = Math.min(i + radius + 1, cells) * stride
  }
  return { low, high }
}

/** Wu's aggregate on a structured brick grid. Fixed solids and voids are
 * excluded as both samples and window centers. Five Tet4s share one window,
 * with the brick density given by their volume-weighted mean. */
export class LocalVolume3D {
  private readonly table: Float64Array
  private readonly column: Float64Array
  private readonly values: Float64Array
  private readonly averages: Float64Array
  private readonly inverseCount: Float64Array
  private readonly active: number
  private readonly xs: ReturnType<typeof boxOffsets>
  private readonly ys: ReturnType<typeof boxOffsets>
  private readonly zs: ReturnType<typeof boxOffsets>

  constructor(private readonly grid: Grid3D, radiusMm: number, readonly alphaMax: number,
    readonly p: number, solid: Uint8Array, voidMask: Uint8Array, private readonly tet = false) {
    const { nelx, nely, nelz } = grid
    const count = elementCount(grid)
    const [hx, hy, hz] = cellSize(grid)
    const row = nelx + 1, plane = row * (nely + 1)
    this.xs = boxOffsets(nelx, Math.floor(radiusMm / hx), 1)
    this.ys = boxOffsets(nely, Math.floor(radiusMm / hy), row)
    this.zs = boxOffsets(nelz, Math.floor(radiusMm / hz), plane)
    this.table = new Float64Array(plane * (nelz + 1))
    this.column = new Float64Array(row)
    this.values = Float64Array.from({ length: count }, (_, e) => Number(!solid[e] && !voidMask[e]))
    this.averages = new Float64Array(count)
    this.inverseCount = new Float64Array(count)
    this.active = this.values.reduce((sum, value) => sum + value, 0)
    this.boxSum(this.values, this.averages)
    for (let e = 0; e < count; e++) if (this.values[e]) this.inverseCount[e] = 1 / this.averages[e]
  }

  private boxSum(input: Float64Array, output: Float64Array) {
    const { nelx, nely, nelz } = this.grid
    const { table, column, xs, ys, zs } = this
    const row = nelx + 1, plane = row * (nely + 1)
    // Padded integral volume. All prefix sums are formed by addition.
    for (let z = 0, e = 0; z < nelz; z++) {
      column.fill(0)
      for (let y = 0, base = (z + 1) * plane + row; y < nely; y++, base += row) {
        let sum = 0
        for (let x = 1; x <= nelx; x++, e++) {
          sum += input[e]
          column[x] += sum
          table[base + x] = table[base + x - plane] + column[x]
        }
      }
    }
    for (let z = 0, e = 0; z < nelz; z++) for (let y = 0; y < nely; y++) {
      const ll = zs.low[z] + ys.low[y], lh = zs.low[z] + ys.high[y]
      const hl = zs.high[z] + ys.low[y], hh = zs.high[z] + ys.high[y]
      for (let x = 0; x < nelx; x++, e++) {
        const low = xs.low[x], high = xs.high[x]
        output[e] = (table[hh + high] - table[hh + low]) - (table[hl + high] - table[hl + low])
          - (table[lh + high] - table[lh + low]) + (table[ll + high] - table[ll + low])
      }
    }
  }

  /** Evaluate the constraint and, optionally, its gradient in projected density space. */
  evaluate(density: Float64Array, gradient?: Float64Array) {
    const { values, averages, inverseCount, active, p, tet, alphaMax } = this
    if (tet) {
      for (let e = 0, t = 0; e < values.length; e++, t += 5) {
        values[e] = inverseCount[e] ? (2 * density[t] + density[t + 1] + density[t + 2] + density[t + 3] + density[t + 4]) / 6 : 0
      }
    } else {
      for (let e = 0; e < values.length; e++) values[e] = inverseCount[e] ? density[e] : 0
    }
    this.boxSum(values, averages)
    let max = 0
    for (let e = 0; e < values.length; e++) {
      averages[e] = Math.max(0, averages[e] * inverseCount[e])
      max = Math.max(max, averages[e])
    }
    if (!max) {
      // The zero subgradient is valid for p > 1 at the origin. For p = 1,
      // the mean has a constant derivative on the nonnegative density domain.
      gradient?.fill(0)
      if (!gradient || p !== 1 || !active) return { value: -alphaMax, norm: 0, max }
    }
    let sum = 0
    const reciprocalMax = 1 / max
    for (let e = 0; e < values.length; e++) {
      const ratio = averages[e] === max ? 1 : Number.isFinite(reciprocalMax) ? averages[e] * reciprocalMax : averages[e] / max
      const square = ratio * ratio, fourth = square * square, eighth = fourth * fourth
      const power = p === 16 ? ratio * square * fourth * eighth : ratio ** (p - 1)
      sum += power * ratio
      values[e] = power * inverseCount[e]
    }
    const root = (sum / active) ** (1 / p)
    const norm = max * root
    if (gradient) {
      const scale = p === 1 ? 1 / active : root / sum
      // A symmetric box sum transposes itself. Window normalization belongs
      // to the source of each adjoint contribution, not its destination.
      this.boxSum(values, averages)
      if (tet) {
        for (let e = 0, t = 0; e < values.length; e++, t += 5) {
          const corner = inverseCount[e] ? Math.max(0, averages[e]) * scale / 6 : 0
          gradient[t] = 2 * corner
          gradient[t + 1] = gradient[t + 2] = gradient[t + 3] = gradient[t + 4] = corner
        }
      } else {
        for (let e = 0; e < values.length; e++) gradient[e] = inverseCount[e] ? Math.max(0, averages[e]) * scale : 0
      }
    }
    return { value: norm - alphaMax, norm, max }
  }
}
