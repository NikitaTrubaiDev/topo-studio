import { tetCentroids, tetVolumeFraction } from './elementT4'
import { cellSize, elementCount, type ElementType3D, type Grid3D } from './types3d'
import { WasmFilter3D, type WasmBackend3D } from './wasmBackend'

type FilterStencil = {
  offsets: number[][]
  delta: Int32Array
  weights: Float64Array
  sum: number
}

export class DensityFilter3D {
  private readonly inverseWeight: Float64Array
  private readonly stencils: FilterStencil[][]
  private readonly perCell: number
  private readonly rim: number[]
  private readonly voidMask?: Uint8Array
  private readonly compact?: { starts: Uint32Array; columns: Uint32Array; weights: Float64Array }
  private wasm?: WasmFilter3D

  constructor(private readonly grid: Grid3D, radius: number, passiveVoid?: Uint8Array,
    elementType: ElementType3D = 'hex8', compact = false) {
    const { nelx, nely, nelz } = grid
    const count = elementCount(grid, elementType)
    const isTet = elementType === 'tet4'
    const perCell = isTet ? 5 : 1
    const centroids = isTet ? tetCentroids : [[[0.5, 0.5, 0.5]], [[0.5, 0.5, 0.5]]]
    const size = cellSize(grid)
    const [hx, hy, hz] = size
    const radiusMm = radius * Math.min(...size)
    const counts = [nelx, nely, nelz]
    const [rx, ry, rz] = size.map((side, axis) =>
      Math.min(counts[axis] - 1, Math.max(0, Math.ceil(radiusMm / side + (isTet ? 0.5 : 0)) - 1)))
    this.perCell = perCell
    this.rim = [rx, ry, rz]
    this.voidMask = passiveVoid?.some(Boolean) ? passiveVoid : undefined
    this.stencils = centroids.map((parity, p) => parity.map(([cx, cy, cz]) => {
      const offsets: number[][] = [], delta: number[] = [], weights: number[] = []
      let sum = 0
      for (let z = -rz; z <= rz; z++) for (let y = -ry; y <= ry; y++) for (let x = -rx; x <= rx; x++) {
        centroids[(p + x + y + z) & 1].forEach(([nx, ny, nz], tet) => {
          const distance = Math.hypot((x + nx - cx) * hx, (y + ny - cy) * hy, (z + nz - cz) * hz)
          const weight = (radiusMm - distance) * (isTet ? tetVolumeFraction(tet) : 1)
          if (weight <= 0) return
          offsets.push([x, y, z])
          delta.push(((z * nely + y) * nelx + x) * perCell + tet)
          weights.push(weight)
          sum += weight
        })
      }
      return { offsets, delta: Int32Array.from(delta), weights: Float64Array.from(weights), sum }
    }))
    // Geometry and cone weights repeat every two cells. Store only the small
    // stencils and one normalization per element, even at the largest radius.
    this.inverseWeight = new Float64Array(count)
    this.multiply(undefined, this.inverseWeight, false)
    // Bound the optional CSR cache on both the JavaScript and WASM heaps.
    if (compact && !isTet && count * this.stencils[0][0].delta.length <= 1_500_000) {
      this.compact = this.compactRows()
    }
  }

  private compactRows() {
    const { nelx, nely, nelz } = this.grid
    const { delta, offsets, weights } = this.stencils[0][0]
    const count = this.inverseWeight.length
    const starts = new Uint32Array(count + 1)
    const columns = new Uint32Array(count * delta.length)
    const values = new Float64Array(columns.length)
    let e = 0, entries = 0
    for (let z = 0; z < nelz; z++) for (let y = 0; y < nely; y++) for (let x = 0; x < nelx; x++, e++) {
      if (this.inverseWeight[e]) {
        for (let i = 0; i < delta.length; i++) {
          const [dx, dy, dz] = offsets[i]
          if (x + dx < 0 || x + dx >= nelx || y + dy < 0 || y + dy >= nely || z + dz < 0 || z + dz >= nelz) continue
          const other = e + delta[i]
          if (!this.inverseWeight[other]) continue
          columns[entries] = other
          values[entries++] = weights[i] * this.inverseWeight[e]
        }
      }
      starts[e + 1] = entries
    }
    return { starts, columns: columns.subarray(0, entries), weights: values.subarray(0, entries) }
  }

  private multiplyCompact(input: Float64Array, output: Float64Array, transpose: boolean) {
    const { starts, columns, weights } = this.compact!
    if (transpose) {
      output.fill(0)
      for (let e = 0; e < input.length; e++) {
        for (let j = starts[e]; j < starts[e + 1]; j++) output[columns[j]] += weights[j] * input[e]
      }
    } else {
      for (let e = 0; e < output.length; e++) {
        let value = 0
        for (let j = starts[e]; j < starts[e + 1]; j++) value += weights[j] * input[columns[j]]
        output[e] = value
      }
    }
  }

  private multiply(input: Float64Array | undefined, output: Float64Array, transpose: boolean) {
    const { nelx, nely, nelz } = this.grid
    const { inverseWeight, stencils, perCell, voidMask } = this
    const [rx, ry, rz] = this.rim
    let base = 0
    for (let z = 0; z < nelz; z++) for (let y = 0; y < nely; y++) for (let x = 0; x < nelx; x++, base += perCell) {
      const interior = x >= rx && x < nelx - rx && y >= ry && y < nely - ry && z >= rz && z < nelz - rz
      const family = stencils[(x + y + z) & 1]
      for (let t = 0; t < perCell; t++) {
        const e = base + t
        if (voidMask?.[e]) {
          if (!transpose) output[e] = 0
          continue
        }
        const { offsets, delta, weights, sum } = family[t]
        if (input && interior && !voidMask) {
          if (transpose) {
            const value = input[e] * inverseWeight[e]
            for (let i = 0; i < delta.length; i++) output[base + delta[i]] += weights[i] * value
          } else {
            let value = 0
            for (let i = 0; i < delta.length; i++) value += weights[i] * input[base + delta[i]]
            output[e] = value * inverseWeight[e]
          }
          continue
        }
        if (!input && interior && !voidMask) {
          output[e] = 1 / sum
          continue
        }
        let value = 0
        const scaled = transpose ? input![e] * inverseWeight[e] : 0
        for (let i = 0; i < delta.length; i++) {
          if (!interior) {
            const shift = offsets[i]
            const a = x + shift[0], b = y + shift[1], c = z + shift[2]
            if (a < 0 || a >= nelx || b < 0 || b >= nely || c < 0 || c >= nelz) continue
          }
          const other = base + delta[i]
          if (voidMask?.[other]) continue
          if (transpose) output[other] += weights[i] * scaled
          else value += input ? weights[i] * input[other] : weights[i]
        }
        if (!transpose) output[e] = input ? value * inverseWeight[e] : 1 / value
      }
    }
  }

  apply(input: Float64Array, output: Float64Array) {
    if (this.accelerate(input, output, false)) return output
    if (this.compact) this.multiplyCompact(input, output, false)
    else this.multiply(input, output, false)
    return output
  }

  transpose(input: Float64Array, output: Float64Array) {
    if (this.accelerate(input, output, true)) return output
    if (this.compact) this.multiplyCompact(input, output, true)
    else {
      output.fill(0)
      this.multiply(input, output, true)
    }
    return output
  }

  setBackend(backend?: WasmBackend3D) {
    const previous = this.wasm
    this.wasm = undefined
    previous?.dispose()
    if (!backend) return
    const { nelx, nely, nelz } = this.grid
    const { perCell, inverseWeight } = this
    const compact = this.compact
    const stencils = this.stencils.flat()
    const starts = new Uint32Array(stencils.length + 1)
    stencils.forEach(({ delta }, row) => { starts[row + 1] = starts[row] + delta.length })
    const entries = starts[stencils.length]
    try {
      this.wasm = new WasmFilter3D(backend, inverseWeight.length, memory => {
        if (compact) {
          const rows = memory.upload(compact.starts), columns = memory.upload(compact.columns), weights = memory.upload(compact.weights)
          return (input, output, transpose) =>
            backend.abi.filter_csr(inverseWeight.length, inverseWeight.length, rows, columns, weights, input, output, transpose)
        }
        const rows = memory.upload(starts), inverse = memory.upload(inverseWeight)
        const shiftPtr = memory.allocate(16 * entries), weightPtr = memory.allocate(8 * entries)
        const shifts = new Int32Array(backend.abi.memory.buffer, shiftPtr, 4 * entries)
        const values = memory.f64(weightPtr, entries)
        stencils.forEach(({ offsets, delta, weights }, row) => {
          values.set(weights, starts[row])
          offsets.forEach(([x, y, z], i) => shifts.set([x, y, z, delta[i]], 4 * (starts[row] + i)))
        })
        return (input, output, transpose) => backend.abi.filter_stencil(nelx, nely, nelz, perCell, rows,
          shiftPtr, weightPtr, inverse, input, output, transpose)
      })
    } catch {
      this.wasm = undefined
    }
  }

  private accelerate(input: Float64Array, output: Float64Array, transpose: boolean) {
    if (!this.wasm) return false
    try {
      this.wasm.apply(input, output, transpose)
      return true
    } catch {
      this.setBackend()
      return false
    }
  }
}

/** Project the filtered field in place and record the derivative for HбµЂ. */
export function projectDensity3D(
  density: Float64Array, derivative: Float64Array, beta: number, solid: Uint8Array, voidMask: Uint8Array, eta = 0.5,
) {
  const edge = Math.tanh(beta * eta)
  const span = edge + Math.tanh(beta * (1 - eta))
  for (let i = 0; i < density.length; i++) {
    if (solid[i] || voidMask[i]) {
      density[i] = solid[i]
      derivative[i] = 0
    } else if (beta > 0) {
      const mid = Math.tanh(beta * (density[i] - eta))
      density[i] = (edge + mid) / span
      derivative[i] = beta * (1 - mid * mid) / span
    } else {
      derivative[i] = 1
    }
  }
}

/** Match the weighted projected volume without re-filtering, using bracketed Newton steps. */
export function volumeThreshold3D(density: Float64Array, weights: Float64Array, beta: number,
  target: number, eta: number, tolerance: number) {
  let low = 0, high = 1
  for (let iteration = 0; iteration < 32; iteration++) {
    const left = Math.tanh(beta * eta), right = Math.tanh(beta * (1 - eta))
    const span = left + right
    const leftSlope = beta * (1 - left * left), spanSlope = beta * (right * right - left * left)
    let error = -target, slope = 0
    for (let i = 0; i < density.length; i++) {
      if (!weights[i]) continue
      const mid = Math.tanh(beta * (density[i] - eta))
      const value = (left + mid) / span
      error += weights[i] * value
      slope += weights[i] * (leftSlope - beta * (1 - mid * mid) - value * spanSlope) / span
    }
    if (Math.abs(error) <= tolerance) return eta
    if (error > 0) low = eta
    else high = eta
    const next = eta - error / slope
    eta = next > low && next < high ? next : (low + high) / 2
  }
  return undefined
}
