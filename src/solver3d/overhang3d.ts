import { cellSize, foldsXZDiagonal3D, type BuildDirection3D, type Grid3D, type Symmetry3D } from './types3d'

export const overhangSharpness3D = 2000
export const overhangEpsilon3D = 1e-4
const footprintSize = 5
type Masks = { solid?: Uint8Array; void?: Uint8Array }

function axes(direction: BuildDirection3D) {
  const build = 'XYZ'.indexOf(direction[1])
  const [u, v] = [0, 1, 2].filter(axis => axis !== build)
  return { build, u, v }
}

/** Effective self-supporting angles from the build axis, in degrees, in XYZ
 * order along the two lateral axes. The fixed cross footprint gives
 * atan(h_lateral / h_build), which is 45° on cubic cells. */
export function overhangAngles3D(grid: Grid3D, direction: BuildDirection3D): [number, number] {
  const { build, u, v } = axes(direction)
  const size = cellSize(grid)
  return [Math.atan(size[u] / size[build]) * 180 / Math.PI, Math.atan(size[v] / size[build]) * 180 / Math.PI]
}

export function overhangSymmetryConflict3D(direction: BuildDirection3D, symmetry?: Symmetry3D, grid?: Grid3D) {
  if (direction[1] !== 'Y' && (grid ? foldsXZDiagonal3D(grid, symmetry) : symmetry === 'xzDiag')) return true
  // The rectangular xzDiag fallback still mirrors both X and Z.
  return symmetry?.includes(direction[1].toLowerCase()) ?? false
}

/** Normalized KS mean. It is C∞, lies between the arithmetic mean and
 * maximum, and is exactly constant for equal inputs. Shifting by the
 * maximum avoids overflow and guarantees a weight sum of at least one.
 * When requested, weights receives the normalized partial derivatives. */
export function overhangSupport3D(values: ArrayLike<number>, sharpness = overhangSharpness3D,
  count = values.length, weights?: Float64Array) {
  let peak = -Infinity
  for (let i = 0; i < count; i++) peak = Math.max(peak, values[i])
  let sum = 0
  for (let i = 0; i < count; i++) {
    const weight = Math.exp(sharpness * (values[i] - peak))
    sum += weight
    if (weights) weights[i] = weight
  }
  if (weights) for (let i = 0; i < count; i++) weights[i] /= sum
  return peak + Math.log(sum / count) / sharpness
}

/** Langelaar's C∞ minimum with zero-support correction. The result is
 * exactly zero at zero support and exactly one at (1, 1). At unit support
 * it is the uncorrected Langelaar minimum, approximately the input density.
 * S·L(x,0) ≤ smin(x,S) ≤ L(x,S) ≤ max(x,S) on the unit square.
 * Both partials are nonnegative: the input partial is g(x−S)−(1−S)g(x),
 * with g(d) = (1−d/sqrt(d²+ε))/2 decreasing. This makes the layer recursion
 * monotone, so increasing design density cannot decrease printed volume. */
export function overhangMinimum3D(input: number, support: number, epsilon = overhangEpsilon3D,
  slopes?: Float64Array) {
  const root = Math.sqrt(epsilon)
  const delta = input - support
  const r = Math.sqrt(delta * delta + epsilon)
  const r0 = Math.sqrt(input * input + epsilon)
  const baseline = 0.5 * (input + (root - r0))
  if (slopes) {
    slopes[0] = 0.5 * (1 - delta / r) - (1 - support) * 0.5 * (1 - input / r0)
    slopes[1] = 0.5 * (1 + delta / r) + baseline
  }
  return 0.5 * (input + support + (root - r)) - (1 - support) * baseline
}

/** Enumerate build layers and their truncated previous-layer voxel crosses.
 * Neighbors are packed at the start of each row. The first layer has no row entries. */
function footprint(grid: Grid3D, direction: BuildDirection3D) {
  const { build, u, v } = axes(direction)
  const dims = [grid.nelx, grid.nely, grid.nelz]
  const strides = [1, grid.nelx, grid.nelx * grid.nely]
  const sign = direction[0] === '+' ? 1 : -1
  const size = dims[0] * dims[1] * dims[2]
  const order = new Uint32Array(size)
  const neighbors = new Int32Array(footprintSize * size).fill(-1)
  const plateSize = dims[u] * dims[v]
  let i = 0
  for (let layer = 0; layer < dims[build]; layer++) {
    const b = sign > 0 ? layer : dims[build] - 1 - layer
    for (let j = 0; j < dims[v]; j++) for (let k = 0; k < dims[u]; k++) {
      const e = b * strides[build] + j * strides[v] + k * strides[u]
      order[i++] = e
      if (!layer) continue
      const below = e - sign * strides[build]
      let slot = footprintSize * e
      neighbors[slot++] = below
      if (k > 0) neighbors[slot++] = below - strides[u]
      if (k + 1 < dims[u]) neighbors[slot++] = below + strides[u]
      if (j > 0) neighbors[slot++] = below - strides[v]
      if (j + 1 < dims[v]) neighbors[slot] = below + strides[v]
    }
  }
  return { order, neighbors, plateSize }
}

/** One-way Langelaar layer recursion on a structured Hex8 grid. Prescribed
 * voids contribute zero support. Prescribed solids retain unit density and
 * support higher layers. The filter adds no anchoring columns, and diagnostics
 * count unsupported prescribed solids separately. */
export class OverhangFilter3D {
  private readonly footprint
  private readonly inputSlope: Float64Array
  private readonly supportSlope: Float64Array
  private readonly adjoint: Float64Array
  private readonly values = new Float64Array(footprintSize)
  private readonly weights = new Float64Array(footprintSize)
  private readonly slopes = new Float64Array(2)
  private readonly sharpness: number
  private readonly epsilon: number

  constructor(private readonly grid: Grid3D, readonly direction: BuildDirection3D, private readonly masks?: Masks,
    options?: { sharpness?: number; epsilon?: number }) {
    this.footprint = footprint(grid, direction)
    const size = this.footprint.order.length
    this.inputSlope = new Float64Array(size)
    this.supportSlope = new Float64Array(footprintSize * size)
    this.adjoint = new Float64Array(size)
    this.sharpness = options?.sharpness ?? overhangSharpness3D
    this.epsilon = options?.epsilon ?? overhangEpsilon3D
  }

  /** Forward map. Derivative-free evaluations leave the last adjoint cache intact. */
  apply(input: Float64Array, output: Float64Array, derivatives = true) {
    const { order, neighbors, plateSize } = this.footprint
    const { values, weights, slopes, inputSlope, supportSlope } = this
    for (let i = 0; i < order.length; i++) {
      const e = order[i]
      const start = footprintSize * e
      const isVoid = this.masks?.void?.[e]
      const isSolid = this.masks?.solid?.[e]
      if (isVoid || isSolid || i < plateSize) {
        output[e] = isVoid ? 0 : isSolid ? 1 : input[e]
        if (derivatives) {
          inputSlope[e] = isVoid || isSolid ? 0 : 1
          supportSlope.fill(0, start, start + footprintSize)
        }
        continue
      }
      let count = 0
      while (count < footprintSize && neighbors[start + count] >= 0) {
        values[count] = output[neighbors[start + count]]
        count++
      }
      const support = overhangSupport3D(values, this.sharpness, count, derivatives ? weights : undefined)
      const value = overhangMinimum3D(input[e], support, this.epsilon, derivatives ? slopes : undefined)
      output[e] = Math.min(1, Math.max(0, value))
      if (!derivatives) continue
      inputSlope[e] = slopes[0]
      for (let k = 0; k < footprintSize; k++) supportSlope[start + k] = k < count ? slopes[1] * weights[k] : 0
    }
    return output
  }

  /** Exact reverse-mode adjoint of the last derivative-recording apply.
   * Sweep from the last layer to the plate. Output may alias gradient. */
  transpose(gradient: Float64Array, output: Float64Array) {
    const { order, neighbors, plateSize } = this.footprint
    const { adjoint, inputSlope, supportSlope } = this
    adjoint.set(gradient)
    for (let i = order.length - 1; i >= 0; i--) {
      const e = order[i]
      const value = adjoint[e]
      output[e] = inputSlope[e] * value
      if (i < plateSize) continue
      const start = footprintSize * e
      for (let k = start; k < start + footprintSize && neighbors[k] >= 0; k++) {
        adjoint[neighbors[k]] += supportSlope[k] * value
      }
    }
    return output
  }

  status(density: ArrayLike<number>, threshold = 0.5) {
    return measureStatus(this.footprint, this.grid, this.direction, density, threshold, this.masks)
  }
}

export function applyOverhang3D(filter: OverhangFilter3D, input: Float64Array, output: Float64Array, derivatives = true) {
  return filter.apply(input, output, derivatives)
}

export function applyOverhangAdjoint3D(filter: OverhangFilter3D, gradient: Float64Array, output: Float64Array) {
  return filter.transpose(gradient, output)
}

export interface OverhangStatus3D {
  direction: BuildDirection3D
  /** Percentage of above-plate free solid cells with no solid footprint cell. */
  violationPct: number
  unsupported: number
  solidAbovePlate: number
  /** Above-plate prescribed solids with no solid footprint cell. */
  passiveUnsupported: number
  /** Self-supporting angles from the build axis along the two lateral axes. */
  anglesDeg: [number, number]
}

function measureStatus({ order, neighbors, plateSize }: ReturnType<typeof footprint>, grid: Grid3D,
  direction: BuildDirection3D, density: ArrayLike<number>, threshold: number, masks?: Masks): OverhangStatus3D {
  const isSolid = (e: number) => !masks?.void?.[e] && (masks?.solid?.[e] || density[e] >= threshold)
  let unsupported = 0, solidAbovePlate = 0, passiveUnsupported = 0
  for (let i = plateSize; i < order.length; i++) {
    const e = order[i]
    if (!isSolid(e)) continue
    let supported = false
    const start = footprintSize * e
    for (let k = start; k < start + footprintSize && neighbors[k] >= 0; k++) {
      if (isSolid(neighbors[k])) {
        supported = true
        break
      }
    }
    if (masks?.solid?.[e]) passiveUnsupported += Number(!supported)
    else {
      solidAbovePlate++
      unsupported += Number(!supported)
    }
  }
  return { direction, violationPct: solidAbovePlate ? 100 * unsupported / solidAbovePlate : 0,
    unsupported, solidAbovePlate, passiveUnsupported, anglesDeg: overhangAngles3D(grid, direction) }
}

export function overhangStatus3D(grid: Grid3D, density: ArrayLike<number>, direction: BuildDirection3D,
  threshold = 0.5, masks?: Masks) {
  return measureStatus(footprint(grid, direction), grid, direction, density, threshold, masks)
}
