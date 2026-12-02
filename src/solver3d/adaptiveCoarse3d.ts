import type { AdaptiveMesh3D } from './adaptiveMesh3d'
import { h8Corners } from './elementH8'

/** Trilinear prolongation from a bounded reference grid to physical mesh nodes. */
export function adaptiveTransfer3D(mesh: AdaptiveMesh3D) {
  const { positions, dimensions, pitch, stats } = mesh
  if (stats.nodes <= 512) return
  const dims = dimensions.map(n => Math.max(1, Math.ceil(n / 8)))
  const count = () => dims.reduce((a, n) => a * (n + 1), 1)
  while (count() > 200) {
    const axis = dims.indexOf(Math.max(...dims))
    dims[axis]--
  }
  const columns = new Uint32Array(8 * stats.nodes)
  const weights = new Float64Array(columns.length)
  for (let n = 0; n < stats.nodes; n++) {
    const coordinate = dims.map((m, d) => Math.max(0, Math.min(m, positions[3 * n + d] * m / (dimensions[d] * pitch[d]))))
    const [x, y, z] = coordinate.map((t, d) => Math.min(dims[d] - 1, Math.floor(t)))
    const [a, b, c] = [coordinate[0] - x, coordinate[1] - y, coordinate[2] - z]
    h8Corners.forEach(([i, j, k], corner) => {
      columns[8 * n + corner] = 3 * (((z + k) * (dims[1] + 1) + y + j) * (dims[0] + 1) + x + i)
      weights[8 * n + corner] = (i ? a : 1 - a) * (j ? b : 1 - b) * (k ? c : 1 - c)
    })
  }
  return { columns, weights, dofs: 3 * count() }
}

export type AdaptiveTransfer3D = NonNullable<ReturnType<typeof adaptiveTransfer3D>>

/** Galerkin coarse solve. Fixed fine rows are already zero in K and in the residual. */
export class AdaptiveCoarse3D {
  private readonly factor: Float64Array
  private readonly rhs: Float64Array
  private ready = false

  constructor(private readonly transfer: AdaptiveTransfer3D) {
    this.factor = new Float64Array(transfer.dofs ** 2)
    this.rhs = new Float64Array(transfer.dofs)
  }

  prepare(starts: Int32Array, fineColumns: Int32Array, blocks: Float64Array) {
    const { columns, weights, dofs } = this.transfer
    const { factor } = this
    factor.fill(0)
    for (let n = 0; n < starts.length - 1; n++) {
      for (let q = starts[n]; q < starts[n + 1]; q++) {
        const other = 8 * (fineColumns[q] / 3), block = 9 * q
        for (let i = 8 * n; i < 8 * n + 8; i++) {
          if (!weights[i]) continue
          for (let j = other; j < other + 8; j++) {
            const r = columns[i], c = columns[j], w = weights[i] * weights[j]
            if (!w || r < c) continue
            for (let a = 0; a < 3; a++) {
              const row = (r + a) * dofs + c
              for (let b = 0; b < (r === c ? a + 1 : 3); b++) factor[row + b] += w * blocks[block + 3 * a + b]
            }
          }
        }
      }
    }
    this.ready = false
    for (let i = 0; i < dofs; i++) {
      // Void regions and partial restraints can leave dependent interpolation columns.
      // A small relative shift regularizes those columns without changing the fine operator.
      const row = i * dofs
      factor[row + i] = factor[row + i] > 0 ? factor[row + i] * (1 + 1e-9) : 1
      for (let j = 0; j < i; j++) {
        let value = factor[row + j]
        for (let k = 0; k < j; k++) value -= factor[row + k] * factor[j * dofs + k]
        factor[row + j] = value / factor[j * dofs + j]
        factor[row + i] -= factor[row + j] ** 2
      }
      if (!(factor[row + i] > 0 && Number.isFinite(factor[row + i]))) return
      factor[row + i] = Math.sqrt(factor[row + i])
    }
    this.ready = true
  }

  correct(residual: Float64Array, output: Float64Array, fixed: Uint8Array) {
    if (!this.ready) return
    const { columns, weights, dofs } = this.transfer
    const { factor, rhs } = this
    rhs.fill(0)
    for (let d = 0, i = 0; d < fixed.length; d += 3) for (let c = 0; c < 8; c++, i++) {
      const j = columns[i], w = weights[i]
      for (let a = 0; a < 3; a++) if (!fixed[d + a]) rhs[j + a] += w * residual[d + a]
    }
    for (let i = 0; i < dofs; i++) {
      for (let j = 0; j < i; j++) rhs[i] -= factor[i * dofs + j] * rhs[j]
      rhs[i] /= factor[i * dofs + i]
    }
    for (let i = dofs - 1; i >= 0; i--) {
      rhs[i] /= factor[i * dofs + i]
      for (let j = 0; j < i; j++) rhs[j] -= factor[i * dofs + j] * rhs[i]
    }
    for (let d = 0, i = 0; d < fixed.length; d += 3) for (let c = 0; c < 8; c++, i++) {
      const j = columns[i], w = weights[i]
      for (let a = 0; a < 3; a++) if (!fixed[d + a]) output[d + a] += w * rhs[j + a]
    }
  }
}
