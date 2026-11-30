import type { Vector3D } from './types3d'

export const basis3D: readonly Vector3D[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
export const xyz3D = (values: ArrayLike<number>, offset = 0): Vector3D => [values[offset], values[offset + 1], values[offset + 2]]
export const add3D = (a: Vector3D, b: Vector3D): Vector3D => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
export const sub3D = (a: Vector3D, b: Vector3D): Vector3D => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
export const scale3D = (a: Vector3D, s: number): Vector3D => [a[0] * s, a[1] * s, a[2] * s]
export const dot3D = (a: Vector3D, b: Vector3D) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
export const cross3D = (a: Vector3D, b: Vector3D): Vector3D =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
export const norm3D = (a: Vector3D) => Math.hypot(...a)
export const unit3D = (a: Vector3D): Vector3D => scale3D(a, 1 / (norm3D(a) || 1))
export const perpendicular3D = (a: Vector3D, unit: Vector3D) => sub3D(a, scale3D(unit, dot3D(a, unit)))

/** Eigenpairs of a real symmetric 3Г—3 matrix, in ascending eigenvalue order. */
export function symmetricEigen3D(matrix: readonly (readonly number[])[]) {
  const entries = matrix.map(row => [...row])
  const vectors = basis3D.map(row => [...row])
  const pairs = [[0, 1], [0, 2], [1, 2]]
  for (let iteration = 0; iteration < 32; iteration++) {
    let [p, q] = pairs[0]
    for (const [i, j] of pairs) if (Math.abs(entries[i][j]) > Math.abs(entries[p][q])) [p, q] = [i, j]
    const apq = entries[p][q], app = entries[p][p], aqq = entries[q][q]
    if (Math.abs(apq) <= 1e-15 * (Math.abs(app) + Math.abs(aqq))) break
    const angle = 0.5 * Math.atan2(2 * apq, aqq - app)
    const c = Math.cos(angle), s = Math.sin(angle)
    entries[p][p] = c * c * app - 2 * c * s * apq + s * s * aqq
    entries[q][q] = s * s * app + 2 * c * s * apq + c * c * aqq
    entries[p][q] = entries[q][p] = 0
    for (let i = 0; i < 3; i++) {
      if (i !== p && i !== q) {
        const [a, b] = [entries[i][p], entries[i][q]]
        entries[i][p] = entries[p][i] = c * a - s * b
        entries[i][q] = entries[q][i] = s * a + c * b
      }
      const [a, b] = [vectors[i][p], vectors[i][q]]
      vectors[i][p] = c * a - s * b
      vectors[i][q] = s * a + c * b
    }
  }
  return entries.map((row, i) => ({ value: row[i], vector: xyz3D(vectors.map(v => v[i])) }))
    .sort((a, b) => a.value - b.value)
}

export function solveSymmetric3D(matrix: readonly (readonly number[])[], rhs: Vector3D) {
  const pairs = symmetricEigen3D(matrix)
  let solution: Vector3D = [0, 0, 0]
  for (const { value, vector } of pairs) {
    if (value > pairs[2].value * 1e-12) solution = add3D(solution, scale3D(vector, dot3D(rhs, vector) / value))
  }
  return solution
}
