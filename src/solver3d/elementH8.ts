import { condenseQuadraticModes } from '../solver/qm6'

/** Local node order. X varies fastest, then Y, then Z. */
export const h8Corners = [
  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
  [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
] as const

/** Row-major elasticity in the order xx, yy, zz, xy, yz, zx (engineering shear). */
export function elasticity3D(E: number, nu: number) {
  const D = new Float64Array(36)
  const shear = E / (2 * (1 + nu))
  const lambda = 2 * shear * nu / (1 - 2 * nu)
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) D[i * 6 + j] = lambda + (i === j ? 2 * shear : 0)
    D[(i + 3) * 7] = shear
  }
  return D
}

/** Row-major 6×24 strain-displacement matrix, evaluated at the center by default. */
export function strainDisplacementH8(hx: number, hy: number, hz: number, xi = 0, eta = 0, zeta = 0) {
  const B = new Float64Array(6 * 24)
  h8Corners.forEach(([x, y, z], i) => {
    const sx = 2 * x - 1, sy = 2 * y - 1, sz = 2 * z - 1
    const dx = sx * (1 + sy * eta) * (1 + sz * zeta) / (4 * hx)
    const dy = sy * (1 + sx * xi) * (1 + sz * zeta) / (4 * hy)
    const dz = sz * (1 + sx * xi) * (1 + sy * eta) / (4 * hz)
    const d = 3 * i
    B[d] = B[3 * 24 + d + 1] = B[5 * 24 + d + 2] = dx
    B[24 + d + 1] = B[3 * 24 + d] = B[4 * 24 + d + 2] = dy
    B[2 * 24 + d + 2] = B[4 * 24 + d + 1] = B[5 * 24 + d] = dz
  })
  return B
}

/** Row-major 6×9 Bα. Columns are (u, v, w) for each of 1−ξ², 1−η², 1−ζ² in order. */
export function incompatibleStrainDisplacementH8(hx: number, hy: number, hz: number, xi = 0, eta = 0, zeta = 0) {
  const B = new Float64Array(6 * 9)
  const dx = -4 * xi / hx
  const dy = -4 * eta / hy
  const dz = -4 * zeta / hz
  B[0] = B[3 * 9 + 1] = B[5 * 9 + 2] = dx
  B[9 + 4] = B[3 * 9 + 3] = B[4 * 9 + 5] = dy
  B[2 * 9 + 8] = B[4 * 9 + 7] = B[5 * 9 + 6] = dz
  return B
}

/**
 * H8-QM6 template for an axis-aligned brick. All matrices are row-major.
 * The 9×24 recovery maps nodal displacements to internal amplitudes. At each
 * Gauss point the total strain is Bu u + Ba recovery u, in elasticity3D order.
 */
export function h8Qm6Template(E: number, nu: number, hx: number, hy: number, hz: number) {
  const g = 1 / Math.sqrt(3)
  const gaussPoints = []
  for (const xi of [-g, g]) for (const eta of [-g, g]) for (const zeta of [-g, g]) {
    gaussPoints.push({
      point: [xi, eta, zeta] as const,
      Bu: strainDisplacementH8(hx, hy, hz, xi, eta, zeta),
      Ba: incompatibleStrainDisplacementH8(hx, hy, hz, xi, eta, zeta),
    })
  }
  const { Ke, recovery } = condenseQuadraticModes(gaussPoints, elasticity3D(1, nu), 6, 24, 9, hx * hy * hz / 8, E)
  return { Ke, recovery, gaussPoints }
}

/** Condensed 24×24 H8-QM6 stiffness via exact 2×2×2 Gauss integration. */
export function h8Stiffness(E: number, nu: number, hx: number, hy: number, hz: number) {
  return h8Qm6Template(E, nu, hx, hy, hz).Ke
}

export function vonMises3D(xx: number, yy: number, zz: number, xy: number, yz: number, zx: number) {
  return Math.hypot((xx - yy) / Math.SQRT2, (yy - zz) / Math.SQRT2, (zz - xx) / Math.SQRT2,
    Math.sqrt(3) * xy, Math.sqrt(3) * yz, Math.sqrt(3) * zx)
}
