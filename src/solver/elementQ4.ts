import { condenseQuadraticModes } from './qm6'

/** Plane-stress constitutive matrix in [εxx, εyy, γxy] order. */
export function planeStressD(E: number, nu: number): Float64Array {
  const scale = E / (1 - nu * nu)
  return Float64Array.of(scale, nu * scale, 0, nu * scale, scale, 0, 0, 0, scale * (1 - nu) / 2)
}

/** Row-major B for a rectangle with counterclockwise nodes BL, BR, TR, TL. */
export function strainDisplacement(xi: number, eta: number, hx = 1, hy = 1): Float64Array {
  const B = new Float64Array(24)
  const signs = [-1, -1, 1, -1, 1, 1, -1, 1]
  for (let dof = 0; dof < 8; dof += 2) {
    const sx = signs[dof]
    const sy = signs[dof + 1]
    const dx = sx * (1 + sy * eta) / (2 * hx)
    const dy = sy * (1 + sx * xi) / (2 * hy)
    B[dof] = dx
    B[8 + dof + 1] = dy
    B[16 + dof] = dy
    B[16 + dof + 1] = dx
  }
  return B
}

export const centerB = strainDisplacement(0, 0)

/** Row-major 3×4 Bα. Columns are (u, v) for 1−ξ², then (u, v) for 1−η². */
export function incompatibleStrainDisplacementQ4(xi: number, eta: number, hx = 1, hy = 1): Float64Array {
  const dx = -4 * xi / hx
  const dy = -4 * eta / hy
  return Float64Array.of(dx, 0, 0, 0, 0, 0, 0, dy, 0, dx, dy, 0)
}

/**
 * Q4-QM6 template for a rectangle. All matrices are row-major.
 * The 4×8 recovery maps nodal displacements to internal amplitudes. At each
 * Gauss point the total strain is Bu u + Ba recovery u, in plane-stress order.
 */
export function q4Qm6Template(E: number, nu: number, hx = 1, hy = 1) {
  const g = 1 / Math.sqrt(3)
  const gaussPoints = []
  for (const xi of [-g, g]) for (const eta of [-g, g]) {
    gaussPoints.push({
      point: [xi, eta] as const,
      Bu: strainDisplacement(xi, eta, hx, hy),
      Ba: incompatibleStrainDisplacementQ4(xi, eta, hx, hy),
    })
  }
  const { Ke, recovery } = condenseQuadraticModes(gaussPoints, planeStressD(1, nu), 3, 8, 4, hx * hy / 4, E)
  return { Ke, recovery, gaussPoints }
}

/** Condensed 8×8 plane-stress Q4-QM6 stiffness via exact 2×2 Gauss integration. */
export function elementStiffness(E: number, nu: number, hx = 1, hy = 1): Float64Array {
  return q4Qm6Template(E, nu, hx, hy).Ke
}
