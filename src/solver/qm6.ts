/**
 * Integrate and condense Wilson–Taylor quadratic modes for an axis-aligned Q4 or H8.
 * Requires axis-aligned geometry and isotropic elasticity so Kαα is diagonal.
 * The affine Jacobian is constant, and each incompatible gradient has zero element mean.
 */
export function condenseQuadraticModes(
  gaussPoints: readonly { Bu: Float64Array, Ba: Float64Array }[],
  D: Float64Array, strains: number, nodalDofs: number, internalDofs: number,
  weight: number, E: number,
) {
  const Ke = new Float64Array(nodalDofs ** 2)
  const recovery = new Float64Array(internalDofs * nodalDofs)
  const internalDiagonal = new Float64Array(internalDofs)
  const DBu = new Float64Array(strains * nodalDofs)
  const DBa = new Float64Array(strains * internalDofs)

  for (const { Bu, Ba } of gaussPoints) {
    DBu.fill(0)
    DBa.fill(0)
    for (let r = 0; r < strains; r++) for (let s = 0; s < strains; s++) {
      const d = D[r * strains + s]
      for (let j = 0; j < nodalDofs; j++) DBu[r * nodalDofs + j] += d * Bu[s * nodalDofs + j]
      for (let a = 0; a < internalDofs; a++) DBa[r * internalDofs + a] += d * Ba[s * internalDofs + a]
    }

    for (let i = 0; i < nodalDofs; i++) for (let j = i; j < nodalDofs; j++) {
      let value = 0
      for (let r = 0; r < strains; r++) value += Bu[r * nodalDofs + i] * DBu[r * nodalDofs + j]
      Ke[i * nodalDofs + j] += value * weight
    }
    // Modes along distinct natural axes are odd in distinct coordinates. On one
    // axis, different displacement components occupy uncoupled strains in D.
    // Thus Kaa is diagonal for constant box geometry and isotropic elasticity.
    for (let a = 0; a < internalDofs; a++) {
      let diagonal = 0
      for (let r = 0; r < strains; r++) diagonal += Ba[r * internalDofs + a] * DBa[r * internalDofs + a]
      internalDiagonal[a] += diagonal * weight
      for (let i = 0; i < nodalDofs; i++) {
        let value = 0
        for (let r = 0; r < strains; r++) value += Ba[r * internalDofs + a] * DBu[r * nodalDofs + i]
        recovery[a * nodalDofs + i] += value * weight
      }
    }
  }

  // Store Kau in recovery during assembly, then overwrite each row with -Kaa⁻¹ Kau
  // once its contribution to the Schur complement has been applied.
  for (let a = 0; a < internalDofs; a++) {
    const row = a * nodalDofs
    for (let i = 0; i < nodalDofs; i++) {
      const coefficient = -recovery[row + i] / internalDiagonal[a]
      for (let j = i; j < nodalDofs; j++) Ke[i * nodalDofs + j] += coefficient * recovery[row + j]
      recovery[row + i] = coefficient
    }
  }
  // D was assembled with unit modulus. Recovery is independent of E, and the
  // condensed stiffness has the same linear modulus scaling as the original.
  for (let i = 0; i < nodalDofs; i++) for (let j = i; j < nodalDofs; j++) {
    const value = E * Ke[i * nodalDofs + j]
    Ke[i * nodalDofs + j] = Ke[j * nodalDofs + i] = value
  }
  return { Ke, recovery }
}

/** Unit-modulus stress matrix D(Bu + Ba R) at one point, in row-major order. */
export function stressDisplacement(D: Float64Array, Bu: Float64Array,
  Ba?: Float64Array, recovery?: Float64Array) {
  const strains = Math.sqrt(D.length), width = Bu.length / strains
  const internal = Ba ? Ba.length / strains : 0
  const stress = new Float64Array(Bu.length)
  for (let s = 0; s < strains; s++) for (let j = 0; j < width; j++) {
    let strain = Bu[s * width + j]
    for (let a = 0; a < internal; a++) strain += Ba![s * internal + a] * recovery![a * width + j]
    for (let r = 0; r < strains; r++) stress[r * width + j] += D[r * strains + s] * strain
  }
  return stress
}
