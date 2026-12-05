import type { Grid3D } from './types3d'

/**
 * Mirrored load cases (Phase 18.6b).
 *
 * A structured Hex8 problem can be invariant under a lattice symmetry g of its grid: axis flips
 * followed by an optional x <-> z swap on a square footprint. When the stiffness template, the
 * supports and the passive void mask are invariant under g, K = T K T^-1, where T maps a nodal
 * vector field v to (T v)[g(n)] = R v[n]. A load case whose force is f' = s T f (s = +-1) for an
 * earlier case f then has the displacement u' = s T u, the same compliance, and, for a density
 * field with rho(g(e)) = rho(e), the element sensitivities d'(g(e)) = d(e). Such a case is not
 * solved: its results are mapped from the solved case.
 *
 * The density condition is checked bit for bit on every analysis; a case whose map fails it is
 * solved directly. The mapped displacement is the exact mirror of the solved case's iterate,
 * so it differs from a direct solve of the mirrored case only within the PCG tolerance.
 */

export type GridSymmetry3D = {
  /** Mirrored node of each node. */
  nodes: Int32Array
  /** Mirrored element of each element. */
  elements: Int32Array
  /** Displacement component a maps onto component `components[a]` with factor `signs[a]`. */
  components: readonly [number, number, number]
  signs: readonly [number, number, number]
}

export type MirroredCase3D = { source: number; sign: 1 | -1; symmetry: GridSymmetry3D }

/** Relative tolerance for floating-point setup data (stiffness template, assembled forces). */
const setupTolerance = 1e-10

function symmetry(grid: Grid3D, flip: readonly [boolean, boolean, boolean], swap: boolean): GridSymmetry3D {
  const { nelx, nely, nelz } = grid
  const map = (p: readonly [number, number, number], n: readonly [number, number, number]) => {
    const q = p.map((v, d) => flip[d] ? n[d] - v : v)
    return swap ? [q[2], q[1], q[0]] : q
  }
  const nodes = new Int32Array((nelx + 1) * (nely + 1) * (nelz + 1))
  for (let z = 0, n = 0; z <= nelz; z++) for (let y = 0; y <= nely; y++) for (let x = 0; x <= nelx; x++, n++) {
    const [a, b, c] = map([x, y, z], [nelx, nely, nelz])
    nodes[n] = (c * (nely + 1) + b) * (nelx + 1) + a
  }
  const elements = new Int32Array(nelx * nely * nelz)
  for (let z = 0, e = 0; z < nelz; z++) for (let y = 0; y < nely; y++) for (let x = 0; x < nelx; x++, e++) {
    const [a, b, c] = map([x, y, z], [nelx - 1, nely - 1, nelz - 1])
    elements[e] = (c * nely + b) * nelx + a
  }
  const signs = flip.map(f => f ? -1 : 1) as [number, number, number]
  return { nodes, elements, components: swap ? [2, 1, 0] : [0, 1, 2], signs }
}

/** Corner permutation of a Hex8 brick (corner bits x = 1, y = 2, z = 4) under the symmetry. */
function corner(c: number, flip: readonly [boolean, boolean, boolean], swap: boolean) {
  let bits = [c & 1, (c >> 1) & 1, (c >> 2) & 1].map((b, d) => flip[d] ? 1 - b : b)
  if (swap) bits = [bits[2], bits[1], bits[0]]
  return bits[0] | bits[1] << 1 | bits[2] << 2
}

function invariantTemplate(ke: Float64Array, flip: readonly [boolean, boolean, boolean], swap: boolean, g: GridSymmetry3D) {
  let scale = 0
  for (const v of ke) scale = Math.max(scale, Math.abs(v))
  const dof = (i: number) => 3 * corner(Math.floor(i / 3), flip, swap) + g.components[i % 3]
  for (let i = 0; i < 24; i++) for (let j = 0; j < 24; j++) {
    const mapped = ke[24 * dof(i) + dof(j)] * g.signs[i % 3] * g.signs[j % 3]
    if (Math.abs(mapped - ke[24 * i + j]) > setupTolerance * scale) return false
  }
  return true
}

function mirrors(g: GridSymmetry3D, source: Float64Array, target: Float64Array, sign: number, scale: number) {
  const { nodes, components, signs } = g
  for (let n = 0; n < nodes.length; n++) {
    const m = 3 * nodes[n]
    for (let a = 0; a < 3; a++) {
      if (Math.abs(target[m + components[a]] - sign * signs[a] * source[3 * n + a]) > setupTolerance * scale) return false
    }
  }
  return true
}

/**
 * Pair every load case with an earlier, directly solved case it mirrors. Undefined when the grid
 * admits no symmetry of the whole problem or no case mirrors another. Only structured Hex8 grids
 * qualify (the Tet4 subdivision alternates between bricks); callers exclude self-weight, whose
 * load depends on the density.
 */
export function mirroredLoadCases3D(grid: Grid3D, ke: Float64Array, fixed: Uint8Array, passive: Uint8Array | undefined,
  forces: readonly Float64Array[]): (MirroredCase3D | undefined)[] | undefined {
  if (forces.length < 2 || ke.length !== 576) return undefined
  const { nelx, nelz, widthMm, depthMm } = grid
  const symmetries: GridSymmetry3D[] = []
  for (let k = 1; k < 16; k++) {
    const flip = [!!(k & 1), !!(k & 2), !!(k & 4)] as const
    const swap = !!(k & 8)
    if (swap && (nelx !== nelz || Math.abs(widthMm - depthMm) > setupTolerance * widthMm)) continue
    const g = symmetry(grid, flip, swap)
    if (!invariantTemplate(ke, flip, swap, g)) continue
    let invariant = true
    for (let n = 0; n < g.nodes.length && invariant; n++) {
      for (let a = 0; a < 3; a++) if (fixed[3 * n + a] !== fixed[3 * g.nodes[n] + g.components[a]]) invariant = false
    }
    if (passive) for (let e = 0; e < g.elements.length && invariant; e++) if (passive[e] !== passive[g.elements[e]]) invariant = false
    if (invariant) symmetries.push(g)
  }
  if (!symmetries.length) return undefined
  const result: (MirroredCase3D | undefined)[] = []
  const sources: number[] = []
  for (let c = 0; c < forces.length; c++) {
    let found: MirroredCase3D | undefined
    for (const s of sources) {
      let scale = 0
      for (const v of forces[s]) scale = Math.max(scale, Math.abs(v))
      if (!scale) continue
      for (const g of symmetries) {
        for (const sign of [1, -1] as const) {
          if (!found && mirrors(g, forces[s], forces[c], sign, scale)) found = { source: s, sign, symmetry: g }
        }
      }
      if (found) break
    }
    result.push(found)
    if (!found) sources.push(c)
  }
  return result.some(Boolean) ? result : undefined
}

/** True when the element field is bit-for-bit invariant under the symmetry. */
export function symmetricField3D(g: GridSymmetry3D, field: ArrayLike<number>) {
  const { elements } = g
  for (let e = 0; e < elements.length; e++) if (field[elements[e]] !== field[e]) return false
  return true
}

/** u' = s T u. */
export function mirrorDisplacement3D({ source, sign, symmetry: g }: MirroredCase3D, displacements: readonly Float64Array[],
  out: Float64Array) {
  const u = displacements[source]
  const { nodes, components, signs } = g
  for (let n = 0; n < nodes.length; n++) {
    const m = 3 * nodes[n]
    for (let a = 0; a < 3; a++) out[m + components[a]] = sign * signs[a] * u[3 * n + a]
  }
  return out
}

/** d'(g(e)) = d(e). */
export function mirrorElements3D(g: GridSymmetry3D, values: ArrayLike<number>, out: Float64Array) {
  const { elements } = g
  for (let e = 0; e < elements.length; e++) out[elements[e]] = values[e]
  return out
}
