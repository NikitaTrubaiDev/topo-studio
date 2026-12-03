import { adaptiveBoundary3D, generateAdaptiveMesh3D, type AdaptiveMesh3D } from './adaptiveMesh3d'
import { rigidComponents3D, rigidComponentsStable3D, supportDirections3D } from './design3d'
import { tetVolumeFraction } from './elementT4'
import { compileBoundaryRegions3D, gravityIntegration3D } from './loads3d'
import { elementTopology3D } from './mesh3d'
import { overhangStatus3D } from './overhang3d'
import { Analysis3D, validateProblem3D } from './simp3d'
import { cellSize, nodePosition, ProblemError3D, type SimpProblem3D, type Support3D } from './types3d'
import type { WasmBackend3D } from './wasmBackend'

type Components3D = ReturnType<typeof rigidComponents3D>

/** Union-find over shared-node joints: the group (root body) of every rigid body,
 * matching the grouping of the design-time support check in `design3d.ts`. */
export function jointGroups3D({ count, joints }: Pick<Components3D, 'count' | 'joints'>) {
  const parents = Int32Array.from({ length: count }, (_, i) => i)
  const root = (body: number) => {
    while (body !== parents[body]) {
      parents[body] = parents[parents[body]]
      body = parents[body]
    }
    return body
  }
  for (const bodies of joints.values()) {
    const first = root(bodies.values().next().value!)
    for (const body of bodies) parents[root(body)] = first
  }
  return parents.map((_, body) => root(body))
}

/** Rigid-body modes at a point in normalized coordinates (same rows as `design3d.ts`). */
function rigidModes3D(position: ArrayLike<number>, scale: number) {
  const [x, y, z] = Array.from(position, value => value / scale - 0.5)
  return [[1, 0, 0, 0, z, -y], [0, 1, 0, -z, 0, x], [0, 0, 1, y, -x, 0]]
}

/**
 * Bodies that move in some mechanism of the support and shared-node constraints of
 * `rigidComponentsStable3D`. The constraint rows are eliminated in the same column order
 * (6 rigid modes per body). A column without a pivot spans one null-space vector; back
 * substitution gives its support, and a body moves exactly when some basis vector is
 * nonzero on its columns. A rigidly fixed body is never reported, however it is joined.
 */
export function mechanismBodies3D({ count, firstBody, joints }: Components3D, supports: readonly Support3D[],
  scale: number, position: (node: number) => ArrayLike<number>) {
  const pivots = new Map<number, Map<number, number>>()
  const addRow = (modes: readonly number[], a: number, b = -1) => {
    const row = new Map<number, number>()
    modes.forEach((value, i) => {
      if (!value) return
      row.set(6 * a + i, value)
      if (b >= 0) row.set(6 * b + i, -value)
    })
    while (row.size) {
      let column = Infinity
      for (const key of row.keys()) column = Math.min(column, key)
      const value = row.get(column)!
      row.delete(column)
      if (Math.abs(value) <= 1e-10) continue
      const pivot = pivots.get(column)
      if (!pivot) {
        for (const [key, coefficient] of row) row.set(key, coefficient / value)
        pivots.set(column, row)
        return
      }
      for (const [key, coefficient] of pivot) row.set(key, (row.get(key) ?? 0) - coefficient * value)
    }
  }
  for (const support of supports) {
    const body = firstBody[support.node]
    if (!(body >= 0)) continue
    const modes = rigidModes3D(position(support.node), scale)
    for (const [x, y, z] of supportDirections3D(support)) addRow(modes[0].map((value, i) => x * value + y * modes[1][i] + z * modes[2][i]), body)
  }
  for (const [node, bodies] of joints) {
    const first = firstBody[node]
    const modes = rigidModes3D(position(node), scale)
    for (const body of bodies) if (body !== first) for (const row of modes) addRow(row, first, body)
  }
  const moving = new Uint8Array(count)
  const columns = [...pivots.keys()].sort((a, b) => b - a)
  const vector = new Float64Array(6 * count)
  for (let free = 0; free < 6 * count; free++) {
    if (pivots.has(free)) continue
    moving[Math.floor(free / 6)] = 1
    // Pivot rows only reference larger columns, so the vector vanishes above `free`.
    vector[free] = 1
    for (const column of columns) {
      if (column > free) continue
      let value = 0
      for (const [key, coefficient] of pivots.get(column)!) value -= coefficient * vector[key]
      vector[column] = value
      if (Math.abs(value) > 1e-9) moving[Math.floor(column / 6)] = 1
    }
    vector.fill(0, 0, free + 1)
  }
  return moving
}

/** Nodes with an explicit nodal or surface load in any case, before constraint projection
 * and without self-weight. A load on a fully restrained node is still marked here even
 * though it vanishes from the projected right-hand side. */
function externalLoadNodes3D(problem: SimpProblem3D, mesh: AdaptiveMesh3D | undefined,
  setup: { loaded: Uint8Array; gravity?: unknown }) {
  // Without gravity the boundary assembly already marked exactly these nodes before projection.
  if (!setup.gravity) return setup.loaded
  const loaded = new Uint8Array(setup.loaded.length)
  const nodal = mesh ? adaptiveBoundary3D(problem, mesh).loadCases : problem.loadCases
  const regions = compileBoundaryRegions3D(problem, mesh).cases
  nodal.forEach(({ forces }, i) => {
    for (const { node, fx, fy, fz } of [...forces, ...regions[i]]) {
      if ((fx || fy || fz) && node >= 0 && node < loaded.length) loaded[node] = 1
    }
  })
  return loaded
}

/** Reanalyze a thresholded design on its FEA mesh at full solid modulus.
 *
 * Face-connected bodies joined through shared nodes or edges form one group.
 * Groups without a support or prescribed solid are dropped as free islands
 * (`disconnectedRemoved`). If the retained structure is not rigidly supported,
 * the bodies that move in a mechanism (for example a speck hanging on a single
 * support node, or an appendage hinged on one edge of a supported body) are
 * dropped (`unstableRemoved`), provided the removal keeps every prescribed solid
 * and leaves material at every explicitly loaded node. Self-weight does not protect
 * a body. Explicit loads protect it even when the load sits on a restrained node and
 * vanishes from the projected right-hand side. A rigid joint (three non-collinear
 * shared nodes) is a load path and is kept. Each removed element is counted once.
 *
 * With design symmetry and a symmetric thresholded field, removal is orbit-consistent:
 * an element is removed together with its whole symmetry orbit, so the verified
 * design keeps the exact symmetry even when supports differ across an orbit. A free
 * island whose orbit has a loaded or prescribed-solid member elsewhere is kept whole.
 * A mechanism that cannot be resolved by such safe pruning is a
 * `componentSupport3dError`; an explicitly loaded node that loses its material to
 * island removal is an `attachment3dError`. */
export function verifyDesign3D(problem: SimpProblem3D, density: Float64Array, threshold: number, backend?: WasmBackend3D) {
  const { grid, material, elementType = 'hex8' } = problem
  if (problem.params.overhang !== undefined && elementType === 'adaptiveTet4') throw new ProblemError3D('settings3dError')
  const mesh = elementType === 'adaptiveTet4' ? problem.mesh ?? generateAdaptiveMesh3D(problem) : undefined
  const input = mesh ? { ...problem, mesh } : problem
  const setup = validateProblem3D(input)
  if (density.length !== setup.solid.length || !Number.isFinite(threshold) || threshold < 0 || threshold > 1
    || density.some(value => !Number.isFinite(value))) throw new ProblemError3D('settings3dError')

  const binary = density.map((value, e) => Number(!setup.voidMask[e] && (setup.solid[e] || value >= threshold)))
  const voidMask = Uint8Array.from(binary, value => 1 - value)
  const { nodes, neighbors, width, faceCount } = elementTopology3D(grid, elementType, binary, mesh)
  const nodeCount = setup.fixed.length / 3
  const components = () => rigidComponents3D(voidMask, nodeCount,
    e => neighbors.subarray(faceCount * e, faceCount * (e + 1)),
    e => nodes.subarray(width * e, width * (e + 1)))
  const elementNodes = (e: number) => nodes.subarray(width * e, width * (e + 1))
  const supports = new Uint8Array(nodeCount)
  for (const support of setup.supports) {
    if (support.fixX || support.fixY || support.fixZ || support.directions?.length) supports[support.node] = 1
  }
  const external = externalLoadNodes3D(input, mesh, setup)
  const position = (n: number) => mesh ? mesh.positions.subarray(3 * n, 3 * n + 3) : nodePosition(grid, n)
  const scale = Math.max(grid.widthMm, grid.heightMm, grid.depthMm)
  // Nodes touching the thresholded design before pruning.
  const touched = new Uint8Array(nodeCount)
  for (let e = 0; e < binary.length; e++) if (binary[e]) for (const n of elementNodes(e)) touched[n] = 1
  const protectedElement = (e: number) => setup.solid[e] === 1 || elementNodes(e).some(n => external[n] === 1)

  // Symmetry orbits (CSR), used only when the thresholded field is orbit-symmetric.
  const { representatives } = setup
  let orbitStart: Int32Array | undefined, orbitMembers: Int32Array | undefined
  if (representatives.some((rep, e) => rep !== e) && binary.every((value, e) => value === binary[representatives[e]])) {
    orbitStart = new Int32Array(binary.length + 1)
    for (const rep of representatives) orbitStart[rep + 1]++
    for (let e = 0; e < binary.length; e++) orbitStart[e + 1] += orbitStart[e]
    const fill = orbitStart.slice(0, binary.length)
    orbitMembers = new Int32Array(binary.length)
    for (let e = 0; e < binary.length; e++) orbitMembers[fill[representatives[e]]++] = e
  }
  const marks = new Uint8Array(binary.length)
  /** Extend the marks to whole orbits. With `keepProtected`, an orbit whose unmarked members
   * include a loaded or prescribed-solid element is kept whole instead. */
  const extendToOrbits = (keepProtected: boolean) => {
    if (!orbitStart || !orbitMembers) return
    // Orbits are disjoint, so deciding one never changes the marks another orbit sees.
    const decided = new Uint8Array(binary.length)
    for (let e = 0; e < binary.length; e++) {
      const rep = representatives[e]
      if (!marks[e] || decided[rep]) continue
      decided[rep] = 1
      const members = orbitMembers.subarray(orbitStart[rep], orbitStart[rep + 1])
      const keep = keepProtected && members.some(member => binary[member] && !marks[member] && protectedElement(member))
      for (const member of members) marks[member] = keep ? 0 : 1
    }
  }
  /** Removing the marked elements keeps every prescribed solid and leaves material at every
   * explicitly loaded node that has material now. */
  const safeRemoval = () => {
    const remaining = new Uint8Array(nodeCount)
    for (let e = 0; e < binary.length; e++) if (binary[e] && !marks[e]) for (const n of elementNodes(e)) remaining[n] = 1
    for (let e = 0; e < binary.length; e++) {
      if (!binary[e] || !marks[e]) continue
      if (setup.solid[e] || elementNodes(e).some(n => external[n] && !remaining[n])) return false
    }
    return true
  }
  /** Remove the marked elements. Returns the number of removed elements. */
  const removeMarked = () => {
    let removed = 0
    for (let e = 0; e < binary.length; e++) {
      if (!marks[e] || !binary[e]) continue
      voidMask[e] = 1
      binary[e] = 0
      removed++
    }
    marks.fill(0)
    return removed
  }

  let disconnectedRemoved = 0, unstableRemoved = 0
  let retained = components()
  for (;;) {
    // Free islands: groups with neither a support nor a prescribed solid.
    const groups = jointGroups3D(retained)
    const anchored = new Uint8Array(retained.count)
    for (let e = 0; e < binary.length; e++) {
      if (!binary[e]) continue
      if (setup.solid[e] || elementNodes(e).some(n => supports[n])) anchored[groups[retained.components[e]]] = 1
    }
    let floating = false
    for (let e = 0; e < binary.length; e++) {
      if (!binary[e] || anchored[groups[retained.components[e]]]) continue
      marks[e] = 1
      floating = true
    }
    // A loaded island is still removed here; the attachment check below reports it.
    if (floating) extendToOrbits(true)
    const islands = floating ? removeMarked() : 0
    if (islands) {
      disconnectedRemoved += islands
      retained = components()
      continue
    }
    if (!retained.count || rigidComponentsStable3D(retained, setup.supports, scale, position)) break
    // Mechanisms: drop the moving bodies (with their orbits) when that is safe. Removing bodies
    // never fixes another moving body, so an unsafe removal is a genuine support error.
    const moving = mechanismBodies3D(retained, setup.supports, scale, position)
    for (let e = 0; e < binary.length; e++) if (binary[e] && moving[retained.components[e]]) marks[e] = 1
    extendToOrbits(false)
    if (!safeRemoval()) throw new ProblemError3D('componentSupport3dError')
    const removed = removeMarked()
    if (!removed) throw new ProblemError3D('componentSupport3dError')
    unstableRemoved += removed
    retained = components()
  }
  for (let n = 0; n < nodeCount; n++) {
    if (external[n] && touched[n] && retained.firstBody[n] < 0) throw new ProblemError3D('attachment3dError')
  }
  for (const force of setup.forces) {
    if (force.some((value, d) => value !== 0 && retained.firstBody[Math.floor(d / 3)] < 0)) {
      throw new ProblemError3D('attachment3dError')
    }
  }
  if (!retained.count || !rigidComponentsStable3D(retained, setup.supports, scale, position)) {
    throw new ProblemError3D('componentSupport3dError')
  }

  const cellVolume = cellSize(grid).reduce((a, b) => a * b)
  let volume = 0
  for (let e = 0; e < binary.length; e++) {
    if (binary[e]) volume += mesh?.volumes[e] ?? cellVolume * (elementType === 'tet4' ? tetVolumeFraction(e % 5) : 1)
  }
  const analysis = new Analysis3D(input, setup.fixed, setup.forces, backend, setup.directions,
    gravityIntegration3D(input, voidMask, mesh), voidMask)
  try {
    const equilibrium = analysis.solve(binary, 1, 1e-6)
    return { density: binary, disconnectedRemoved, unstableRemoved, vonMises: analysis.vonMises,
      ...equilibrium, ...analysis.stressSummary(binary, voidMask), engine: analysis.engine,
      solidFraction: volume / (grid.widthMm * grid.heightMm * grid.depthMm),
      mass: volume * material.densityKgM3 * 1e-6,
      ...(problem.params.overhang && { overhang: overhangStatus3D(grid, binary, problem.params.overhang, 0.5, setup.brickMasks) }) }
  } finally {
    analysis.setBackend()
  }
}

export type VerificationResult3D = ReturnType<typeof verifyDesign3D>
