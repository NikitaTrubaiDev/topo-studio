import { generateAdaptiveMesh3D } from './adaptiveMesh3d'
import { rigidComponents3D, rigidComponentsStable3D } from './design3d'
import { tetVolumeFraction } from './elementT4'
import { gravityIntegration3D } from './loads3d'
import { elementTopology3D } from './mesh3d'
import { Analysis3D, validateProblem3D } from './simp3d'
import { cellSize, nodePosition, ProblemError3D, type SimpProblem3D } from './types3d'
import type { WasmBackend3D } from './wasmBackend'

/** Union-find over shared-node joints: the group (root body) of every rigid body,
 * matching the grouping of the design-time support check in `design3d.ts`. */
export function jointGroups3D({ count, joints }: Pick<ReturnType<typeof rigidComponents3D>, 'count' | 'joints'>) {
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

/** Reanalyze a thresholded design on its FEA mesh at full solid modulus.
 *
 * Face-connected bodies joined through shared nodes or edges form one group.
 * Groups without a support or prescribed solid are dropped as free islands
 * (`disconnectedRemoved`). If the retained structure is not rigidly supported,
 * unstable groups that carry no external nodal load and contain no prescribed
 * solid (for example a speck hanging on a single support node or edge) are
 * dropped as well (`unstableRemoved`), self-weight included. Any remaining
 * instability is a `componentSupport3dError`. */
export function verifyDesign3D(problem: SimpProblem3D, density: Float64Array, threshold: number, backend?: WasmBackend3D) {
  const { grid, material, elementType = 'hex8' } = problem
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
  const loaded = new Uint8Array(nodeCount)
  for (const force of setup.forces) force.forEach((value, d) => { if (value !== 0) loaded[Math.floor(d / 3)] = 1 })
  const position = (n: number) => mesh ? mesh.positions.subarray(3 * n, 3 * n + 3) : nodePosition(grid, n)
  const scale = Math.max(grid.widthMm, grid.heightMm, grid.depthMm)
  const remove = (labels: Int32Array, groups: Int32Array, keep: (group: number) => boolean) => {
    let removed = 0
    for (let e = 0; e < binary.length; e++) {
      if (!binary[e] || keep(groups[labels[e]])) continue
      voidMask[e] = 1
      binary[e] = 0
      removed++
    }
    return removed
  }

  const initial = components()
  const initialGroups = jointGroups3D(initial)
  const anchored = new Uint8Array(initial.count)
  for (let e = 0; e < binary.length; e++) {
    if (!binary[e]) continue
    if (setup.solid[e] || elementNodes(e).some(n => supports[n])) anchored[initialGroups[initial.components[e]]] = 1
  }
  const disconnectedRemoved = remove(initial.components, initialGroups, group => anchored[group] === 1)
  let retained = components()
  let unstableRemoved = 0
  if (retained.count && !rigidComponentsStable3D(retained, setup.supports, scale, position)) {
    const groups = jointGroups3D(retained)
    const sample = new Int32Array(retained.count).fill(-1)
    const required = new Uint8Array(retained.count)
    for (let e = 0; e < binary.length; e++) {
      if (!binary[e]) continue
      const group = groups[retained.components[e]]
      if (sample[group] < 0) sample[group] = elementNodes(e)[0]
      if (setup.solid[e] || elementNodes(e).some(n => loaded[n])) required[group] = 1
    }
    // Marking one node of a group asks the elimination for that group's full rank only.
    const probe = new Uint8Array(nodeCount)
    const keep = new Uint8Array(retained.count).fill(1)
    for (let group = 0; group < retained.count; group++) {
      if (sample[group] < 0 || required[group]) continue
      probe[sample[group]] = 1
      if (!rigidComponentsStable3D(retained, setup.supports, scale, position, probe)) keep[group] = 0
      probe[sample[group]] = 0
    }
    unstableRemoved = remove(retained.components, groups, group => keep[group] === 1)
    if (unstableRemoved) retained = components()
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
      mass: volume * material.densityKgM3 * 1e-6 }
  } finally {
    analysis.setBackend()
  }
}

export type VerificationResult3D = ReturnType<typeof verifyDesign3D>
