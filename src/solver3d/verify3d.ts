import { generateAdaptiveMesh3D } from './adaptiveMesh3d'
import { rigidComponents3D, rigidComponentsStable3D } from './design3d'
import { tetVolumeFraction } from './elementT4'
import { gravityIntegration3D } from './loads3d'
import { elementTopology3D } from './mesh3d'
import { Analysis3D, validateProblem3D } from './simp3d'
import { cellSize, nodePosition, ProblemError3D, type SimpProblem3D } from './types3d'
import type { WasmBackend3D } from './wasmBackend'

/** Reanalyze a thresholded design on its FEA mesh at full solid modulus. */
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
  const { components: labels, count } = components()
  const supports = new Uint8Array(nodeCount)
  for (const support of setup.supports) {
    if (support.fixX || support.fixY || support.fixZ || support.directions?.length) supports[support.node] = 1
  }
  const anchored = new Uint8Array(count)
  for (let e = 0; e < binary.length; e++) {
    if (!binary[e]) continue
    if (setup.solid[e] || nodes.subarray(width * e, width * (e + 1)).some(n => supports[n])) anchored[labels[e]] = 1
  }
  let disconnectedRemoved = 0
  for (let e = 0; e < binary.length; e++) {
    if (!binary[e] || anchored[labels[e]]) continue
    voidMask[e] = 1
    binary[e] = 0
    disconnectedRemoved++
  }
  const retained = components()
  for (const force of setup.forces) {
    if (force.some((value, d) => value !== 0 && retained.firstBody[Math.floor(d / 3)] < 0)) {
      throw new ProblemError3D('attachment3dError')
    }
  }
  const position = (n: number) => mesh ? mesh.positions.subarray(3 * n, 3 * n + 3) : nodePosition(grid, n)
  if (!retained.count || !rigidComponentsStable3D(retained, setup.supports,
    Math.max(grid.widthMm, grid.heightMm, grid.depthMm), position)) throw new ProblemError3D('componentSupport3dError')

  const cellVolume = cellSize(grid).reduce((a, b) => a * b)
  let volume = 0
  for (let e = 0; e < binary.length; e++) {
    if (binary[e]) volume += mesh?.volumes[e] ?? cellVolume * (elementType === 'tet4' ? tetVolumeFraction(e % 5) : 1)
  }
  const analysis = new Analysis3D(input, setup.fixed, setup.forces, backend, setup.directions,
    gravityIntegration3D(input, voidMask, mesh), voidMask)
  try {
    const equilibrium = analysis.solve(binary, 1, 1e-6)
    return { density: binary, disconnectedRemoved, vonMises: analysis.vonMises,
      ...equilibrium, ...analysis.stressSummary(binary, voidMask), engine: analysis.engine,
      solidFraction: volume / (grid.widthMm * grid.heightMm * grid.depthMm),
      mass: volume * material.densityKgM3 * 1e-6 }
  } finally {
    analysis.setBackend()
  }
}

export type VerificationResult3D = ReturnType<typeof verifyDesign3D>
