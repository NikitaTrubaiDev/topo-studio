import { expect, it } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import { extractImplicitSurface, prepareImplicitExport } from '../implicitExport'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, estimateImplicitFill } from '../implicitSdf'
import { diffuseLevelSet3D, LevelSet3D, levelSetRampIterations3D } from '../levelSet3d'
import { boltBracketBores3D, defaultParams3D, makePreset3D, presetGrid3D } from '../presets3d'
import { signedTriangleVolume6 } from '../surface3d'
import { elementIndex, type Grid3D } from '../types3d'
import { loadWasmBackend3D } from '../wasmBackend'

const quality = presetGrid3D([24, 12, 8])
const balanced = presetGrid3D([36, 18, 12])
const parameters = { ...defaultParams3D, volFrac: 0.26, symmetry: 'z' as const }
const organic = { ...defaultImplicitSettings, style: 'organicBionic' as const }

function expectConnectedSolid(phi: Float64Array, { nelx: nx, nely: ny }: Grid3D) {
  const first = phi.findIndex(value => value > 0)
  expect(first).toBeGreaterThanOrEqual(0)
  const seen = new Set([first]), queue = [first]
  const layer = nx * ny
  for (const e of queue) {
    const x = e % nx, y = Math.floor(e / nx) % ny
    for (const next of [x > 0 ? e - 1 : -1, x + 1 < nx ? e + 1 : -1,
      y > 0 ? e - nx : -1, y + 1 < ny ? e + nx : -1, e - layer, e + layer]) {
      if (phi[next] > 0 && !seen.has(next)) {
        seen.add(next)
        queue.push(next)
      }
    }
  }
  expect(seen.size).toBe(phi.reduce((count, value) => count + Number(value > 0), 0))
}

it('starts with solid stock and four open bolt bores', () => {
  const problem = makePreset3D('boltBracket3d', balanced, parameters)
  const solver = new LevelSet3D(problem)
  const { solid, void: cut } = solver.passiveMasks
  const phi = solver.initialPhi(), density = solver.initialDensity()
  expect(solid.some(Boolean)).toBe(true)
  expect(cut.some(Boolean)).toBe(true)
  expect(phi.every((value, e) => value === (cut[e] ? -1 : 1) && density[e] === (cut[e] ? 0 : 1))).toBe(true)
  const bores = boltBracketBores3D(problem.grid)
  const field = buildImplicitField({ ...problem, elementType: 'hex8', density, phi, bores, threshold: 0.5 })
  const evaluate = createImplicitEvaluator(field, organic)
  for (const bore of bores) {
    expect(evaluate(0, bore.y, bore.z)).toBeGreaterThan(0)
    expect(evaluate(bore.depth / 2, bore.y, bore.z)).toBeGreaterThan(0)
    expect(evaluate(bore.depth + 3, bore.y, bore.z)).toBeLessThan(0)
  }
  expect(evaluate(60, 30, 20)).toBeLessThan(0)
  expect(estimateImplicitFill(field, organic)).toBeGreaterThan(0.98)
})

it.each(['cantilever3d', 'boltBracket3d', 'archBridge3d'] as const)('ramps the connected %s to 26% without compliance spikes', async preset => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const grid = preset === 'cantilever3d' ? quality : balanced
  const problem = makePreset3D(preset, grid, parameters)
  const solver = new LevelSet3D(problem, undefined, backend)
  const { solid, void: cut } = solver.passiveMasks
  const fixedVolume = solid.reduce((sum, value) => sum + value, 0) / solid.length
  let previousVolume = 1, previousCompliance = Infinity
  let rampCompliance = Infinity, iteration = 0
  const iterations = 25
  for (let i = 1; i <= iterations; i++) {
    const snapshot = solver.step()
    const { phi } = snapshot
    iteration = snapshot.iteration
    expect(snapshot.iteration).toBe(i)
    expect(snapshot.volFrac).toBeCloseTo(snapshot.targetVolFrac, 8)
    expect(snapshot.volFrac).toBeLessThanOrEqual(previousVolume + 1e-8)
    expect(snapshot.compliance).toBeGreaterThan(0)
    expect(Number.isFinite(snapshot.compliance)).toBe(true)
    const ratio = (snapshot.volFrac - fixedVolume) / (previousVolume - fixedVolume)
    expect(snapshot.compliance).toBeLessThanOrEqual(previousCompliance * 1.00101 / ratio ** 2)
    previousVolume = snapshot.volFrac
    previousCompliance = snapshot.compliance
    if (i === levelSetRampIterations3D) rampCompliance = snapshot.compliance
    expect(snapshot.metrics.mass).toBeGreaterThan(0)
    expect(snapshot.metrics.maxDeflection).toBeGreaterThan(0)
    expect(snapshot.metrics.safetyFactor).toBeGreaterThan(0)
    expect(snapshot.metrics.p95SafetyFactor!).toBeGreaterThanOrEqual(snapshot.metrics.safetyFactor!)
    const layer = grid.nelx * grid.nely
    expect(phi.every((value, e) => value >= -1 && value <= 1 &&
      (!solid[e] || value === 1) && (!cut[e] || value === -1) &&
      value === phi[(grid.nelz - 1 - Math.floor(e / layer)) * layer + e % layer])).toBe(true)
    expectConnectedSolid(phi, grid)
    if (i >= levelSetRampIterations3D && (snapshot.done || i === iterations)) {
      const field = buildImplicitField({ ...problem, elementType: 'hex8', phi, density: snapshot.density,
        bores: preset === 'boltBracket3d' ? boltBracketBores3D(grid) : undefined, threshold: 0.5 })
      expect(Math.abs(estimateImplicitFill(field, organic) - 0.26)).toBeLessThan(0.03)
    }
    if (snapshot.done) break
  }
  expect(solver.engine).toBe('wasm')
  expect(previousVolume).toBeCloseTo(0.26, 8)
  if (preset !== 'cantilever3d') {
    expect(iteration).toBe(iterations)
    expect(previousCompliance).toBeLessThan(0.99 * rampCompliance)
  }
  solver.setBackend()
}, 45000)

it('damps high-frequency level-set gradients more strongly as surface tension rises', () => {
  const grid = presetGrid3D([12, 6, 4])
  const { nelx: nx, nely: ny, nelz: nz } = grid
  const phi = Float64Array.from({ length: nx * ny * nz }, (_, e) => {
    const z = Math.floor(e / (nx * ny)), y = Math.floor(e / nx) % ny, x = e % nx
    return 0.15 * Math.sin(x / 3) + 0.6 * (-1) ** (x + y + z)
  })
  const energy = (field: Float64Array) => {
    let value = 0
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      const e = elementIndex(grid, x, y, z)
      if (x + 1 < nx) value += (field[e + 1] - field[e]) ** 2
      if (y + 1 < ny) value += (field[e + nx] - field[e]) ** 2
      if (z + 1 < nz) value += (field[e + nx * ny] - field[e]) ** 2
    }
    return value
  }
  const values = [0, 0.1, 0.3, 0.8, 1.5].map(tau => energy(diffuseLevelSet3D(grid, phi, tau)))
  expect(values.every((value, i) => i === 0 || value < values[i - 1])).toBe(true)
  expect(values[4]).toBeLessThan(0.01 * values[0])
})

it('continues a tight volume ramp when high surface tension threatens the bridge load paths', async () => {
  const backend = await loadWasmBackend3D()
  const problem = makePreset3D('archBridge3d', quality, { ...parameters, volFrac: 0.12 })
  const solver = new LevelSet3D(problem, { surfaceTension: 1.5 }, backend)
  let frame = solver.step()
  while (!frame.done && frame.iteration < 40) {
    const previousVolume = frame.volFrac
    frame = solver.step()
    expect(frame.volFrac).toBeLessThanOrEqual(previousVolume + 1e-8)
    expect(frame.volFrac).toBeCloseTo(frame.targetVolFrac, 8)
    expectConnectedSolid(frame.phi, quality)
  }
  expect(frame.iteration).toBeGreaterThan(levelSetRampIterations3D)
  expect(frame.volFrac).toBeCloseTo(0.12, 8)
  expect(frame.done).toBe(true)
  expect(solver.engine).toBe('wasm')
  solver.setBackend()
}, 30000)

it('matches WASM SIMD and JavaScript level-set solutions across load cases', async () => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const problem = makePreset3D('cantilever3d', presetGrid3D([12, 6, 4]), parameters)
  const [load] = problem.loadCases
  problem.loadCases = [load, { id: 'torsion', forces: load.forces.map(force => ({ ...force, fy: 0, fz: 35 })) }]
  const wasm = new LevelSet3D(problem, undefined, backend), js = new LevelSet3D(problem)
  const relative = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let error = 0, norm = 0
    for (let i = 0; i < a.length; i++) {
      error += (a[i] - b[i]) ** 2
      norm += b[i] ** 2
    }
    return Math.sqrt(error / norm)
  }
  for (let i = 0; i < levelSetRampIterations3D + 2; i++) {
    const a = wasm.step(), b = js.step()
    expect(relative([a.compliance, a.volFrac], [b.compliance, b.volFrac])).toBeLessThan(1e-5)
    expect(relative(a.phi, b.phi)).toBeLessThan(1e-5)
    expect(relative(a.vonMises, b.vonMises)).toBeLessThan(1e-5)
    for (let c = 0; c < a.displacements.length; c++) {
      expect(relative(a.displacements[c], b.displacements[c])).toBeLessThan(1e-5)
    }
  }
  expect(wasm.engine).toBe('wasm')
  wasm.setBackend()
}, 30000)

it.each(['boltBracket3d', 'archBridge3d'] as const)('exports the solved %s as watertight STL and OBJ', async preset => {
  const backend = await loadWasmBackend3D()
  const problem = makePreset3D(preset, quality, parameters)
  const solver = new LevelSet3D(problem, undefined, backend)
  let frame = solver.step()
  while (frame.iteration < levelSetRampIterations3D) frame = solver.step()
  solver.setBackend()
  const field = buildImplicitField({ ...problem, elementType: 'hex8', phi: frame.phi, density: frame.density,
    bores: preset === 'boltBracket3d' ? boltBracketBores3D(quality) : undefined, threshold: 0.5 })
  const surface = extractImplicitSurface(field, organic, 96)
  const { vertices, triangles } = surface
  const parents = Int32Array.from({ length: vertices.length / 3 }, (_, vertex) => vertex)
  const root = (vertex: number) => {
    while (parents[vertex] !== vertex) {
      parents[vertex] = parents[parents[vertex]]
      vertex = parents[vertex]
    }
    return vertex
  }
  for (let i = 0; i < triangles.length; i += 3) {
    const parent = root(triangles[i])
    parents[root(triangles[i + 1])] = parent
    parents[root(triangles[i + 2])] = parent
  }
  const volumes = new Map<number, number>()
  for (let i = 0; i < triangles.length; i += 3) {
    const parent = root(triangles[i])
    const signedVolume = signedTriangleVolume6(vertices, triangles[i], triangles[i + 1], triangles[i + 2], 0) / 6
    volumes.set(parent, (volumes.get(parent) ?? 0) + signedVolume)
  }
  // Internal cavity shells are negative. A second positive shell is a detached solid.
  expect([...volumes.values()].filter(volume => volume > 0)).toHaveLength(1)
  expect([...volumes.values()].reduce((sum, volume) => sum + volume, 0)).toBeGreaterThan(0)
  const result = prepareImplicitExport(field, organic, 96)
  expect(result.valid).toEqual({ stl: true, obj: true })
  expect(new DataView(result.stl!).getUint32(80, true)).toBe(result.triangles)
  expect(new TextDecoder().decode(result.obj!)).toMatch(/^f \d+\/\//m)
}, 30000)

it('provides nonempty translations for every message in all three languages', () => {
  for (const language of languages) {
    expect(Object.keys(dictionaries[language])).toEqual(Object.keys(dictionaries.en))
    expect(Object.values(dictionaries[language]).every(message => message.trim().length > 0)).toBe(true)
  }
})
