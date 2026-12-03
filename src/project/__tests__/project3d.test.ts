import { readFileSync } from 'node:fs'
import { expect, it } from 'vitest'
import { generateAdaptiveMesh3D } from '../../solver3d/adaptiveMesh3d'
import { defaultImplicitSettings, shellInfillDefaults } from '../../solver3d/implicitSdf'
import { LevelSet3D } from '../../solver3d/levelSet3d'
import { makePreset3D, defaultParams3D } from '../../solver3d/presets3d'
import { Simp3D } from '../../solver3d/simp3d'
import { appVersion } from '../../version'
import { encodeValue, decodeValue } from '../codec3d'
import { parseProject3D, serializeProject3D } from '../project3d'
import { fixtureGrid, fixtureRun, projectFixture } from './fixtures3d'

it('matches the package version', () => {
  expect(appVersion).toBe(JSON.parse(readFileSync(new URL('../../../package.json', import.meta.url), 'utf8')).version)
})

it.each([Float64Array, Float32Array, Uint8Array, Uint32Array, Int32Array])('round-trips %s and empty arrays', Type => {
  const data = Type.of(9, -1, 0.75, Infinity)
  expect(decodeValue(encodeValue(data))).toEqual(data)
  expect(decodeValue(encodeValue(new Type(0)))).toEqual(new Type(0))
})

it('preserves non-finite numbers, negative zero and large little-endian arrays', () => {
  expect(decodeValue(encodeValue([NaN, Infinity, -Infinity, -0]))).toEqual([NaN, Infinity, -Infinity, -0])
  expect(encodeValue(Uint32Array.of(0x04030201))).toEqual({ $typed: 'u32', length: 1, data: 'AQIDBA==' })
  const large = new Float64Array(4_000_000)
  large[0] = -1.2345
  large[large.length - 1] = Math.PI
  const restored = decodeValue(encodeValue(large)) as Float64Array
  expect(restored.length).toBe(large.length)
  expect(restored.every((n, i) => n === large[i])).toBe(true)
})

it.each([false, true])('round-trips geometry, boundary, implicit settings and verification (CAD=%s)', cad => {
  const project = projectFixture(cad)
  project.mode = 'implicit3d'
  project.implicit = { settings: { ...defaultImplicitSettings, ...shellInfillDefaults, style: 'shellInfill' },
    latticeMemory: { tpmsLattice: { lattice: 'diamond', cellSizeMm: 8 } }, surfaceTension: 0.24, color: 'aluminum', exportResolution: 64 }
  const facets = Float64Array.of(0, 0, 0, 0, 1, 0, 0, 0, 1)
  project.boundary = {
    supports: [{ node: 1, fixX: true, fixY: true, fixZ: true }],
    supportRegions: [{ id: 'boundary-2', kind: 'pin', restraint: 'radial',
      target: { kind: 'bore', center: [0, 0, 0], axis: [1, 0, 0], radiusMm: 1, lengthMm: 2, facets } }],
    loadCases: [{ id: 'case-4', forces: [{ node: 2, fx: 0, fy: -50, fz: 0 }],
      loads: [{ id: 'boundary-3', kind: 'pressure', pressureMPa: 2,
        target: { kind: 'face', center: [0, 0, 0], normal: [1, 0, 0], areaMm2: 0.5, facets } }] }],
  }
  expect(parseProject3D(serializeProject3D(project))).toEqual(project)
  project.boundary.supportRegions![0].target = { ...project.boundary.supportRegions![0].target, facets: new Float64Array(8) } as never
  expect(() => parseProject3D(serializeProject3D(project))).toThrow(expect.objectContaining({ code: 'field',
    field: 'boundary.supportRegions[0].target.facets' }))
})

it('distinguishes malformed JSON, formats, versions, enums, fields and array dimensions', () => {
  expect(() => parseProject3D('{')).toThrow(expect.objectContaining({ code: 'json' }))
  const p = projectFixture(true)
  for (const [invalid, code, field] of [
    [{ ...p, format: '2d' }, 'format'],
    [{ ...p, schemaVersion: 2 }, 'version'],
    [{ ...p, mode: 'implicit3d' }, 'field', 'implicit'],
    [{ ...p, mode: 'pdf' }, 'mode'],
    [{ ...p, view: { ...p.view, mode: 'heat' } }, 'field', 'view.mode'],
    [{ ...p, params: { ...p.params, volFrac: NaN } }, 'field', 'params.volFrac'],
    [{ ...p, solved: { ...p.solved, frame: { ...p.solved!.frame, density: p.solved!.frame.density.slice(1) } } },
      'dimensions', 'solved.frame.density'],
  ] as const) {
    expect(() => parseProject3D(serializeProject3D(invalid as never))).toThrow(expect.objectContaining({ code, ...(field && { field }) }))
  }
  expect(() => decodeValue({ $typed: 'f64', length: 2, data: 'AAAAAAAAAAA=' })).toThrow(expect.objectContaining({ code: 'dimensions' }))
  expect(() => decodeValue({ $typed: 'u8', length: 1, data: 'A*==' })).toThrow(expect.objectContaining({ code: 'field' }))
})

it('round-trips an adaptive mesh and rejects inconsistent neighbor and stress arrays', () => {
  const mesh = generateAdaptiveMesh3D(makePreset3D('cantilever3d', fixtureGrid, defaultParams3D, undefined, 'adaptiveTet4'))
  const project = projectFixture(true)
  project.mesh.elementType = 'adaptiveTet4'
  project.solved = { ...fixtureRun(mesh.stats.elements), refinedMesh: mesh }
  expect(parseProject3D(serializeProject3D(project))).toEqual(project)
  project.solved.refinedMesh = { ...mesh, neighbors: mesh.neighbors.slice(1) }
  expect(() => parseProject3D(serializeProject3D(project))).toThrow(expect.objectContaining({
    code: 'dimensions', field: 'solved.refinedMesh.neighbors',
  }))
  project.solved.refinedMesh = undefined
  project.solved.frame.vonMises = new Float64Array(0)
  expect(parseProject3D(serializeProject3D(project))).toEqual(project)
  project.solved.frame.vonMises = new Float64Array(mesh.stats.elements + 1)
  expect(() => parseProject3D(serializeProject3D(project))).toThrow(expect.objectContaining({
    code: 'dimensions', field: 'solved.frame.vonMises',
  }))
})

it('round-trips the optional constrained stress sample and validates its range', () => {
  const project = projectFixture()
  const sample = project.solved!.samples[0]
  sample.maxVonMises = 20
  sample.stressPeakMPa = 12
  expect(parseProject3D(serializeProject3D(project)).solved!.samples[0]).toEqual(sample)
  sample.stressPeakMPa = -1
  expect(() => parseProject3D(serializeProject3D(project))).toThrow(expect.objectContaining({
    code: 'field', field: 'solved.samples[0].stressPeakMPa',
  }))
})

const maxDelta = (a: Float64Array, b: Float64Array) => a.reduce((max, value, i) => Math.max(max, Math.abs(value - b[i])), 0)

it.each([false, true])('round-trips a projected SIMP checkpoint and resumes on JS (stress=%s)', stress => {
  const params = { ...defaultParams3D, heaviside: true, continuation: 'adaptive' as const,
    solveTolerance: 'strict' as const, changeTol: 0,
    ...(stress && { stressConstraint: { maxStressMPa: 30, warmupIterations: 0 } }) }
  const problem = makePreset3D('cantilever3d', fixtureGrid, params)
  const original = new Simp3D(problem)
  let frame = original.step()
  for (let i = 1; i < 10; i++) frame = original.step()
  const { displacements: _unused, ...storedFrame } = frame
  const p = projectFixture(true)
  p.params = params
  const checkpoint = { kind: 'simp' as const, ...original.continuationState(), maxIter: params.maxIter }
  p.solved = { state: 'paused', frame: storedFrame, samples: [], solver: checkpoint }
  const { solver } = parseProject3D(serializeProject3D(p)).solved!
  if (solver?.kind !== 'simp') throw new Error('Missing SIMP state')
  expect(encodeValue(solver)).toEqual(encodeValue(checkpoint))
  const restored = new Simp3D(problem, { ...solver, preserveDesign: true })
  expect(encodeValue(restored.continuationState())).toEqual(encodeValue(original.continuationState()))
  if (stress) expect(solver.optimizer?.mma).toBeDefined()
  // Strict PCG uses a 1e-6 residual tolerance after iteration 10.
  for (let i = 0; i < 2; i++) {
    const a = original.step(), b = restored.step()
    expect(b.iteration).toBe(a.iteration)
    expect(b.beta).toBe(a.beta)
    expect(restored.continuationState().stressStart).toBe(original.continuationState().stressStart)
    expect(maxDelta(a.density, b.density)).toBeLessThanOrEqual(1e-6)
    expect(maxDelta(original.designDensity, restored.designDensity)).toBeLessThanOrEqual(1e-6)
    expect(Math.abs(b.compliance / a.compliance - 1)).toBeLessThanOrEqual(1e-6)
  }
})

it('round-trips an organic level-set checkpoint and resumes on JS', () => {
  const problem = makePreset3D('cantilever3d', fixtureGrid)
  const original = new LevelSet3D(problem)
  original.step()
  const { displacements: _unused, ...frame } = original.step()
  const p = projectFixture(true)
  p.mode = 'implicit3d'
  p.implicit = { settings: { ...defaultImplicitSettings, style: 'organicBionic' }, latticeMemory: {},
    surfaceTension: 0.24, color: 'bone', exportResolution: 64 }
  const checkpoint = { kind: 'levelSet' as const, ...original.resumeState() }
  p.solved = { state: 'paused', frame, samples: [], solver: checkpoint }
  const { solver } = parseProject3D(serializeProject3D(p)).solved!
  if (solver?.kind !== 'levelSet') throw new Error('Missing level-set state')
  expect(encodeValue(solver)).toEqual(encodeValue(checkpoint))
  const restored = new LevelSet3D(problem, undefined, undefined, solver)
  expect(encodeValue(restored.resumeState())).toEqual(encodeValue(original.resumeState()))
  // Level-set analysis uses a 1e-8 PCG residual tolerance.
  for (let i = 0; i < 2; i++) {
    const a = original.step(), b = restored.step()
    expect(b.iteration).toBe(a.iteration)
    expect(maxDelta(a.density, b.density)).toBeLessThanOrEqual(1e-8)
    expect(maxDelta(a.phi!, b.phi!)).toBeLessThanOrEqual(1e-8)
    expect(Math.abs(b.compliance / a.compliance - 1)).toBeLessThanOrEqual(1e-8)
  }
})
