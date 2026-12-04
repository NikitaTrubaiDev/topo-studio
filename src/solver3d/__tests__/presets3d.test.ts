import { expect, it } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import { materials } from '../../solver/presets'
import { generateAdaptiveMesh3D, maxAdaptiveTetrahedra3D } from '../adaptiveMesh3d'
import { rigidRank3D } from '../design3d'
import { prepareImplicitExport } from '../implicitExport'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, skeletalImplicitThreshold } from '../implicitSdf'
import { parseStl3D } from '../import3d'
import { LevelSet3D, levelSetRampIterations3D } from '../levelSet3d'
import {
  adaptiveResolutions3D, defaultLiquidVolume3D, defaultParams3D, isEngineeringPreset3D, makePreset3D,
  presetCoarseSequencingGrid3D, presetLoadCaseCount3D, presets3D, presetSize3D, presetStudioGrid3D, presetSymmetry3D,
  presetVolumeFraction3D, qualityLabels3D, resolutions3D, resolvePresetGrid3D, skeletalFilterRadius3D, skeletalParams3D,
  studioTier3D, type Preset3D,
} from '../presets3d'
import { coarseProblem3D } from '../sequencing3d'
import { Simp3D, validateProblem3D } from '../simp3d'
import { signedTriangleVolume6, type Surface3D } from '../surface3d'
import { isWatertight } from '../surfaceValidation3d'
import { cellSize, elementCount, elementIndex, maxCellAspectRatio3D, squareFootprint3D, type SimpParams3D, type SimpProblem3D, type Snapshot3D,
  type Vector3D } from '../types3d'
import { preflightAdaptiveSolver3D } from '../unstructuredTet4'
import { prepareMesh3D } from '../voxelize3d'
import { loadWasmBackend3D } from '../wasmBackend'

const implicitParams = (preset: Preset3D) => ({
  ...defaultParams3D, volFrac: defaultLiquidVolume3D, symmetry: presetSymmetry3D(preset, true),
})

const organic = { ...defaultImplicitSettings, style: 'organicBionic' as const }
const engineeringPresets = presets3D.filter(isEngineeringPreset3D)

it.each(presets3D)('%s provides four nested multigrid tiers and an opt-in Studio tier', preset => {
  expect(qualityLabels3D).toHaveLength(4)
  const budgets = [[8_000, 20_000], [18_000, 42_000], [36_000, 72_000], [90_000, 170_000], [220_000, 410_000]]
  let previous = 0
  for (const [tier, [low, high]] of budgets.entries()) {
    const { grid, impossible } = resolvePresetGrid3D(preset, tier === 4 ? studioTier3D : tier)
    const context = `${preset} tier ${tier}`
    expect(impossible, context).toBe(false)
    expect([grid.widthMm, grid.heightMm, grid.depthMm], context).toEqual(Object.values(presetSize3D(preset)))
    // Three 2:1 Galerkin levels stay nested: multiples of 8 from 16 cells, else of 4.
    for (const n of [grid.nelx, grid.nely, grid.nelz]) expect(n % (n >= 16 ? 8 : 4), context).toBe(0)
    expect(elementCount(grid), context).toBeGreaterThanOrEqual(low)
    expect(elementCount(grid), context).toBeLessThanOrEqual(high)
    expect(elementCount(grid), context).toBeGreaterThan(previous)
    previous = elementCount(grid)
    const pitch = cellSize(grid)
    expect(Math.max(...pitch) / Math.min(...pitch), context).toBeLessThanOrEqual(2)
  }
  const studio = presetStudioGrid3D(preset)
  expect(studio).toEqual(resolvePresetGrid3D(preset, studioTier3D).grid)
  expect(resolvePresetGrid3D(preset, studioTier3D, true).grid).toEqual(resolvePresetGrid3D(preset, 3, true).grid)
  const ultra = resolvePresetGrid3D(preset, 3).grid
  for (const grid of [ultra, studio]) {
    const sequence = presetCoarseSequencingGrid3D(preset, grid)
    expect(sequence?.coarseGrid).toEqual([grid.nelx / 2, grid.nely / 2, grid.nelz / 2])
    expect(sequence?.iterations).toBeLessThan(skeletalParams3D.maxIter)
  }
  expect(presetCoarseSequencingGrid3D(preset, resolvePresetGrid3D(preset, 0).grid)).toBeUndefined()
})

it('skips a coarse stage that would consume the whole iteration budget', () => {
  // Review repro: Skeletal Ultra cantilever at 500×60×40 mm with maxIter 40 previewed but failed on Play.
  const short = resolvePresetGrid3D('cantilever3d', 3, false, { widthMm: 500, heightMm: 60, depthMm: 40 }).grid
  expect(presetCoarseSequencingGrid3D('cantilever3d', short)?.coarseGrid).toEqual([short.nelx / 2, short.nely / 2, short.nelz / 2])
  expect(presetCoarseSequencingGrid3D('cantilever3d', short, 40, 40)).toBeUndefined()
  expect(presetCoarseSequencingGrid3D('cantilever3d', short, 40, 41)).toBeDefined()
})

it('resolves every preset at its natural size to its exact hand-picked tier grids', () => {
  const expected: Record<'generic' | 'droneFrame' | 'suspensionUpright' | 'aeroBracket', readonly (readonly [number, number, number])[]> = {
    generic: [[32, 16, 16], [48, 24, 16], [64, 32, 24], [96, 48, 32], [128, 64, 40]],
    droneFrame: [[32, 8, 32], [48, 16, 48], [64, 16, 64], [72, 24, 72], [112, 32, 112]],
    suspensionUpright: [[24, 32, 16], [32, 48, 16], [40, 56, 24], [56, 72, 24], [72, 96, 32]],
    aeroBracket: [[32, 24, 24], [40, 32, 24], [56, 40, 32], [72, 48, 48], [96, 64, 64]],
  }
  for (const preset of presets3D) {
    const tiers = expected[isEngineeringPreset3D(preset) ? preset : 'generic']
    for (const [i, counts] of tiers.entries()) {
      const { grid, impossible } = resolvePresetGrid3D(preset, i === 4 ? studioTier3D : i)
      expect(impossible, `${preset} tier ${i}`).toBe(false)
      expect([grid.nelx, grid.nely, grid.nelz], `${preset} tier ${i}`).toEqual(counts)
    }
  }
})

it('keeps resized presets monotone, within budget and aspect limit, and multigrid-friendly', () => {
  const sizes = [
    { widthMm: 120, heightMm: 60, depthMm: 120 },
    { widthMm: 1000, heightMm: 100, depthMm: 80 },
    { widthMm: 200, heightMm: 200, depthMm: 5 },
    { widthMm: 300, heightMm: 300, depthMm: 300 },
  ] as const
  // Every even candidate loses a boundary feature on its 2:1 coarse stage: these keep a non-sequencing grid.
  const coarseStageRejected = new Set(['droneFrame 1000x100x80 tier 3', 'suspensionUpright 120x60x120 tier 3',
    'suspensionUpright 1000x100x80 tier 3', 'suspensionUpright 1000x100x80 tier 4'])
  for (const preset of ['cantilever3d', 'droneFrame', 'suspensionUpright', 'aeroBracket'] as const) {
    for (const size of sizes) {
      let previous = 0
      for (const tier of [0, 1, 2, 3, studioTier3D]) {
        const budget = elementCount(resolvePresetGrid3D(preset, tier).grid)
        const { grid, impossible } = resolvePresetGrid3D(preset, tier, false, size)
        const context = `${preset} ${size.widthMm}x${size.heightMm}x${size.depthMm} tier ${tier}`
        const counts = [grid.nelx, grid.nely, grid.nelz]
        const pitch = cellSize(grid)
        expect(impossible, context).toBe(false)
        expect(elementCount(grid), context).toBeLessThanOrEqual(budget)
        expect(Math.max(...pitch) / Math.min(...pitch), context).toBeLessThanOrEqual(maxCellAspectRatio3D)
        expect(elementCount(grid), context).toBeGreaterThan(previous)
        previous = elementCount(grid)
        if (tier >= 3 && Math.min(...counts) >= 8 && !coarseStageRejected.has(context)) {
          for (const n of counts) expect(n % 2, context).toBe(0)
          if (!(preset === 'suspensionUpright' && tier === 3 && size.widthMm === 300)) {
            expect(presetCoarseSequencingGrid3D(preset, grid)?.coarseGrid, context).toEqual(counts.map(n => n / 2))
          }
        }
        if (coarseStageRejected.has(context)) expect(presetCoarseSequencingGrid3D(preset, grid), context).toBeUndefined()
        if (size.widthMm === 120 && size.heightMm === 60 && size.depthMm === 120 && (preset === 'cantilever3d' || preset === 'droneFrame')) {
          expect(Math.max(...pitch) / Math.min(...pitch), context).toBeLessThanOrEqual(1.6)
          if (tier >= 3) {
            for (const n of counts) expect(n % 8, context).toBe(0)
            expect(presetCoarseSequencingGrid3D(preset, grid)?.coarseGrid, context).toEqual(counts.map(n => n / 2))
          }
        }
      }
    }
  }
})

it('prefers sequencing-eligible Ultra/Studio grids over larger multiples that drop below the cutoff', () => {
  const uprightTall = resolvePresetGrid3D('suspensionUpright', 3, false, { widthMm: 100, heightMm: 200, depthMm: 100 }).grid
  expect([uprightTall.nelx, uprightTall.nely, uprightTall.nelz]).toEqual([36, 72, 36])
  expect(elementCount(uprightTall)).toBe(93_312)
  expect(presetCoarseSequencingGrid3D('suspensionUpright', uprightTall)?.coarseGrid).toEqual([18, 36, 18])
})

it('skips sequencing-eligible grids whose 2:1 coarse stage loses a preset feature', () => {
  // 58x28x58 sequenced on 29x14x29, which lost an attachment and failed on Start.
  const uprightSquare = resolvePresetGrid3D('suspensionUpright', 3, false, { widthMm: 120, heightMm: 60, depthMm: 120 }).grid
  expect([uprightSquare.nelx, uprightSquare.nely, uprightSquare.nelz]).toEqual([56, 24, 56])
  expect(presetCoarseSequencingGrid3D('suspensionUpright', uprightSquare)).toBeUndefined()
  // 248x24x16 (coarse 124x12x8) failed the same way; the non-sequencing baseline keeps every feature.
  const drone = resolvePresetGrid3D('droneFrame', 3, false, { widthMm: 1000, heightMm: 100, depthMm: 80 }).grid
  expect([drone.nelx, drone.nely, drone.nelz]).toEqual([248, 25, 20])
  expect(presetCoarseSequencingGrid3D('droneFrame', drone)).toBeUndefined()
  // Presets without boundary features keep their even Ultra/Studio grids.
  const beam = resolvePresetGrid3D('cantilever3d', 3, false, { widthMm: 1000, heightMm: 100, depthMm: 80 }).grid
  expect(presetCoarseSequencingGrid3D('cantilever3d', beam)?.coarseGrid).toEqual([beam.nelx / 2, beam.nely / 2, beam.nelz / 2])
})

it('validates the remapped coarse stage of every sequencing grid the Ultra/Studio preset selection emits', () => {
  // Coarse stages that pass the cheap feature check but still lose an attachment after the 2:1 remap.
  // Start falls back to a plain fine-grid run for these (see the worker regression).
  const safetyNet = new Set(['suspensionUpright 120x60x120 tier 4', 'suspensionUpright 100x200x100 tier 3',
    'droneFrame 1000x100x80 tier 4'])
  let sequenced = 0, combos = 0
  for (const preset of presets3D) {
    const natural = presetSize3D(preset)
    const sizes = [natural, { widthMm: 120, heightMm: 60, depthMm: 120 }, { widthMm: 1000, heightMm: 100, depthMm: 80 },
      { ...natural, widthMm: 2 * natural.widthMm }, { widthMm: 100, heightMm: 200, depthMm: 100 }]
    for (const size of sizes) for (const tier of [3, studioTier3D]) {
      combos++
      const grid = resolvePresetGrid3D(preset, tier, false, size).grid
      const sequencing = presetCoarseSequencingGrid3D(preset, grid)
      const context = `${preset} ${size.widthMm}x${size.heightMm}x${size.depthMm} tier ${tier}`
      if (!sequencing) {
        expect(safetyNet.has(context), context).toBe(false)
        continue
      }
      // The skeletal problem the workbench builds (sequencing is only used by the skeletal SIMP solve).
      const symmetry = presetSymmetry3D(preset, true)
      const params: SimpParams3D = { ...defaultParams3D, ...skeletalParams3D, volFrac: presetVolumeFraction3D(preset, true),
        symmetry: symmetry === 'xzDiag' && !squareFootprint3D(grid) ? 'xz' : symmetry, rmin: skeletalFilterRadius3D(grid), sequencing }
      const validate = () => validateProblem3D(coarseProblem3D(makePreset3D(preset, grid, params, materials.steel)))
      if (safetyNet.has(context)) expect(validate, context).toThrow(expect.objectContaining({ code: 'attachment3dError' }))
      else {
        expect(validate, context).not.toThrow()
        sequenced++
      }
    }
  }
  expect(combos).toBe(70)
  expect(sequenced).toBe(63)
}, 180_000)

it('preserves preset features and solvable boundaries when resizing thin parts', () => {
  const uprightGrid = resolvePresetGrid3D('suspensionUpright', 1, false, { widthMm: 100, heightMm: 100, depthMm: 1 }).grid
  expect([uprightGrid.nelx, uprightGrid.nely, uprightGrid.nelz]).toEqual([150, 150, 1])
  const upright = makePreset3D('suspensionUpright', uprightGrid)
  expect(() => validateProblem3D(upright)).not.toThrow()
  for (const load of upright.loadCases.flatMap(loadCase => loadCase.loads ?? [])) {
    if (load.kind !== 'gravity' && load.target.kind !== 'point') expect(load.target.facets.length, load.id).toBeGreaterThan(0)
  }

  const bracketGrid = resolvePresetGrid3D('boltBracket3d', 0, false, { widthMm: 20, heightMm: 80, depthMm: 2 }).grid
  expect([bracketGrid.nelx, bracketGrid.nely, bracketGrid.nelz]).toEqual([26, 105, 3])
  const bracket = makePreset3D('boltBracket3d', bracketGrid)
  expect(bracket.analyticalFeatures).toHaveLength(8)
  expect(bracket.supports.length).toBeLessThan((bracketGrid.nely + 1) * (bracketGrid.nelz + 1))
  expect(() => validateProblem3D(bracket)).not.toThrow()

  // Cached Studio resolutions stay isolated from caller mutations.
  const first = resolvePresetGrid3D('aeroBracket', studioTier3D, false, { widthMm: 100, heightMm: 100, depthMm: 1 })
  const snapshot = { ...first.grid }
  first.grid.nelx = 1
  const second = resolvePresetGrid3D('aeroBracket', studioTier3D, false, { widthMm: 100, heightMm: 100, depthMm: 1 })
  expect(second.grid).toEqual(snapshot)
})

it('keeps adaptive resized-beam tiers strictly monotone', () => {
  const counts = [0, 1, 2, 3].map(tier => {
    const { grid, impossible } = resolvePresetGrid3D('cantilever3d', tier, true, { widthMm: 120, heightMm: 10, depthMm: 10 })
    expect(impossible).toBe(false)
    return elementCount(grid)
  })
  expect(counts).toEqual([384, 512, 640, 704])
  for (const size of [{ widthMm: 120, heightMm: 10, depthMm: 10 }, { widthMm: 200, heightMm: 15, depthMm: 12 }] as const) {
    let previous = 0
    for (const tier of [0, 1, 2, 3]) {
      const { grid, impossible } = resolvePresetGrid3D('cantilever3d', tier, true, size)
      expect(impossible).toBe(false)
      expect(elementCount(grid)).toBeGreaterThan(previous)
      previous = elementCount(grid)
    }
  }
})

it('adopts the converged skeletal schedule with a per-tier filter of 1.55 cells and at least 2.4 mm', () => {
  expect(skeletalParams3D).toMatchObject({ penal: 3, penalStart: 1.5, rmin: 1.55, heaviside: true, continuation: 'adaptive',
    betaMax: 32, solveTolerance: 'adaptive', liteFrames: true, maxIter: 140, changeTol: 0.003, moveLimit: 0.15 })
  for (const preset of presets3D) for (const tier of [0, 1, 2, 3, studioTier3D]) {
    const { grid } = resolvePresetGrid3D(preset, tier)
    const rmin = skeletalFilterRadius3D(grid), pitch = Math.min(...cellSize(grid))
    const cells = tier === 0 ? 2 : 1.55
    expect(rmin).toBeGreaterThanOrEqual(cells)
    expect(rmin * pitch).toBeGreaterThanOrEqual(2.4 - 1e-12)
    expect(rmin === cells || Math.abs(rmin * pitch - 2.4) < 1e-12).toBe(true)
  }
  expect(skeletalFilterRadius3D(resolvePresetGrid3D('droneFrame', 0).grid)).toBe(2)
  expect(skeletalFilterRadius3D(presetStudioGrid3D('aeroBracket')) * 92 / 64).toBeCloseTo(2.4, 12)
})

it.each(presets3D)('%s stays within the 16 analytical GLSL features with mirror-exact hardware', preset => {
  for (const tier of [0, 1, 2, 3, studioTier3D]) {
    const { grid } = resolvePresetGrid3D(preset, tier)
    const problem = makePreset3D(preset, grid)
    expect(problem.analyticalFeatures?.length ?? 0).toBeLessThanOrEqual(16)
    if (tier === studioTier3D) {
      const setup = validateProblem3D(problem)
      expect(rigidRank3D(grid, setup.supports)).toBe(6)
      expect(setup.forces).toHaveLength(presetLoadCaseCount3D(preset))
    }
    const symmetry = presetSymmetry3D(preset)
    const { nelx: nx, nely: ny, nelz: nz } = grid
    for (const mask of [problem.passive?.solid, problem.passive?.void]) {
      if (!mask) continue
      let mirrored = true
      for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
        const e = elementIndex(grid, x, y, z)
        if (symmetry.includes('x')) mirrored &&= mask[e] === mask[elementIndex(grid, nx - 1 - x, y, z)]
        if (symmetry.includes('z')) mirrored &&= mask[e] === mask[elementIndex(grid, x, y, nz - 1 - z)]
      }
      expect(mirrored, `${preset} tier ${tier}`).toBe(true)
    }
  }
  const counts: Partial<Record<Preset3D, number>> = { droneFrame: 14, suspensionUpright: 14, aeroBracket: 16 }
  if (counts[preset]) expect(makePreset3D(preset, resolvePresetGrid3D(preset, 0).grid).analyticalFeatures).toHaveLength(counts[preset]!)
}, 120_000)

it.each([
  ['droneFrame', [220, 64, 220]],
  ['suspensionUpright', [110, 150, 48]],
  ['aeroBracket', [140, 96, 92]],
] as const)('%s uses its natural physical dimensions in both grid families', (preset, dimensions) => {
  for (const adaptive of [false, true]) {
    const { grid } = resolvePresetGrid3D(preset, 0, adaptive)
    expect([grid.widthMm, grid.heightMm, grid.depthMm]).toEqual(dimensions)
  }
})

const angled = [118.75 * Math.sin(42 * Math.PI / 180), 118.75 * Math.cos(42 * Math.PI / 180)] as const
it.each([
  ['droneFrame', [[0, 100, 0], [0, 0, 0], [0, 0, 0], [60, 0, 0], [0, 0, 60], [0, 120, 0], [0, 100, 0]]],
  ['suspensionUpright', [[0, 1800, 0], [-1500, 1350, 0], [0, 0, 1200]]],
  ['aeroBracket', [[0, 100, 0], [106.25, 0, 0], [angled[0], angled[1], 0], [-106.25, 0, 0], [-angled[0], angled[1], 0], [0, 0, 0]]],
] as const)('%s transmits the design loads in every case', (preset, resultants) => {
  const { grid } = resolvePresetGrid3D(preset, 0)
  const problem = makePreset3D(preset, grid)
  const { forces } = validateProblem3D(problem)
  for (const [c, rhs] of forces.entries()) {
    const net = [0, 0, 0]
    for (let i = 0; i < rhs.length; i++) net[i % 3] += rhs[i]
    net.forEach((value, axis) => expect(value).toBeCloseTo(resultants[c][axis], 8))
  }
  expect(forces).toHaveLength(presetLoadCaseCount3D(preset))
  const moments = problem.loadCases.flatMap(loadCase => (loadCase.loads ?? [])
    .filter(load => load.kind === 'torque').map(load => load.momentNm))
  expect(moments).toEqual({ droneFrame: [0.32, -0.32, -0.32, 0.32, -0.32, 0.32, 0.32, -0.32], suspensionUpright: [-150], aeroBracket: [] }[preset])
})

it.each([['droneFrame', 'xz'], ['aeroBracket', 'xz'], ['suspensionUpright', 'z']] as const)(
  '%s load set is closed under its mirror planes', (preset, planes) => {
    // Every case maps under each reflection onto itself or onto another case, up to
    // sign. Then the von Mises envelope is exactly mirror-symmetric.
    const { grid } = resolvePresetGrid3D(preset, 0)
    const { forces } = validateProblem3D(makePreset3D(preset, grid))
    const { nelx: nx, nely: ny, nelz: nz } = grid
    const node = (x: number, y: number, z: number) => (z * (ny + 1) + y) * (nx + 1) + x
    for (const [mx, mz] of ([[true, false], [false, true]] as const).filter(([mx]) => planes.includes(mx ? 'x' : 'z'))) {
      for (const rhs of forces) {
        const image = new Float64Array(rhs.length)
        for (let z = 0; z <= nz; z++) for (let y = 0; y <= ny; y++) for (let x = 0; x <= nx; x++) {
          const from = 3 * node(x, y, z), to = 3 * node(mx ? nx - x : x, y, mz ? nz - z : z)
          image[to] = (mx ? -1 : 1) * rhs[from]
          image[to + 1] = rhs[from + 1]
          image[to + 2] = (mz ? -1 : 1) * rhs[from + 2]
        }
        const scale = Math.max(...rhs.map(Math.abs))
        const match = forces.some(other => [1, -1].some(sign => other.every((value, i) => Math.abs(value - sign * image[i]) <= 1e-9 * scale)))
        expect(match, `${preset} ${mx ? 'x' : 'z'}`).toBe(true)
      }
    }
  })

it('drone frame load set is closed under the x <-> z diagonal and the full D4 group', () => {
  // The diagonal swap maps roll to pitch and side-x to side-z. Yaw is axial, so the swap reverses it
  // on the two diagonal motors: hover maps onto its reversed-yaw twin, never onto itself.
  const { grid } = resolvePresetGrid3D('droneFrame', 0)
  const { forces } = validateProblem3D(makePreset3D('droneFrame', grid))
  const { nelx: nx, nely: ny, nelz: nz } = grid
  expect(nx).toBe(nz)
  const node = (x: number, y: number, z: number) => (z * (ny + 1) + y) * (nx + 1) + x
  const reflect = (rhs: Float64Array, mx: boolean, mz: boolean, swap: boolean) => {
    const image = new Float64Array(rhs.length)
    for (let z = 0; z <= nz; z++) for (let y = 0; y <= ny; y++) for (let x = 0; x <= nx; x++) {
      const from = 3 * node(x, y, z)
      let [tx, tz] = [mx ? nx - x : x, mz ? nz - z : z]
      let [fx, fz] = [(mx ? -1 : 1) * rhs[from], (mz ? -1 : 1) * rhs[from + 2]]
      if (swap) [tx, tz, fx, fz] = [tz, tx, fz, fx]
      const to = 3 * node(tx, y, tz)
      image[to] = fx
      image[to + 1] = rhs[from + 1]
      image[to + 2] = fz
    }
    return image
  }
  const matches = (image: Float64Array, scale: number) => forces.findIndex(other =>
    [1, -1].some(sign => other.every((value, i) => Math.abs(value - sign * image[i]) <= 1e-9 * scale)))
  for (const [c, rhs] of forces.entries()) {
    const scale = Math.max(...rhs.map(Math.abs))
    for (const [mx, mz, swap] of [[true, false, false], [false, true, false], [false, false, true], [true, true, true]] as const) {
      expect(matches(reflect(rhs, mx, mz, swap), scale), `case ${c + 1} mx=${mx} mz=${mz} swap=${swap}`).toBeGreaterThanOrEqual(0)
    }
  }
  // The pairs the swap exchanges: roll <-> pitch, side-x <-> side-z, hover <-> reversed-yaw hover.
  const partner = (c: number) => matches(reflect(forces[c], false, false, true), Math.max(...forces[c].map(Math.abs)))
  expect([0, 1, 2, 3, 4, 5, 6].map(partner)).toEqual([6, 2, 1, 4, 3, 5, 0])
})

it.each(presets3D)('%s validates with feasible defaults at every quality and element type', preset => {
  for (const elementType of ['hex8', 'tet4', 'adaptiveTet4'] as const) {
    const adaptive = elementType === 'adaptiveTet4'
    const tiers = adaptive ? adaptiveResolutions3D : resolutions3D
    expect(tiers).toHaveLength(4)
    let previousCount = 0
    for (let tier = 0; tier < tiers.length; tier++) {
      const { grid, impossible } = resolvePresetGrid3D(preset, tier, adaptive)
      const context = `${elementType} quality ${tier}`
      expect(impossible, context).toBe(false)
      expect(elementCount(grid), context).toBeGreaterThan(previousCount)
      previousCount = elementCount(grid)
      const pitch = cellSize(grid)
      expect(Math.max(...pitch) / Math.min(...pitch), context).toBeLessThanOrEqual(4)
      const base = makePreset3D(preset, grid, undefined, undefined, elementType)
      const mesh = adaptive ? generateAdaptiveMesh3D(base) : undefined
      if (mesh) {
        expect(mesh.stats.elements, context).toBeLessThanOrEqual(maxAdaptiveTetrahedra3D)
        preflightAdaptiveSolver3D(base, mesh)
      }
      const problems: SimpProblem3D[] = [{ ...base, mesh }]
      if (elementType === 'hex8') problems.push(makePreset3D(preset, grid, implicitParams(preset)))
      for (const problem of problems) {
        const setup = validateProblem3D(problem)
        const { solid, void: cut } = setup.brickMasks
        const fraction = (mask: Uint8Array) => mask.reduce((sum, bit) => sum + bit, 0) / mask.length
        expect(problem.params.volFrac, context).toBeGreaterThan(fraction(solid))
        expect(problem.params.volFrac, context).toBeLessThan(1 - fraction(cut))
        expect(setup.forces, context).toHaveLength(presetLoadCaseCount3D(preset))
        if (!adaptive) expect(rigidRank3D(grid, setup.supports), context).toBe(6)
      }
    }
  }
}, 60_000)

function expectFinite(frame: Snapshot3D, { solid, void: cut }: { solid: Uint8Array; void: Uint8Array }) {
  expect(frame.compliance).toBeGreaterThan(0)
  expect(Number.isFinite(frame.compliance)).toBe(true)
  expect(frame.density.every((rho, e) => Number.isFinite(rho) && rho >= 0 && rho <= 1
    && (!solid[e] || rho === 1) && (!cut[e] || rho === 0))).toBe(true)
  expect(frame.vonMises.every(Number.isFinite)).toBe(true)
  expect(frame.displacements.every(values => values.every(Number.isFinite))).toBe(true)
}

it.each(presets3D)('%s sculpts stable solutions and retains the passive masks', async preset => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const grid = resolvePresetGrid3D(preset, 0).grid
  const fem = makePreset3D(preset, grid)
  const simp = new Simp3D(fem, undefined, undefined, backend)
  try {
    const { brickMasks } = validateProblem3D(fem)
    const start = simp.step()
    let frame = start
    for (let i = 0; i < 5; i++) {
      frame = simp.step()
      expectFinite(frame, brickMasks)
    }
    expect(simp.engine).toBe('wasm')
    expect(frame.compliance).toBeLessThan(start.compliance)
    expect(frame.volFrac).toBeCloseTo(fem.params.volFrac, 4)
  } finally {
    simp.setBackend()
  }

  const problem = makePreset3D(preset, grid, implicitParams(preset))
  const levelSet = new LevelSet3D(problem, undefined, backend)
  try {
    const { solid, void: cut } = levelSet.passiveMasks
    let rampReached = false
    let frame = levelSet.step()
    while (!frame.done && frame.iteration < levelSetRampIterations3D + 4) {
      const previous = frame
      frame = levelSet.step()
      expectFinite(frame, levelSet.passiveMasks)
      expect(frame.volFrac).toBeLessThanOrEqual(previous.volFrac + 1e-8)
      expect(frame.phi.every((phi, e) => phi >= -1 && phi <= 1
        && (!solid[e] || phi === 1) && (!cut[e] || phi === -1))).toBe(true)
      if (previous.volFrac <= problem.params.volFrac + 1e-8) {
        expect(frame.compliance).toBeLessThanOrEqual(1.001 * previous.compliance + 1e-12)
      }
      rampReached ||= frame.targetVolFrac <= problem.params.volFrac + 1e-8
    }
    expect(levelSet.engine).toBe('wasm')
    expect(frame.iteration).toBeGreaterThanOrEqual(levelSetRampIterations3D)
    expect(frame.volFrac).toBeCloseTo(problem.params.volFrac, 8)
    expect(rampReached).toBe(true)
  } finally {
    levelSet.setBackend()
  }
}, 180_000)

it.each(engineeringPresets)('%s solves in conforming and adaptive Tet4 on WASM SIMD', async preset => {
  const backend = await loadWasmBackend3D()
  for (const elementType of ['tet4', 'adaptiveTet4'] as const) {
    const grid = resolvePresetGrid3D(preset, 0, elementType === 'adaptiveTet4').grid
    const problem = makePreset3D(preset, grid, undefined, undefined, elementType)
    const solver = new Simp3D(problem, undefined, undefined, backend)
    try {
      const setup = validateProblem3D(solver.problem)
      const first = solver.step()
      const next = solver.step()
      expect(solver.engine).toBe('wasm')
      expect(next.compliance).toBeLessThan(first.compliance)
      expectFinite(next, { solid: setup.solid, void: setup.voidMask })
      expect(next.volFrac).toBeCloseTo(problem.params.volFrac, 4)
    } finally {
      solver.setBackend()
    }
  }
}, 90_000)

const openBores: Partial<Record<Preset3D, readonly { axis: 0 | 1 | 2; center: Vector3D }[]>> = {
  droneFrame: [[32, 32], [32, 188], [188, 32], [188, 188]].map(([x, z]) => ({
    axis: 1, center: [x, 8, z],
  })),
  suspensionUpright: [[51, 75], [36, 135], [71, 16], [94, 77], [12, 52], [12, 98]].map(([x, y]) => ({ axis: 2, center: [x, y, 24] })),
  aeroBracket: [
    { axis: 1, center: [19, 0, 17] }, { axis: 1, center: [19, 0, 75] },
    { axis: 1, center: [121, 0, 17] }, { axis: 1, center: [121, 0, 75] },
    { axis: 2, center: [70, 77, 46] },
  ],
}

function expectPositiveVolume({ vertices, triangles }: Surface3D) {
  let volume6 = 0
  for (let i = 0; i < triangles.length; i += 3) {
    volume6 += signedTriangleVolume6(vertices, triangles[i], triangles[i + 1], triangles[i + 2], 0)
  }
  expect(volume6).toBeGreaterThan(0)
}

function read3mfMesh(bytes: ArrayBuffer): Surface3D {
  const view = new DataView(bytes)
  const decode = (offset: number, size: number) => new TextDecoder().decode(new Uint8Array(bytes, offset, size))
  for (let offset = 0; offset + 30 <= bytes.byteLength && view.getUint32(offset, true) === 0x04034b50;) {
    const size = view.getUint32(offset + 18, true)
    const nameSize = view.getUint16(offset + 26, true)
    const payload = offset + 30 + nameSize + view.getUint16(offset + 28, true)
    if (decode(offset + 30, nameSize) === '3D/3dmodel.model') {
      expect(view.getUint16(offset + 8, true)).toBe(0)
      const xml = decode(payload, size)
      return {
        vertices: Float64Array.from(Array.from(xml.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"/g))
          .flatMap(match => match.slice(1).map(Number))),
        triangles: Uint32Array.from(Array.from(xml.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"/g))
          .flatMap(match => match.slice(1).map(Number))),
      }
    }
    offset = payload + size
  }
  throw new Error('Missing 3MF model entry')
}

it.each(engineeringPresets)('%s solves and exports a connected skeletal SIMP design', async preset => {
  const backend = await loadWasmBackend3D()
  expect(backend).toBeDefined()
  const grid = resolvePresetGrid3D(preset, 0).grid
  const params = { ...defaultParams3D, ...skeletalParams3D, rmin: skeletalFilterRadius3D(grid),
    volFrac: presetVolumeFraction3D(preset, true), symmetry: presetSymmetry3D(preset, true), preserveBoundaryMaterial: false }
  const problem = makePreset3D(preset, grid, params)
  const solver = new Simp3D(problem, undefined, undefined, backend)
  try {
    const first = solver.step()
    let frame = first
    while (!frame.done) frame = solver.step()
    expectFinite(frame, solver.passiveMasks)
    expect(solver.engine).toBe('wasm')
    expect(frame.iteration).toBeGreaterThanOrEqual(50)
    expect(frame.compliance).toBeLessThan(first.compliance * 0.7)
    expect(frame.volFrac).toBeCloseTo(params.volFrac, 3)
    const { nelx: nx, nely: ny, nelz: nz } = grid
    const { density, vonMises } = frame
    let symmetric = true
    let stressDifference = 0
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
      const e = elementIndex(grid, x, y, z)
      const mirroredZ = elementIndex(grid, x, y, nz - z - 1)
      symmetric &&= density[e] === density[mirroredZ]
      if (params.symmetry === 'xz' || params.symmetry === 'xzDiag') {
        const mirroredX = elementIndex(grid, nx - x - 1, y, z)
        symmetric &&= density[e] === density[mirroredX]
        stressDifference = Math.max(stressDifference, Math.abs(vonMises[e] - vonMises[mirroredX]),
          Math.abs(vonMises[e] - vonMises[mirroredZ]))
      }
      if (params.symmetry === 'xzDiag') {
        // The x <-> z diagonal: every orbit of the square has eight members.
        const swapped = elementIndex(grid, z, y, x)
        symmetric &&= density[e] === density[swapped]
        stressDifference = Math.max(stressDifference, Math.abs(vonMises[e] - vonMises[swapped]))
      }
    }
    expect(symmetric).toBe(true)
    if (params.symmetry === 'xz' || params.symmetry === 'xzDiag') expect(stressDifference / frame.maxVonMises).toBeLessThan(0.003)
    if (preset === 'aeroBracket') {
      const peak = [0, 0, 0, 0]
      for (let z = 0; z < nz; z++) for (let y = 0; y < ny && (y + 0.5) * 96 / ny < 16; y++) for (let x = 0; x < nx; x++) {
        const e = elementIndex(grid, x, y, z)
        const side = 2 * Number(x >= nx / 2) + Number(z >= nz / 2)
        if (solver.passiveMasks.solid[e]) peak[side] = Math.max(peak[side], vonMises[e])
      }
      expect(Math.min(...peak)).toBeGreaterThan(0.01)
      expect(Math.min(...peak)).toBeGreaterThan(0.8 * Math.max(...peak))
    }
    const field = buildImplicitField({ ...problem, elementType: 'hex8', density, stress: frame.vonMises,
      passive: solver.passiveMasks, threshold: skeletalImplicitThreshold, skeletalIteration: frame.iteration })
    const settings = { ...defaultImplicitSettings, style: 'skeletalBionic' as const }
    if (preset === 'aeroBracket') {
      const evaluate = createImplicitEvaluator(field, settings)
      for (const x of [19, 121]) for (const z of [17, 75]) {
        for (const radius of [7, 10, 13.4]) for (let i = 0; i < 16; i++) {
          const angle = i * Math.PI / 8
          const px = x + radius * Math.cos(angle), pz = z + radius * Math.sin(angle)
          expect(evaluate(px, 15.99, pz)).toBeLessThan(0)
          expect(evaluate(px, 16, pz)).toBeCloseTo(0, 8)
          for (const y of [16.01, 20, 40, 80, 95]) expect(evaluate(px, y, pz)).toBeGreaterThan(0)
        }
      }
    }
    const result = prepareImplicitExport(field, settings, 96)
    expect(result.valid).toEqual({ stl: true, obj: true })
    const stl = prepareMesh3D(parseStl3D(result.stl!)), mf = read3mfMesh(result.threeMf!)
    expect(isWatertight(stl, true)).toBe(true)
    expect(isWatertight(mf)).toBe(true)
    expectPositiveVolume(stl)
    expectPositiveVolume(mf)
    const connected = new Int32Array(mf.vertices.length / 3).map((_, i) => i)
    function root(i: number) {
      while (i !== connected[i]) i = connected[i] = connected[connected[i]]
      return i
    }
    for (let i = 0; i < mf.triangles.length; i += 3) {
      const a = root(mf.triangles[i])
      connected[root(mf.triangles[i + 1])] = a
      connected[root(mf.triangles[i + 2])] = a
    }
    const shells = new Set(connected.map((_, i) => root(i)))
    expect(shells.size).toBe(1)
  } finally {
    solver.setBackend()
  }
}, 180_000)

it.each(engineeringPresets)('%s keeps its bores open in Organic and TPMS', async preset => {
  const backend = await loadWasmBackend3D()
  const grid = resolvePresetGrid3D(preset, 0).grid
  const problem = makePreset3D(preset, grid, implicitParams(preset))
  const solver = new LevelSet3D(problem, undefined, backend)
  try {
    let frame = solver.step()
    while (frame.iteration < levelSetRampIterations3D && !frame.done) frame = solver.step()
    const input = { ...problem, elementType: 'hex8' as const, density: frame.density, passive: solver.passiveMasks, threshold: 0.5 }
    const field = buildImplicitField({ ...input, phi: frame.phi })
    const lattice = buildImplicitField(input)
    for (const evaluate of [createImplicitEvaluator(field, organic),
      createImplicitEvaluator(lattice, { ...defaultImplicitSettings, style: 'tpmsLattice' })]) {
      for (const { axis, center } of openBores[preset]!) {
        const span = [grid.widthMm, grid.heightMm, grid.depthMm][axis]
        const offsets = axis === 1 ? [0, 0.08, 0.15, 0.25] : [0, 0.15, 0.5, 0.85, 1]
        for (const offset of offsets) {
          const point: [number, number, number] = [...center]
          point[axis] = span * offset
          expect(evaluate(...point), point.join(', ')).toBeGreaterThan(0)
        }
      }
    }
    if (preset === 'suspensionUpright') return
    const result = prepareImplicitExport(field, organic, 96)
    expect(result.valid).toEqual({ stl: true, obj: true })
    const stl = prepareMesh3D(parseStl3D(result.stl!))
    const threeMf = read3mfMesh(result.threeMf!)
    expect(new DataView(result.stl!).getUint32(80, true)).toBe(result.triangles)
    expect(stl.triangles.length / 3).toBe(result.triangles)
    expect(threeMf.triangles.length / 3).toBe(result.triangles)
    expect(isWatertight(stl, true)).toBe(true)
    expect(isWatertight(threeMf)).toBe(true)
    expectPositiveVolume(stl)
    expectPositiveVolume(threeMf)
  } finally {
    solver.setBackend()
  }
}, 90_000)

it('provides a name and a description for all seven presets in EN, DE, and RU', () => {
  for (const language of languages) {
    expect(Object.keys(dictionaries[language])).toEqual(Object.keys(dictionaries.en))
    for (const preset of presets3D) {
      expect(dictionaries[language][preset]).not.toBe('')
      expect(dictionaries[language][`${preset}Detail`]).not.toBe('')
    }
  }
})
