import { describe, expect, it } from 'vitest'
import { groundShadowSteps, makeImplicitRaymarch } from '../../components/implicitShader'
import {
  analyticalFeatureDistance, buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, skeletalFairing, upsampleBSpline3D,
  type ImplicitField, type ImplicitSettings, type Point3,
} from '../implicitSdf'
import {
  defaultParams3D, makePreset3D, presetSymmetry3D, presetVolumeFraction3D, resolvePresetGrid3D, skeletalFilterRadius3D, skeletalParams3D,
} from '../presets3d'
import { Simp3D } from '../simp3d'
import { elementCount, type AnalyticalFeature3D, type Grid3D } from '../types3d'
import { loadWasmBackend3D } from '../wasmBackend'

const skeletal: ImplicitSettings = { ...defaultImplicitSettings, style: 'skeletalBionic' }

/** 6-connected solid components of the rendered part, sampled on a `step` mm grid. */
function solidComponents(field: ImplicitField, step = 1) {
  const evaluate = createImplicitEvaluator(field, skeletal)
  const dims = field.size.map(mm => Math.round(mm / step)) as Point3
  const [nx, ny, nz] = dims, layer = nx * ny, count = nx * ny * nz
  const solid = new Uint8Array(count)
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    solid[i] = Number(evaluate((x + 0.5) * field.size[0] / nx, (y + 0.5) * field.size[1] / ny, (z + 0.5) * field.size[2] / nz) < 0)
  }
  const labels = new Int32Array(count).fill(-1), queue = new Int32Array(count), sizes: number[] = []
  for (let seed = 0; seed < count; seed++) {
    if (!solid[seed] || labels[seed] >= 0) continue
    let head = 0, tail = 0
    labels[seed] = sizes.length
    queue[tail++] = seed
    while (head < tail) {
      const i = queue[head++], x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / layer)
      for (const [inside, j] of [[x > 0, i - 1], [x + 1 < nx, i + 1], [y > 0, i - nx], [y + 1 < ny, i + nx],
        [z > 0, i - layer], [z + 1 < nz, i + layer]] as const) {
        if (inside && solid[j] && labels[j] < 0) { labels[j] = sizes.length; queue[tail++] = j }
      }
    }
    sizes.push(tail)
  }
  return sizes
}

function mirrorError(field: ImplicitField, axes: readonly ('x' | 'z')[]) {
  const [fx, fy, fz] = field.dimensions
  let error = 0
  for (let z = 0, i = 0; z < fz; z++) for (let y = 0; y < fy; y++) for (let x = 0; x < fx; x++, i++) {
    for (const axis of axes) {
      const j = ((axis === 'z' ? fz - 1 - z : z) * fy + y) * fx + (axis === 'x' ? fx - 1 - x : x)
      for (let channel = 0; channel < 4; channel++) error = Math.max(error, Math.abs(field.rgba[4 * i + channel] - field.rgba[4 * j + channel]))
    }
  }
  return error
}

/** Converged-looking Balanced drone: two-cell truss members from each motor ring to the stack plate and a
 * lower chord, plus detached 2x2x2 droplets and an edge-connected diagonal chain floating in mid-air. */
function syntheticDrone() {
  const { grid } = resolvePresetGrid3D('droneFrame', 1)
  const problem = makePreset3D('droneFrame', grid)
  const masks = new Simp3D(problem).passiveMasks
  const { nelx: nx, nely: ny, nelz: nz, widthMm: W, heightMm: H, depthMm: D } = grid
  const h: Point3 = [W / nx, H / ny, D / nz]
  const members: [Point3, Point3][] = []
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const motor: Point3 = [W / 2 + sx * 78, 54, D / 2 + sz * 78], hub: Point3 = [W / 2 + sx * 18, 58, D / 2 + sz * 18]
    const chord: Point3 = [W / 2 + sx * 30, 10, D / 2 + sz * 30]
    members.push([motor, hub], [motor, chord], [chord, hub])
  }
  const distance = (p: Point3, [a, b]: [Point3, Point3]) => {
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]]
    const t = Math.max(0, Math.min(1, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2)))
    return Math.hypot(ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2])
  }
  const density = new Float64Array(elementCount(grid))
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    const p: Point3 = [(x + 0.5) * h[0], (y + 0.5) * h[1], (z + 0.5) * h[2]]
    density[i] = Number(members.some(member => distance(p, member) < 5.5))
  }
  // Mid-air debris, mirrored into all four quadrants: droplets and a diagonal chain of 2x2x2 blocks that
  // touch along edges only. None of it reaches a member, the hardware or the stack plate.
  // The blocks sit on the z mid-plane between the arms, clear of the service bays (x >= 181 mm).
  const debris: Point3[] = []
  const blocks: Point3[] = [[29, 7, nz / 2 - 1], ...[0, 1, 2].map(k => [33 + 2 * k, 1 + 2 * k, nz / 2 - 1] as Point3)]
  for (const [bx, by, bz] of blocks) for (const mx of [false, true]) {
    for (let dz = 0; dz < 2; dz++) for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const x = mx ? nx - 1 - (bx + dx) : bx + dx
      density[((bz + dz) * ny + by + dy) * nx + x] = 1
    }
    debris.push([(mx ? nx - 1 - bx : bx + 1) * h[0], (by + 1) * h[1], (bz + 1) * h[2]])
  }
  for (let i = 0; i < density.length; i++) if (masks.void?.[i]) density[i] = 0
  return { grid, problem, masks, density, debris }
}

describe('Phase 16 visual polish: connectivity', () => {
  it('prunes every detached droplet and chain on the Balanced drone, keeping one mirror-symmetric part', () => {
    const { grid, problem, masks, density, debris } = syntheticDrone()
    const solids = (problem.analyticalFeatures ?? []).filter(feature => feature.role === 'solid')
    // The debris really is detached and really is material: clear of the hardware, outside every void.
    const voids = (problem.analyticalFeatures ?? []).filter(feature => feature.role === 'void')
    for (const point of debris) {
      expect(Math.min(...solids.map(feature => analyticalFeatureDistance(feature, ...point)))).toBeGreaterThan(10)
      expect(Math.min(...voids.map(feature => analyticalFeatureDistance(feature, ...point)))).toBeGreaterThan(2)
    }
    // Without pruning the debris would render: the voxels are solid.
    expect(debris.every(([x, y, z]) => density[(Math.floor(z / (grid.depthMm / grid.nelz)) * grid.nely
      + Math.floor(y / (grid.heightMm / grid.nely))) * grid.nelx + Math.floor(x / (grid.widthMm / grid.nelx))] === 1)).toBe(true)
    for (const quality of ['preview', 'final'] as const) {
      const field = buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 120,
        passive: masks, analyticalFeatures: problem.analyticalFeatures, quality })
      const evaluate = createImplicitEvaluator(field, skeletal)
      for (const point of debris) expect(evaluate(...point), `${quality} debris at ${point.map(v => v.toFixed(1))}`).toBeGreaterThan(0)
      expect(solidComponents(field), quality).toHaveLength(1)
      expect(mirrorError(field, ['x', 'z']), quality).toBeLessThanOrEqual(1e-5)
      expect(field.slopes[3].every(slope => slope < 1.1)).toBe(true)
    }
  }, 60_000)

  it('keeps detached parts that are at least half the largest when no hardware anchors the design', () => {
    const grid: Grid3D = { nelx: 24, nely: 12, nelz: 12, widthMm: 120, heightMm: 60, depthMm: 60 }
    const density = new Float64Array(elementCount(grid))
    for (let z = 0, i = 0; z < 12; z++) for (let y = 0; y < 12; y++) for (let x = 0; x < 24; x++, i++) {
      // Two mirror-image bars and a small droplet.
      density[i] = Number(((x >= 2 && x < 10) || (x >= 14 && x < 22)) && y >= 4 && y < 8 && z >= 4 && z < 8 || (x >= 11 && x < 13 && y >= 9 && y < 11 && z >= 5 && z < 7))
    }
    const field = buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 60 })
    expect(solidComponents(field)).toHaveLength(2)
    expect(createImplicitEvaluator(field, skeletal)(60, 50, 30)).toBeGreaterThan(0)
  })

  it('solves the Balanced drone at its preset volume into a single connected skeletal part', async () => {
    const backend = await loadWasmBackend3D()
    expect(backend).toBeDefined()
    const { grid } = resolvePresetGrid3D('droneFrame', 1)
    const params = { ...defaultParams3D, ...skeletalParams3D, rmin: skeletalFilterRadius3D(grid), volFrac: presetVolumeFraction3D('droneFrame', true),
      symmetry: presetSymmetry3D('droneFrame', true), preserveBoundaryMaterial: false }
    const problem = makePreset3D('droneFrame', grid, params)
    const solver = new Simp3D(problem, undefined, undefined, backend)
    try {
      let frame = solver.step()
      while (!frame.done) frame = solver.step()
      const field = buildImplicitField({ grid, elementType: 'hex8', density: frame.density, threshold: 0.5, skeletalIteration: frame.iteration,
        passive: solver.passiveMasks, analyticalFeatures: problem.analyticalFeatures, quality: 'final' })
      const sizes = solidComponents(field)
      expect(sizes).toHaveLength(1)
      // A real truss, not a plate: well under a fifth of the box is solid.
      expect(sizes[0]).toBeLessThan(0.2 * grid.widthMm * grid.heightMm * grid.depthMm)
      expect(mirrorError(field, ['x', 'z'])).toBeLessThanOrEqual(1e-5)
    } finally {
      solver.setBackend()
    }
  }, 600_000)
})

/** Binary voxel tube along an oblique axis: mean radius, radial ripple and normal deviation (degrees RMS). */
function binaryTube(quality: 'preview' | 'final', radiusCells: number, cell = 4) {
  const n = 32
  const grid: Grid3D = { nelx: n, nely: n, nelz: 16, widthMm: n * cell, heightMm: n * cell, depthMm: 16 * cell }
  const a: Point3 = [16, 16, 20], length = Math.hypot(1, 0.62, 0.35), d: Point3 = [1 / length, 0.62 / length, 0.35 / length]
  const radius = radiusCells * cell
  const axial = (p: Point3) => {
    const v = [p[0] - a[0], p[1] - a[1], p[2] - a[2]], t = v[0] * d[0] + v[1] * d[1] + v[2] * d[2]
    return Math.hypot(v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2])
  }
  const density = new Float64Array(elementCount(grid))
  for (let z = 0, i = 0; z < grid.nelz; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
    density[i] = Number(axial([(x + 0.5) * cell, (y + 0.5) * cell, (z + 0.5) * cell]) < radius)
  }
  const evaluate = createImplicitEvaluator(buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 80, quality }), skeletal)
  const ul = Math.hypot(d[0], d[1]), u: Point3 = [-d[1] / ul, d[0] / ul, 0]
  const w: Point3 = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]]
  const radii: number[] = [], angles: number[] = []
  for (let s = 30; s <= 90; s += 0.75) for (let k = 0; k < 24; k++) {
    const theta = 2 * Math.PI * k / 24, c: Point3 = [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s]
    const r = [0, 1, 2].map(axis => u[axis] * Math.cos(theta) + w[axis] * Math.sin(theta)) as Point3
    let lo = 0, hi = 3 * radius
    for (let i = 0; i < 50; i++) {
      const m = (lo + hi) / 2
      if (evaluate(c[0] + r[0] * m, c[1] + r[1] * m, c[2] + r[2] * m) < 0) lo = m
      else hi = m
    }
    const m = (lo + hi) / 2, p: Point3 = [c[0] + r[0] * m, c[1] + r[1] * m, c[2] + r[2] * m], e = 0.15
    const g = [0, 1, 2].map(axis => {
      const plus: Point3 = [...p], minus: Point3 = [...p]
      plus[axis] += e
      minus[axis] -= e
      return evaluate(...plus) - evaluate(...minus)
    })
    radii.push(m)
    angles.push(Math.acos(Math.min(1, (g[0] * r[0] + g[1] * r[1] + g[2] * r[2]) / Math.hypot(...g))) * 180 / Math.PI)
  }
  const mean = radii.reduce((x, y) => x + y, 0) / radii.length
  return {
    mean: mean / radius,
    ripple: Math.sqrt(radii.reduce((sum, r) => sum + (r - mean) ** 2, 0) / radii.length) / radius,
    normalRms: Math.sqrt(angles.reduce((sum, angle) => sum + angle * angle, 0) / angles.length),
  }
}

describe('Phase 16 visual polish: smooth skeletal surface', () => {
  it('upsamples with a C2 cubic B-spline that never reproduces a voxel plateau and keeps mirror symmetry', () => {
    const dims: Point3 = [6, 1, 1]
    const volume = upsampleBSpline3D([0, 0, 1, 1, 0, 0], dims, 2)
    expect(volume).toHaveLength(48)
    // Every axis is upsampled; the first x row carries the profile.
    const fine = volume.subarray(0, 12)
    expect(volume.subarray(36, 48)).toEqual(fine)
    for (let i = 0; i < 6; i++) expect(fine[i]).toBe(fine[11 - i])
    // The plateau [1, 1] becomes a rounded crest below 1, and the step has no flat landing next to it.
    expect(Math.max(...fine)).toBeLessThan(1)
    expect(fine[4]).toBeLessThan(fine[5])
    // Linear data is reproduced exactly away from the ends.
    const ramp = upsampleBSpline3D([0, 1, 2, 3, 4, 5], dims, 2).subarray(0, 12)
    for (let i = 3; i < 9; i++) expect(ramp[i]).toBeCloseTo((2 * i + 1) / 4 - 0.5, 12)
  })

  it.each([['preview', 2], ['final', 2], ['final', 3]] as const)('fairs a binary %s voxel tube (radius %s cells) without shrinking it', (quality, cells) => {
    const tube = binaryTube(quality, cells)
    // Phase 16 W3 (Taubin), radius 2 preview / final and radius 3 final: ripple 2.96 / 3.00 / 2.26%,
    // normal RMS 4.80 / 4.61 / 4.29 degrees. The radial ripple of a voxelized tube is mostly aliasing that
    // no filter can recover; the normal deviation is what the studio highlights show.
    const reference = quality === 'preview' ? { ripple: 0.0296, normal: 4.8 } : cells === 2 ? { ripple: 0.03, normal: 4.61 }
      : { ripple: 0.0226, normal: 4.29 }
    expect(Math.abs(tube.mean - 1)).toBeLessThanOrEqual(0.02)
    expect(tube.ripple).toBeLessThanOrEqual(1.02 * reference.ripple)
    expect(tube.normalRms).toBeLessThan(0.97 * reference.normal)
    console.log(`binary tube ${quality} r${cells}: mean ${tube.mean.toFixed(3)} ripple ${(100 * tube.ripple).toFixed(2)}% normal RMS ${tube.normalRms.toFixed(2)} deg`)
  }, 30_000)

  it('keeps a member that meets a domain face at full section up to the face', () => {
    const grid: Grid3D = { nelx: 24, nely: 12, nelz: 12, widthMm: 120, heightMm: 60, depthMm: 60 }
    const density = new Float64Array(elementCount(grid))
    for (let z = 0, i = 0; z < 12; z++) for (let y = 0; y < 12; y++) for (let x = 0; x < 24; x++, i++) {
      density[i] = Number(Math.hypot((y + 0.5) * 5 - 30, (z + 0.5) * 5 - 30) < 8)
    }
    for (const quality of ['preview', 'final'] as const) {
      const evaluate = createImplicitEvaluator(buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5,
        skeletalIteration: 60, quality }), skeletal)
      const area = (x: number) => {
        let inside = 0
        for (let u = -15; u < 15; u += 0.25) for (let v = -15; v < 15; v += 0.25) inside += Number(evaluate(x, 30 + u + 0.125, 30 + v + 0.125) < 0)
        return inside
      }
      const middle = area(60)
      // Phase 16 W3 locked the fairing within blend + 1 texel of the face and pinched the member there by up to 29%.
      for (const x of [0.5, 2, 4, 8]) expect(Math.abs(area(x) / middle - 1), `${quality} x = ${x}`).toBeLessThanOrEqual(0.01)
    }
  })

  it('selects the binary fairing for converged designs and the light fairing for density ramps', () => {
    expect(skeletalFairing.sigmaBinary).toBeGreaterThanOrEqual(1)
    expect(skeletalFairing.sigmaGrey).toBeGreaterThanOrEqual(0.8)
    expect(skeletalFairing.sigmaGrey).toBeLessThanOrEqual(skeletalFairing.sigmaBinary)
  })
})

describe('Phase 16 visual polish: defaults and draft shading', () => {
  it('blends organic legs into hardware with a 2.5 mm fillet while bores stay exact', () => {
    expect(defaultImplicitSettings.blendMm).toBe(2.5)
    const { grid } = resolvePresetGrid3D('droneFrame', 1)
    const { problem, masks, density } = syntheticDrone()
    const field = buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 120,
      passive: masks, analyticalFeatures: problem.analyticalFeatures })
    const evaluate = createImplicitEvaluator(field, skeletal)
    const bores = (problem.analyticalFeatures ?? []).filter((feature): feature is Extract<AnalyticalFeature3D, { kind: 'cylinder' }> =>
      feature.kind === 'cylinder' && feature.role === 'void' && feature.radius < 10)
    expect(bores).toHaveLength(4)
    for (const bore of bores) {
      // Motor bores: just inside the bore is air, just outside is the motor ring, at the exact radius.
      const p: Point3 = [bore.center[0] + bore.radius - 0.05, 60, bore.center[2]]
      const q: Point3 = [bore.center[0] + bore.radius + 0.05, 60, bore.center[2]]
      expect(evaluate(...p)).toBeCloseTo(0.05, 6)
      expect(evaluate(...q)).toBeCloseTo(-0.05, 6)
    }
  })

  it('skips the ground shadow trace in draft frames', () => {
    expect(groundShadowSteps.draft).toBe(0)
    expect(groundShadowSteps.studio).toBe(48)
    const field = buildImplicitField({ grid: { nelx: 4, nely: 4, nelz: 4, widthMm: 40, heightMm: 40, depthMm: 40 }, elementType: 'hex8',
      density: new Float64Array(64).fill(1), threshold: 0.5, skeletalIteration: 10 })
    const preview = makeImplicitRaymarch(field, [])
    const shader = (preview.ground.material as unknown as { fragmentShader: string }).fragmentShader
    expect(shader).toMatch(/groundSteps > 0 && leave > enter/)
    preview.setQuality('draft')
    expect((preview.ground.material as unknown as { uniforms: { groundSteps: { value: number } } }).uniforms.groundSteps.value).toBe(0)
    preview.setQuality('studio')
    expect((preview.ground.material as unknown as { uniforms: { groundSteps: { value: number } } }).uniforms.groundSteps.value).toBe(48)
    preview.dispose()
  })

  it('keeps the engineering volume fractions in their continuous-truss ranges', () => {
    expect(presetVolumeFraction3D('droneFrame')).toBeGreaterThanOrEqual(0.08)
    expect(presetVolumeFraction3D('droneFrame')).toBeLessThanOrEqual(0.085)
    expect(presetVolumeFraction3D('aeroBracket')).toBeGreaterThanOrEqual(0.11)
    expect(presetVolumeFraction3D('aeroBracket')).toBeLessThanOrEqual(0.13)
    expect(presetVolumeFraction3D('suspensionUpright')).toBeGreaterThanOrEqual(0.14)
    expect(presetVolumeFraction3D('suspensionUpright')).toBeLessThanOrEqual(0.15)
  })
})
