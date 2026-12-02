import { afterEach, describe, expect, it, vi } from 'vitest'
import { createImplicitFieldScheduler3D, implicitPreviewIntervalMs, implicitSettleMs, type ImplicitFieldResult3D } from '../../components/implicitWorker3D'
import type { ImplicitFieldRequest3D, ImplicitWorkerEvent3D } from '../../workers/protocol3d'
import { isWatertight } from '../export3d'
import { extractImplicitSurface, implicitExportResolutions, implicitTriangleBudget, prepareImplicitExport, prepareImplicitSurface } from '../implicitExport'
import {
  buildImplicitField, createImplicitEvaluator, createImplicitFieldBuilder, defaultImplicitSettings, implicitFieldFactor,
  implicitFinalTexelBudget, sampleImplicitField, type ImplicitField, type ImplicitSettings, type Point3,
} from '../implicitSdf'
import { prepareCadSurface3D } from '../marchingCubes'
import { makePreset3D, presets3D, resolvePresetGrid3D } from '../presets3d'
import { Simp3D } from '../simp3d'
import { triangleNormal } from '../surface3d'
import { elementCount, type Grid3D } from '../types3d'

const skeletal: ImplicitSettings = { ...defaultImplicitSettings, style: 'skeletalBionic' }
const liquid: ImplicitSettings = { ...defaultImplicitSettings, style: 'organicBionic' }

// Phase 15 reference for the skeletal topology channel, frozen from commit 376947d:
// monotone cubic 2×, axial-crossing EDT, Gaussian σ = 1.5 texels and a −0.18σ offset.
function halfFloat(value: number) {
  if (value === 0) return 0
  const quantum = 2 ** Math.max(-24, Math.floor(Math.log2(Math.abs(value))) - 10)
  return Math.round(value / quantum) * quantum
}

function phase15SignedField(values: Float32Array, levels: Point3, pitch: Point3, far: number) {
  const count = values.length, inside = new Uint8Array(count), output = new Float32Array(count)
  let occupied = 0
  for (let i = 0; i < count; i++) occupied += inside[i] = Number(values[i] >= 0)
  if (occupied === 0 || occupied === count) return output.fill(occupied ? -far : far)
  const distance = new Float64Array(count), sites = new Int32Array(count), length = Math.max(...levels)
  const parabola = new Int32Array(length), breaks = new Float64Array(length + 1)
  const line = new Float64Array(length), owners = new Int32Array(length)
  const [nx, ny, nz] = levels, strides: Point3 = [1, nx, nx * ny]
  for (const target of [0, 1]) {
    for (let i = 0; i < count; i++) { distance[i] = inside[i] === target ? 0 : Infinity; sites[i] = i }
    for (let axis = 0; axis < 3; axis++) {
      const stride = strides[axis], n = levels[axis], scale = pitch[axis] ** 2
      for (let block = 0; block < count; block += stride * n) for (let offset = 0; offset < stride; offset++) {
        const start = block + offset
        let last = -1
        for (let i = 0; i < n; i++) {
          line[i] = distance[start + i * stride]
          owners[i] = sites[start + i * stride]
          if (!Number.isFinite(line[i])) continue
          let cross = -Infinity
          while (last >= 0) {
            const previous = parabola[last]
            cross = (line[i] - line[previous]) / (2 * scale * (i - previous)) + (i + previous) / 2
            if (cross > breaks[last]) break
            last--
          }
          parabola[++last] = i
          breaks[last] = last === 0 ? -Infinity : cross
        }
        if (last < 0) continue
        breaks[last + 1] = Infinity
        for (let i = 0, best = 0; i < n; i++) {
          while (breaks[best + 1] < i) best++
          const p = parabola[best]
          distance[start + i * stride] = line[p] + scale * (i - p) ** 2
          sites[start + i * stride] = owners[p]
        }
      }
    }
    for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
      if (inside[i] === target) continue
      const site = sites[i]
      const dx = Math.abs(x - site % nx), dy = Math.abs(y - Math.floor(site / nx) % ny), dz = Math.abs(z - Math.floor(site / (nx * ny)))
      let magnitude = Math.hypot(Math.max(0, dx - 0.5) * pitch[0], Math.max(0, dy - 0.5) * pitch[1], Math.max(0, dz - 0.5) * pitch[2])
      if (dx + dy + dz === 1) magnitude = Math.sqrt(distance[i]) * Math.abs(values[i] / (values[i] - values[site]))
      output[i] = halfFloat((target ? 1 : -1) * Math.max(far * 1e-7, magnitude))
    }
  }
  return output
}

function phase15Field(grid: Grid3D, density: ArrayLike<number>, threshold = 0.5): ImplicitField {
  const size: Point3 = [grid.widthMm, grid.heightMm, grid.depthMm], bricks: Point3 = [grid.nelx, grid.nely, grid.nelz]
  const dims: Point3 = [2 * bricks[0], 2 * bricks[1], 2 * bricks[2]]
  const pitch: Point3 = [size[0] / dims[0], size[1] / dims[1], size[2] / dims[2]]
  let values: Float32Array | Float64Array = Float64Array.from(density, value => value - threshold)
  const tangent = (a: number, b: number) => a * b > 0 ? 2 * a * b / (a + b) : 0
  const current = [...bricks]
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const n = current[axis], block = n * stride, fine: Float32Array = new Float32Array(values.length * 2)
    for (let i = 0; i < 2 * n; i++) {
      const at = Math.max(0, Math.min(n - 1, (i - 0.5) / 2)), j = Math.floor(at), t = at - j, u = 1 - t
      const previous = Math.max(0, j - 1), next = Math.min(n - 1, j + 1), last = Math.min(n - 1, j + 2)
      for (let start = 0; start < values.length; start += block) for (let offset = 0; offset < stride; offset++) {
        const base = start + offset, a = values[base + j * stride], b = values[base + next * stride]
        const m = tangent(a - values[base + previous * stride], b - a), q = tangent(b - a, values[base + last * stride] - b)
        fine[2 * start + offset + i * stride] = u * u * ((1 + 2 * t) * a + t * m) + t * t * ((1 + 2 * u) * b - u * q)
      }
    }
    values = fine
    current[axis] *= 2
    stride *= current[axis]
  }
  const far = halfFloat(Math.hypot(...size))
  const distance = phase15SignedField(values as Float32Array, dims, pitch, far)
  const sigma = 1.5 * Math.min(...pitch)
  let source = distance, target = new Float32Array(distance.length)
  for (let axis = 0, stride = 1; axis < 3; axis++) {
    const n = dims[axis], block = n * stride, weight = Math.exp(-0.5 * (pitch[axis] / sigma) ** 2), outer = weight ** 4
    for (let start = 0; start < distance.length; start += block) for (let i = start; i < start + block; i++) {
      const low = Math.max(start + i % stride, i - stride), high = Math.min(start + block - stride + i % stride, i + stride)
      const lower = Math.max(start + i % stride, i - 2 * stride), upper = Math.min(start + block - stride + i % stride, i + 2 * stride)
      target[i] = (source[i] + weight * (source[low] + source[high]) + outer * (source[lower] + source[upper])) / (1 + 2 * (weight + outer))
    }
    ;[source, target] = [target, source]
    stride *= n
  }
  const rgba = new Float32Array(4 * distance.length)
  for (let i = 0; i < distance.length; i++) {
    rgba[4 * i + 2] = far
    rgba[4 * i + 3] = halfFloat(source[i] - 0.18 * sigma)
  }
  return { size, dimensions: dims, rgba, hasSolid: false, stressReference: 0, slopes: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]] }
}

/** Mean curvature by central differences of the shared evaluator. */
function meanCurvature(f: (x: number, y: number, z: number) => number, [px, py, pz]: Point3, h: number) {
  const v = (dx: number, dy: number, dz: number) => f(px + dx * h, py + dy * h, pz + dz * h)
  const f0 = v(0, 0, 0)
  const gx = (v(1, 0, 0) - v(-1, 0, 0)) / (2 * h), gy = (v(0, 1, 0) - v(0, -1, 0)) / (2 * h), gz = (v(0, 0, 1) - v(0, 0, -1)) / (2 * h)
  const fxx = (v(1, 0, 0) - 2 * f0 + v(-1, 0, 0)) / h ** 2, fyy = (v(0, 1, 0) - 2 * f0 + v(0, -1, 0)) / h ** 2
  const fzz = (v(0, 0, 1) - 2 * f0 + v(0, 0, -1)) / h ** 2
  const fxy = (v(1, 1, 0) - v(1, -1, 0) - v(-1, 1, 0) + v(-1, -1, 0)) / (4 * h * h)
  const fxz = (v(1, 0, 1) - v(1, 0, -1) - v(-1, 0, 1) + v(-1, 0, -1)) / (4 * h * h)
  const fyz = (v(0, 1, 1) - v(0, 1, -1) - v(0, -1, 1) + v(0, -1, -1)) / (4 * h * h)
  const g2 = gx * gx + gy * gy + gz * gz
  return (gx * gx * (fyy + fzz) + gy * gy * (fxx + fzz) + gz * gz * (fxx + fyy)
    - 2 * (gx * gy * fxy + gx * gz * fxz + gy * gz * fyz)) / (2 * g2 ** 1.5)
}

function standardDeviation(values: number[]) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length
  return Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length)
}

function surfaceRadius(f: (x: number, y: number, z: number) => number, center: Point3, direction: Point3, reach: number) {
  let inside = 0, outside = reach
  for (let i = 0; i < 60; i++) {
    const r = (inside + outside) / 2
    if (f(center[0] + direction[0] * r, center[1] + direction[1] * r, center[2] + direction[2] * r) < 0) inside = r
    else outside = r
  }
  return (inside + outside) / 2
}

function fibonacciSphere(count: number): Point3[] {
  const golden = Math.PI * (3 - Math.sqrt(5))
  return Array.from({ length: count }, (_, i) => {
    const y = 1 - 2 * (i + 0.5) / count, r = Math.sqrt(1 - y * y)
    return [r * Math.cos(golden * i), y, r * Math.sin(golden * i)]
  })
}

describe('Phase 16 skeletal SDF fairing', () => {
  it.each([[30, 30, false], [31.25, 30.6, false], [32.1, 28.7, true]] as const)(
    'keeps a 1.5-cell strut at %s, %s (diagonal %s) within 5% radius and 3% volume', (cy, cz, diagonal) => {
      // A filtered SIMP strut: density ramps linearly over two cells about radius 1.5 cells (5 mm cells).
      const cell = 5, radius = 1.5 * cell
      const grid: Grid3D = diagonal ? { nelx: 20, nely: 20, nelz: 12, widthMm: 100, heightMm: 100, depthMm: 60 }
        : { nelx: 24, nely: 12, nelz: 12, widthMm: 120, heightMm: 60, depthMm: 60 }
      const axisDistance = (x: number, y: number, z: number) => diagonal ? Math.hypot((x - y) / Math.SQRT2, z - cz) : Math.hypot(y - cy, z - cz)
      const density = new Float64Array(elementCount(grid))
      for (let z = 0, i = 0; z < grid.nelz; z++) for (let y = 0; y < grid.nely; y++) for (let x = 0; x < grid.nelx; x++, i++) {
        density[i] = Math.min(1, Math.max(0, 0.5 + (radius - axisDistance((x + 0.5) * cell, (y + 0.5) * cell, (z + 0.5) * cell)) / (2 * cell)))
      }
      for (const quality of ['preview', 'final'] as const) {
        const field = buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 50, quality })
        const evaluate = createImplicitEvaluator(field, skeletal)
        let area = 0
        const step = 0.1
        for (let u = -15; u < 15; u += step) for (let v = -15; v < 15; v += step) {
          const a = u + step / 2, b = v + step / 2
          const point: Point3 = diagonal ? [50 + a / Math.SQRT2, 50 - a / Math.SQRT2, cz + b] : [60, cy + a, cz + b]
          if (evaluate(...point) < 0) area += step * step
        }
        const radii = Array.from({ length: 48 }, (_, k) => {
          const theta = 2 * Math.PI * k / 48
          const direction: Point3 = diagonal ? [Math.cos(theta) / Math.SQRT2, -Math.cos(theta) / Math.SQRT2, Math.sin(theta)]
            : [0, Math.cos(theta), Math.sin(theta)]
          return surfaceRadius(evaluate, diagonal ? [50, 50, cz] : [60, cy, cz], direction, 3 * radius)
        })
        const mean = radii.reduce((a, b) => a + b, 0) / radii.length
        expect(Math.abs(mean / radius - 1), quality).toBeLessThanOrEqual(0.05)
        expect(Math.abs(area / (Math.PI * radius * radius) - 1), quality).toBeLessThanOrEqual(0.03)
      }
    }, 30_000)

  it('halves the mean-curvature roughness of a converged (binary) sphere relative to Phase 15', () => {
    const n = 20, cell = 5, radius = 30
    const grid: Grid3D = { nelx: n, nely: n, nelz: n, widthMm: n * cell, heightMm: n * cell, depthMm: n * cell }
    const density = new Float64Array(elementCount(grid))
    for (let z = 0, i = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
      density[i] = Number(Math.hypot((x + 0.5) * cell - 50, (y + 0.5) * cell - 50, (z + 0.5) * cell - 50) < radius)
    }
    const center: Point3 = [50, 50, 50], directions = fibonacciSphere(400)
    function roughness(field: ImplicitField) {
      const evaluate = createImplicitEvaluator(field, skeletal)
      const radii: number[] = [], curvatures: number[] = []
      for (const direction of directions) {
        const r = surfaceRadius(evaluate, center, direction, 49)
        radii.push(r)
        curvatures.push(meanCurvature(evaluate, [50 + direction[0] * r, 50 + direction[1] * r, 50 + direction[2] * r], 1.25))
      }
      return { curvature: standardDeviation(curvatures), radius: radii.reduce((a, b) => a + b, 0) / radii.length }
    }
    const reference = roughness(phase15Field(grid, density))
    const preview = roughness(buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 50 }))
    const final = roughness(buildImplicitField({ grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 50, quality: 'final' }))
    expect(final.curvature).toBeLessThanOrEqual(0.5 * reference.curvature)
    expect(preview.curvature).toBeLessThanOrEqual(0.55 * reference.curvature)
    // Fairing is non-shrinking: the faired sphere keeps its radius better than the offset Gaussian.
    for (const result of [preview, final]) expect(Math.abs(result.radius - radius)).toBeLessThan(Math.abs(reference.radius - radius))
  }, 30_000)

  it('keeps symmetric drone inputs mirror-symmetric to 1e-5 mm in preview and final fields', () => {
    const { grid } = resolvePresetGrid3D('droneFrame', 0)
    const problem = makePreset3D('droneFrame', grid)
    const { nelx: nx, nely: ny, nelz: nz } = grid
    const mirror = (i: number, mx: boolean, mz: boolean) => {
      const x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / (nx * ny))
      return ((mz ? nz - 1 - z : z) * ny + y) * nx + (mx ? nx - 1 - x : x)
    }
    const raw = Float64Array.from({ length: elementCount(grid) }, (_, i) => {
      const x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / (nx * ny))
      return 0.5 + 0.45 * Math.sin(0.7 * x + 0.3) * Math.cos(0.55 * z - 0.2) * Math.sin(0.9 * y + 0.4)
    })
    const orbit = (values: ArrayLike<number>) => Float64Array.from(values, (_, i) =>
      (values[i] + values[mirror(i, true, false)] + values[mirror(i, false, true)] + values[mirror(i, true, true)]) / 4)
    const mask = (values?: Uint8Array) => values && Uint8Array.from(values, (_, i) =>
      Number(!!(values[i] || values[mirror(i, true, false)] || values[mirror(i, false, true)] || values[mirror(i, true, true)])))
    const passive = { solid: mask(problem.passive?.solid), void: mask(problem.passive?.void) }
    for (const quality of ['preview', 'final'] as const) {
      const field = buildImplicitField({ grid, elementType: 'hex8', density: orbit(raw), passive, threshold: 0.5,
        analyticalFeatures: problem.analyticalFeatures, skeletalIteration: 40, quality })
      const [fx, fy, fz] = field.dimensions
      let error = 0
      for (let z = 0, i = 0; z < fz; z++) for (let y = 0; y < fy; y++) for (let x = 0; x < fx; x++, i++) {
        for (const [mx, mz] of [[true, false], [false, true]] as const) {
          const j = ((mz ? fz - 1 - z : z) * fy + y) * fx + (mx ? fx - 1 - x : x)
          for (let channel = 0; channel < 4; channel++) error = Math.max(error, Math.abs(field.rgba[4 * i + channel] - field.rgba[4 * j + channel]))
        }
      }
      expect(error, quality).toBeLessThanOrEqual(1e-5)
    }
  }, 30_000)
})

describe('Phase 16 final-quality field', () => {
  it('chooses the finest 2–4× reconstruction within the texture and texel budgets', () => {
    expect(implicitFieldFactor([62, 18, 62])).toBe(2)
    expect(implicitFieldFactor([62, 18, 62], 'final')).toBe(4)
    expect(implicitFieldFactor([62, 18, 62], 'final', 200)).toBe(3)
    expect(implicitFieldFactor([62, 18, 62], 'final', 128)).toBe(2)
    expect(implicitFieldFactor([80, 40, 22], 'final')).toBe(3)
    expect(implicitFieldFactor([112, 32, 112], 'final')).toBe(2)
    for (const bricks of [[62, 18, 62], [80, 40, 22], [56, 38, 34], [46, 62, 24]]) {
      const factor = implicitFieldFactor(bricks, 'final')
      expect(bricks.every(n => factor * n <= 256)).toBe(true)
      expect(factor ** 3 * bricks.reduce((a, b) => a * b, 1)).toBeLessThanOrEqual(implicitFinalTexelBudget)
    }
  })

  it('builds the Ultra drone final field (3 s budget under W3_BENCH) with certified slopes, no NaN and half-float texels', () => {
    const { grid } = resolvePresetGrid3D('droneFrame', 3)
    const problem = makePreset3D('droneFrame', grid)
    const solver = new Simp3D(problem)
    const density = Float64Array.from({ length: elementCount(grid) }, (_, i) => {
      const x = i % grid.nelx, y = Math.floor(i / grid.nelx) % grid.nely, z = Math.floor(i / (grid.nelx * grid.nely))
      return 0.5 + 0.5 * Math.sin(0.4 * x) * Math.cos(0.37 * z) * Math.sin(0.5 * y + 0.3)
    })
    const input = { grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 60,
      passive: solver.passiveMasks, analyticalFeatures: problem.analyticalFeatures, quality: 'final' } as const
    const build = createImplicitFieldBuilder()
    // The wall-clock budget is a benchmark (W3_BENCH=1); the parallel suite only checks correctness.
    const bench = !!process.env.W3_BENCH
    let elapsed = Infinity, field: ImplicitField | undefined
    for (let attempt = 0; attempt < (bench ? 3 : 1) && (attempt === 0 || elapsed > 3000); attempt++) {
      const start = performance.now()
      field = build(input)
      elapsed = Math.min(elapsed, performance.now() - start)
    }
    if (bench) expect(elapsed).toBeLessThanOrEqual(3000)
    if (!field) throw new Error('No field')
    const factor = implicitFieldFactor([grid.nelx, grid.nely, grid.nelz], 'final')
    expect(field.dimensions).toEqual([factor * grid.nelx, factor * grid.nely, factor * grid.nelz])
    const [nx, ny] = field.dimensions, strides = [1, nx, nx * ny]
    const pitch = field.size.map((mm, axis) => mm / field!.dimensions[axis])
    let finite = true, representable = true
    for (let i = 0; i < field.rgba.length; i++) {
      const value = field.rgba[i]
      finite &&= Number.isFinite(value)
      // Density and stress lie in [0, 1]; the distances are quantized explicitly.
      representable &&= value === halfFloat(value)
    }
    expect(finite).toBe(true)
    expect(representable).toBe(true)
    // The packed slopes bound every axial texel difference (the march certificate).
    for (let axis = 0; axis < 3; axis++) {
      const stride = strides[axis], n = field.dimensions[axis]
      const steepest = [0, 0, 0, 0]
      for (let i = 0; i < field.rgba.length / 4; i++) {
        if (Math.floor(i / stride) % n === n - 1) continue
        for (let channel = 0; channel < 4; channel++) {
          steepest[channel] = Math.max(steepest[channel], Math.abs(field.rgba[4 * (i + stride) + channel] - field.rgba[4 * i + channel]) / pitch[axis])
        }
      }
      for (let channel = 0; channel < 4; channel++) expect(steepest[channel]).toBeLessThanOrEqual(field.slopes[channel][axis] * (1 + 1e-12))
      expect(field.slopes[3][axis]).toBeLessThan(1.1)
    }
    // The final field still reproduces the analytical bores exactly.
    const evaluate = createImplicitEvaluator(field, skeletal)
    for (const bore of problem.analyticalFeatures ?? []) {
      if (bore.kind !== 'cylinder' || bore.role !== 'void') continue
      const a = 'xyz'.indexOf(bore.axis), u = (a + 1) % 3, v = (a + 2) % 3
      const point: Point3 = [...bore.center]
      for (const delta of [-0.01, 0.01]) {
        point[u] = bore.center[u] + bore.radius + delta
        point[v] = bore.center[v]
        if (sampleImplicitField(field, ...point)[2] < 0) expect(evaluate(...point)).toBeCloseTo(-delta, 6)
      }
    }
  }, 60_000)

  it('keeps preview and final passive transforms cached side by side', () => {
    const { grid } = resolvePresetGrid3D('aeroBracket', 0)
    const problem = makePreset3D('aeroBracket', grid)
    const density = new Float64Array(elementCount(grid)).fill(0.6)
    const input = { grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 30, passive: problem.passive,
      analyticalFeatures: problem.analyticalFeatures } as const
    const build = createImplicitFieldBuilder()
    const preview = build(input), final = build({ ...input, quality: 'final' })
    expect(final.dimensions.map((n, axis) => n / preview.dimensions[axis])).toEqual(Array(3).fill(implicitFieldFactor(
      [grid.nelx, grid.nely, grid.nelz], 'final') / 2))
    expect(build(input)).toEqual(preview)
    expect(build({ ...input, quality: 'final' })).toEqual(final)
    expect(buildImplicitField({ ...input, quality: 'final' })).toEqual(final)
  }, 30_000)
})

describe('Phase 16 FEM surface', () => {
  it('meshes drone Balanced on the 2× path with facet normals within 25° (area p95)', () => {
    const { grid } = resolvePresetGrid3D('droneFrame', 1)
    const problem = makePreset3D('droneFrame', grid)
    const masks = new Simp3D(problem).passiveMasks
    const { widthMm: W, heightMm: H, depthMm: D, nelx, nely, nelz } = grid
    // Filtered SIMP arms and webs: density ramps linearly over 12 mm about 7 mm tubes.
    const segments: [Point3, Point3][] = []
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
      const tip: Point3 = [W / 2 + sx * 0.42 * W, 0.3 * H, D / 2 + sz * 0.42 * D]
      segments.push([[W / 2, 0.7 * H, D / 2], tip], [[W / 2, 0.25 * H, D / 2], tip],
        [[W / 2 + sx * 0.2 * W, 0.68 * H, D / 2 + sz * 0.2 * D], [W / 2 + sx * 0.3 * W, 0.3 * H, D / 2 + sz * 0.3 * D]])
    }
    const distanceTo = (p: Point3, [a, b]: [Point3, Point3]) => {
      const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]]
      const t = Math.max(0, Math.min(1, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2)))
      return Math.hypot(ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2])
    }
    const nearest = (p: Point3) => segments.map(segment => distanceTo(p, segment)).sort((a, b) => a - b)
    const rho = (p: Point3) => Math.max(0, Math.min(1, 0.5 + (7 - nearest(p)[0]) / 12))
    const [hx, hy, hz] = [W / nelx, H / nely, D / nelz]
    const density = Float64Array.from({ length: elementCount(grid) }, (_, i) =>
      masks?.void?.[i] ? 0 : masks?.solid?.[i] ? 1 : rho([(i % nelx + 0.5) * hx, (Math.floor(i / nelx) % nely + 0.5) * hy, (Math.floor(i / (nelx * nely)) + 0.5) * hz]))
    const result = prepareCadSurface3D(density, grid, 0.5, 4, masks, 'hex8')
    expect(result.refined).toBe(true)
    expect(result.valid).toEqual({ stl: true, obj: true })
    const { vertices, triangles, pinned } = result.surface
    const passiveNear = (p: Point3) => {
      const ex = Math.floor(p[0] / hx), ey = Math.floor(p[1] / hy), ez = Math.floor(p[2] / hz)
      for (let dz = -2; dz <= 2; dz++) for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const x = ex + dx, y = ey + dy, z = ez + dz
        if (x < 0 || y < 0 || z < 0 || x >= nelx || y >= nely || z >= nelz) continue
        const e = (z * nely + y) * nelx + x
        if (masks?.solid?.[e] || masks?.void?.[e]) return true
      }
      return false
    }
    const deviations: [number, number][] = []
    for (let i = 0; i < triangles.length; i += 3) {
      const corners = [triangles[i], triangles[i + 1], triangles[i + 2]]
      if (corners.some(v => pinned?.[v])) continue
      const p = [0, 1, 2].map(d => corners.reduce((sum, v) => sum + vertices[3 * v + d], 0) / 3) as Point3
      // Organic surfaces only: away from the domain planes, passive hardware and strut junctions.
      if (p.some((value, d) => value < 2 || value > [W, H, D][d] - 2) || passiveNear(p)) continue
      const distances = nearest(p)
      if (distances[1] - distances[0] < 4) continue
      const gradient = [0, 1, 2].map(d => {
        const a: Point3 = [...p], b: Point3 = [...p]
        a[d] -= 0.05
        b[d] += 0.05
        return rho(a) - rho(b)
      })
      const normal = triangleNormal(vertices, corners[0], corners[1], corners[2])
      const area = Math.hypot(...normal), length = Math.hypot(...gradient)
      if (!(length > 0)) continue
      const cosine = (normal[0] * gradient[0] + normal[1] * gradient[1] + normal[2] * gradient[2]) / (area * length)
      deviations.push([Math.acos(Math.max(-1, Math.min(1, cosine))) * 180 / Math.PI, area])
    }
    expect(deviations.length).toBeGreaterThan(1000)
    deviations.sort((a, b) => a[0] - b[0])
    const total = deviations.reduce((sum, [, area]) => sum + area, 0)
    let covered = 0, p95 = 0
    for (const [angle, area] of deviations) {
      covered += area
      if (covered >= 0.95 * total) { p95 = angle; break }
    }
    expect(p95).toBeLessThanOrEqual(25)
  }, 60_000)
})

describe('Phase 16 implicit export', () => {
  it('adds 192 and 256 voxel exports under a two-million-triangle budget', () => {
    expect(implicitExportResolutions).toEqual([64, 96, 128, 192, 256])
    expect(implicitTriangleBudget).toBe(2_000_000)
  })

  it('projects bore vertices onto the exact radius within 0.02 mm', () => {
    const { grid } = resolvePresetGrid3D('boltBracket3d', 0)
    const problem = makePreset3D('boltBracket3d', grid)
    const field = buildImplicitField({ grid, elementType: 'hex8', density: new Float64Array(elementCount(grid)).fill(0.6),
      passive: problem.passive, analyticalFeatures: problem.analyticalFeatures, skeletalIteration: 0, threshold: 0.5 })
    const surface = extractImplicitSurface(field, skeletal, 128)
    let checked = 0
    for (const bore of problem.analyticalFeatures ?? []) {
      if (bore.kind !== 'cylinder' || bore.role !== 'void') continue
      const a = 'xyz'.indexOf(bore.axis), u = (a + 1) % 3, v = (a + 2) % 3
      for (let i = 0; i < surface.vertices.length; i += 3) {
        const p = surface.vertices.subarray(i, i + 3)
        const radial = Math.hypot(p[u] - bore.center[u], p[v] - bore.center[v])
        // Rim vertices on the domain planes belong to the clipped faces, not the bore wall.
        if (p.some((value, d) => value === 0 || value === field.size[d])) continue
        if (Math.abs(p[a] - bore.center[a]) > bore.halfLength - 1 || Math.abs(radial - bore.radius) > 0.25) continue
        expect(Math.abs(radial - bore.radius)).toBeLessThanOrEqual(0.02)
        checked++
      }
    }
    expect(checked).toBeGreaterThan(100)
  }, 30_000)

  // The engineering presets run in export3d.test.ts and implicitSdf.test.ts, in parallel with this file.
  it.each(presets3D.slice(0, 4))('exports %s watertight for skeletal, liquid and TPMS fields at 128 and 192', preset => {
    const { grid } = resolvePresetGrid3D(preset, 0)
    const problem = makePreset3D(preset, grid)
    const solver = new Simp3D(problem)
    const masks = solver.passiveMasks
    const { nelx, nely } = grid
    // A deterministic member pattern over the preset's initial design.
    const density = Float64Array.from(solver.initialDensity(), (value, i) => {
      const x = i % nelx, y = Math.floor(i / nelx) % nely, z = Math.floor(i / (nelx * nely))
      const pattern = 0.5 + 0.5 * Math.sin(0.55 * x + 0.2) * Math.cos(0.5 * z + 0.1) + 0.25 * Math.sin(0.8 * y)
      return masks?.void?.[i] ? 0 : masks?.solid?.[i] ? 1 : Math.min(1, Math.max(0, 0.5 * value + 0.5 * pattern))
    })
    const base = { grid, elementType: 'hex8', density, passive: masks, analyticalFeatures: problem.analyticalFeatures } as const
    const fields: [ImplicitSettings, ImplicitField][] = [
      [skeletal, buildImplicitField({ ...base, threshold: 0.5, skeletalIteration: 40 })],
      [liquid, buildImplicitField({ ...base, threshold: 0.5, phi: Float64Array.from(density, value => Math.max(-1, Math.min(1, 2 * (value - 0.5)))) })],
      // A carved gyroid with cells scaled to the domain keeps the lattice exports test-sized.
      [{ ...defaultImplicitSettings, composition: 'carvedLattice', cellSizeMm: Math.max(40, Math.max(grid.widthMm, grid.heightMm, grid.depthMm) / 4) },
        buildImplicitField({ ...base, threshold: 0.35 })],
    ]
    let projected = 0
    for (const [settings, field] of fields) for (const resolution of [128, 192] as const) {
      const result = prepareImplicitSurface(field, settings, resolution)
      expect(result.valid, `${settings.style ?? 'tpms'} ${resolution}`).toEqual({ stl: true, obj: true })
      expect(result.surface.triangles.length).toBeGreaterThan(0)
      expect(isWatertight(result.surface, true)).toBe(true)
      projected += Number(result.projected)
    }
    // Projection survives validation on most surfaces; failures fall back cleanly.
    expect(projected).toBeGreaterThanOrEqual(4)
    if (preset !== 'cantilever3d') return
    const exported = prepareImplicitExport(fields[0][1], skeletal, 128)
    expect(exported).toMatchObject({ valid: { stl: true, obj: true }, projected: true })
    expect(new DataView(exported.stl!).getUint32(80, true)).toBe(exported.triangles)
  }, 180_000)
})

describe('Phase 16 implicit field scheduling', () => {
  afterEach(() => { vi.useRealTimers() })
  type FakeWorker = { postMessage: ReturnType<typeof vi.fn>; terminate: ReturnType<typeof vi.fn>; onmessage?: (event: { data: unknown }) => void;
    onerror?: () => void }
  function setup(maxTextureSize?: number) {
    vi.useFakeTimers()
    const workers: FakeWorker[] = [], results: ImplicitFieldResult3D[] = []
    const scheduler = createImplicitFieldScheduler3D({
      spawn: () => {
        const worker: FakeWorker = { postMessage: vi.fn(), terminate: vi.fn() }
        workers.push(worker)
        return worker as unknown as Worker
      },
      publish: result => results.push(result), maxTextureSize, now: () => Date.now(),
    })
    const last = () => workers.at(-1)!
    const request = (worker = last()) => worker.postMessage.mock.calls.at(-1)?.[0] as ImplicitFieldRequest3D | undefined
    const reply = (worker = last()) => worker.onmessage?.({ data: { type: 'implicit-field', field: { quality: request(worker)?.input.quality } } })
    return { scheduler, workers, results, last, request, reply }
  }
  const { grid } = resolvePresetGrid3D('droneFrame', 3)
  const frame = (iteration: number) => ({ grid, elementType: 'hex8', density: new Float64Array(elementCount(grid)), threshold: 0.5,
    skeletalIteration: iteration } as const)

  it('throttles previews to 4 Hz and coalesces frames into the latest input', () => {
    const { scheduler, last, request, reply } = setup()
    const first = frame(1), second = frame(2), third = frame(3)
    scheduler.update(first, false)
    expect(request()?.input).toBe(first)
    scheduler.update(second, false)
    scheduler.update(third, false)
    reply()
    expect(last().postMessage).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(implicitPreviewIntervalMs - 1)
    expect(last().postMessage).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(1)
    expect(last().postMessage).toHaveBeenCalledTimes(2)
    expect(request()?.input).toBe(third)
    reply()
    vi.advanceTimersByTime(10 * implicitSettleMs)
    // Running: no final build.
    expect(last().postMessage).toHaveBeenCalledTimes(2)
  })

  it('requests one final build on pause and keeps the preview if it fails', () => {
    const { scheduler, results, last, request, reply } = setup()
    const paused = frame(40)
    scheduler.update(paused, true)
    reply()
    expect(request()?.input).toMatchObject({ quality: 'final', skeletalIteration: 40 })
    reply()
    expect(results.map(result => result.quality)).toEqual(['preview', 'final'])
    expect(results.every(result => result.input === paused)).toBe(true)
    scheduler.update(paused, true)
    expect(last().postMessage).toHaveBeenCalledTimes(2)
    const next = frame(41)
    scheduler.update(next, true)
    vi.advanceTimersByTime(implicitPreviewIntervalMs)
    reply()
    last().onmessage?.({ data: { type: 'error' } })
    expect(results.at(-1)).toMatchObject({ quality: 'preview', input: next })
  })

  it('finalizes after an idle period without a settled flag and cancels a stale final build', () => {
    const { scheduler, workers, last, request, reply } = setup()
    const idle = frame(10)
    scheduler.update(idle)
    reply()
    expect(last().postMessage).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(implicitSettleMs)
    expect(request()?.input.quality).toBe('final')
    // A new frame terminates the slow final build and previews on a fresh worker.
    const resumed = frame(11)
    scheduler.update(resumed, false)
    expect(workers[0].terminate).toHaveBeenCalled()
    expect(workers).toHaveLength(2)
    vi.advanceTimersByTime(implicitPreviewIntervalMs)
    expect(request()?.input).toBe(resumed)
  })

  it('never requests final builds for lattices or when no finer factor fits', () => {
    const lattice = setup()
    lattice.scheduler.update({ grid, elementType: 'hex8', density: new Float64Array(elementCount(grid)), threshold: 0.35 }, true)
    lattice.reply()
    expect(lattice.last().postMessage).toHaveBeenCalledTimes(1)
    vi.useRealTimers()
    const small = setup(100)
    small.scheduler.update(frame(5), true)
    small.reply()
    expect(small.last().postMessage).toHaveBeenCalledTimes(1)
  })
})

describe('Phase 16 surface worker', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.resetModules()
  })

  it('packs a final-quality skeletal field at the finer reconstruction and transfers it', async () => {
    const events: ImplicitWorkerEvent3D[] = []
    const scope = {
      onmessage: undefined as ((event: { data: ImplicitFieldRequest3D }) => void) | undefined,
      postMessage(event: ImplicitWorkerEvent3D, transfer: ArrayBuffer[]) {
        events.push(structuredClone(event, { transfer }))
        expect(transfer.every(buffer => buffer.byteLength === 0)).toBe(true)
      },
    }
    vi.stubGlobal('self', scope)
    await import('../../workers/surface3dWorker')
    const grid = { nelx: 6, nely: 4, nelz: 4, widthMm: 30, heightMm: 20, depthMm: 20 }
    const density = Float64Array.from({ length: 96 }, (_, i) => i % 6 > 1 && i % 6 < 4 ? 1 : 0)
    const input = { grid, elementType: 'hex8', density, threshold: 0.5, skeletalIteration: 30 } as const
    scope.onmessage!({ data: { type: 'implicit-field', input } })
    scope.onmessage!({ data: { type: 'implicit-field', input: { ...input, quality: 'final' } } })
    scope.onmessage!({ data: { type: 'implicit-field', input: { ...input, quality: 'final', maxTextureSize: 20 } } })
    expect(events.map(event => event.type === 'implicit-field' ? event.field.dimensions : undefined))
      .toEqual([[12, 8, 8], [24, 16, 16], [18, 12, 12]])
  })
})
