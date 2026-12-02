import { spawnSync } from 'node:child_process'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { resolve, join } from 'node:path'
import { pathToFileURL } from 'node:url'

// Pass an output directory and one of bench, studio, high, drone-full, or an engineering preset ID.
// The timed process loads a compiled module without the build tool's RSS overhead.
const out = resolve(process.argv[2] ?? '.vite/phase16')
const mode = process.argv[3] ?? 'bench'
const names = ['droneFrame', 'aeroBracket', 'suspensionUpright']
const sourceRoot = resolve(process.env.PHASE16_SOURCE_ROOT ?? '.')
const wasmPath = join(sourceRoot, 'src/wasm/topo_solver.wasm')
const modules = ['presets3d', 'simp3d', 'wasmBackend', 'implicitSdf', 'implicitExport']
if (!process.env.PHASE16_NODE_MODULES) {
  const { rolldown } = await import('rolldown')
  const directory = await mkdtemp(join(tmpdir(), 'topostudio-bench-'))
  const bundled = join(directory, 'modules.mjs')
  const entry = join(directory, 'entry.mjs')
  try {
    await writeFile(entry, modules.map(name => 'export * as ' + name + ' from ' +
      JSON.stringify(join(sourceRoot, 'src/solver3d', name + '.ts').replaceAll('\\', '/'))).join('\n'))
    const build = await rolldown({ input: entry, platform: 'node', resolve: { extensions: ['.ts', '.js'] }, plugins: [{
      name: 'phase16-wasm-url',
      resolveId: id => id.endsWith('topo_solver.wasm?url&no-inline') ? '\0phase16-wasm-url' : null,
      load: id => id === '\0phase16-wasm-url' ? 'export default ' + JSON.stringify(pathToFileURL(wasmPath).href) : null,
    }] })
    try { await build.write({ file: bundled, format: 'esm' }) }
    finally { await build.close() }
    const child = spawnSync(process.execPath, process.argv.slice(1), {
      stdio: 'inherit', env: { ...process.env, PHASE16_NODE_MODULES: pathToFileURL(bundled).href },
    })
    if (child.error) throw child.error
    process.exitCode = child.status ?? 1
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
} else await run(await import(process.env.PHASE16_NODE_MODULES))

async function run(modules) {
  await mkdir(out, { recursive: true })
  const { presets3d: presets, simp3d: { Simp3D, Analysis3D }, wasmBackend: { WasmBackend3D, WasmSolver3D },
    implicitSdf: { buildImplicitField, defaultImplicitSettings, skeletalImplicitThreshold },
    implicitExport: { prepareImplicitExport } } = modules
  const wasmModule = await WebAssembly.compile(await readFile(wasmPath))
  const mean = values => values.reduce((a, b) => a + b, 0) / values.length
  const rows = []
  let samples = [], analysisMs = 0, updateMs = 0, filterMs = 0, bytes = 0
  const solve = WasmSolver3D.prototype.solve
  WasmSolver3D.prototype.solve = function (...args) {
    const start = performance.now()
    const value = solve.apply(this, args)
    samples.push({ ...value, ms: performance.now() - start, tolerance: args[2] })
    if (!bytes) bytes = this.stats.bytes
    return value
  }
  const timed = (obj, name, add) => {
    const original = obj[name]
    obj[name] = function (...args) {
      const start = performance.now()
      try { return original.apply(this, args) }
      finally { add(performance.now() - start) }
    }
  }
  timed(Analysis3D.prototype, 'solve', ms => { analysisMs += ms })
  timed(Simp3D.prototype, 'update', ms => { updateMs += ms })
  timed(Simp3D.prototype, 'density', ms => { filterMs += ms })
  const problemFor = (id, tier, threeCases) => {
    const grid = id === 'cantilever3d' ? presets.presetGrid3D([64, 32, 20]) : presets.resolvePresetGrid3D(id, tier).grid
    const skeletal = id !== 'cantilever3d'
    const problem = presets.makePreset3D(id, grid, { ...presets.defaultParams3D,
      ...(skeletal && { ...presets.skeletalParams3D, rmin: presets.skeletalFilterRadius3D(grid) }),
      volFrac: presets.presetVolumeFraction3D(id, true), symmetry: presets.presetSymmetry3D(id, true) })
    if (threeCases) problem.loadCases = problem.loadCases.slice(0, 3)
    return problem
  }
  async function sample(id, tier, cap, threeCases = false) {
    const backend = new WasmBackend3D((await WebAssembly.instantiate(wasmModule)).exports)
    const problem = problemFor(id, tier, threeCases)
    const { grid, params } = problem
    const start = performance.now()
    const solver = new Simp3D(problem, undefined, undefined, backend)
    const initMs = performance.now() - start
    const row = { id, tier, grid, size: grid.nelx * grid.nely * grid.nelz, changeTol: params.changeTol,
      cases: problem.loadCases.map(load => load.id), initMs, steps: [], maxVolumeError: 0, maxDensityMirror: 0, maskErrors: 0 }
    const masks = solver.passiveMasks
    let frame
    for (let i = 0; i < cap; i++) {
      samples = []
      analysisMs = updateMs = filterMs = bytes = 0
      const t = performance.now()
      try { frame = solver.step() }
      catch (error) {
        row.error = { message: error.message, code: error.code, residual: error.relativeResidual, iteration: i + 1 }
        row.failedStep = { pcg: samples, bytes, wallMs: performance.now() - t, analysisMs, updateMs, densityMs: filterMs }
        break
      }
      row.steps.push({ iteration: frame.iteration, beta: frame.beta, change: frame.change, done: frame.done, compliance: frame.compliance,
        massG: frame.metrics.mass, wallMs: performance.now() - t, pcg: samples, bytes, analysisMs, updateMs, densityMs: filterMs })
      row.maxVolumeError = Math.max(row.maxVolumeError, Math.abs(frame.volFrac / params.volFrac - 1))
      const { nelx: nx, nely: ny, nelz: nz } = grid
      for (let z = 0, e = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, e++) {
        const density = frame.density[e]
        if (masks?.solid?.[e] && density !== 1 || masks?.void?.[e] && density !== 0) row.maskErrors++
        if (params.symmetry === 'xz') row.maxDensityMirror = Math.max(row.maxDensityMirror, Math.abs(density - frame.density[e + nx - 1 - 2 * x]))
        if (['xz', 'z'].includes(params.symmetry)) row.maxDensityMirror = Math.max(row.maxDensityMirror,
          Math.abs(density - frame.density[e + (nz - 1 - 2 * z) * nx * ny]))
      }
      if (frame.done) break
    }
    row.engine = solver.engine
    row.wallMs = performance.now() - start
    row.rssBytes = Math.max(process.resourceUsage().maxRSS * 1024, process.memoryUsage.rss())
    row.bytesPerNode = (row.steps[0] ?? row.failedStep)?.bytes / ((grid.nelx + 1) * (grid.nely + 1) * (grid.nelz + 1))
    row.meanPcg = mean(row.steps.flatMap(step => step.pcg.map(result => result.iterations)))
    row.meanWallMs = mean(row.steps.map(step => step.wallMs))
    row.meanOcFilterMs = mean(row.steps.filter(step => step.beta > 0).map(step => step.updateMs + step.densityMs))
    row.converged = Boolean(frame?.done && frame.change <= params.changeTol && frame.beta === params.betaMax)
    rows.push(row)
    const { steps, ...summary } = row
    console.log(JSON.stringify({ ...summary, first: steps[0], last: steps.at(-1), stepCount: steps.length }))
    await writeFile(join(out, 'phase16_qa_node_' + mode + '.json'), JSON.stringify(rows, null, 2))
    solver.setBackend()
    return { row, problem, masks, frame }
  }
  if (mode === 'bench') {
    for (const id of [...names, 'cantilever3d']) await sample(id, 3, id === 'droneFrame' ? 8 : 1)
  } else if (mode === 'studio') {
    await sample('droneFrame', 4, 1, true)
  } else if (mode === 'high' || mode === 'drone-full') {
    await sample('droneFrame', mode === 'high' ? 2 : 1, 140)
  } else {
    const id = mode
    if (!names.includes(id)) throw Error('Expected bench, studio, high, drone-full or an engineering preset')
    const { frame, masks, problem, row } = await sample(id, 1, 140)
    if (!frame) throw Error('No density available for export')
    const settings = { ...defaultImplicitSettings, style: 'skeletalBionic', composition: 'carvedLattice' }
    const field = buildImplicitField({ grid: problem.grid, elementType: 'hex8', density: frame.density, stress: frame.vonMises,
      threshold: skeletalImplicitThreshold, skeletalIteration: frame.iteration, passive: masks, analyticalFeatures: problem.analyticalFeatures,
      quality: 'final' })
    row.fieldDimensions = field.dimensions
    row.fieldMirror = fieldMirror(field, problem.params.symmetry)
    row.exports = []
    for (const resolution of [128, 192]) {
      const start = performance.now()
      const result = prepareImplicitExport(field, settings, resolution)
      for (const [format, bytes] of [['stl', result.stl], ['obj', result.obj], ['3mf', result.threeMf]]) {
        const info = bytes && meshMetrics(decode(format, bytes), field.size, problem.params.symmetry, resolution, problem.analyticalFeatures)
        const entry = { resolution, format, valid: result.valid, projected: result.projected, ms: performance.now() - start, ...info }
        row.exports.push(entry)
        console.log(JSON.stringify(entry))
      }
      await writeFile(join(out, 'phase16_qa_node_' + mode + '.json'), JSON.stringify(rows, null, 2))
    }
  }
}

function decode(format, bytes) {
  const view = new DataView(bytes)
  const vertices = [], faces = []
  if (format === 'stl') {
    const known = new Map()
    for (let f = 0, offset = 84; f < view.getUint32(80, true); f++, offset += 50) for (let v = 0; v < 3; v++) {
      const xyz = [0, 1, 2].map(d => view.getFloat32(offset + 12 + 12 * v + 4 * d, true))
      const key = xyz.join(',')
      if (!known.has(key)) {
        known.set(key, vertices.length / 3)
        vertices.push(...xyz)
      }
      faces.push(known.get(key))
    }
  } else if (format === 'obj') {
    for (const line of new TextDecoder().decode(bytes).split('\n')) {
      if (line.startsWith('v ')) vertices.push(...line.slice(2).split(' ').map(Number))
      if (line.startsWith('f ')) faces.push(...line.slice(2).split(' ').map(value => Number(value.split('/')[0]) - 1))
    }
  } else {
    const decoder = new TextDecoder()
    for (let offset = 0; view.getUint32(offset, true) === 0x04034b50;) {
      const len = view.getUint32(offset + 18, true)
      const n = view.getUint16(offset + 26, true)
      const extra = view.getUint16(offset + 28, true)
      const name = decoder.decode(new Uint8Array(bytes, offset + 30, n))
      offset += 30 + n + extra
      if (name.endsWith('.model')) {
        const xml = decoder.decode(new Uint8Array(bytes, offset, len))
        for (const match of xml.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"\/>/g)) vertices.push(...match.slice(1).map(Number))
        for (const match of xml.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"\/>/g)) faces.push(...match.slice(1).map(Number))
      }
      offset += len
    }
  }
  return { vertices, faces }
}

function fieldMirror(field, symmetry) {
  const [nx, ny, nz] = field.dimensions
  let error = 0
  for (let z = 0, i = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    const reflected = [i + (nz - 1 - 2 * z) * nx * ny]
    if (symmetry === 'xz') reflected.push(i + nx - 1 - 2 * x)
    // Channels 2 and 3 are boss and topology SDF. Void SDF is a separate array.
    for (const j of reflected) {
      error = Math.max(error, Math.abs(field.rgba[4 * i + 2] - field.rgba[4 * j + 2]),
        Math.abs(field.rgba[4 * i + 3] - field.rgba[4 * j + 3]),
        Math.abs((field.voidSdf?.[i] ?? 0) - (field.voidSdf?.[j] ?? 0)))
    }
  }
  return error
}

function meshMetrics({ vertices, faces }, size, symmetry, resolution, features) {
  const count = vertices.length / 3
  const edges = new Map()
  let volume6 = 0
  for (let i = 0; i < faces.length; i += 3) {
    const [ia, ib, ic] = faces.slice(i, i + 3)
    for (const [a, b] of [[ia, ib], [ib, ic], [ic, ia]]) {
      const key = Math.min(a, b) * count + Math.max(a, b)
      const entry = edges.get(key) ?? [0, 0]
      entry[0]++
      entry[1] += a < b ? 1 : -1
      edges.set(key, entry)
    }
    const [a, b, c] = [ia, ib, ic].map(idx => vertices.slice(3 * idx, 3 * idx + 3))
    volume6 += a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])
  }
  let boundary = 0, nonmanifold = 0, orientation = 0
  for (const [n, sum] of edges.values()) {
    boundary += Number(n === 1)
    nonmanifold += Number(n > 2)
    orientation += Number(n === 2 && sum !== 0)
  }
  const pitch = Math.max(...size) / resolution
  const bins = new Map()
  for (let i = 0; i < vertices.length; i += 3) {
    const key = vertices.slice(i, i + 3).map(v => Math.floor(v / pitch)).join(',')
    if (!bins.has(key)) bins.set(key, [])
    bins.get(key).push(i)
  }
  const mirror = {}
  for (const axis of symmetry === 'xz' ? [0, 2] : [2]) {
    let maximum = 0, over = 0
    for (let i = 0; i < vertices.length; i += 3) {
      const p = vertices.slice(i, i + 3)
      p[axis] = size[axis] - p[axis]
      const [x, y, z] = p.map(v => Math.floor(v / pitch))
      let nearest = Infinity
      for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        for (const j of bins.get([x + dx, y + dy, z + dz].join(',')) ?? []) {
          nearest = Math.min(nearest, Math.hypot(p[0] - vertices[j], p[1] - vertices[j + 1], p[2] - vertices[j + 2]))
        }
      }
      if (nearest > pitch) over++
      maximum = Math.max(maximum, nearest)
    }
    mirror['xyz'[axis]] = { maxWithinSearchVoxels: Number.isFinite(maximum) ? maximum / pitch : null, verticesOverOneVoxel: over }
  }
  const cylinders = features.filter(f => f.kind === 'cylinder').map(f => {
    const axis = 'xyz'.indexOf(f.axis), u = (axis + 1) % 3, v = (axis + 2) % 3
    let maxError = 0, samples = 0
    // Classify exposed cylindrical side vertices by distance from the analytic side
    // and exclude the cap/mating region where different surfaces can intersect.
    for (let i = 0; i < vertices.length; i += 3) {
      if (Math.abs(vertices[i + axis] - f.center[axis]) >= f.halfLength - pitch * 0.1) continue
      const error = Math.abs(Math.hypot(vertices[i + u] - f.center[u], vertices[i + v] - f.center[v]) - f.radius)
      if (error <= pitch * 0.02) {
        samples++
        maxError = Math.max(maxError, error)
      }
    }
    return { role: f.role, axis: f.axis, center: f.center, radius: f.radius, samples, maxError: samples ? maxError : null }
  })
  return { vertices: count, triangles: faces.length / 3, boundary, nonmanifold, orientation, volumeMm3: volume6 / 6, mirror, cylinders }
}
