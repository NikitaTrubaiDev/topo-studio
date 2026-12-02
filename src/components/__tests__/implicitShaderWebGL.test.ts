import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { Matrix4, Plane, Raycaster, Vector3, type Vector4 } from 'three'
import { expect, it } from 'vitest'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, sdBox, shellInfillDefaults, tpmsTypes, type ImplicitSettings,
  type Point3 } from '../../solver3d/implicitSdf'
import { elementIndex, type AnalyticalFeature3D } from '../../solver3d/types3d'
import { implicitColorModes, makeImplicitPicker, makeImplicitRaymarch } from '../implicitShader'

const grid = { nelx: 4, nely: 4, nelz: 4, widthMm: 48, heightMm: 48, depthMm: 48 }
const solid = new Uint8Array(64), voidMask = new Uint8Array(64)
solid[elementIndex(grid, 0, 1, 1)] = 1
for (let x = 0; x < grid.nelx; x++) voidMask[elementIndex(grid, x, 1, 2)] = 1
const density = Float64Array.from(solid, (_, i) => i % grid.nelx < 2 ? 0.2 : 0.8)
const input = { grid, elementType: 'hex8', density, threshold: 0.5,
  stress: Float64Array.from(density, (value, i) => value * (1 + i % 3)), stressReference: 2.4,
  passive: { solid, void: voidMask } } as const
const field = buildImplicitField(input)
const carved = { ...defaultImplicitSettings, composition: 'carvedLattice' as const }

const styles = [0, 2].flatMap(shellThicknessMm => [0, 1].flatMap(blendMm =>
  (['density', 'stress'] as const).map(driver => ({ shellThicknessMm, blendMm, driver }))))

it.each(tpmsTypes)('bounds carved %s ray steps with hard and smooth unions and rims', lattice => {
  for (const style of styles) {
    const evaluate = createImplicitEvaluator(field, { ...carved, lattice, ...style })
    const direction = new Vector3(1, 0.13, -0.17).normalize()
    const march = evaluate.ray(direction.x, direction.y, direction.z)
    const state = { phi: 0, step: 0 }
    for (const y of [4.5, 12.7, 18.1, 30.5]) for (const z of [7.6, 19.1, 27.3, 36.5]) {
      for (let x = 0.05; x < 47.95; x += 0.57) {
        march(x, y, z, state)
        expect(Math.max(state.phi, sdBox(x, y, z, field.size))).toBeCloseTo(evaluate(x, y, z), 10)
        expect(state.step).toBeGreaterThanOrEqual(0)
        const step = Math.min(state.step, (47.99 - x) / direction.x, (z - 0.01) / -direction.z)
        for (let sample = 1; sample <= 8; sample++) {
          const t = step * sample / 8
          const next = evaluate(x + t * direction.x, y + t * direction.y, z + t * direction.z)
          expect(next * Math.sign(state.phi)).toBeGreaterThanOrEqual(-1e-10)
        }
      }
    }
  }
})

type ShaderRay = {
  origin: Point3
  target: Point3
  section: Point3
  viewForward: Point3
  floats: [string, number][]
  ints: [string, number][]
  vectors: [string, Point3][]
  featureUniforms?: [string, number[]][]
}

// Serialized into the local browser fixture. It deliberately uses only browser globals.
function renderRays(fragment: string, production: string | null, rays: ShaderRay[], dimensions: Point3, rgba: number[], cutouts: number[]) {
  const output = document.querySelector('#result')!
  try {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 1
    const context = canvas.getContext('webgl2')
    if (!context) throw Error('WebGL2 unavailable')
    const gl = context
    const vertex = '#version 300 es\nuniform vec3 rayTarget; out vec3 worldPoint; void main() {' +
      'vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);' +
      'gl_Position = vec4(p, 0.0, 1.0); worldPoint = rayTarget; }'
    function link(source: string) {
      const program = gl.createProgram()!
      for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, source]] as const) {
        const shader = gl.createShader(type)!
        gl.shaderSource(shader, text)
        gl.compileShader(shader)
        const log = gl.getShaderInfoLog(shader)?.trim()
        if (log || !gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(log || 'Shader compilation failed')
        gl.attachShader(program, shader)
        gl.deleteShader(shader)
      }
      gl.linkProgram(program)
      const log = gl.getProgramInfoLog(program)?.trim()
      if (log || !gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(log || 'Shader linking failed')
      return program
    }
    if (production) gl.deleteProgram(link(production))
    const program = link(fragment)
    gl.useProgram(program)
    gl.disable(gl.DITHER)
    // A discarded ray reads as NaN rather than a valid float of zero.
    gl.clearColor(0, 0, 192 / 255, 127 / 255)
    const uniform = (name: string) => gl.getUniformLocation(program, name)
    for (const [unit, name, internal, format, data] of [
      [0, 'fieldTexture', gl.RGBA16F, gl.RGBA, rgba], [1, 'voidTexture', gl.R16F, gl.RED, cutouts],
    ] as const) {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_3D, gl.createTexture())
      gl.texImage3D(gl.TEXTURE_3D, 0, internal, ...dimensions, 0, format, gl.FLOAT, new Float32Array(data))
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
      for (const wrap of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R])
        gl.texParameteri(gl.TEXTURE_3D, wrap, gl.CLAMP_TO_EDGE)
      gl.uniform1i(uniform(name), unit)
    }
    const bytes = new Uint8Array(4), value = new DataView(bytes.buffer)
    const hits = rays.map(({ origin, target, section, viewForward: [x, y, z], floats, ints, vectors, featureUniforms }) => {
      for (const [name, value] of floats) gl.uniform1f(uniform(name), value)
      for (const [name, value] of ints) gl.uniform1i(uniform(name), value)
      for (const [name, value] of vectors) gl.uniform3fv(uniform(name), value)
      for (const [name, value] of featureUniforms ?? []) gl.uniform4fv(uniform(name), value)
      gl.uniform3fv(uniform('cameraPosition'), origin)
      gl.uniform3fv(uniform('rayTarget'), target)
      gl.uniform3fv(uniform('sectionMax'), section)
      // Only the view-depth row is used by the march interval.
      gl.uniformMatrix4fv(uniform('viewMatrix'), false, [1, 0, -x, 0, 0, 1, -y, 0, 0, 0, -z, 0, 0, 0, 0, 1])
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
      const error = gl.getError()
      if (error) throw Error('GL error ' + error)
      return value.getFloat32(0, true)
    })
    output.textContent = JSON.stringify({ hits })
  } catch (error) { output.textContent = String(error) }
}

const browser = [process.env.CHROME_PATH, '/usr/bin/google-chrome', '/usr/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ...[process.env.ProgramFiles, process.env.LOCALAPPDATA].filter(Boolean).map(dir => join(dir!, 'Google/Chrome/Application/chrome.exe')),
  process.env['ProgramFiles(x86)'] && join(process.env['ProgramFiles(x86)'], 'Microsoft/Edge/Application/msedge.exe'),
].find(path => path && existsSync(path))

const backends: [string, string[]][] = [['SwiftShader', ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']]]
if (process.platform === 'win32') backends.push(['Direct3D 11', ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist']])

const shaderModes = backends.flatMap(([backend, flags]) => ['carved', 'organic', 'analytical', 'shellInfill'].map(mode =>
  [backend, mode, flags] as const))

// Shell + TPMS: a converged skeletal beam (radius 17 mm along x) with a passive end block, a voxel cutout,
// an analytical boss and bore, and a von Mises stress rising along x.
const infillGrid = { nelx: 8, nely: 8, nelz: 8, widthMm: 48, heightMm: 48, depthMm: 48 }
const infillSolid = new Uint8Array(512), infillVoid = new Uint8Array(512)
for (let y = 2; y < 6; y++) for (let z = 2; z < 6; z++) infillSolid[elementIndex(infillGrid, 7, y, z)] = 1
for (let x = 3; x < 5; x++) infillVoid[elementIndex(infillGrid, x, 6, 4)] = 1
const infillDensity = Float64Array.from({ length: 512 }, (_, i) =>
  Math.hypot((Math.floor(i / 8) % 8 + 0.5) * 6 - 24, (Math.floor(i / 64) + 0.5) * 6 - 24) < 17 ? 1 : 0)
const infillField = buildImplicitField({ grid: infillGrid, elementType: 'hex8', density: infillDensity, threshold: 0.5,
  skeletalIteration: 40, passive: { solid: infillSolid, void: infillVoid },
  stress: Float64Array.from(infillDensity, (value, i) => value * (i % 8) / 7), stressReference: 1,
  analyticalFeatures: [
    { kind: 'cylinder', role: 'solid', axis: 'z', center: [9, 24, 24], radius: 8, halfLength: 22 },
    { kind: 'cylinder', role: 'void', axis: 'z', center: [9, 24, 24], radius: 3.5, halfLength: 30 },
  ] })
const infillSettings: ImplicitSettings[] = tpmsTypes.flatMap(lattice => [
  { ...defaultImplicitSettings, ...shellInfillDefaults, style: 'shellInfill', lattice, cellSizeMm: 9 },
  { ...defaultImplicitSettings, ...shellInfillDefaults, style: 'shellInfill', lattice, cellSizeMm: 11, driver: 'uniform',
    shellThicknessMm: 1.5, blendMm: 0, infillDensity: 0.45 },
])

it.skipIf(!browser).each(shaderModes)('matches CPU and %s WebGL2 %s ray hits', (_backend, mode, flags) => {
  const infill = mode === 'shellInfill'
  const organic = mode === 'organic' || mode === 'analytical'
  const exact = mode === 'analytical'
  const analyticalFeatures: AnalyticalFeature3D[] = [
    { kind: 'cylinder', role: 'solid', axis: 'x', center: [8, 24, 24], radius: 11, halfLength: 8 },
    { kind: 'cylinder', role: 'void', axis: 'x', center: [24, 24, 24], radius: 6, halfLength: 26 },
    { kind: 'box', role: 'solid', min: [9, 15, 20], max: [28, 33, 35] },
    { kind: 'box', role: 'void', min: [16, 20, 12], max: [30, 28, 39] },
  ]
  const testField = infill ? infillField : exact ? buildImplicitField({ ...input, density: new Float64Array(64), passive: undefined,
    skeletalIteration: 65, analyticalFeatures }) : organic ? buildImplicitField({ ...input, phi: Float64Array.from(density, (value, i) =>
    solid[i] ? 1 : voidMask[i] ? -1 : 2 * value - 1 + 0.2 * Math.sin(i)) }) : field
  const preview = makeImplicitRaymarch(testField, [])
  const { material, geometry } = preview.mesh
  const { fragmentShader, uniforms } = material
  // Keep the production marcher and expose its actual hit distance as four bytes.
  const header = '#version 300 es\nprecision highp float; precision highp int;\n' +
    'uniform vec3 cameraPosition; uniform mat4 viewMatrix;\n'
  const production = header + fragmentShader.replace(/^\s*#include <.*>$/gm, '')
  const fragment = header + fragmentShader.split('  vec3 p = origin + t * ray;')[0] +
    'uint bits = floatBitsToUint(t); fragColor = vec4(uvec4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & 255u) / 255.0; }'
  const rays: { origin: Point3; delta: Point3; cut?: number; axis?: number; near?: number; far?: number }[] = infill ? [
    // Exterior: the skin, grazing the skin, the boss and its bore, the passive block, the cutout, a corner.
    { origin: [-12, 24, 24], delta: [1, 0, 0] },
    { origin: [-12, 24, 41.5], delta: [1, 0.002, -0.001] },
    { origin: [-12, 24, 27], delta: [1, 0.03, -0.02] },
    { origin: [9, 24, 70], delta: [0, 0, -1] },
    { origin: [9, 27.1, 70], delta: [0.01, 0, -1] },
    { origin: [60, 25, 23], delta: [-1, 0.04, 0.03] },
    { origin: [26, 62, 27], delta: [0, -1, 0.02] },
    { origin: [-20, -20, -20], delta: [1, 1, 1] },
    { origin: [30, 24, 70], delta: [-0.3, 0.05, -1] },
    // Section cutaways through the core, the skin and the boss, on each axis, straight and oblique.
    { origin: [62, 24, 24], delta: [-1, 0, 0], cut: 24 },
    { origin: [62, 30.5, 19], delta: [-1, 0.12, 0.07], cut: 30 },
    { origin: [26, 62, 25], delta: [0.05, -1, 0], cut: 24, axis: 1 },
    { origin: [31, 62, 18], delta: [-0.2, -1, 0.15], cut: 27, axis: 1 },
    { origin: [27, 23, 62], delta: [0, 0.05, -1], cut: 24, axis: 2 },
    { origin: [9, 24, 62], delta: [0, 0, -1], cut: 30, axis: 2 },
    { origin: [20, 31, 62], delta: [0.3, -0.25, -1], cut: 26, axis: 2 },
    // Camera inside the core, inside the boss and inside the bore.
    { origin: [30, 24, 24], delta: [-0.2, 1, 0.1], near: 0.2 },
    { origin: [9, 30, 24], delta: [1, 0, 0], near: 0.15 },
    { origin: [9, 24, 10], delta: [0, 0, 1], near: 0.25 },
  ] : exact ? [
    { origin: [-6, 24, 24], delta: [1, 0, 0] },
    { origin: [-6, 19.8, 19.8], delta: [1, 0, 0] },
    { origin: [6, 24, 24], delta: [0, 1, 1] },
    { origin: [6, 24, 24], delta: [0.2, -1, 0.6] },
    { origin: [4, 38, 24], delta: [0, -1, 0.2] },
    { origin: [25, 45, 28], delta: [0, -1, 0] },
    { origin: [26, 24, 27], delta: [0, 1, 0.4] },
    { origin: [34, 30, 30], delta: [-1, 0, 0], cut: 22 },
  ] : [
    { origin: [-12, 18, 18], delta: [1, 0, 0] }, // boss
    { origin: [-12, 18, 30], delta: [1, 0, 0] }, // uninterrupted bore
    { origin: [-12, 9.4, 7.2], delta: [1, 0.07, -0.04] },
    { origin: [63, 25, 26], delta: [-1, -0.13, 0.09] },
    { origin: [62, 18.4, 24.6], delta: [-1, 0, 0], cut: 31.5 },
    { origin: [36, 62, 12.5], delta: [0.05, -1, 0], cut: 28.7, axis: 1 },
    { origin: [41, 32.4, 62], delta: [0, 0.05, -1], cut: 33.1, axis: 2 },
    { origin: [16.9, -9, 10.2], delta: [0.29, 1, 0.08] },
    { origin: [34, 21, 11], delta: [-1, 0.1, 0.2] },
    { origin: [6, 18, 18], delta: [1, 0, 0], near: 0.15 }, // inside a boss
    { origin: [6, 18, 18], delta: [1, 0, 0], near: 0.15, far: 0.5 }, // far plane cuts through the boss
    { origin: [12, 18, 30], delta: [1, 0, 0], near: 0.25 }, // camera inside a bore
    { origin: [-0.1, 18, 18], delta: [1, 0.05, 0.02], near: 0.3 }, // near plane clips the entry face
  ]
  const settingsList = infill ? infillSettings : organic ? [0, 1.5].map(blendMm => ({ ...carved, style: exact ? 'skeletalBionic' as const : 'organicBionic' as const, blendMm }))
    : tpmsTypes.flatMap(lattice => styles.map(style => ({ ...carved, lattice, ...style })))
  const cases = settingsList.flatMap(settings => {
    preview.update(testField, settings, 'titanium')
    const floats = ['wave', 'curvature', 'minWall', 'maxWall', 'skinMm', 'blendMm', 'epsilon']
    const ints = ['lattice', 'driver', 'usesTopology', 'hasSolid', 'hasVoid', 'organicBionic', 'shellInfill', 'featureCount']
    const vectors = ['domainSize', 'fieldDimensions', 'gradeSlopes', 'solidSlopes', 'topologySlopes', 'voidSlopes']
    const featureUniforms: ShaderRay['featureUniforms'] = exact || infill ? [
      ['featureA[0]', uniforms.featureA.value.flatMap((vector: Vector4) => vector.toArray())],
      ['featureB[0]', uniforms.featureB.value.flatMap((vector: Vector4) => vector.toArray())],
    ] : undefined
    return rays.map(({ origin, delta, cut, axis = 0, near = 0, far = 160 }): ShaderRay & { expected: number | null } => {
      const direction = new Vector3(...delta).normalize()
      const viewForward = direction.clone().add(new Vector3(0.3, -0.4, 0.07)).normalize()
      const forward = viewForward.dot(direction)
      const pick = makeImplicitPicker(testField, settings, cut ? [new Plane(new Vector3().setComponent(axis, -1), cut)] : [])
      const section: Point3 = [48, 48, 48]
      if (cut) section[axis] = cut
      return { origin, target: new Vector3(...origin).add(new Vector3(...delta)).toArray(), section,
        viewForward: viewForward.toArray(),
        floats: [['cameraNear', near], ['cameraFar', far], ...floats.map((name): [string, number] => [name, uniforms[name].value])],
        ints: ints.map(name => [name, +uniforms[name].value]), vectors: vectors.map(name => [name, uniforms[name].value.toArray()]), featureUniforms,
        expected: pick(new Raycaster(new Vector3(...origin), direction, near / forward, far / forward))?.distance ?? null }
    })
  })
  // Shell + TPMS: the GLSL material classifies every point along the exterior and cutaway rays like the CPU.
  const probes = infill ? settingsList.flatMap((settings, s) => {
    const sdf = createImplicitEvaluator(testField, settings).ray(1, 0, 0)
    const state = { phi: 0, step: 0 }
    return rays.flatMap(({ origin, delta, cut, axis = 0 }, r) => {
      const { floats, ints, vectors, featureUniforms } = cases[s * rays.length + r]
      const direction = new Vector3(...delta).normalize()
      const section: Point3 = [48, 48, 48]
      if (cut) section[axis] = cut
      return Array.from({ length: 48 }, (_, k) => new Vector3(...origin).addScaledVector(direction, 2 + 1.37 * k))
        .filter(point => point.toArray().every((value, d) => value > 0.05 && value < section[d] - 0.05))
        .map((point): ShaderRay & { expected: number } => {
          sdf(point.x, point.y, point.z, state)
          return { origin: point.toArray(), target: point.toArray(), section, viewForward: [0, 0, 1], floats, ints, vectors,
            featureUniforms, expected: state.phi }
        })
    })
  }) : []
  geometry.dispose()
  material.dispose()
  if (infill) {
    const classify = header + fragmentShader.split('\nvoid main() {')[0] + '\nvoid main() { float phi = refineMaterial(worldPoint);' +
      ' uint bits = floatBitsToUint(phi); fragColor = vec4(uvec4(bits, bits >> 8u, bits >> 16u, bits >> 24u) & 255u) / 255.0; }'
    const args = [classify, null, probes, testField.dimensions, [...testField.rgba], [...testField.voidSdf!]].map(value => JSON.stringify(value))
    const result = runFixture('implicit-classify-', '(' + renderRays.toString() + ')(' + args.join(',') + ')', flags)
    expect(result).toMatch(/^\{"hits":/)
    const { hits } = JSON.parse(result!) as { hits: (number | null)[] }
    expect(hits).toHaveLength(probes.length)
    expect(probes.length).toBeGreaterThan(2000)
    let inside = 0
    probes.forEach(({ expected }, i) => {
      expect(hits[i], 'probe ' + i).not.toBeNull()
      const found = hits[i]!
      expect(Math.abs(found - expected), 'probe ' + i).toBeLessThan(0.004)
      if (Math.abs(expected) > 0.004) expect(found < 0, 'probe ' + i).toBe(expected < 0)
      inside += Number(expected < 0)
    })
    // Both the solid skin, bosses and lattice walls and the open pores are sampled.
    expect(inside).toBeGreaterThan(0.2 * probes.length)
    expect(inside).toBeLessThan(0.8 * probes.length)
  }
  const cache = resolve('.vite')
  mkdirSync(cache, { recursive: true })
  const directory = mkdtempSync(join(cache, 'implicit-webgl-'))
  const fixture = join(directory, 'index.html')
  try {
    const args = [fragment, production, cases, testField.dimensions, [...testField.rgba], testField.voidSdf ? [...testField.voidSdf] :
      Array.from({ length: testField.rgba.length / 4 }, () => 0)].map(value => JSON.stringify(value))
    writeFileSync(fixture, '<!doctype html><pre id="result"></pre><script>(' + renderRays.toString() + ')(' + args.join(',') + ')</script>')
    const output = execFileSync(browser!, ['--headless', '--no-sandbox', '--disable-dev-shm-usage', '--no-first-run', '--disable-extensions', '--disable-default-apps',
      ...flags, '--user-data-dir=' + join(directory, 'profile'),
      '--dump-dom', pathToFileURL(fixture).href], { encoding: 'utf8', timeout: 25000, windowsHide: true })
    const result = output.match(/<pre id="result">([^<]*)<\/pre>/)?.[1]
    expect(result).toMatch(/^\{"hits":/)
    const { hits } = JSON.parse(result!) as { hits: (number | null)[] }
    expect(hits).toHaveLength(cases.length)
    expect(hits.filter(hit => hit !== null).length).toBeGreaterThan(cases.length / 2)
    cases.forEach(({ expected }, i) => {
      if (expected === null) expect(hits[i], 'ray ' + i).toBeNull()
      else {
        expect(hits[i], 'ray ' + i).not.toBeNull()
        expect(Math.abs(hits[i]! - expected), 'ray ' + i).toBeLessThan(0.004)
      }
    })
  } finally {
    if (dirname(directory) === cache) rmSync(directory, { recursive: true, force: true, maxRetries: 5 })
  }
}, 30000)

type ShadingDraw = { program: number; target: Point3; camera: Point3; viewForward: Point3; overrides: Record<string, number> }

// Serialized into the local browser fixture. It links each program, sets every
// active uniform by its reflected type and reads back one shaded pixel per draw.
function renderShading(sources: string[], values: Record<string, number | number[]>, draws: ShadingDraw[], dimensions: Point3,
  rgba: number[], cutouts: number[]) {
  const output = document.querySelector('#result')!
  try {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 1
    const gl = canvas.getContext('webgl2')
    if (!gl) throw Error('WebGL2 unavailable')
    const vertex = '#version 300 es\nuniform vec3 rayTarget; out vec3 worldPoint; void main() {' +
      'vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);' +
      'gl_Position = vec4(p, 0.0, 1.0); worldPoint = rayTarget; }'
    const programs = sources.map(source => {
      const program = gl.createProgram()!
      for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, source]] as const) {
        const shader = gl.createShader(type)!
        gl.shaderSource(shader, text)
        gl.compileShader(shader)
        const log = gl.getShaderInfoLog(shader)?.trim()
        if (log || !gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(log || 'Shader compilation failed')
        gl.attachShader(program, shader)
        gl.deleteShader(shader)
      }
      gl.linkProgram(program)
      const log = gl.getProgramInfoLog(program)?.trim()
      if (log || !gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(log || 'Shader linking failed')
      return program
    })
    for (const [unit, internal, format, data] of [[0, gl.RGBA16F, gl.RGBA, rgba], [1, gl.R16F, gl.RED, cutouts]] as const) {
      gl.activeTexture(gl.TEXTURE0 + unit)
      gl.bindTexture(gl.TEXTURE_3D, gl.createTexture())
      gl.texImage3D(gl.TEXTURE_3D, 0, internal, ...dimensions, 0, format, gl.FLOAT, new Float32Array(data))
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    }
    gl.disable(gl.DITHER)
    const bytes = new Uint8Array(4)
    const pixels = draws.map(({ program: index, target, camera, viewForward: [x, y, z], overrides }) => {
      const program = programs[index]
      gl.useProgram(program)
      const all: Record<string, number | number[]> = { ...values, ...overrides, cameraPosition: camera, rayTarget: target,
        viewMatrix: [1, 0, -x, 0, 0, 1, -y, 0, 0, 0, -z, 0, 0, 0, 0, 1] }
      for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
        const info = gl.getActiveUniform(program, i)!
        const name = info.name.replace(/\[0\]$/, '')
        const location = gl.getUniformLocation(program, info.name)
        if (info.type === gl.SAMPLER_3D) { gl.uniform1i(location, name === 'voidTexture' ? 1 : 0); continue }
        const value = all[name]
        if (value === undefined) throw Error('No value for uniform ' + name)
        const list = typeof value === 'number' ? [value] : value
        if (info.type === gl.FLOAT) gl.uniform1f(location, list[0])
        else if (info.type === gl.INT || info.type === gl.BOOL) gl.uniform1i(location, list[0])
        else if (info.type === gl.FLOAT_VEC3) gl.uniform3fv(location, list)
        else if (info.type === gl.FLOAT_VEC4) gl.uniform4fv(location, list)
        else if (info.type === gl.FLOAT_MAT4) gl.uniformMatrix4fv(location, false, list)
        else throw Error('Unexpected uniform type for ' + name)
      }
      gl.clearColor(0, 0, 0, 0)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
      const error = gl.getError()
      if (error) throw Error('GL error ' + error)
      return [...bytes]
    })
    output.textContent = JSON.stringify({ pixels })
  } catch (error) { output.textContent = String(error) }
}

function uniformValue(value: unknown): number | number[] | undefined {
  if (typeof value === 'number') return value
  if (typeof value === 'boolean') return +value
  if (Array.isArray(value)) return value.flatMap(item => uniformValue(item) as number[])
  if (value && typeof (value as { toArray?: unknown }).toArray === 'function') return (value as { toArray(): number[] }).toArray()
}

function runFixture(directoryPrefix: string, script: string, flags: string[]) {
  const cache = resolve('.vite')
  mkdirSync(cache, { recursive: true })
  const directory = mkdtempSync(join(cache, directoryPrefix))
  try {
    const fixture = join(directory, 'index.html')
    writeFileSync(fixture, '<!doctype html><pre id="result"></pre><script>' + script + '</script>')
    const output = execFileSync(browser!, ['--headless', '--no-sandbox', '--disable-dev-shm-usage', '--no-first-run', '--disable-extensions', '--disable-default-apps',
      ...flags, '--user-data-dir=' + join(directory, 'profile'),
      '--dump-dom', pathToFileURL(fixture).href], { encoding: 'utf8', timeout: 25000, maxBuffer: 16 * 1024 * 1024, windowsHide: true })
    return output.match(/<pre id="result">([^<]*)<\/pre>/)?.[1]
  } finally {
    if (dirname(directory) === cache) rmSync(directory, { recursive: true, force: true, maxRetries: 5 })
  }
}

it.skipIf(!browser).each(backends)('shades every finish, soft shadows and the ground catcher on %s without warnings', (_backend, flags) => {
  // Two slabs: a floor (y < 12 mm) and a ceiling (y > 36 mm) with open space between.
  const shaded = buildImplicitField({ ...input, passive: undefined, phi: Float64Array.from(density, (_, i) =>
    Math.floor(i / grid.nelx) % grid.nely % 3 === 0 ? 1 : -1) })
  const preview = makeImplicitRaymarch(shaded, [])
  const { material, geometry } = preview.mesh
  const header = '#version 300 es\nprecision highp float; precision highp int;\n' +
    'uniform vec3 cameraPosition; uniform mat4 viewMatrix;\n'
  const strip = (source: string) => header + source.replace(/^\s*#include <.*>$/gm, '')
  const sources = [strip(material.fragmentShader), strip(preview.ground.material.fragmentShader)]
  preview.update(shaded, { ...carved, style: 'organicBionic', blendMm: 1.5 }, 'titanium')
  const values: Record<string, number | number[]> = { worldToClip: new Matrix4().toArray(), cameraNear: 0, cameraFar: 200, pixelAngle: 0.002 }
  for (const [name, { value }] of Object.entries(preview.ground.material.uniforms)) {
    const converted = uniformValue(value)
    if (converted !== undefined && !(name in values)) values[name] = converted
  }
  const forward = (delta: Point3) => new Vector3(...delta).normalize().add(new Vector3(0.3, -0.4, 0.07)).normalize().toArray()
  // Onto the top of the floor slab, which the ceiling slab shades from the key.
  const face = { camera: [-12, 24, 24] as Point3, delta: [1, -0.25, 0] as Point3 }
  const draw = (ray: typeof face, overrides: Record<string, number>): ShadingDraw => ({ program: 0, camera: ray.camera,
    target: new Vector3(...ray.camera).add(new Vector3(...ray.delta)).toArray(), viewForward: forward(ray.delta), overrides })
  const finishes = implicitColorModes.map((_, finish) => draw(face, { finish, studio: 1, softShadows: 0 }))
  const shadows = [1, 0].map(softShadows => draw(face, { finish: 3, studio: 1, softShadows }))
  const drafts = [draw(face, { finish: 0, studio: 0, softShadows: 0 })]
  // The ceiling slab's key shadow falls toward +x; the floor at -x stays lit.
  const groundY = preview.ground.material.uniforms.groundCenter.value.y
  const floor = (x: number, z: number, steps: number): ShadingDraw => ({ program: 1, camera: [x, 80, z], target: [x, groundY, z],
    viewForward: [0, -1, 0], overrides: { groundSteps: steps, groundHidden: 0 } })
  const grounds = [floor(-20, 24, 48), floor(70, 24, 48), floor(70, 24, 16), { ...floor(70, 24, 48), overrides: { groundSteps: 48, groundHidden: 1 } }]
  const draws = [...finishes, ...shadows, ...drafts, ...grounds]
  geometry.dispose()
  material.dispose()
  preview.dispose()
  const args = [sources, values, draws, shaded.dimensions, [...shaded.rgba],
    shaded.voidSdf ? [...shaded.voidSdf] : Array.from({ length: shaded.rgba.length / 4 }, () => 0)].map(value => JSON.stringify(value))
  const result = runFixture('implicit-shading-', '(' + renderShading.toString() + ')(' + args.join(',') + ')', flags)
  expect(result).toMatch(/^\{"pixels":/)
  const { pixels } = JSON.parse(result!) as { pixels: number[][] }
  expect(pixels).toHaveLength(draws.length)
  const [titanium, blasted, aluminum, bone, stress, shadowed, unshadowed, draft, litFloor, shadowFloor, draftFloor, hiddenFloor] = pixels
  const sum = (pixel: number[]) => pixel[0] + pixel[1] + pixel[2]
  for (const pixel of [titanium, blasted, aluminum, bone, stress, shadowed, unshadowed, draft]) {
    expect(pixel[3]).toBe(255)
    expect(sum(pixel)).toBeGreaterThan(30)
  }
  // Polished aluminium is the brightest, most neutral metal; bone is warm.
  expect(sum(aluminum)).toBeGreaterThan(sum(titanium))
  expect(bone[0] / Math.max(1, bone[2])).toBeGreaterThan(1.25 * aluminum[0] / Math.max(1, aluminum[2]))
  expect(titanium[0]).toBeGreaterThan(titanium[2])
  expect(Math.max(...stress.slice(0, 3)) - Math.min(...stress.slice(0, 3))).toBeGreaterThan(25)
  expect(blasted).not.toEqual(titanium)
  // The soft shadow only removes direct key light.
  expect(sum(shadowed)).toBeLessThan(sum(unshadowed) - 20)
  // The catcher darkens the floor under the part and fades in alpha only.
  expect(litFloor[3]).toBeGreaterThan(0)
  expect(sum(shadowFloor)).toBeLessThan(0.6 * sum(litFloor))
  expect(sum(draftFloor)).toBeLessThan(0.6 * sum(litFloor))
  expect(hiddenFloor).toEqual([0, 0, 0, 0])
}, 30000)
