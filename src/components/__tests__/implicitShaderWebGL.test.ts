import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { Plane, Raycaster, Vector3, type Vector4 } from 'three'
import { expect, it } from 'vitest'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, sdBox, tpmsTypes, type Point3 } from '../../solver3d/implicitSdf'
import { elementIndex, type AnalyticalFeature3D } from '../../solver3d/types3d'
import { makeImplicitPicker, makeImplicitRaymarch } from '../implicitShader'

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
function renderRays(fragment: string, production: string, rays: ShaderRay[], dimensions: Point3, rgba: number[], cutouts: number[]) {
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
    gl.deleteProgram(link(production))
    const program = link(fragment)
    gl.useProgram(program)
    gl.disable(gl.DITHER)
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
    const bytes = new Uint8Array(4)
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
      return new DataView(bytes.buffer).getFloat32(0, true) || null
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

const shaderModes = backends.flatMap(([backend, flags]) => ['carved', 'organic', 'analytical'].map(mode =>
  [backend, mode, flags] as const))

it.skipIf(!browser).each(shaderModes)('matches CPU and %s WebGL2 %s ray hits', (_backend, mode, flags) => {
  const organic = mode !== 'carved'
  const exact = mode === 'analytical'
  const analyticalFeatures: AnalyticalFeature3D[] = [
    { kind: 'cylinder', role: 'solid', axis: 'x', center: [8, 24, 24], radius: 11, halfLength: 8 },
    { kind: 'cylinder', role: 'void', axis: 'x', center: [24, 24, 24], radius: 6, halfLength: 26 },
    { kind: 'box', role: 'solid', min: [9, 15, 20], max: [28, 33, 35] },
    { kind: 'box', role: 'void', min: [16, 20, 12], max: [30, 28, 39] },
  ]
  const testField = exact ? buildImplicitField({ ...input, density: new Float64Array(64), passive: undefined,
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
  const rays: { origin: Point3; delta: Point3; cut?: number; axis?: number; near?: number; far?: number }[] = exact ? [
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
  const settingsList = organic ? [0, 1.5].map(blendMm => ({ ...carved, style: exact ? 'skeletalBionic' as const : 'organicBionic' as const, blendMm }))
    : tpmsTypes.flatMap(lattice => styles.map(style => ({ ...carved, lattice, ...style })))
  const cases = settingsList.flatMap(settings => {
    preview.update(testField, settings, 'titanium')
    const floats = ['wave', 'curvature', 'minWall', 'maxWall', 'skinMm', 'blendMm', 'epsilon']
    const ints = ['lattice', 'driver', 'usesTopology', 'hasSolid', 'hasVoid', 'organicBionic', 'featureCount']
    const vectors = ['domainSize', 'fieldDimensions', 'gradeSlopes', 'solidSlopes', 'topologySlopes', 'voidSlopes']
    const featureUniforms: ShaderRay['featureUniforms'] = exact ? [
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
  geometry.dispose()
  material.dispose()
  const cache = resolve('.vite')
  mkdirSync(cache, { recursive: true })
  const directory = mkdtempSync(join(cache, 'implicit-webgl-'))
  const fixture = join(directory, 'index.html')
  try {
    const args = [fragment, production, cases, testField.dimensions, [...testField.rgba], testField.voidSdf ? [...testField.voidSdf] :
      Array.from({ length: testField.rgba.length / 4 }, () => 0)].map(value => JSON.stringify(value))
    writeFileSync(fixture, '<!doctype html><pre id="result"></pre><script>(' + renderRays.toString() + ')(' + args.join(',') + ')</script>')
    const output = execFileSync(browser!, ['--headless', '--no-sandbox', '--disable-dev-shm-usage', '--no-first-run',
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
