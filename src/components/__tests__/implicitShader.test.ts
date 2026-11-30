import { expect, it, vi } from 'vitest'
import { Plane, Raycaster, Vector3 } from 'three'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, tpmsTypes } from '../../solver3d/implicitSdf'
import { makeImplicitPicker, makeImplicitRaymarch } from '../implicitShader'

const grid = { nelx: 2, nely: 2, nelz: 2, widthMm: 120, heightMm: 60, depthMm: 40 }
const solid = new Uint8Array(8).fill(1)
const input = { grid, elementType: 'hex8', density: new Float64Array(8).fill(1), threshold: 0.5 } as const

it('finds the first cut cap from either side and the far face from inside solid material', () => {
  const field = buildImplicitField({ ...input, passive: { solid } })
  const settings = { ...defaultImplicitSettings, minWallMm: 0.04, maxWallMm: 0.04 }
  for (let axis = 0; axis < 3; axis++) {
    const direction = new Vector3().setComponent(axis, 1)
    const cut = field.size[axis] * 0.8
    const plane = new Plane(direction.clone().negate(), cut)
    const pick = makeImplicitPicker(field, settings, [plane])
    const interior = new Vector3(0.0001, 0.0001, 0.0001)
    expect(pick(new Raycaster(interior, direction, 0.02))?.point.getComponent(axis)).toBeCloseTo(cut, 9)
    expect(pick(new Raycaster(interior, direction, 0.02, cut - 1))).toBeUndefined()
    const outside = interior.clone().setComponent(axis, field.size[axis] + 3)
    expect(pick(new Raycaster(outside, direction.clone().negate()))?.point.getComponent(axis)).toBeCloseTo(cut, 9)
    plane.constant = 0
    expect(pick(new Raycaster(interior, direction))).toBeUndefined()
  }
})

it.each(tpmsTypes)('finds the first thin %s sheet on an oblique ray from inside the box', lattice => {
  const field = buildImplicitField(input)
  const settings = { ...defaultImplicitSettings, lattice, driver: 'uniform' as const, cellSizeMm: 7,
    minWallMm: 0.12, maxWallMm: 0.12 }
  const origin = new Vector3(23.8, 18.1, 9.8), direction = new Vector3(0.57, 0.1, 0.82).normalize()
  const start = 0.05, ray = new Raycaster(origin, direction, start, 35)
  const evaluate = createImplicitEvaluator(field, settings)
  const point = new Vector3()
  const value = (t: number) => {
    ray.ray.at(t, point)
    return evaluate(point.x, point.y, point.z)
  }
  const inside = value(start) < 0
  let crossing = start
  while (crossing < 35 && (value(crossing) < 0) === inside) crossing += 0.0005
  expect(crossing).toBeLessThan(20)
  const hit = makeImplicitPicker(field, settings, [])(ray)
  expect(hit?.distance).toBeGreaterThan(crossing - 0.02)
  expect(hit?.distance).toBeLessThan(crossing + 0.002)
})

it('reuses allocated textures across solve frames and disposes each optional texture once', () => {
  const field = buildImplicitField({ ...input, passive: { void: Uint8Array.of(0, 1) } })
  const preview = makeImplicitRaymarch(field, [])
  const { material, geometry } = preview.mesh
  const texture = material.uniforms.fieldTexture.value
  const cutouts = material.uniforms.voidTexture.value
  const disposeTexture = vi.fn(), disposeCutouts = vi.fn()
  texture.addEventListener('dispose', disposeTexture)
  cutouts.addEventListener('dispose', disposeCutouts)
  preview.update(field, defaultImplicitSettings, 'stress')
  const version = texture.version
  preview.update(field, { ...defaultImplicitSettings, blendMm: 0 }, 'titanium')
  expect(texture.version).toBe(version)
  const next = buildImplicitField({ ...input, density: new Float64Array(8).fill(0.7) })
  expect(preview.matches(next)).toBe(true)
  preview.update(next, defaultImplicitSettings, 'titanium')
  expect(material.uniforms.fieldTexture.value).toBe(texture)
  expect(texture.image.data).toBe(next.rgba)
  expect(texture.version).toBe(version + 1)
  expect(disposeCutouts).toHaveBeenCalledTimes(1)
  geometry.dispose()
  material.dispose()
  expect(disposeTexture).toHaveBeenCalledTimes(1)
  expect(disposeCutouts).toHaveBeenCalledTimes(1)
})
