import { expect, it, vi } from 'vitest'
import { Camera, Plane, Raycaster, Scene, Vector2, Vector3, type BufferGeometry, type Material, type PerspectiveCamera, type WebGLRenderer } from 'three'
import { buildImplicitField, createImplicitEvaluator, defaultImplicitSettings, tpmsTypes } from '../../solver3d/implicitSdf'
import { groundShadowSteps, implicitColorModes, makeImplicitPicker, makeImplicitRaymarch } from '../implicitShader'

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

it('maps the five finishes to distinct shader finishes and switches draft and studio quality', () => {
  const field = buildImplicitField(input)
  const preview = makeImplicitRaymarch(field, [])
  const { uniforms } = preview.mesh.material
  expect(implicitColorModes).toEqual(['titanium', 'blastedTitanium', 'aluminum', 'bone', 'stress'])
  const finishes = implicitColorModes.map(color => {
    preview.update(field, defaultImplicitSettings, color)
    return uniforms.finish.value
  })
  expect(new Set(finishes).size).toBe(5)
  // Phase 15 values keep their meaning: titanium is the default finish.
  preview.update(field, defaultImplicitSettings, 'titanium')
  expect(uniforms.finish.value).toBe(0)
  expect(uniforms).not.toHaveProperty('colorByStress')
  const ground = preview.ground.material.uniforms
  preview.setQuality('draft')
  expect([uniforms.studio.value, uniforms.softShadows.value, ground.groundSteps.value]).toEqual([false, true, groundShadowSteps.draft])
  preview.setQuality('studio', false)
  expect([uniforms.studio.value, uniforms.softShadows.value, ground.groundSteps.value]).toEqual([true, false, groundShadowSteps.studio])
  expect(groundShadowSteps.studio).toBeLessThanOrEqual(48)
  preview.dispose()
})

it('shares the field textures with a ground catcher that hides under section cuts and is disposed with the preview', () => {
  const field = buildImplicitField({ ...input, passive: { void: Uint8Array.of(0, 1) } })
  const planes: Plane[] = []
  const preview = makeImplicitRaymarch(field, planes)
  const { mesh, ground } = preview
  expect(ground.parent).toBe(mesh)
  expect(ground.material.uniforms.fieldTexture).toBe(mesh.material.uniforms.fieldTexture)
  expect(ground.material.uniforms.voidTexture).toBe(mesh.material.uniforms.voidTexture)
  expect(ground.material.transparent).toBe(true)
  expect(ground.material.depthWrite).toBe(false)
  // Slightly below the domain, never inside it.
  ground.geometry.computeBoundingBox()
  expect(ground.geometry.boundingBox!.max.y).toBeLessThan(0)
  expect(ground.geometry.boundingBox!.max.y).toBeGreaterThan(-0.01 * Math.hypot(...field.size))
  const hits: unknown[] = []
  ground.raycast(new Raycaster(new Vector3(60, 50, 20), new Vector3(0, -1, 0)), hits as never)
  expect(hits).toHaveLength(0)
  const renderer = { getDrawingBufferSize: (target: Vector2) => target.set(800, 600) } as unknown as WebGLRenderer
  const before = (object: typeof ground | typeof mesh, camera: Camera) =>
    object.onBeforeRender(renderer, new Scene(), camera, object.geometry as BufferGeometry, object.material as Material, null as never)
  const camera = Object.assign(new Camera(), { near: 0.1, far: 500, fov: 37 }) as unknown as PerspectiveCamera
  before(ground, camera)
  expect(ground.material.uniforms.groundHidden.value).toBe(false)
  before(mesh, camera)
  expect(mesh.material.uniforms.pixelAngle.value).toBeCloseTo(2 * Math.tan(37 * Math.PI / 360) / 600, 12)
  planes.push(new Plane(new Vector3(-1, 0, 0), 60))
  before(ground, camera)
  expect(ground.material.uniforms.groundHidden.value).toBe(true)
  const texture = mesh.material.uniforms.fieldTexture.value, cutouts = mesh.material.uniforms.voidTexture.value
  const disposed = { texture: vi.fn(), cutouts: vi.fn(), ground: vi.fn(), groundGeometry: vi.fn() }
  texture.addEventListener('dispose', disposed.texture)
  cutouts.addEventListener('dispose', disposed.cutouts)
  ground.material.addEventListener('dispose', disposed.ground)
  ground.geometry.addEventListener('dispose', disposed.groundGeometry)
  const scene = new Scene().add(mesh)
  preview.dispose()
  expect(scene.children).toHaveLength(0)
  for (const spy of Object.values(disposed)) expect(spy).toHaveBeenCalledTimes(1)
})

it('uses half a texel of the current field for organic normals', () => {
  const field = buildImplicitField(input)
  const preview = makeImplicitRaymarch(field, [])
  const { fragmentShader, uniforms } = preview.mesh.material
  preview.update(field, { ...defaultImplicitSettings, style: 'organicBionic' }, 'titanium')
  expect(uniforms.organicPitch.value).toBeCloseTo(Math.min(...field.size.map((mm, axis) => mm / field.dimensions[axis])), 12)
  expect(fragmentShader).toContain('max(2.0 * epsilon, 0.5 * organicPitch)')
  // The directionless Phase 15 ambient wash is gone; AO only scales indirect light.
  expect(fragmentShader).not.toContain('0.42 + 0.22 * n.y')
  expect(fragmentShader).not.toMatch(/lit \* ao/)
  preview.dispose()
})
