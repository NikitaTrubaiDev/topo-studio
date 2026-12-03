import { useEffect, useEffectEvent, useId, useImperativeHandle, useMemo, useRef, useState } from 'react'
import {
  ACESFilmicToneMapping, ArrowHelper, BackSide, BoxGeometry, BufferAttribute, BufferGeometry, Color, ConeGeometry, CylinderGeometry,
  DirectionalLight, DoubleSide, EdgesGeometry, FrontSide, GridHelper, Group, HemisphereLight, InstancedMesh, Line, LineBasicMaterial, LineSegments,
  MathUtils, Mesh, MeshBasicMaterial, MeshPhysicalMaterial, MeshStandardMaterial, NeutralToneMapping, Object3D, PerspectiveCamera, Plane, Raycaster,
  Scene, SphereGeometry, Vector2, Vector3, WebGLRenderer, type Texture,
} from 'three'
import { useTranslation } from '../i18n'
import { fromMillimeters } from '../solver/lengthUnits'
import { brickMasks3D, caseColor3D, caseNumber, forceMagnitude3D, validForceMagnitude3D, type EditTool3D, type ForceVector3D } from '../solver3d/design3d'
import { nodalField3D } from '../solver3d/mesh3d'
import type { SurfacePicking3D } from '../solver3d/surfacePicking3d'
import { cellSize, nodeIndex3D, nodePosition, type BoundaryTarget3D, type Grid3D, type SelectionMode3D, type SimpProblem3D } from '../solver3d/types3d'
import type { Surface3D, creaseGeometry3D } from '../solver3d/surface3d'
import { sampleImplicitField, type ImplicitField, type ImplicitSettings, type Point3 } from '../solver3d/implicitSdf'
import { createCamera3D, isFitShortcut, type CameraMode3D, type QuickView3D } from './camera3d'
import { canRaymarchImplicit, implicitStressPalette, makeImplicitPicker, makeImplicitRaymarch, type ImplicitColorMode, type ImplicitRenderQuality } from './implicitShader'
import { createStudioEnvironment, studioFillDirection, studioKeyDirection } from './studioLighting'
import { useImplicitPreview3D } from './implicitWorker3D'
import { createSoftwareViewport3D } from './softwareViewport3D'
import { designDomainMesh3D, firstVisibleMeshHit3D, pointVisible3D, snapEditNode3D } from './viewportPicking3d'
import { selectionModes3D, type BoundaryEntry3D } from './LoadsConstraints3D'
import { addKeepInGlyphs3D, addRegionGlyphs3D, targetHighlight3D } from './boundaryGlyphs3d'
import { createEraseGlyphs3D, eraseCandidates3D, eraseSegmentContinuous3D, touchEraseCapsule3D, type EraseTarget3D } from './boundaryErase3d'
import { useLatestSurfaceJob3D } from './surfaceJobs3d'
import { Tooltip } from './Tooltip'
import type { FemEvent3D, FemGeometry3D, FemRequest3D, ImplicitExportRequest3D, TimedSnapshot3D } from '../workers/protocol3d'

const views = [
  ['iso', 'iso3d', 'hint3dIso'], ['front', 'front3d', 'hint3dFront'], ['top', 'top3d', 'hint3dTop'],
  ['right', 'right3d', 'hint3dRight'], ['fit', 'fit3d', 'hint3dFit'],
] as const
import { viewChoices3D as choices } from './workbenchOptions3d'
export interface ViewportCapture3D { capture(): string | undefined }
export type ViewMode3D = typeof choices[number][0]

const refinementPalette = ['#607fa5', '#34c5dd', '#f1ab49']

/** `auto` renders drafts while the camera moves and a studio frame once it rests. */
export type RenderQuality3D = 'auto' | ImplicitRenderQuality
/** Pixel budgets of the implicit ray marcher. Studio frames also cap the device pixel ratio at 2. */
export const draftPixelBudget3D = 350_000
export const studioPixelBudget3D = 2_000_000
export const studioIdleMs3D = 150
const studioTargetMs = 150, studioShadowLimitMs = 250

export function implicitFrameQuality3D(requested: RenderQuality3D, interacting: boolean, solving: boolean): ImplicitRenderQuality {
  return requested === 'auto' ? interacting || solving ? 'draft' : 'studio' : requested
}

function femMessage(request: FemRequest3D) { return request }

/** Device pixel ratio for the given canvas size: full in FEM views, budgeted in the implicit view. */
export function viewportPixelRatio3D(width: number, height: number, devicePixelRatio: number, implicitView: boolean,
  quality: ImplicitRenderQuality, studioBudget = studioPixelBudget3D) {
  const dpr = Math.min(2, devicePixelRatio || 1)
  if (!implicitView || !width || !height) return dpr
  return Math.min(dpr, Math.sqrt((quality === 'draft' ? draftPixelBudget3D : studioBudget) / (width * height)))
}
const axes = ['X', 'Y', 'Z']

function stressColor(color: Color, ratio: number) {
  const stressPalette = implicitStressPalette
  const scaled = MathUtils.clamp(Number.isNaN(ratio) ? 0 : ratio, 0, 1) * (stressPalette.length - 1)
  const index = Math.min(stressPalette.length - 2, Math.floor(scaled))
  return color.copy(stressPalette[index]).lerp(stressPalette[index + 1], scaled - index)
}

function disposeGroup(group: Group | Scene) {
  const geometries = new Set<BufferGeometry>()
  group.traverse(object => {
    if (object instanceof InstancedMesh) object.dispose()
    if (object instanceof Mesh || object instanceof Line) {
      geometries.add(object.geometry)
      if (Array.isArray(object.material)) object.material.forEach(material => material.dispose())
      else object.material.dispose()
    }
  })
  for (const geometry of geometries) geometry.dispose()
  group.clear()
}

function layoutForces(problem: SimpProblem3D) {
  const { grid, loadCases } = problem
  const forces = loadCases.flatMap(load => load.forces.map((force, index) => ({ ...force, index, caseId: load.id, magnitude: forceMagnitude3D(force) }))
    .filter(force => validForceMagnitude3D(force.magnitude)))
  const max = forces.reduce((peak, force) => Math.max(peak, force.magnitude), 0)
  const span = Math.max(grid.widthMm, grid.heightMm, grid.depthMm)
  const size = Math.min(...cellSize(grid))
  const counts = new Map<number, number>(), next = new Map<number, number>()
  for (const { node } of forces) counts.set(node, (counts.get(node) ?? 0) + 1)
  return forces.map(force => {
    const direction = new Vector3(force.fx, force.fy, force.fz)
    const length = arrowLength(span, force.magnitude, max)
    direction.divideScalar(force.magnitude)
    const point = new Vector3(...nodePosition(grid, force.node))
    const order = next.get(force.node) ?? 0
    next.set(force.node, order + 1)
    // Fan arrows out at shared nodes so matching vectors from different cases
    // remain visible as separate arrows and never occupy the same depth.
    const shift = order - ((counts.get(force.node) ?? 1) - 1) / 2
    if (shift) {
      const sideways = new Vector3(0, Math.abs(direction.y) < 0.9 ? 1 : 0, Math.abs(direction.y) < 0.9 ? 0 : 1)
      point.addScaledVector(sideways.cross(direction).normalize(), shift * size * 0.48)
    }
    return { ...force, direction, point, length }
  })
}

function addBoundaryOverlays(problem: SimpProblem3D, supportLayer: Group, forceLayer: Group, caseId: string, editing: boolean, clippingPlanes: Plane[]) {
  const { grid, supports } = problem
  const size = Math.min(...cellSize(grid))
  const marker = new InstancedMesh(new BoxGeometry(), new MeshBasicMaterial({ color: '#54dac8', clippingPlanes }), supports.length)
  marker.userData.boundaries = supports.map(({ node }): BoundaryEntry3D => ({ kind: 'nodalSupport', node }))
  const matrix = new Object3D()
  supports.forEach((support, i) => {
    matrix.position.fromArray(nodePosition(grid, support.node))
    matrix.scale.set(size * 0.32, size * (support.fixX || support.fixZ ? 0.32 : 0.7), size * 0.32)
    matrix.updateMatrix()
    marker.setMatrixAt(i, matrix.matrix)
  })
  supportLayer.add(marker)
  const forces = layoutForces(problem)
  if (!forces.length) return
  const shaft = new InstancedMesh(new CylinderGeometry(1, 1, 1, 6),
    new MeshBasicMaterial({ toneMapped: false, depthTest: !editing, depthWrite: !editing, clippingPlanes }), forces.length)
  const head = new InstancedMesh(new ConeGeometry(1, 1, 8),
    new MeshBasicMaterial({ toneMapped: false, depthTest: !editing, depthWrite: !editing, clippingPlanes }), forces.length)
  shaft.renderOrder = head.renderOrder = editing ? 2 : 0
  shaft.userData.boundaries = head.userData.boundaries = forces.map(({ caseId, index }): BoundaryEntry3D => ({ kind: 'nodalLoad', caseId, index }))
  const y = new Vector3(0, 1, 0)
  forces.forEach(({ point, direction, length, caseId: id }, i) => {
    const tip = Math.min(length * 0.34, size * 1.4)
    const radius = Math.min(size * 0.22, tip * 0.28)
    matrix.quaternion.setFromUnitVectors(y, direction)
    matrix.scale.set(radius * 0.37, length - tip, radius * 0.37)
    matrix.position.copy(point).addScaledVector(direction, -(length + tip) / 2)
    matrix.updateMatrix()
    shaft.setMatrixAt(i, matrix.matrix)
    const shade = new Color(caseColor3D(caseNumber(id) - 1))
    if (caseId !== id) shade.multiplyScalar(0.66)
    shaft.setColorAt(i, shade)
    head.setColorAt(i, shade)
    matrix.scale.set(radius, tip, radius)
    matrix.position.copy(point).addScaledVector(direction, -tip / 2)
    matrix.updateMatrix()
    head.setMatrixAt(i, matrix.matrix)
  })
  forceLayer.add(shaft, head)
}

export function arrowLength(span: number, magnitude: number, max: number) {
  if (!validForceMagnitude3D(magnitude)) return 0
  const scale = validForceMagnitude3D(max) ? Math.max(magnitude, max) : magnitude
  return span * (0.045 + 0.13 * Math.sqrt(magnitude / scale))
}

function createViewportBackend(canvas: HTMLCanvasElement) {
  const context = canvas.getContext('webgl2', { antialias: true })
  const renderer = context ? new WebGLRenderer({ canvas, context, antialias: true }) : undefined
  const software = !renderer && createSoftwareViewport3D(canvas)
  if (!renderer && !software) throw new Error('No viewport rendering context')
  if (renderer) {
    renderer.toneMapping = ACESFilmicToneMapping
    renderer.toneMappingExposure = 1
    renderer.localClippingEnabled = true
  }
  let studio: ReturnType<typeof createStudioEnvironment> | null = null
  return {
    renderer, software,
    /** PMREM of the analytic studio, baked once per renderer on first use. */
    environment(): Texture | undefined {
      if (studio === null) studio = renderer ? createStudioEnvironment(renderer) : undefined
      return studio?.texture
    },
    dispose() {
      studio?.dispose()
      studio = null
      renderer?.dispose()
    },
  }
}

// Times GPU work when EXT_disjoint_timer_query_webgl2 is available. Results
// are polled for a few frames only while a query is pending, so an idle
// viewport schedules no animation frames.
export function createGpuTimer(renderer: Pick<WebGLRenderer, 'getContext'> | undefined) {
  let gl: WebGL2RenderingContext | undefined
  let extension: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null = null
  try {
    gl = renderer?.getContext() as WebGL2RenderingContext | undefined
    extension = gl?.getExtension('EXT_disjoint_timer_query_webgl2') ?? null
  } catch {
    extension = null
  }
  let pending: { query: WebGLQuery; done: (ms: number) => void } | undefined
  let poll = 0
  let polls = 0
  const maxPolls = 30
  function abandon() {
    if (pending && gl) {
      try { gl.deleteQuery(pending.query) } catch { /* context already gone */ }
    }
    pending = undefined
    polls = 0
  }
  function check() {
    poll = 0
    if (!gl || !extension || !pending) return
    // A lost context answers every query with null; stop instead of spinning RAF.
    if (gl.isContextLost()) { abandon(); return }
    const available = gl.getQueryParameter(pending.query, gl.QUERY_RESULT_AVAILABLE) as boolean | null
    const disjoint = gl.getParameter(extension.GPU_DISJOINT_EXT) as boolean | null
    if (available === null || disjoint === null) { abandon(); return }
    if (!available && !disjoint) {
      if (++polls >= maxPolls) { abandon(); return }
      poll = requestAnimationFrame(check)
      return
    }
    if (available && !disjoint) pending.done(Number(gl.getQueryParameter(pending.query, gl.QUERY_RESULT)) / 1e6)
    abandon()
  }
  return {
    measure(draw: () => void, done: (ms: number) => void) {
      if (!gl || !extension || pending || gl.isContextLost()) { draw(); return }
      const query = gl.createQuery()
      if (!query) { draw(); return }
      gl.beginQuery(extension.TIME_ELAPSED_EXT, query)
      try { draw() } finally { gl.endQuery(extension.TIME_ELAPSED_EXT) }
      pending = { query, done }
      polls = 0
      poll = requestAnimationFrame(check)
    },
    dispose() {
      cancelAnimationFrame(poll)
      if (pending) gl?.deleteQuery(pending.query)
      pending = undefined
    },
  }
}

function setupScene(canvas: HTMLCanvasElement, grid: Grid3D, { renderer, software }: ReturnType<typeof createViewportBackend>) {
  const { widthMm: x, heightMm: y, depthMm: z } = grid
  const span = Math.hypot(x, y, z)
  const center = new Vector3(x / 2, y / 2, z / 2)
  const scene = new Scene()
  scene.background = new Color('#141d27')
  scene.add(new HemisphereLight('#d2e6ff', '#586c74', 2.15))
  // The key and rim follow the analytic studio so CAD highlights agree with the implicit view.
  const key = new DirectionalLight('#e7efff', 4.1)
  key.position.copy(center).addScaledVector(studioKeyDirection, span * 2)
  key.target.position.copy(center)
  const rim = new DirectionalLight('#8ce0f4', 3.3)
  rim.position.copy(center).addScaledVector(studioFillDirection, span * 2)
  rim.target.position.copy(center)
  scene.add(key, rim, key.target, rim.target)
  const ground = new GridHelper(span * 2, 28, '#394955', '#263541')
  ground.position.set(center.x, -0.035 * span, center.z)
  scene.add(ground)
  const box = new BoxGeometry(x * 1.004, y * 1.004, z * 1.004)
  const domain = new LineSegments(new EdgesGeometry(box), new LineBasicMaterial({ color: '#7899ab', transparent: true, opacity: 0.48 }))
  box.dispose()
  domain.position.copy(center)
  scene.add(domain)
  const model = new Group(), implicitLayer = new Group(), ghost = new Group(), supports = new Group(), loads = new Group()
  const stock = new Group(), selection = new Group(), hover = new Group(), keepIn = new Group()
  const marker = new Mesh(new SphereGeometry(Math.min(...cellSize(grid)) * 0.28, 12, 8),
    new MeshBasicMaterial({ color: '#e9feff', depthTest: false, depthWrite: false }))
  const planes: Plane[] = []
  const brush = new Group()
  const brushSphere = new SphereGeometry(1, 16, 12)
  const brushStyle = { color: '#ff6b5e', transparent: true, depthWrite: false, toneMapped: false, clippingPlanes: planes }
  brush.add(new Mesh(brushSphere, new MeshBasicMaterial({ ...brushStyle, opacity: 0.18 })),
    new Mesh(brushSphere, new MeshBasicMaterial({ ...brushStyle, wireframe: true, opacity: 0.26 })))
  brush.visible = false
  const arrow = new ArrowHelper(new Vector3(0, 1, 0), new Vector3(), 1, '#fbb075')
  for (const mesh of [arrow.line, arrow.cone]) {
    if (!Array.isArray(mesh.material)) {
      mesh.material.depthTest = false
      mesh.material.depthWrite = false
    }
    mesh.renderOrder = 3
  }
  marker.renderOrder = 3
  marker.visible = arrow.visible = false
  scene.add(model, implicitLayer, ghost, stock, keepIn, selection, hover, supports, loads, marker, arrow, brush)
  const camera = new PerspectiveCamera(37, 1, span * 0.01, span * 25)
  let pendingRender = 0, implicitView = false, idle = 0
  // Adaptive quality: drafts while the camera moves, then one studio frame once
  // it rests. Rendering stays on demand, so nothing is drawn while idle.
  const quality = { requested: 'auto' as RenderQuality3D, interacting: false, solving: false, budget: studioPixelBudget3D, shadows: true,
    last: undefined as ImplicitRenderQuality | undefined }
  const current = () => implicitFrameQuality3D(quality.requested, quality.interacting, quality.solving)
  const timer = createGpuTimer(renderer)
  const layers = {
    raymarch: undefined as ReturnType<typeof makeImplicitRaymarch> | undefined,
    picker: undefined as ReturnType<typeof makeImplicitPicker> | undefined,
  }
  const draw = () => {
    pendingRender = 0
    const frameQuality = current()
    resizeBuffer(frameQuality)
    const { raymarch } = layers
    // The studio floor replaces the grid under an uncut implicit part.
    ground.visible = !(implicitView && raymarch?.mesh.visible && !planes.length)
    raymarch?.setQuality(frameQuality, quality.shadows)
    if (renderer) {
      renderer.toneMapping = implicitView ? NeutralToneMapping : ACESFilmicToneMapping
      timer.measure(() => renderer.render(scene, camera), ms => {
        canvas.dataset[frameQuality === 'draft' ? 'draftGpuMs' : 'studioGpuMs'] = ms.toFixed(2)
        if (frameQuality !== 'studio' || !implicitView) return
        // Keep later studio frames near budget on slow GPUs.
        if (ms > studioTargetMs) quality.budget = Math.max(draftPixelBudget3D, quality.budget * MathUtils.clamp(studioTargetMs / ms, 0.5, 0.9))
        if (ms > studioShadowLimitMs) quality.shadows = false
      })
      canvas.dataset.renderQuality = frameQuality
      canvas.dataset.renderPixels = String(canvas.width * canvas.height)
    } else if (software) software.render(scene, camera)
    quality.last = frameQuality
  }
  const render = () => {
    if (pendingRender) return
    pendingRender = requestAnimationFrame(draw)
  }
  function interaction(active: boolean) {
    clearTimeout(idle)
    if (active) {
      quality.interacting = true
      return
    }
    idle = window.setTimeout(() => {
      quality.interacting = false
      if (quality.last !== current()) render()
    }, studioIdleMs3D)
  }
  const controls = createCamera3D(canvas, camera, center, span, render, interaction)
  const sectionPlanes = [new Plane(new Vector3(-1, 0, 0), x), new Plane(new Vector3(0, -1, 0), y),
    new Plane(new Vector3(0, 0, -1), z)]
  let bufferKey = ''
  function resizeBuffer(frameQuality = current(), force = false) {
    const { clientWidth: w, clientHeight: h } = canvas
    if (!w || !h) return
    if (renderer) {
      const ratio = viewportPixelRatio3D(w, h, window.devicePixelRatio, implicitView, frameQuality, quality.budget)
      // Resizing reallocates and clears the drawing buffer, so skip no-op resizes.
      const key = `${w}x${h}@${ratio}`
      if (!force && key === bufferKey) return
      bufferKey = key
      if (renderer.getPixelRatio() !== ratio) renderer.setPixelRatio(ratio)
      renderer.setSize(w, h, false)
    } else if (software) software.resize(w, h)
  }
  const resize = () => {
    resizeBuffer(current(), true)
    if (canvas.clientWidth && canvas.clientHeight) controls.resize(canvas.clientWidth / canvas.clientHeight)
  }
  resize()
  const observer = new ResizeObserver(resize)
  observer.observe(canvas)
  return { model, implicitLayer, ghost, stock, selection, hover, keepIn, supports, loads, controls, planes, sectionPlanes, render, camera, marker, arrow, brush, renderer,
    captureFrame() {
      if (!canvas.clientWidth || !canvas.clientHeight) return undefined
      cancelAnimationFrame(pendingRender)
      const requested = quality.requested
      quality.requested = 'studio'
      try {
        draw()
        return canvas.width && canvas.height ? canvas.toDataURL('image/png') : undefined
      } finally {
        quality.requested = requested
        render()
      }
    },
    get raymarch() { return layers.raymarch },
    set raymarch(value) { layers.raymarch = value },
    get picker() { return layers.picker },
    set picker(value) { layers.picker = value },
    setImplicitView(value: boolean) {
      if (implicitView === value) return
      implicitView = value
      resizeBuffer()
      render()
    },
    setRenderQuality(value: RenderQuality3D) {
      if (quality.requested === value) return
      quality.requested = value
      render()
    },
    setSolving(value: boolean) {
      if (quality.solving === value) return
      quality.solving = value
      if (quality.last !== current()) render()
    },
    /** A short interaction such as a hover update: draft now, studio after the idle delay. */
    nudge() {
      interaction(true)
      interaction(false)
    },
    dispose() {
      cancelAnimationFrame(pendingRender)
      clearTimeout(idle)
      timer.dispose()
      observer.disconnect()
      controls.dispose()
      disposeGroup(scene)
  } }
}

function femMesh(data: FemGeometry3D, wireframe: boolean, planes: Plane[], levels?: Uint8Array, opacity?: number) {
  const position = new BufferAttribute(data.positions, 3)
  let geometry = new BufferGeometry()
  geometry.setAttribute('position', position)
  geometry.setIndex(new BufferAttribute(data.triangles, 1))
  if (levels) {
    const expanded = geometry.toNonIndexed()
    geometry.dispose()
    geometry = expanded
    const palette = refinementPalette.map(value => new Color(value))
    const colors = new Float32Array(3 * data.triangles.length)
    data.faceElements.forEach((e, face) => {
      const color = palette[levels[e]]
      for (let j = 0; j < 3; j++) color.toArray(colors, 9 * face + 3 * j)
    })
    geometry.setAttribute('color', new BufferAttribute(colors, 3))
  }
  const group = new Group()
  const surface = opacity === undefined ? new MeshStandardMaterial({
    color: levels ? '#ffffff' : '#afc3d7', vertexColors: !!levels, metalness: levels ? 0.02 : 0.28,
    roughness: 0.54, flatShading: true, side: FrontSide, clippingPlanes: planes,
    polygonOffset: wireframe, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  }) : new MeshBasicMaterial({ color: '#84b4cc', transparent: true, opacity, depthWrite: false,
    side: FrontSide, clippingPlanes: planes, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 })
  group.add(new Mesh(geometry, surface))
  if (wireframe) {
    const edges = new BufferGeometry()
    edges.setAttribute('position', new BufferAttribute(data.positions, 3))
    edges.setIndex(new BufferAttribute(data.edges, 1))
    group.add(new LineSegments(edges, new LineBasicMaterial({ color: opacity === undefined ? '#233447' : '#8babbe',
      clippingPlanes: planes, ...(opacity !== undefined && { transparent: true, opacity: opacity * 1.5, depthWrite: false }) })))
  }
  return group
}

export function surfaceMesh(problem: Pick<SimpProblem3D, 'grid' | 'elementType'>, surface: Surface3D, planes: Plane[], frame?: TimedSnapshot3D,
  render?: ReturnType<typeof creaseGeometry3D>, environment?: Texture) {
  const { faceElements, triangles, vertices } = surface
  const geometry = new BufferGeometry()
  const stressMaterial = () => new MeshBasicMaterial({ vertexColors: true, toneMapped: false, side: FrontSide, clippingPlanes: planes })
  if (frame && faceElements) {
    const positions = render?.positions ?? Float32Array.from({ length: 3 * triangles.length }, (_, i) =>
      vertices[3 * triangles[Math.floor(i / 3)] + i % 3])
    const colors = new Float32Array(positions.length)
    const peak = [frame.p95VonMises, frame.maxVonMises].find(value => Number.isFinite(value) && value > 0) ?? 1
    const color = new Color()
    faceElements.forEach((element, face) => {
      stressColor(color, frame.vonMises[element] / peak)
      for (let corner = 0; corner < 3; corner++) color.toArray(colors, 9 * face + 3 * corner)
    })
    geometry.setAttribute('position', new BufferAttribute(positions, 3))
    geometry.setAttribute('color', new BufferAttribute(colors, 3))
    return new Mesh(geometry, stressMaterial())
  }
  if (!frame && render) {
    geometry.setAttribute('position', new BufferAttribute(render.positions, 3))
    geometry.setAttribute('normal', new BufferAttribute(render.normals, 3))
  } else {
    geometry.setAttribute('position', new BufferAttribute(Float32Array.from(vertices), 3))
    geometry.setIndex(new BufferAttribute(triangles, 1))
    if (!frame) geometry.computeVertexNormals()
  }
  if (frame) {
    const { grid } = problem
    const { nelx, nely, nelz } = grid
    const size = cellSize(grid)
    const nodal = problem.elementType === 'tet4' ? nodalField3D(grid, 'tet4', frame.vonMises, frame.density) : undefined
    const offset = nodal ? 0 : 0.5
    const maxX = nelx - 2 * offset, maxY = nely - 2 * offset, maxZ = nelz - 2 * offset
    const colors = new Float32Array(vertices.length)
    const peak = [frame.p95VonMises, frame.maxVonMises].find(value => Number.isFinite(value) && value > 0) ?? 1
    const color = new Color()
    for (let j = 0; j < vertices.length; j += 3) {
      const cx = MathUtils.clamp(vertices[j] / size[0] - offset, 0, maxX)
      const cy = MathUtils.clamp(vertices[j + 1] / size[1] - offset, 0, maxY)
      const cz = MathUtils.clamp(vertices[j + 2] / size[2] - offset, 0, maxZ)
      const x = Math.floor(cx), y = Math.floor(cy), z = Math.floor(cz)
      let value = 0, weightSum = 0
      for (let k = 0; k <= 1; k++) for (let l = 0; l <= 1; l++) for (let m = 0; m <= 1; m++) {
        const e = ((Math.min(z + k, nelz - 1) * nely + Math.min(y + l, nely - 1)) * nelx + Math.min(x + m, nelx - 1))
        const w = (k ? cz - z : 1 - cz + z) * (l ? cy - y : 1 - cy + y) * (m ? cx - x : 1 - cx + x)
        const weighted = nodal ? w : w * frame.density[e]
        const stress = nodal ? nodal[nodeIndex3D(grid, Math.min(x + m, nelx), Math.min(y + l, nely), Math.min(z + k, nelz))]
          : frame.vonMises[e]
        if (!(weighted > 0 && Number.isFinite(weighted) && Number.isFinite(stress))) continue
        value += weighted * stress
        weightSum += weighted
      }
      stressColor(color, value / (weightSum || 1) / peak).toArray(colors, j)
    }
    geometry.setAttribute('color', new BufferAttribute(colors, 3))
    return new Mesh(geometry, stressMaterial())
  }
  // With the studio PMREM the CAD surface reads as machined metal. Without it
  // (software or test renderers) it keeps the light-only Phase 15 look.
  return new Mesh(geometry, environment ? new MeshPhysicalMaterial({
    color: '#a3afbc', metalness: 0.55, roughness: 0.36, envMap: environment, envMapIntensity: 0.42,
    side: FrontSide, clippingPlanes: planes,
  }) : new MeshStandardMaterial({
    color: '#afc3d7', metalness: 0.37, roughness: 0.42, side: FrontSide, clippingPlanes: planes,
  }))
}

export type Editor3D = {
  tool: EditTool3D
  setTool: (tool: EditTool3D) => void
  force: ForceVector3D
  caseId: string
  place?: (node: number) => void
  remove?: (node: number) => void
  regions?: {
    selection: SelectionMode3D
    select: (mode: SelectionMode3D) => void
    getPicker: () => SurfacePicking3D
    radiusMm: number
    highlighted?: BoundaryTarget3D
    hoveredLoad?: string
    hoveredKeepIn?: string
    gravity: boolean
    place: (target?: BoundaryTarget3D) => void
    remove: (entry: BoundaryEntry3D) => void
    erase?: {
      radiusMm: number
      minMm: number
      maxMm: number
      setRadiusMm: (value: number) => void
      target: EraseTarget3D
      setTarget: (target: EraseTarget3D) => void
      apply: (entries: readonly BoundaryEntry3D[]) => void
    }
  }
}

const editTools = [
  ['orbit', 'boundaryOrbit3d', 'hint3dOrbitInspect', 'hint3dOrbitInspect'],
  ['load', 'boundaryAddLoad3d', 'hint3dPlaceLoad', 'hint3dBoundaryPlaceLoad'],
  ['support', 'boundaryAddSupport3d', 'hint3dPlaceSupport', 'hint3dBoundaryPlaceSupport'],
  ['keepIn', 'boundaryKeepIn3d', 'hint3dBoundaryKeepIn', 'hint3dBoundaryKeepIn'],
  ['erase', 'boundaryErase3d', 'hint3dBoundaryErase', 'hint3dBoundaryErase'],
] as const
const eraseTargets = [['all', 'eraseAll3d'], ['supports', 'eraseSupports3d'], ['loads', 'eraseLoads3d']] as const

type EraseStroke = ReturnType<typeof eraseCandidates3D> & {
  pointer: number
  touched: Set<BoundaryEntry3D>
  glyphs: ReturnType<typeof createEraseGlyphs3D>
  previous: Vector3
  previousClient: Vector2
  hasHit: boolean
}

export function SectionPlanes3D({ sections, setSections, grid }: {
  sections: number[]
  setSections: (values: number[]) => void
  grid: Grid3D
}) {
  const { t, length, lengthLabel } = useTranslation()
  const id = useId()
  const limits = [grid.widthMm, grid.heightMm, grid.depthMm]
  return <div className="section-planes-3d" role="group" aria-label={t('sections3d')}>
    {sections.map((value, i) => {
      const coordinate = `${length(value * limits[i])} ${lengthLabel}`
      return <div key={axes[i]} className="section-axis-3d">
        <Tooltip message="hint3dSection"><label htmlFor={`${id}-${i}`}>{axes[i]}</label></Tooltip>
        <input id={`${id}-${i}`} type="range" min={0} max={100} step={1} value={Math.round(100 * value)}
          aria-valuetext={coordinate}
          onChange={event => setSections(sections.map((prior, axis) => axis === i ? event.target.valueAsNumber / 100 : prior))} />
        <output>{coordinate}</output>
      </div>
    })}
  </div>
}

export function Viewport3D({ active, problem, density, mode, setMode, view, surface, frame, threshold, setThreshold, renderData, editor, implicit,
  importedModel, showMountingFace, renderQuality = 'auto', solving = false, captureRef, viewSections, onSectionsChange }: {
  captureRef?: React.Ref<ViewportCapture3D | null>
  viewSections?: number[]
  onSectionsChange?: (sections: number[]) => void
  active: boolean
  problem: SimpProblem3D
  density: Float64Array | undefined
  mode: ViewMode3D
  setMode: (mode: ViewMode3D) => void
  view: Exclude<ViewMode3D, 'auto'> | 'implicit'
  surface?: Surface3D
  frame?: TimedSnapshot3D
  threshold: number
  setThreshold: (value: number) => void
  renderData?: ReturnType<typeof creaseGeometry3D>
  implicit?: { field?: ImplicitField; settings: ImplicitSettings; color: ImplicitColorMode; failed: boolean; pending: boolean; mountingFace?: boolean;
    sections: number[]; showEditor?: boolean }
  importedModel?: boolean
  showMountingFace?: boolean
  editor: Editor3D
  /** `auto` (default) drafts while the camera moves and renders a studio frame 150 ms after it rests. */
  renderQuality?: RenderQuality3D
  solving?: boolean
}) {
  const { t, significant, fixed, length, lengthLabel, lengthUnit } = useTranslation()
  const hintId = useId()
  const brushId = useId()
  const canvas = useRef<HTMLCanvasElement>(null)
  const backend = useRef<ReturnType<typeof createViewportBackend> | undefined>(undefined)
  const scene = useRef<ReturnType<typeof setupScene> | null>(null)
  const stroke = useRef<EraseStroke>(undefined)
  useImperativeHandle(captureRef, () => ({ capture: () => scene.current?.captureFrame() }), [])
  const [failed, setFailed] = useState(false)
  const [fallbackNeeded, setFallbackNeeded] = useState(false)
  const [cameraMode, setCameraMode] = useState<CameraMode3D>('nx')
  const [showSupports, setShowSupports] = useState(true)
  const [wireframe, setWireframe] = useState(false)
  const [showGhost, setShowGhost] = useState(false)
  const [ghostOpacity, setGhostOpacity] = useState(0.15)
  const femView = view === 'voxels' || view === 'density'
  const refinementView = view === 'density'
  const showEdges = wireframe || refinementView
  const [showLoads, setShowLoads] = useState(true)
  const [pointerTarget, setPointerTarget] = useState<BoundaryTarget3D>()
  useEffect(() => {
    if (importedModel) { setShowSupports(true); setShowLoads(true) }
  }, [importedModel])
  const [localSections, setSections] = useState([1, 1, 1])
  const sections = implicit?.sections ?? viewSections ?? localSections
  const sectioned = sections.some(value => value < 1)
  const femThreshold = problem.mesh && !frame && !showGhost ? Number.MIN_VALUE
    : mode === 'auto' && !showGhost ? Math.min(0.12, threshold) : threshold
  const femType = problem.elementType ?? 'hex8'
  const hasDensity = !!density
  const { grid, params, passive, mesh, elementType } = problem
  const { voidMask } = useMemo(() => brickMasks3D({ grid, params, passive }), [grid, params, passive])
  const tool = editor.tool
  const { getPicker, selection: selectionMode, highlighted, radiusMm, gravity, hoveredLoad, hoveredKeepIn, erase } = editor.regions ?? {}
  const eraseProblem = tool === 'erase' ? problem : undefined
  const activePicker = tool !== 'orbit' && !(tool === 'load' && gravity) ? getPicker : undefined
  const implicitView = view === 'implicit'
  const implicitField = implicit?.field
  const implicitSettings = implicit?.settings
  const implicitColor = implicit?.color
  const mountingFace = showMountingFace ?? implicit?.mountingFace
  const sectionMax = useMemo<Point3 | undefined>(() => {
    if (!sectioned) return
    const [x, y, z] = sections
    return [x === 1 ? grid.widthMm : grid.widthMm * (x - 1e-6),
      y === 1 ? grid.heightMm : grid.heightMm * (y - 1e-6),
      z === 1 ? grid.depthMm : grid.depthMm * (z - 1e-6)]
  }, [grid, sections, sectioned])
  const fallbackRequest = useMemo<ImplicitExportRequest3D | undefined>(() =>
    active && fallbackNeeded && implicitField && implicitSettings ? {
      type: 'implicit-mesh', field: implicitField, settings: implicitSettings, resolution: 64, sectionMax,
    } : undefined, [active, fallbackNeeded, implicitField, implicitSettings, sectionMax])
  const fallback = useImplicitPreview3D(fallbackRequest)
  const femRequest = useMemo<FemRequest3D | undefined>(() => active && (femView || showGhost) && density
    ? { type: 'fem', density, grid, threshold: femThreshold, elementType: femType, wireframe: femView && showEdges, mesh,
      ...(showGhost && { ghostThreshold: threshold }) } : undefined,
  [active, femView, density, grid, femThreshold, femType, showEdges, mesh, showGhost, threshold])
  const femResult = useLatestSurfaceJob3D<FemRequest3D, FemEvent3D>(femRequest, solving ? 220 : 0, femMessage)
  const [fem, setFem] = useState<{ request: FemRequest3D; geometry: FemEvent3D }>()
  useEffect(() => {
    if (femResult?.event) setFem({ request: femResult.request, geometry: femResult.event })
  }, [femResult])
  const placeNode = useEffectEvent((node: number) => editor.place?.(node))
  const placeRegion = useEffectEvent((target?: BoundaryTarget3D) => editor.regions?.place(target))
  const applyErase = useEffectEvent((entries: readonly BoundaryEntry3D[]) => editor.regions?.erase?.apply(entries))
  const removeBoundary = useEffectEvent((entry: BoundaryEntry3D) => {
    if (editor.regions) editor.regions.remove(entry)
    else if (entry.kind === 'nodalSupport') editor.remove?.(entry.node)
    else if (entry.kind === 'nodalLoad') {
      const force = problem.loadCases.find(load => load.id === entry.caseId)?.forces[entry.index]
      if (force) editor.remove?.(force.node)
    }
  })

  useEffect(() => {
    if (!active || !canvas.current) return
    let current: ReturnType<typeof setupScene>
    try {
      backend.current ??= createViewportBackend(canvas.current)
      current = setupScene(canvas.current, grid, backend.current)
      scene.current = current
      setFailed(false)
    } catch {
      setFailed(true)
      return
    }
    function shortcut(event: KeyboardEvent) {
      if (isFitShortcut(event)) current.controls.fit()
    }
    window.addEventListener('keydown', shortcut)
    return () => {
      window.removeEventListener('keydown', shortcut)
      current.dispose()
      scene.current = null
    }
  }, [active, grid])

  useEffect(() => () => {
    backend.current?.dispose()
    backend.current = undefined
  }, [])

  useEffect(() => { scene.current?.controls.setMode(cameraMode) }, [active, grid, cameraMode])

  useEffect(() => { scene.current?.setRenderQuality(renderQuality) }, [active, grid, renderQuality])
  useEffect(() => { scene.current?.setSolving(solving) }, [active, grid, solving])

  useEffect(() => {
    scene.current?.controls.setIsoDirection(mountingFace ? new Vector3(-1, 0.55, 0.68) : new Vector3(1, 1, 1))
  }, [active, grid, mountingFace])

  useEffect(() => {
    scene.current?.setImplicitView(implicitView)
  }, [active, grid, implicitView])

  useEffect(() => {
    const current = scene.current
    if (!current) return
    const supported = implicitField && current.renderer && canRaymarchImplicit(current.renderer, implicitField)
    setFallbackNeeded(!!implicitField && !supported)
    if (current.raymarch && (!implicitView || (implicitField && (!supported || !current.raymarch.matches(implicitField))))) {
      current.raymarch.dispose()
      current.raymarch = undefined
    }
    if (supported && implicitSettings && implicitColor) {
      if (!current.raymarch) {
        current.raymarch = makeImplicitRaymarch(implicitField, current.planes)
        current.implicitLayer.add(current.raymarch.mesh)
      }
      current.raymarch.update(implicitField, implicitSettings, implicitColor)
    }
    if (current.raymarch) current.raymarch.mesh.visible = !!supported
    current.render()
  }, [active, grid, implicitView, implicitField, implicitSettings, implicitColor])

  useEffect(() => {
    const current = scene.current
    if (!current) return
    current.picker = current.raymarch?.mesh.visible && implicitField && implicitSettings
      ? makeImplicitPicker(implicitField, implicitSettings, current.planes) : undefined
  }, [active, grid, implicitField, implicitSettings])

  useEffect(() => {
    const current = scene.current
    if (!current || current.raymarch || !fallbackNeeded || !fallback || fallback.event.type !== 'implicit-mesh') return
    const { surface } = fallback.event, { field } = fallback.request
    if (!implicitField || !field.size.every((mm, axis) => mm === implicitField.size[axis])) return
    const { implicitLayer, planes } = current
    const matchingSection = fallback.request.type === 'implicit-mesh' && fallback.request.sectionMax === sectionMax
    const environment = backend.current?.environment()
    const skin = surfaceMesh({ grid }, surface, sectioned && !matchingSection ? planes : [], undefined, undefined, environment)
    if (implicitColor === 'stress') {
      const vertices = surface.vertices
      const colors = new Float32Array(vertices.length), sample = new Float64Array(5), color = new Color()
      for (let i = 0; i < vertices.length; i += 3) {
        sampleImplicitField(field, vertices[i], vertices[i + 1], vertices[i + 2], sample)
        stressColor(color, sample[1]).toArray(colors, i)
      }
      skin.geometry.setAttribute('color', new BufferAttribute(colors, 3))
      skin.material.vertexColors = true
      skin.material.color.set(0xffffff)
    } else if (implicitColor === 'bone') {
      skin.material.color.set('#d6bc98')
      if (skin.material instanceof MeshStandardMaterial) {
        skin.material.metalness = 0
        skin.material.roughness = 0.8
      }
    } else if (environment && skin.material instanceof MeshStandardMaterial) {
      // The ray marcher's metal finishes, approximated by the PMREM material.
      const aluminum = implicitColor === 'aluminum'
      skin.material.color.set(aluminum ? '#f4f5f6' : '#c4bab0')
      skin.material.metalness = 1
      skin.material.roughness = aluminum ? 0.18 : implicitColor === 'blastedTitanium' ? 0.48 : 0.28
    }
    implicitLayer.add(skin)
    current.render()
    return () => {
      if (scene.current !== current) return
      implicitLayer.remove(skin)
      skin.geometry.dispose()
      skin.material.dispose()
      current.render()
    }
  }, [active, grid, !!implicitField, fallbackNeeded, fallback, implicitColor, sectioned, sectionMax])

  function reapplyEraseGlyphs(current: ReturnType<typeof setupScene>) {
    const live = stroke.current
    if (!live) return
    live.glyphs.restore()
    live.glyphs = createEraseGlyphs3D([current.supports, current.loads, current.keepIn])
    live.touched.forEach(live.glyphs.hide)
  }

  useEffect(() => {
    if (!scene.current) return
    const { supports, loads, planes, render } = scene.current
    disposeGroup(supports)
    disposeGroup(loads)
    addBoundaryOverlays(problem, supports, loads, editor.caseId, tool === 'load', planes)
    addRegionGlyphs3D(problem, supports, loads, editor.caseId, planes, hoveredLoad)
    reapplyEraseGlyphs(scene.current)
    render()
  }, [active, problem, editor.caseId, tool, hoveredLoad])

  useEffect(() => {
    if (!scene.current) return
    const { keepIn, planes, render } = scene.current
    disposeGroup(keepIn)
    addKeepInGlyphs3D(problem, keepIn, planes, hoveredKeepIn)
    reapplyEraseGlyphs(scene.current)
    render()
  }, [active, problem, hoveredKeepIn])

  const surfaceFrame = view === 'stress' ? frame : undefined
  useEffect(() => {
    const current = scene.current
    if (!current) return
    const { model, ghost, planes, render } = current
    disposeGroup(model)
    disposeGroup(ghost)
    const clipping = sectioned ? planes : []
    const geometry = hasDensity && fem?.request.grid === grid && fem.request.elementType === femType && fem.request.wireframe === (femView && showEdges) && fem.request.mesh === mesh
      ? fem.geometry : undefined
    const solid = implicitView ? undefined : femView
      ? geometry?.triangles.length && femMesh(geometry, showEdges, clipping, refinementView ? mesh?.levels : undefined)
      : surface?.triangles.length ? surfaceMesh({ grid, elementType }, surface, clipping, surfaceFrame, renderData,
        view === 'stress' ? undefined : backend.current?.environment()) : undefined
    if (solid) {
      model.add(solid)
      const skin = solid instanceof Mesh ? solid : solid.children.find(object => object instanceof Mesh)
      if (clipping.length && skin instanceof Mesh) model.add(new Mesh(skin.geometry,
        new MeshBasicMaterial({ color: '#293a4d', side: BackSide, clippingPlanes: clipping,
          polygonOffset: showEdges && femView, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })))
    }
    if (showGhost && geometry?.ghost?.triangles.length) ghost.add(femMesh(geometry.ghost, true, clipping, undefined, ghostOpacity))
    render()
  }, [active, grid, mesh, elementType, view, implicitView, femView, refinementView, surface, surfaceFrame, fem, femType, hasDensity, showEdges, sectioned, renderData, showGhost, ghostOpacity])

  useEffect(() => {
    const current = scene.current
    if (!current) return
    const dimensions = [grid.widthMm, grid.heightMm, grid.depthMm]
    current.planes.length = 0
    current.sectionPlanes.forEach((plane, i) => {
      if (sections[i] === 1) return
      // Keep the cut off exact element faces and aligned wireframe.
      plane.constant = dimensions[i] * (sections[i] - 1e-6)
      current.planes.push(plane)
    })
    current.marker.visible = current.arrow.visible = false
    current.render()
  }, [active, grid, sections])

  useEffect(() => {
    if (!scene.current) return
    const { supports, loads, render } = scene.current
    supports.visible = showSupports
    loads.visible = showLoads
    render()
  }, [active, grid, showSupports, showLoads])

  useEffect(() => {
    const current = scene.current
    if (!current) return
    const { stock, model, implicitLayer, ghost, planes, render } = current
    disposeGroup(stock)
    model.visible = implicitLayer.visible = ghost.visible = !activePicker
    if (activePicker) {
      const skin = surfaceMesh({ grid }, activePicker().surface, planes)
      skin.material.side = DoubleSide
      stock.add(skin)
    }
    render()
  }, [active, grid, activePicker, sectioned])

  useEffect(() => {
    const current = scene.current
    if (!current) return
    const { selection, hover, planes, render } = current
    disposeGroup(selection)
    disposeGroup(hover)
    const cell = Math.min(...cellSize(grid))
    if (highlighted && !hoveredKeepIn) selection.add(targetHighlight3D(highlighted, '#ffc375', cell, planes))
    if (activePicker && pointerTarget && highlighted !== pointerTarget) {
      hover.add(targetHighlight3D(pointerTarget, tool === 'keepIn' ? '#8fffe0' : '#76fafa', cell, planes))
    }
    render()
  }, [active, activePicker, grid, highlighted, hoveredKeepIn, pointerTarget, tool])

  const { fx, fy, fz } = editor.force
  useEffect(() => {
    const current = scene.current
    const element = canvas.current
    if (!current || !element) return
    const editScene = current
    const { camera, model, implicitLayer, stock, planes, loads, supports, keepIn, marker, arrow, brush, controls, render } = current
    controls.setEditing(tool !== 'orbit')
    const ray = new Raycaster()
    const direction = new Vector3()
    const pointer = new Vector2()
    let fallback: ReturnType<typeof designDomainMesh3D> | undefined
    let previous: BoundaryTarget3D | undefined
    let rightDown: [number, number] | undefined
    const layer = implicitView ? implicitLayer : model
    function aim(event: MouseEvent) {
      const rect = element!.getBoundingClientRect()
      if (!rect.width || !rect.height) return false
      camera.updateMatrixWorld()
      pointer.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height)
      ray.setFromCamera(pointer, camera)
      const forward = ray.ray.direction.dot(camera.getWorldDirection(direction))
      ray.near = camera.near / forward
      ray.far = camera.far / forward
      return true
    }
    // Placement follows the full stock even when a solved frame is eroded.
    function stockHit() {
      stock.updateMatrixWorld(true)
      return firstVisibleMeshHit3D(ray, stock, planes)
    }
    function modelHit() {
      if (activePicker) return stockHit()
      if (editScene.picker && implicitView) return editScene.picker(ray)
      return firstVisibleMeshHit3D(ray, layer.children.some(child => child.visible) ? layer
        : (fallback ??= designDomainMesh3D(grid, voidMask, sectioned)), planes)
    }
    function pick(): BoundaryTarget3D | undefined {
      if (!activePicker) return
      const hit = stockHit()
      const index = hit?.faceIndex ?? -1
      const picker = activePicker()
      if (selectionMode === 'face') return index >= 0 ? picker.face(index) : undefined
      if (selectionMode === 'bore') return picker.boreAlongRay(ray.ray.origin.toArray(), ray.ray.direction.toArray(), hit?.distance ?? ray.far,
        point => pointVisible3D(new Vector3(...point), planes)) ?? picker.bore(index)
      if (hit) {
        const snapped = snapEditNode3D(grid, hit.point, voidMask, planes)
        if (snapped.valid) return { kind: 'point', center: snapped.point.toArray(), radiusMm }
      }
    }
    function setHover(target?: BoundaryTarget3D) {
      if (target === previous || (target?.kind === 'point' && previous?.kind === 'point'
        && target.radiusMm === previous.radiusMm && target.center.every((v, i) => v === previous!.center[i]))) return
      previous = target
      setPointerTarget(target)
    }
    function clear() {
      setHover()
      if (marker.visible || arrow.visible || brush.visible) {
        marker.visible = arrow.visible = brush.visible = false
        if (scene.current === editScene) render()
      }
    }
    const glyphLayers = [keepIn, loads, supports]
    function glyphHit(depth?: number, keepInDepth = depth) {
      let nearest: ReturnType<typeof firstVisibleMeshHit3D>
      for (const layer of glyphLayers) {
        layer.updateMatrixWorld(true)
        const hit = firstVisibleMeshHit3D(ray, layer, planes, layer === keepIn ? keepInDepth : depth)
        if (hit && (!nearest || hit.distance < nearest.distance)) nearest = hit
      }
      return nearest
    }
    function brushAt(event: PointerEvent) {
      const live = stroke.current
      const hit = erase && aim(event) && Math.abs(pointer.x) <= 1 && Math.abs(pointer.y) <= 1
        ? stockHit() ?? glyphHit() : undefined
      if (!erase || !hit) {
        if (live) live.hasHit = false
        clear()
        return
      }
      if (live) {
        const continuous = live.hasHit && eraseSegmentContinuous3D(live.previous.distanceTo(hit.point),
          Math.hypot(event.clientX - live.previousClient.x, event.clientY - live.previousClient.y),
          hit.distance, camera.fov, element!.clientHeight, erase.radiusMm)
        touchEraseCapsule3D(live, live.touched, continuous ? live.previous : hit.point, hit.point, erase.radiusMm, live.glyphs.hide)
        live.previous.copy(hit.point)
        live.previousClient.set(event.clientX, event.clientY)
        live.hasHit = true
      }
      brush.position.copy(hit.point)
      brush.scale.setScalar(erase.radiusMm)
      brush.visible = true
      editScene.nudge()
      render()
    }
    function leave(event: PointerEvent) {
      const live = stroke.current
      if (live && live.pointer === event.pointerId) live.hasHit = false
      clear()
    }
    function hover(event: PointerEvent) {
      if (tool === 'erase') {
        if (stroke.current ? stroke.current.pointer === event.pointerId
          : !event.buttons && !event.shiftKey && !event.ctrlKey && !event.altKey) brushAt(event)
        else clear()
        return
      }
      if (tool === 'orbit' || event.buttons || event.shiftKey || !aim(event)) { clear(); return }
      if (activePicker) { setHover(pick()); return }
      if (getPicker) return
      const hit = modelHit()
      const snapped = hit && snapEditNode3D(grid, hit.point, voidMask, planes)
      if (!snapped) { clear(); return }
      marker.position.copy(snapped.point)
      marker.material.color.set(snapped.valid ? '#e9feff' : '#81909d')
      marker.visible = true
      const magnitude = Math.hypot(fx, fy, fz)
      const length = arrowLength(Math.max(grid.widthMm, grid.heightMm, grid.depthMm), magnitude, magnitude)
      arrow.visible = tool === 'load' && snapped.valid && length > 0
      if (arrow.visible) {
        direction.set(fx, fy, fz).normalize()
        arrow.position.copy(marker.position).addScaledVector(direction, -length)
        arrow.setDirection(direction)
        arrow.setLength(length, length * .24, length * .13)
        arrow.setColor(new Color(caseColor3D(caseNumber(editor.caseId) - 1)))
      }
      // Hover markers redraw on every pointer move, so keep those frames cheap.
      editScene.nudge()
      render()
    }
    function place(event: MouseEvent) {
      if (tool === 'orbit' || tool === 'erase' || event.button !== 0 || event.shiftKey || event.ctrlKey || controls.claimedEditEvent(event) || !aim(event)) return
      if (getPicker) {
        const target = pick()
        if (target || (tool === 'load' && gravity)) placeRegion(target)
        return
      }
      const hit = modelHit()
      const snapped = hit && snapEditNode3D(grid, hit.point, voidMask, planes)
      if (snapped?.valid) placeNode(snapped.node)
    }
    function down(event: PointerEvent) {
      if (event.button === 2) rightDown = [event.clientX, event.clientY]
      if (!eraseProblem || !erase || stroke.current || event.button !== 0 || event.shiftKey || event.ctrlKey || event.altKey
        || controls.claimedEditEvent(event)) return
      event.preventDefault()
      element!.focus({ preventScroll: true })
      element!.setPointerCapture?.(event.pointerId)
      stroke.current = { ...eraseCandidates3D(eraseProblem, erase.target), pointer: event.pointerId,
        touched: new Set(), glyphs: createEraseGlyphs3D(glyphLayers), previous: new Vector3(), previousClient: new Vector2(), hasHit: false }
      brushAt(event)
    }
    function finishStroke(apply: boolean) {
      const live = stroke.current
      if (!live) return
      stroke.current = undefined
      if (element!.hasPointerCapture?.(live.pointer)) element!.releasePointerCapture(live.pointer)
      if (apply && live.touched.size) applyErase([...live.touched])
      else live.glyphs.restore()
      clear()
      if (scene.current === editScene) render()
    }
    function endStroke(event: PointerEvent) {
      if (stroke.current?.pointer !== event.pointerId) return
      if (event.type === 'pointerup') brushAt(event)
      finishStroke(true)
    }
    function cancelStroke(event: KeyboardEvent) {
      if (event.key !== 'Escape' || !stroke.current) return
      event.preventDefault()
      finishStroke(false)
    }
    function remove(event: MouseEvent) {
      event.preventDefault()
      if (event.button !== 2 || event.shiftKey || event.ctrlKey || !aim(event)
        || (rightDown && Math.hypot(event.clientX - rightDown[0], event.clientY - rightDown[1]) > 4)) return
      const depth = modelHit()?.distance
      const hit = glyphHit(depth, depth === undefined ? undefined : depth + Math.min(...cellSize(grid)) * .005)
      if (!hit) return
      const { boundaries, boundary } = hit.object.userData
      const entry: BoundaryEntry3D | undefined = hit.instanceId === undefined ? boundary : boundaries?.[hit.instanceId]
      if (entry) removeBoundary(entry)
    }
    element.addEventListener('pointermove', hover)
    element.addEventListener('pointerleave', leave)
    element.addEventListener('pointerdown', down)
    element.addEventListener('pointerup', endStroke)
    element.addEventListener('pointercancel', endStroke)
    element.addEventListener('lostpointercapture', endStroke)
    if (eraseProblem) window.addEventListener('keydown', cancelStroke)
    element.addEventListener('click', place)
    element.addEventListener('contextmenu', remove)
    return () => {
      element.removeEventListener('pointermove', hover)
      element.removeEventListener('pointerleave', leave)
      element.removeEventListener('pointerdown', down)
      element.removeEventListener('pointerup', endStroke)
      element.removeEventListener('pointercancel', endStroke)
      element.removeEventListener('lostpointercapture', endStroke)
      window.removeEventListener('keydown', cancelStroke)
      element.removeEventListener('click', place)
      element.removeEventListener('contextmenu', remove)
      finishStroke(false)
      clear()
      fallback?.geometry.dispose()
      fallback?.material.dispose()
    }
  }, [active, activePicker, editor.caseId, erase, eraseProblem, fx, fy, fz, getPicker, gravity, grid, implicitView, radiusMm, sectioned,
    selectionMode, tool, voidMask])

  function orient(value: QuickView3D) { scene.current?.controls.fit(value) }
  const hudTarget = (activePicker && pointerTarget) || highlighted
  const brushLength = erase && `${length(erase.radiusMm)} ${lengthLabel}`
  const gravityLabels = problem.loadCases.flatMap(loadCase => (loadCase.loads ?? []).flatMap(load =>
    load.kind === 'gravity' && (loadCase.id === editor.caseId || load.id === hoveredLoad)
      ? [`${t('boundaryGravity3d')} (${load.acceleration.map(v => significant(v)).join(', ')}) m/s²`] : []))

  return (
    <section className="panel viewport viewport-3d" aria-label={t('viewport')}>
      {(editor.regions || !implicit || implicit.showEditor) && <div className="viewport-tools boundary-tools-3d">
        <div className="segmented" role="group" aria-label={t('drawTools')}>
          {editTools.filter(([value]) => value === 'erase' ? !!erase : value !== 'keepIn' || editor.regions).map(([value, label, tip, regionTip]) => <Tooltip key={value} message={editor.regions ? regionTip : tip}>
            <button type="button" disabled={failed && value !== 'orbit'} aria-pressed={tool === value}
              onClick={() => editor.setTool(value)}>{t(label)}</button>
          </Tooltip>)}
        </div>
        {editor.regions && tool !== 'orbit' && tool !== 'erase' && <div className="segmented" role="group" aria-label={t('boundaryTarget3d')}>
          {selectionModes3D.map(([value, label, tip]) => <Tooltip key={value} message={tip}>
            <button type="button" disabled={failed || (tool === 'load' && gravity)} aria-pressed={selectionMode === value}
              onClick={() => editor.regions?.select(value)}>{t(label)}</button>
          </Tooltip>)}
        </div>}
        {tool === 'erase' && erase && <>
          <div className="erase-radius-3d">
            <Tooltip message="hint3dEraseRadius"><label htmlFor={brushId}>{t('eraseRadius3d')}</label></Tooltip>
            <input id={brushId} type="range" min={erase.minMm} max={erase.maxMm} step="any" value={erase.radiusMm}
              aria-valuetext={brushLength} onChange={event => erase.setRadiusMm(event.target.valueAsNumber)} />
            <output htmlFor={brushId}>{brushLength}</output>
          </div>
          <div className="segmented" role="group" aria-label={t('eraseTargets3d')}>
            {eraseTargets.map(([target, label]) => <Tooltip key={target} message="hint3dEraseTargets">
              <button type="button" aria-pressed={erase.target === target} onClick={() => erase.setTarget(target)}>{t(label)}</button>
            </Tooltip>)}
          </div>
        </>}
      </div>}
      <div className="viewport-tools">
        {!implicit && <div className="segmented" role="group" aria-label={t('resultView')}>
          {choices.filter(([value]) => value !== 'density' || femType === 'adaptiveTet4').map(([value, label, tip]) => <Tooltip key={value} message={tip}>
            <button type="button" aria-pressed={mode === value} onClick={() => { editor.setTool('orbit'); setMode(value) }}>{t(label)}</button>
          </Tooltip>)}
        </div>}
        <div className="segmented" role="group" aria-label={t('camera3d')}>
          <Tooltip message="hint3dCameraNX"><button type="button" aria-pressed={cameraMode === 'nx'} onClick={() => setCameraMode('nx')}>Siemens NX</button></Tooltip>
          <Tooltip message="hint3dCameraStandard"><button type="button" aria-pressed={cameraMode === 'standard'} onClick={() => setCameraMode('standard')}>{t('standard3d')}</button></Tooltip>
        </div>
      </div>
      <div className="viewport-field-3d">
        <canvas ref={canvas} data-tool={tool} tabIndex={0} aria-label={t('viewport')} aria-describedby={hintId} />
        <div className="view-presets-3d segmented" role="group" aria-label={t('quickViews3d')}>
          {views.map(([value, label, tip]) => <Tooltip message={tip} key={value}>
            <button type="button" disabled={failed} onClick={() => orient(value)}>{t(label)}{value === 'fit' && ' / F'}</button>
          </Tooltip>)}
        </div>
        <p id={hintId} className="camera-hint-3d">{t(tool === 'erase' ? 'eraseCameraHint3d' : tool !== 'orbit' && editor.regions ? 'boundaryGlyphHint3d'
          : tool === 'load' ? 'hint3dPlaceLoad' : tool === 'support' ? 'hint3dPlaceSupport' : cameraMode === 'nx' ? 'nxHint3d' : 'standardHint3d')}</p>
        <div className="boundary-hud-3d">
          {showLoads && gravityLabels?.map((label, i) => <span key={i}>{label}</span>)}
          {hudTarget && <span>
            {t(hudTarget.kind === 'face' ? 'boundaryFace3d' : hudTarget.kind === 'bore' ? 'boundaryBore3d' : 'boundaryNode3d')}
            {' · '}{t('boundaryCenter3d')} ({hudTarget.center.map(v => length(v)).join(', ')}) {lengthLabel}
            {hudTarget.kind === 'face' && <> · {t('boundaryArea3d')} {significant(fromMillimeters(fromMillimeters(hudTarget.areaMm2, lengthUnit), lengthUnit))} {lengthLabel}²
              <br />{t('boundaryFaceNormal3d')} ({hudTarget.normal.map(v => fixed(v, 3)).join(', ')})</>}
            {hudTarget.kind === 'bore' && <><br />{t('boundaryBoreAxis3d')} ({hudTarget.axis.map(v => fixed(v, 3)).join(', ')})</>}
          </span>}
        </div>
        {failed && <p role="alert" className="viewport-notice-3d">{t('webglError3d')}</p>}
        {!activePicker && implicitView && !failed && (implicit?.pending || (fallbackRequest && !fallback)) &&
          <p role="status" className="viewport-notice-3d">{t('computingImplicitPreview3d')}</p>}
        {!activePicker && implicitView && !failed && (implicit?.failed || (fallback?.request === fallbackRequest && fallback?.event.type === 'error')) &&
          <p role="alert" className="viewport-notice-3d">{t('implicitPreviewError3d')}</p>}
        {!activePicker && !failed && !implicitView && (femView ? mode !== 'auto' && density && !density.some(value => value >= femThreshold)
          : surface && !surface.triangles.length) &&
          <p className="viewport-notice-3d">{t('noMaterial')} {t('helpThreshold')}</p>}
        {refinementView && problem.mesh && <div className="mesh-legend-3d">
          {(['meshCoarse3d', 'meshMedium3d', 'meshFine3d'] as const).map((key, i) => <span key={key}>
            <i style={{ background: refinementPalette[i] }} />{t(key)}
          </span>)}
        </div>}
        {!activePicker && (view === 'stress' || implicitColor === 'stress') && frame && <div className="scale stress-legend-3d">
          <div>{t('stress')} · {t('MPa')}</div>
          <div className="scale-ramp stress-ramp" />
          <div className="scale-labels"><span>0</span><span>{significant(implicitField?.stressReference ?? (frame.p95VonMises || frame.maxVonMises))}</span></div>
          <div className="scale-peak">{t('peakStress')} {significant(frame.maxVonMises)}</div>
        </div>}
      </div>
      <div className="viewport-tools inspection-3d">
        {!implicit && <SectionPlanes3D sections={sections} setSections={onSectionsChange ?? setSections} grid={grid} />}
        {!implicitView && (mode === 'voxels' || refinementView || showGhost) && <div className="mesh-threshold-3d">
          <Tooltip message="hint3dMeshThreshold">
            <label htmlFor="mesh-threshold-3d">{t('threshold')}</label>
          </Tooltip>
          <input id="mesh-threshold-3d" type="range" min={0.01} max={0.99} step={0.01} value={threshold}
            aria-valuetext={fixed(threshold, 2)} onChange={event => setThreshold(event.target.valueAsNumber)} />
        </div>}
        <div className="overlay-controls" role="group" aria-label={t('overlays')}>
          {!implicitView && <Tooltip message="hint3dMeshWireframe"><label><input type="checkbox" checked={wireframe} onChange={event => {
            setWireframe(event.target.checked)
            if (event.target.checked && !femView) setMode('voxels')
          }} />{t('meshWireframe3d')}</label></Tooltip>}
          {!implicitView && <Tooltip message="hint3dGhost"><label><input type="checkbox" checked={showGhost}
            onChange={event => setShowGhost(event.target.checked)} />{t('removedGhost3d')}</label></Tooltip>}
          {!implicitView && showGhost && <Tooltip message="hint3dGhostOpacity"><label>{t('ghostOpacity3d')}
            <input type="range" min={0.05} max={0.35} step={0.01} value={ghostOpacity}
              onChange={event => setGhostOpacity(event.target.valueAsNumber)} />
          </label></Tooltip>}
          <Tooltip message="hint3dSupports"><label><input type="checkbox" checked={showSupports} onChange={event => setShowSupports(event.target.checked)} />{t('supports')}</label></Tooltip>
          <Tooltip message="hint3dForces"><label><input type="checkbox" checked={showLoads} onChange={event => setShowLoads(event.target.checked)} />{t('forces')}</label></Tooltip>
        </div>
      </div>
    </section>
  )
}
