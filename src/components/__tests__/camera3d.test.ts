// @vitest-environment happy-dom

import { PerspectiveCamera, Vector3 } from 'three'
import { expect, it } from 'vitest'
import { cameraGesture, createCamera3D, isFitShortcut } from '../camera3d'

it('uses Siemens NX mouse gestures with Shift pan taking precedence', () => {
  expect(cameraGesture('nx', 1, false, false)).toBe('orbit')
  expect(cameraGesture('nx', 0, true, false)).toBe('pan')
  expect(cameraGesture('nx', 1, true, false)).toBe('pan')
  expect(cameraGesture('nx', 1, false, true)).toBe('zoom')
  expect(cameraGesture('nx', 1, true, true)).toBe('pan')
  expect(cameraGesture('nx', 0, false, false)).toBeUndefined()
})

it('allows conventional left orbit and right or middle pan in Standard mode', () => {
  expect(cameraGesture('standard', 0, false, false)).toBe('orbit')
  expect(cameraGesture('standard', 2, false, false)).toBe('pan')
  expect(cameraGesture('standard', 1, false, false)).toBe('pan')
})

it('suppresses the click after Shift+LMB pan even when Shift is released first', () => {
  const canvas = document.createElement('canvas')
  Object.defineProperty(canvas, 'setPointerCapture', { value: () => {} })
  const controls = createCamera3D(canvas, new PerspectiveCamera(), new Vector3(), 100, () => {})
  controls.setEditing(true)
  const pointer = { pointerId: 1, button: 0 }
  canvas.dispatchEvent(new PointerEvent('pointerdown', { ...pointer, shiftKey: true }))
  canvas.dispatchEvent(new PointerEvent('pointerup', pointer))
  canvas.dispatchEvent(new PointerEvent('lostpointercapture', pointer))
  expect(controls.claimedEditEvent(new PointerEvent('click', pointer))).toBe(true)
  expect(controls.claimedEditEvent(new MouseEvent('click'))).toBe(true)
  expect(controls.claimedEditEvent(new PointerEvent('click', { ...pointer, pointerId: 2 }))).toBe(false)
  canvas.dispatchEvent(new PointerEvent('pointerdown', pointer))
  canvas.dispatchEvent(new PointerEvent('pointerup', pointer))
  expect(controls.claimedEditEvent(new PointerEvent('click', pointer))).toBe(false)
  controls.dispose()
})

it('keeps the entire part within the far plane at maximum zoom distance', () => {
  const canvas = document.createElement('canvas')
  const center = new Vector3(60, 30, 20)
  const span = 2 * center.length()
  const camera = new PerspectiveCamera(37, 1, 0.1, span * 25)
  const controls = createCamera3D(canvas, camera, center, span, () => {})
  controls.fit('iso')
  for (let i = 0; i < 10; i++) canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: 1000 }))
  expect(camera.position.distanceTo(center)).toBeCloseTo(span * 30)
  expect(camera.far).toBeGreaterThan(span * 31)
  camera.updateMatrixWorld()
  expect(new Vector3().project(camera).z).toBeLessThan(1)
  controls.dispose()
})

it('fits with physical F on Russian, German and English layouts and ignores form fields', () => {
  function press(target: EventTarget, key: string, code?: string, ctrlKey = false) {
    let fit = false
    target.addEventListener('keydown', event => { fit = isFitShortcut(event as KeyboardEvent) }, { once: true })
    target.dispatchEvent(new KeyboardEvent('keydown', { key, code, ctrlKey }))
    return fit
  }
  const canvas = document.createElement('canvas')
  expect(press(canvas, 'а', 'KeyF')).toBe(true)
  expect(press(canvas, 'F', 'KeyF')).toBe(true)
  expect(press(canvas, 'f')).toBe(true)
  expect(press(canvas, 'а', 'KeyF', true)).toBe(false)
  expect(press(canvas, 'а', 'KeyA')).toBe(false)
  for (const tag of ['input', 'textarea', 'select']) expect(press(document.createElement(tag), 'а', 'KeyF')).toBe(false)
})

it('refits a preset on resize, keeps its orientation, and fits all domain corners', () => {
  const canvas = document.createElement('canvas')
  const center = new Vector3(60, 30, 20)
  const camera = new PerspectiveCamera(37, 2, 0.1, 5000)
  const controls = createCamera3D(canvas, camera, center, 2 * center.length(), () => {})
  controls.fit('top')
  const wide = camera.position.distanceTo(center)
  controls.resize(0.4)
  expect(camera.position.distanceTo(center)).toBeGreaterThan(wide)
  expect(camera.position.clone().sub(center).normalize().toArray()).toEqual([0, 1, 0])
  expect(camera.up.toArray()).toEqual([0, 0, -1])
  camera.updateMatrixWorld()
  for (const x of [0, 120]) for (const y of [0, 60]) for (const z of [0, 40]) {
    const corner = new Vector3(x, y, z).project(camera)
    expect(corner.toArray().every(value => Math.abs(value) < 1)).toBe(true)
  }
  controls.dispose()
})

it.each(['orbit', 'pan', 'drag zoom', 'wheel zoom'])('preserves a manual %s when resizing until Fit is requested', gesture => {
  const canvas = document.createElement('canvas')
  Object.defineProperty(canvas, 'setPointerCapture', { value: () => {} })
  const center = new Vector3(60, 30, 20)
  const camera = new PerspectiveCamera(37, 2, 0.1, 5000)
  const controls = createCamera3D(canvas, camera, center, 2 * center.length(), () => {})
  controls.fit('iso')
  const fitted = camera.position.clone()
  if (gesture === 'wheel zoom') {
    canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: 50 }))
  } else {
    const buttons = { pointerId: 1, button: 1, shiftKey: gesture === 'pan', ctrlKey: gesture === 'drag zoom' }
    canvas.dispatchEvent(new PointerEvent('pointerdown', buttons))
    canvas.dispatchEvent(new PointerEvent('pointermove', { ...buttons, clientX: 2, clientY: 3 }))
  }
  const manual = camera.position.clone()
  expect(manual.equals(fitted)).toBe(false)
  controls.resize(0.4)
  expect(camera.position.equals(manual)).toBe(true)
  controls.fit()
  const fittedAgain = camera.position.clone()
  controls.resize(2)
  expect(camera.position.equals(fittedAgain)).toBe(false)
  controls.dispose()
})

it('reports drag and wheel interactions so the viewport can draft while the camera moves', () => {
  const canvas = document.createElement('canvas')
  Object.defineProperty(canvas, 'setPointerCapture', { value: () => {} })
  const events: boolean[] = []
  const draws: boolean[] = []
  const controls = createCamera3D(canvas, new PerspectiveCamera(37, 1, 0.1, 5000), new Vector3(60, 30, 20), 140,
    () => draws.push(controls.interacting), active => events.push(active))
  const orbit = { pointerId: 7, button: 1 }
  canvas.dispatchEvent(new PointerEvent('pointerdown', orbit))
  expect(events).toEqual([true])
  expect(controls.interacting).toBe(true)
  canvas.dispatchEvent(new PointerEvent('pointermove', { ...orbit, clientX: 4, clientY: 2 }))
  // Frames drawn mid-gesture see the interaction flag.
  expect(draws).toEqual([true])
  canvas.dispatchEvent(new PointerEvent('pointerup', orbit))
  expect(events).toEqual([true, false])
  expect(controls.interacting).toBe(false)
  // A later lostpointercapture for the same pointer does not report a second end.
  canvas.dispatchEvent(new PointerEvent('lostpointercapture', orbit))
  expect(events).toEqual([true, false])
  // Each wheel notch is a complete start/end pair around its draw.
  canvas.dispatchEvent(new WheelEvent('wheel', { deltaY: 40 }))
  expect(events).toEqual([true, false, true, false])
  expect(draws).toHaveLength(2)
  // Pointers without a camera gesture are not interactions.
  canvas.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 8, button: 0 }))
  expect(events).toHaveLength(4)
  controls.dispose()
})
