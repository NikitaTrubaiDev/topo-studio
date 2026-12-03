import { expect, it } from 'vitest'
import { imageLooksBlank } from '../captureCheck3d'

it('recognizes empty, transparent and uniform captures', () => {
  expect(imageLooksBlank(new Uint8ClampedArray())).toBe(true)
  expect(imageLooksBlank(Uint8ClampedArray.of(255, 0, 0, 0, 0, 125, 0, 0), 1)).toBe(true)
  expect(imageLooksBlank(Uint8ClampedArray.of(7, 7, 7, 255, 7, 7, 7, 255), 1)).toBe(true)
  expect(imageLooksBlank(Uint8ClampedArray.of(0, 7, 7, 255, 7, 7, 7, 255), 1)).toBe(false)
})
