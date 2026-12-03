import { expect, it } from 'vitest'
import { reportFilenameStamp3D } from '../report3d'

it('uses the local date and time in the report filename', () => {
  expect(reportFilenameStamp3D(new Date(2026, 0, 2, 3, 4, 59))).toBe('20260102-0304')
})
