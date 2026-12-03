import { afterEach, expect, it, vi } from 'vitest'
import { openAutosave3D } from '../autosave3d'
import { projectFixture } from './fixtures3d'
import { fakeIndexedDb } from './fakeIndexedDb'

afterEach(() => vi.restoreAllMocks())

it('writes, reads and clears a session', async () => {
  const store = openAutosave3D(fakeIndexedDb().factory)
  const project = projectFixture(true)
  expect(await store.write(project)).toBe('saved')
  expect(await store.read()).toEqual({ savedAt: project.savedAt, mode: project.mode, title: project.title, project })
  await store.clear()
  expect(await store.read()).toBeUndefined()
})

it.each([undefined, fakeIndexedDb({ openError: true }).factory, fakeIndexedDb({ blocked: true }).factory])(
  'gracefully skips unavailable IndexedDB (%s)', async factory => {
    const store = openAutosave3D(factory)
    expect(await store.read()).toBeUndefined()
    expect(await store.write(projectFixture(true))).toBe('skipped')
    await store.clear()
  })

it.each(['request', 'transaction'] as const)('retries a %s quota error with settings only', async kind => {
  const fake = fakeIndexedDb(kind === 'request' ? { putErrors: ['QuotaExceededError'] } : { abortErrors: ['QuotaExceededError'] })
  const store = openAutosave3D(fake.factory)
  expect(await store.write(projectFixture(true))).toBe('settingsOnly')
  expect((await store.read())?.project.solved).toBeUndefined()
  expect(fake.prevented()).toBe(kind === 'request' ? 1 : 0)
})

it('keeps the more recent snapshot when one tab hits quota while another saves', async () => {
  const { factory } = fakeIndexedDb({ putErrors: ['QuotaExceededError'] })
  const first = openAutosave3D(factory)
  const second = openAutosave3D(factory)
  const older = projectFixture(true)
  const newer = { ...older, savedAt: '2026-12-03T10:12:00.000Z', title: 'newer.step' }
  expect(await Promise.all([first.write(older), second.write(newer)])).toEqual(['settingsOnly', 'saved'])
  expect((await first.read())?.project).toEqual(newer)
})

it('skips after a second quota error, clears corrupt JSON and stays silent', async () => {
  const error = vi.spyOn(console, 'error')
  const warn = vi.spyOn(console, 'warn')
  const fake = fakeIndexedDb({ putErrors: ['QuotaExceededError', 'QuotaExceededError'] })
  const store = openAutosave3D(fake.factory)
  expect(await store.write(projectFixture(true))).toBe('skipped')
  expect(fake.prevented()).toBe(2)
  fake.values.set('latest', { json: 'invalid' })
  expect(await store.read()).toBeUndefined()
  expect(fake.values.has('latest')).toBe(false)
  expect(error).not.toHaveBeenCalled()
  expect(warn).not.toHaveBeenCalled()
})
