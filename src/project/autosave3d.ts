import { parseProject3D, serializeProject3D, type Project3D } from './project3d'

type StoredMetadata = Pick<Project3D, 'savedAt' | 'mode' | 'title'>
export type StoredSession3D = StoredMetadata & { project: Project3D }
type StoredRecord = StoredMetadata & { json: string }
type WriteResult = 'saved' | 'settingsOnly' | 'skipped'

const storeName = 'sessions3d'
const key = 'latest'
const maxJsonLength = 48 * 2 ** 20
const writes = new WeakMap<IDBFactory, Promise<WriteResult>>()

export function openAutosave3D(factory?: IDBFactory) {
  // Access to the global getter itself can be denied.
  if (arguments.length === 0) {
    try { factory = globalThis.indexedDB } catch { /* Storage is disabled. */ }
  }

  function open(): Promise<IDBDatabase | undefined> {
    return new Promise(resolve => {
      if (!factory) { resolve(undefined); return }
      try {
        const request = factory.open('topostudio', 1)
        let blocked = false
        request.onupgradeneeded = () => {
          if (!request.result.objectStoreNames.contains(storeName)) request.result.createObjectStore(storeName)
        }
        request.onsuccess = () => {
          const db = request.result
          if (blocked) db.close()
          else resolve(db)
        }
        request.onerror = event => { event.preventDefault(); resolve(undefined) }
        request.onblocked = () => { blocked = true; resolve(undefined) }
      } catch { resolve(undefined) }
    })
  }

  async function transaction(mode: IDBTransactionMode, action: (store: IDBObjectStore) => IDBRequest) {
    const db = await open()
    if (!db) return { status: 'failed' } as const
    try {
      return await new Promise<{ status: 'ok'; value: unknown } | { status: 'quota' | 'failed' }>(resolve => {
        let requestError: string | undefined
        const failure = (error?: string) => resolve({ status: error === 'QuotaExceededError' ? 'quota' : 'failed' })
        try {
          const tx = db.transaction(storeName, mode)
          tx.onabort = () => failure(requestError ?? tx.error?.name)
          tx.onerror = event => event.preventDefault()
          const request = action(tx.objectStore(storeName))
          request.onerror = event => {
            event.preventDefault()
            requestError = request.error?.name
            try { tx.abort() } catch { failure(requestError) }
          }
          tx.oncomplete = () => {
            if (requestError) failure(requestError)
            else resolve({ status: 'ok', value: request.result })
          }
        } catch (error) {
          failure(error instanceof Error ? error.name : undefined)
        }
      })
    } finally { db.close() }
  }

  async function clear() {
    if (factory) await writes.get(factory)
    await transaction('readwrite', store => store.delete(key))
  }

  return {
    clear,
    async read(): Promise<StoredSession3D | undefined> {
      const result = await transaction('readonly', store => store.get(key))
      if (result.status !== 'ok' || result.value === undefined) return
      try {
        const { json, savedAt, mode, title } = result.value as StoredRecord
        if (typeof json !== 'string') throw new Error('Invalid stored record')
        const project = parseProject3D(json)
        if (savedAt !== project.savedAt || mode !== project.mode || title !== project.title) throw new Error('Invalid stored metadata')
        return { savedAt, mode, title, project }
      } catch { await clear() }
    },
    async write(project: Project3D): Promise<WriteResult> {
      if (!factory) return 'skipped'
      const write = async (): Promise<WriteResult> => {
        try {
          const { savedAt, mode, title } = project
          const put = (json: string) => transaction('readwrite', store => store.put({ savedAt, mode, title, json }, key))
          const { solved, ...settings } = project
          const json = serializeProject3D(project)
          if (json.length <= maxJsonLength) {
            const result = await put(json)
            if (result.status === 'ok') return 'saved'
            if (result.status !== 'quota' || !solved) return 'skipped'
          } else if (!solved) return 'skipped'
          const partial = serializeProject3D(settings)
          if (partial.length > maxJsonLength) return 'skipped'
          return (await put(partial)).status === 'ok' ? 'settingsOnly' : 'skipped'
        } catch { return 'skipped' }
      }
      // Serialize the quota retry with other writes, including writes from the other tab.
      const next = (writes.get(factory) ?? Promise.resolve()).then(write)
      writes.set(factory, next)
      return next
    },
  }
}
