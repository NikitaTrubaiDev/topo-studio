type EventHandler = (event: Event) => void
type Request = { result?: unknown; error?: DOMException; onsuccess?: EventHandler; onerror?: EventHandler;
  onupgradeneeded?: EventHandler; onblocked?: EventHandler }

export function fakeIndexedDb(options: { putErrors?: string[]; openError?: boolean; blocked?: boolean; abortErrors?: string[] } = {}) {
  const values = new Map<string, unknown>()
  let created = false
  let prevented = 0
  function event(type: string) { return new Event(type, { cancelable: true }) }
  const database = {
    close() {},
    objectStoreNames: { contains: () => created },
    createObjectStore() { created = true },
    transaction() {
      const tx = {
        error: undefined as DOMException | undefined,
        onabort: undefined as EventHandler | undefined,
        oncomplete: undefined as EventHandler | undefined,
        abort() { queueMicrotask(() => tx.onabort?.(event('abort'))) },
        objectStore() {
          function operation(action: () => unknown, write = false) {
            const request: Request = {}
            queueMicrotask(() => {
              const error = write ? options.putErrors?.shift() : undefined
              const abort = write ? options.abortErrors?.shift() : undefined
              if (error) {
                request.error = new DOMException(error, error)
                const failure = event('error')
                request.onerror?.(failure)
                if (failure.defaultPrevented) prevented++
                else tx.abort()
              } else if (abort) {
                tx.error = new DOMException(abort, abort)
                tx.abort()
              } else {
                request.result = action()
                tx.oncomplete?.(event('complete'))
              }
            })
            return request
          }
          return { get: (key: string) => operation(() => values.get(key)),
            put: (value: unknown, key: string) => operation(() => values.set(key, value), true),
            delete: (key: string) => operation(() => values.delete(key)) }
        },
      }
      return tx
    },
  }
  const factory = {
    open() {
      if (options.openError) throw new DOMException('Denied', 'SecurityError')
      const request: Request = { result: database }
      queueMicrotask(() => {
        if (options.blocked) { request.onblocked?.(event('blocked')); return }
        if (!created) request.onupgradeneeded?.(event('upgradeneeded'))
        request.onsuccess?.(event('success'))
      })
      return request
    },
  } as unknown as IDBFactory
  return { factory, values, prevented: () => prevented }
}
