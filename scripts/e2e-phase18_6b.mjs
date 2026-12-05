import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { createServer } from 'vite'

// Phase 18.6b browser check: the real 3D worker on the drone frame, once on a cross-origin isolated
// dev server (parallel load cases on nested helper workers) and once without the isolation headers
// (sequential fallback). Both runs must publish bit-identical compliance at every step.
// Usage: node scripts/e2e-phase18_6b.mjs [steps] [nelx,nely,nelz]
const steps = Number(process.argv[2] ?? 6)
const grid = process.argv[3] ?? '48,16,48'
const servers = [
  await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error' }),
  // Inline config is deep-merged with vite.config.ts, so the isolation headers are removed in a hook.
  await createServer({ server: { port: 0, host: '127.0.0.1' }, logLevel: 'error',
    plugins: [{ name: 'no-isolation', enforce: 'post', config(config) { delete config.server.headers } }] }),
]
await Promise.all(servers.map(server => server.listen()))
const urls = servers.map(server => server.resolvedUrls.local[0])
const profile = await mkdtemp(join(tmpdir(), 'topostudio-chrome-'))
const chrome = spawn(process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
  '--headless', '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--no-sandbox',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--remote-debugging-port=0',
  '--user-data-dir=' + profile,
], { windowsHide: true, stdio: 'ignore' })

async function until(check, label, timeout = 60_000) {
  const end = Date.now() + timeout
  while (Date.now() < end) {
    const value = await check()
    if (value) return value
    await sleep(150)
  }
  throw new Error('Timed out waiting for ' + label)
}

let socket
try {
  const port = await until(async () => (await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '')).trim(), 'CDP')
  const [number, path] = port.split(/\r?\n/)
  socket = new WebSocket('ws://127.0.0.1:' + number + path)
  await new Promise((ok, fail) => {
    socket.addEventListener('open', ok, { once: true })
    socket.addEventListener('error', fail, { once: true })
  })
  const pending = new Map()
  const workers = new Map()
  let id = 0
  const command = (method, params = {}, sessionId) => new Promise((ok, fail) => {
    const message = { id: ++id, method, params, sessionId }
    pending.set(message.id, response => response.error ? fail(new Error(response.error.message)) : ok(response.result))
    socket.send(JSON.stringify(message))
  })
  socket.addEventListener('message', ({ data }) => {
    const message = JSON.parse(data)
    if (message.id) {
      pending.get(message.id)?.(message)
      pending.delete(message.id)
    } else if (message.method === 'Target.attachedToTarget') {
      const { sessionId, targetInfo, waitingForDebugger } = message.params
      const list = workers.get(message.sessionId ?? 'browser') ?? []
      list.push(targetInfo)
      workers.set(message.sessionId ?? 'browser', list)
      // Follow nested workers too, then let them run.
      void command('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId)
        .catch(() => {}).then(() => waitingForDebugger && command('Runtime.runIfWaitingForDebugger', {}, sessionId).catch(() => {}))
    }
  })

  const results = []
  for (const url of urls) {
    workers.clear()
    const { targetId } = await command('Target.createTarget', { url: 'about:blank' })
    const { sessionId } = await command('Target.attachToTarget', { targetId, flatten: true })
    const send = (method, params) => command(method, params, sessionId)
    await send('Runtime.enable')
    await send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true })
    await send('Page.enable')
    await send('Page.navigate', { url: `${url}scripts/e2e/parallel18_6b.html?steps=${steps}&grid=${grid}` })
    const evaluate = async expression => {
      const result = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true })
      if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text)
      return result.result.value
    }
    await until(() => evaluate('window.__ready === true').catch(() => false), 'page', 120_000)
    const run = await evaluate('window.__run()')
    const all = [...workers.values()].flat()
    run.workers = all.length
    run.helperWorkers = all.filter(info => info.url.startsWith('blob:')).length
    results.push(run)
    await command('Target.closeTarget', { targetId })
  }
  const [parallel, sequential] = results
  console.log(JSON.stringify({ grid, steps, parallel: { ...parallel, frames: parallel.frames.map(f => [f.iteration, f.compliance, Math.round(f.ms)]) },
    sequential: { ...sequential, frames: sequential.frames.map(f => [f.iteration, f.compliance, Math.round(f.ms)]) } }, null, 1))
  assert.equal(parallel.isolated, true, 'the default dev server must be cross-origin isolated')
  assert.equal(sequential.isolated, false, 'the header-less server must not be isolated')
  assert.equal(parallel.engine, 'wasm')
  assert.ok(parallel.helperWorkers >= 1, 'the isolated run must start helper workers')
  assert.equal(sequential.helperWorkers, 0, 'the fallback must not start helper workers')
  assert.deepEqual(parallel.frames.map(f => [f.compliance, f.volFrac, f.change]), sequential.frames.map(f => [f.compliance, f.volFrac, f.change]))
  const median = list => list.map(f => f.ms).sort((a, b) => a - b)[Math.floor(list.length / 2)]
  console.log(`PASS: identical frames; median step ${median(parallel.frames).toFixed(0)} ms parallel vs ${median(sequential.frames).toFixed(0)} ms sequential`)
} finally {
  socket?.close()
  chrome.kill()
  await Promise.all(servers.map(server => server.close()))
  await sleep(500)
  await rm(profile, { recursive: true, force: true }).catch(() => {})
}
