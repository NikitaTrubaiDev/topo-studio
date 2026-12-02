import { spawn } from 'node:child_process'
import { createServer } from 'node:http'
import { readFile, writeFile, mkdir, mkdtemp, rm } from 'node:fs/promises'
import { join, resolve, extname, sep } from 'node:path'
import { tmpdir } from 'node:os'
import { setTimeout as sleep } from 'node:timers/promises'

// Build with npm run build and npm run build -- --base=/topo-studio/ --outDir .vite/phase16-sub.
// Run with node scripts/e2e-phase16.mjs [output-directory] [all|smoke|balanced|high|fem|ui].
const out = resolve(process.argv[2] ?? '.vite/phase16')
const runName = process.argv[3] ?? 'all'
const chromePath = process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const profile = await mkdtemp(join(tmpdir(), 'topostudio-w8-'))
await mkdir(out, { recursive: true })
const subpath = '/topo-studio/'
const mime = { '.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.wasm': 'application/wasm', '.png': 'image/png' }
const server = createServer(async (req, res) => {
  const pathname = new URL(req.url, 'http://localhost').pathname
  const sub = pathname.startsWith(subpath)
  const root = resolve(sub ? '.vite/phase16-sub' : 'dist')
  const file = resolve(root, (sub ? pathname.slice(subpath.length) : pathname.slice(1)) || 'index.html')
  try {
    if (!file.startsWith(root + sep)) throw Error('Invalid path')
    const body = await readFile(file)
    res.writeHead(200, { 'Content-Type': mime[extname(file)] ?? 'application/octet-stream' }).end(body)
  } catch {
    res.writeHead(404).end()
  }
})
await new Promise(ready => server.listen(0, '127.0.0.1', ready))
const origin = 'http://127.0.0.1:' + server.address().port
const chromeFlags = process.env.PHASE16_SWIFTSHADER ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  : ['--enable-gpu', '--use-angle=d3d11', '--ignore-gpu-blocklist']
const chrome = spawn(chromePath, ['--headless', '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--no-sandbox',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows',
  '--enable-precise-memory-info', '--remote-debugging-port=0', '--user-data-dir=' + profile, ...chromeFlags],
{ windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] })
const chromeLog = []
chrome.stderr.on('data', data => chromeLog.push(data.toString()))
const evidence = { origin, runName, chromeFlags, events: [], runs: [], smoke: [], chromeLog }
let socket, browserCommand
async function until(check, label, timeout = 20_000, interval = 150) {
  const start = Date.now()
  while (Date.now() - start < timeout) {
    const value = await check()
    if (value) return value
    await sleep(interval)
  }
  throw Error('Timed out waiting for ' + label)
}

function instrument() {
  const qa = window.__qa = { events: [], contexts: [], frames: [], errors: [], fields: [], surfaces: [] }
  const OriginalWorker = window.Worker
  window.Worker = class extends OriginalWorker {
    constructor(url, options) {
      super(url, options)
      this.addEventListener('error', event => qa.errors.push({ url: String(url), message: event.message }))
      this.addEventListener('message', ({ data }) => {
        if (data.type === 'frame') {
          const { iteration, iterMs, change, beta, volFrac, stage, done, metrics, compliance } = data.snapshot
          qa.frames.push({ iteration, iterMs, change, beta, volFrac, stage, done, metrics, compliance })
        } else if (data.type === 'implicit-field') {
          qa.fields.push({ dimensions: data.field.dimensions, size: data.field.size })
        } else if (data.type === 'surface') {
          qa.surfaces.push({ requestId: data.requestId, triangles: data.surface.triangles.length / 3,
            valid: data.valid, smoothNormals: Boolean(data.render) })
        } else if (data.type === 'error' || data.issue) {
          qa.errors.push({ url: String(url), issue: data.issue, reason: data.reason, residual: data.relativeResidual })
        } else if (['engine', 'done', 'paused'].includes(data.type)) {
          qa.events.push({ type: data.type, engine: data.engine })
        }
      })
    }

    postMessage(data, transfer) {
      if (data.type === 'implicit-field') qa.events.push({ type: 'field-request', quality: data.input.quality, grid: data.input.grid,
        iteration: data.input.skeletalIteration })
      if (data.cad) qa.events.push({ type: 'CAD-request', grid: data.grid, requestId: data.requestId })
      if (data.type === 'preview' && data.problem) {
        qa.events.push({ type: 'preview', grid: data.problem.grid, ids: data.problem.loadCases.map(load => load.id), params: data.problem.params })
      }
      super.postMessage(data, transfer)
    }
  }
  const getContext = HTMLCanvasElement.prototype.getContext
  HTMLCanvasElement.prototype.getContext = function (type, options) {
    const gl = getContext.call(this, type, options)
    if (type === 'webgl2' && gl && !qa.contexts.includes(gl)) {
      qa.contexts.push(gl)
      const debug = gl.getExtension('WEBGL_debug_renderer_info')
      qa.events.push({ type: 'webgl2', renderer: debug && gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) })
      this.addEventListener('webglcontextlost', () => qa.errors.push({ type: 'WebGL context lost' }))
    }
    return gl
  }
}

try {
  const port = await until(async () => (await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '')).trim(), 'CDP port')
  const [number, path] = port.split(/\r?\n/)
  socket = new WebSocket('ws://127.0.0.1:' + number + path)
  await new Promise((ok, fail) => {
    socket.addEventListener('open', ok, { once: true })
    socket.addEventListener('error', fail, { once: true })
  })
  const pending = new Map()
  let id = 0
  browserCommand = (method, params = {}, sessionId) => new Promise((ok, fail) => {
    const message = { id: ++id, method, params, sessionId }
    const timeout = setTimeout(() => {
      pending.delete(message.id)
      fail(Error('CDP timeout: ' + method))
    }, 60_000)
    pending.set(message.id, response => {
      clearTimeout(timeout)
      if (response.error) fail(Error(response.error.message))
      else ok(response.result)
    })
    socket.send(JSON.stringify(message))
  })
  socket.addEventListener('message', ({ data }) => {
    const message = JSON.parse(data)
    if (message.id) {
      pending.get(message.id)?.(message)
      pending.delete(message.id)
    } else if (message.method === 'Target.attachedToTarget') {
      if (message.params.targetInfo.type === 'worker') {
        const worker = message.params.sessionId
        void browserCommand('Runtime.enable', {}, worker).catch(() => {})
        void browserCommand('Log.enable', {}, worker).catch(() => {})
      }
    } else if (['Runtime.consoleAPICalled', 'Runtime.exceptionThrown', 'Log.entryAdded', 'Inspector.targetCrashed'].includes(message.method)) {
      evidence.events.push(message)
    }
  })
  const { targetId } = await browserCommand('Target.createTarget', { url: 'about:blank' })
  const { sessionId } = await browserCommand('Target.attachToTarget', { targetId, flatten: true })
  const send = (method, params) => browserCommand(method, params, sessionId)
  await Promise.all(['Page', 'Runtime', 'Log'].map(domain => send(domain + '.enable')))
  await send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true })
  await send('Page.addScriptToEvaluateOnNewDocument', { source: '(' + instrument.toString() + ')()' })
  const size = (width, height) => send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false })
  await size(1280, 800)
  const evaluate = async (fn, ...args) => {
    const result = await send('Runtime.evaluate', { expression: '(' + fn.toString() + ')(...' + JSON.stringify(args) + ')',
      returnByValue: true, awaitPromise: true })
    if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text)
    return result.result.value
  }
  const wait = (fn, label, timeout, ...args) => until(() => evaluate((source, args) =>
    Boolean(eval('(' + source + ')')(...args)), fn.toString(), args), label, timeout)
  const click = selector => evaluate(selector => document.querySelector(selector)?.click(), selector)
  const set = (selector, value) => evaluate((selector, value) => {
    const control = document.querySelector(selector)
    if (!control) throw Error('Missing ' + selector)
    control.value = value
    control.dispatchEvent(new Event('change', { bubbles: true }))
  }, selector, value)
  const activate = async tab => {
    await click('#tab-' + tab)
    await wait(tab => document.querySelector('#panel-' + tab + ' canvas'), tab + ' canvas', 20_000, tab)
    await sleep(350)
  }
  const capture = async (name, crop = true) => {
    const clip = crop ? await evaluate(() => {
      const { x, y, width, height } = document.querySelector('.viewport-field-3d canvas').getBoundingClientRect()
      return { x: x + scrollX, y: y + scrollY, width, height, scale: 1 }
    }) : undefined
    const { data } = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: crop, clip })
    await writeFile(join(out, 'phase16_qa_' + name + '.png'), Buffer.from(data, 'base64'))
    console.log('Captured', name)
  }
  const telemetry = () => evaluate(() => ({
    ...__qa, contexts: __qa.contexts.map(gl => ({ error: gl.getError(), lost: gl.isContextLost() })),
    memory: performance.memory && {
      usedJSHeapSize: performance.memory.usedJSHeapSize, totalJSHeapSize: performance.memory.totalJSHeapSize,
      jsHeapSizeLimit: performance.memory.jsHeapSizeLimit,
    }, canvas: { ...document.querySelector('[role=tabpanel]:not([hidden]) .viewport-field-3d canvas')?.dataset },
    status: document.querySelector('[role=tabpanel]:not([hidden]) main .status')?.textContent,
    hud: document.querySelector('[role=tabpanel]:not([hidden]) .perf-hud-3d')?.innerText,
  }))
  const save = () => writeFile(join(out, 'phase16_qa_e2e_' + runName + '.json'), JSON.stringify(evidence, null, 2))
  const goto = async base => {
    await send('Page.navigate', { url: origin + base })
    await wait(base => location.pathname === base && Boolean(document.querySelector('#tab-planar')), 'app at ' + base, 20_000, base)
  }
  const language = value => evaluate(value => [...document.querySelectorAll('button')]
    .find(button => button.textContent.trim() === value)?.click(), value)
  const setup = async (preset, tier) => {
    await activate('implicit')
    await language('EN')
    await evaluate(() => [...document.querySelectorAll('.implicit-style-3d button')]
      .find(button => button.textContent.includes('Skeletal Bionic')).click())
    await set('#implicit-preset-3d', preset)
    await set('#implicit-quality-3d', String(tier))
    await set('#implicit-render-quality-3d', 'auto')
    await wait(() => !document.querySelector('button.play').disabled, preset + ' Play enabled', 30_000)
  }
  const run = async (base, preset, tier, limit, shots) => {
    await goto(base)
    await setup(preset, tier)
    const entry = { base, preset, tier }
    evidence.runs.push(entry)
    const start = Date.now()
    await click('button.play')
    try {
      await wait(() => __qa.frames.some(frame => frame.done) || document.querySelector('#panel-implicit .status-error'),
        preset + ' completion', limit)
    } catch (error) {
      entry.error = error.message
      await evaluate(() => document.querySelectorAll('.transport button')[1]?.click())
    }
    entry.wallMs = Date.now() - start
    await wait(() => document.querySelector('.perf-final') || document.querySelector('.status-error'), 'final-quality SDF', 45_000)
      .catch(error => { entry.fieldError = error.message })
    entry.telemetry = await telemetry()
    console.log('Solve', preset, tier, entry.wallMs, entry.telemetry.frames.at(-1), entry.telemetry.errors)
    await save()
    if (!shots.length || !entry.telemetry.frames.length) return
    const orbit = async index => {
      await evaluate(index => document.querySelectorAll('.view-presets-3d button')[index - 1]?.click(), index)
      await sleep(550)
    }
    await evaluate(() => {
      for (const control of document.querySelectorAll('.overlay-controls input:checked')) control.click()
    })
    await set('#implicit-render-quality-3d', 'studio')
    await size(1920, 1080)
    for (const [name, view, finish] of shots) {
      await set('#implicit-finish-3d', finish)
      await orbit(view)
      await capture(name)
    }
    await size(1280, 800)
    if (preset === 'droneFrame') {
      await set('#implicit-finish-3d', 'blastedTitanium')
      await set('#implicit-render-quality-3d', 'draft')
      await orbit(1)
      entry.draft = (await telemetry()).canvas
      await set('#implicit-render-quality-3d', 'auto')
      await orbit(1)
      await language('RU')
      await evaluate(() => window.scrollTo(0, 0))
      await capture('ui_1280x800_ru', false)
      await language('EN')
    }
    entry.afterShots = await telemetry()
  }
  const presets = [
    ['droneFrame', [['drone_iso', 1, 'blastedTitanium'], ['drone_top', 3, 'titanium'], ['drone_side', 4, 'titanium']]],
    ['aeroBracket', [['aero_iso', 1, 'blastedTitanium'], ['aero_front', 2, 'blastedTitanium'], ['aero_stress', 1, 'stress']]],
    ['suspensionUpright', [['upright_iso', 1, 'titanium'], ['upright_front', 2, 'titanium']]],
  ]
  const dictionaryKeys = new Set((await readFile('src/i18n/dictionaries.ts', 'utf8'))
    .matchAll(/^ {2}(\w+): (\[.*\]),?\r?$/gm)
    .filter(([, key, labels]) => !labels.includes(JSON.stringify(key)))
    .map(([, key]) => key))
  if (['all', 'smoke'].includes(runName)) for (const base of ['/', subpath]) {
    await goto(base)
    const entry = { base, languages: [], cases: [] }
    evidence.smoke.push(entry)
    for (const lang of ['EN', 'DE', 'RU']) {
      await language(lang)
      for (const tab of ['planar', 'fem', 'implicit']) {
        await activate(tab)
        if (tab === 'implicit') await evaluate(() => document.querySelectorAll('.implicit-style-3d button')[0]?.click())
        const inspection = await evaluate((language, tab) => {
          const panel = document.querySelector('#panel-' + tab)
          const options = id => [...(document.querySelector(id)?.options ?? [])].map(o => [o.value, o.textContent, o.disabled])
          return { language, tab, title: document.querySelector('#tab-' + tab).textContent, documentLanguage: document.documentElement.lang,
            viewport: [innerWidth, innerHeight, document.documentElement.scrollWidth],
            visibleNotice: [...panel.querySelectorAll('[role=alert]')].map(e => e.textContent),
            controls: [...panel.querySelectorAll('label, button, option')].map(e => e.textContent.trim()),
            finish: options('#implicit-finish-3d'), renderQuality: options('#implicit-render-quality-3d'),
            quality: options('#implicit-quality-3d'), branching: !!document.querySelector('#implicit-bone-branching-3d-toggle') }
        }, lang, tab)
        inspection.rawKeys = inspection.controls.filter(label => dictionaryKeys.has(label))
        entry.languages.push(inspection)
      }
    }
    await language('EN')
    await click('#implicit-bone-branching-3d-toggle')
    entry.branchingEnabled = await evaluate(() => ({
      enabled: document.querySelector('#implicit-bone-branching-3d-toggle')?.checked,
      strength: document.querySelector('#implicit-bone-branching-3d-strength')?.value,
    }))
    await click('#implicit-bone-branching-3d-toggle')
    for (const [preset] of presets.slice(0, 2)) {
      await setup(preset, 1)
      const cases = () => evaluate(() => [...(document.querySelector('#panel-implicit .case-select-3d select')?.options ?? [])].map(o => o.value))
      const before = await cases()
      await click('#panel-implicit .boundary-actions-3d button:first-of-type')
      await sleep(500)
      const after = await cases()
      entry.cases.push({ preset, before, after })
    }
    entry.telemetry = await telemetry()
    await save()
  }
  if (runName === 'ui') {
    await goto(subpath)
    await setup('droneFrame', 1)
    await evaluate(() => document.querySelectorAll('.transport button')[2].click())
    await wait(() => __qa.frames.length > 0, 'single solved frame', 60_000)
    await wait(() => document.querySelector('.perf-final'), 'final-quality SDF', 60_000)
    await set('#implicit-render-quality-3d', 'draft')
    await wait(() => document.querySelector('.viewport-field-3d canvas')?.dataset.renderQuality === 'draft', 'draft frame')
    evidence.draft = (await telemetry()).canvas
    await set('#implicit-render-quality-3d', 'auto')
    const { x, y } = await evaluate(() => {
      const rect = document.querySelector('.viewport-field-3d canvas').getBoundingClientRect()
      return { x: Math.round(rect.left + rect.width / 2), y: Math.round(rect.top + rect.height / 2) }
    })
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', button: 'middle', buttons: 4, clickCount: 1, x, y })
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', buttons: 4, x: x + 24, y: y + 13 })
    await wait(() => document.querySelector('.viewport-field-3d canvas')?.dataset.renderQuality === 'draft', 'automatic orbit draft frame')
    evidence.orbitDraft = (await telemetry()).canvas
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', button: 'middle', buttons: 0, clickCount: 1, x: x + 24, y: y + 13 })
    await wait(() => document.querySelector('.viewport-field-3d canvas')?.dataset.renderQuality === 'studio', 'idle Studio frame')
    await language('RU')
    await capture('ui_1280x800_ru', false)
    evidence.ui = await telemetry()
  }
  if (runName === 'all' || runName === 'balanced') {
    for (const [index, [preset, shots]] of presets.entries()) {
      try { await run(index === 1 ? '/' : subpath, preset, 1, 295_000, shots) }
      catch (error) { evidence.events.push({ preset, error: error.stack }) }
      await save()
    }
  }
  if (runName === 'high') for (const [preset] of presets.slice(0, 2)) {
    try { await run(subpath, preset, 2, 180_000, []) }
    catch (error) { evidence.events.push({ preset, error: error.stack }) }
    await save()
  }
  if (runName === 'fem' || runName === 'all') {
    await goto('/')
    await activate('fem')
    await language('EN')
    await set('#preset-3d', 'droneFrame')
    await set('#resolution-3d', '1')
    await wait(() => !document.querySelector('button.play').disabled, 'FEM Play enabled')
    await click('button.play')
    await wait(() => __qa.frames.length >= 12 || __qa.errors.length, 'FEM optimization frames', 100_000)
    await evaluate(() => [...document.querySelectorAll('.transport button')][1].click())
    await click('.viewport-tools-3d [aria-label] button:nth-of-type(2)')
    await evaluate(() => [...document.querySelectorAll('.viewport-3d button')].find(button => /smooth CAD/i.test(button.textContent))?.click())
    await wait(() => __qa.surfaces.some(surface => surface.smoothNormals), 'FEM Smooth CAD output', 40_000)
    await capture('fem_drone')
    evidence.fem = await telemetry()
  }
} catch (error) {
  evidence.error = error.stack
  console.error(error)
  process.exitCode = 1
} finally {
  if (browserCommand && socket?.readyState === WebSocket.OPEN) {
    void browserCommand('Browser.close').catch(() => {})
    await Promise.race([new Promise(done => chrome.once('exit', done)), sleep(3000)])
  }
  if (chrome.exitCode === null) chrome.kill()
  socket?.close()
  await new Promise(done => server.close(done))
  await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }).catch(error => { evidence.cleanup = error.message })
  await writeFile(join(out, 'phase16_qa_e2e_' + runName + '.json'), JSON.stringify(evidence, null, 2))
  process.exit(process.exitCode ?? 0)
}
