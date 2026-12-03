import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createServer } from 'node:http'
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { extname, join, resolve, sep } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'

// Run npm run build before invoking this script. Pass the configured base path for a subpath build.
const out = await mkdtemp(join(tmpdir(), 'topostudio-phase18-3-'))
const profile = await mkdtemp(join(tmpdir(), 'topostudio-chrome-'))
const root = resolve('dist')
const base = process.argv[2] ?? '/'
const mime = { '.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.wasm': 'application/wasm' }
const server = createServer(async (req, res) => {
  try {
    const request = new URL(req.url, 'http://localhost').pathname
    assert(request.startsWith(base))
    const path = resolve(root, request.slice(base.length) || 'index.html')
    assert(path.startsWith(root + sep))
    const bytes = await readFile(path)
    res.writeHead(200, { 'Content-Type': mime[extname(path)] ?? 'application/octet-stream' }).end(bytes)
  } catch { res.writeHead(404).end() }
})
await new Promise(ready => server.listen(0, '127.0.0.1', ready))
const url = 'http://127.0.0.1:' + server.address().port + base
const chrome = spawn(process.env.CHROME_PATH ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
  '--headless', '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--no-sandbox',
  '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--remote-debugging-port=0',
  '--user-data-dir=' + profile, '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
], { windowsHide: true, stdio: 'ignore' })
let socket, command
const summary = { out, pdfs: [], screenshots: [], errors: [] }
async function until(check, label, timeout = 30_000) {
  const end = Date.now() + timeout
  while (Date.now() < end) {
    const value = await check()
    if (value) return value
    await sleep(175)
  }
  throw new Error('Timed out waiting for ' + label)
}

function instrument() {
  const qa = window.__qa = { frames: [], errors: [], verified: [], restored: [], restores: [], pngs: [] }
  const WorkerBase = window.Worker
  window.Worker = class extends WorkerBase {
    constructor(url, options) {
      super(url, options)
      this.addEventListener('message', ({ data }) => {
        if (data.type === 'frame') {
          const { iteration, volFrac, compliance, done } = data.snapshot
          qa.frames.push({ iteration, volFrac, compliance, done })
        }
        if (data.type === 'verified') qa.verified.push(data.result.mass)
        if (data.type === 'surface' && data.surface.triangles.length) qa.surfaceReady = true
        if (data.type === 'restored') qa.restored.push(data.requestId)
        if (data.type === 'error') qa.errors.push(data.issue)
      })
    }
    postMessage(data, transfer) {
      if (data.type === 'restore') qa.restores.push({ iteration: data.frame.iteration, done: data.frame.done })
      super.postMessage(data, transfer)
    }
  }
  const capture = HTMLCanvasElement.prototype.toDataURL
  HTMLCanvasElement.prototype.toDataURL = function (format, ...args) {
    const result = capture.call(this, format, ...args)
    if (format === 'image/png' && this.isConnected) qa.pngs.push(result)
    return result
  }
}

try {
  const port = await until(async () => (await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '')).trim(), 'CDP')
  const [number, path] = port.split(/\r?\n/)
  socket = new WebSocket('ws://127.0.0.1:' + number + path)
  await new Promise((ok, fail) => {
    socket.addEventListener('open', ok, { once: true })
    socket.addEventListener('error', fail, { once: true })
  })
  const pending = new Map()
  let id = 0
  command = (method, params = {}, sessionId) => new Promise((ok, fail) => {
    const message = { id: ++id, method, params, sessionId }
    const timer = setTimeout(() => { pending.delete(message.id); fail(new Error('CDP timeout: ' + method)) }, 40_000)
    pending.set(message.id, response => {
      clearTimeout(timer)
      response.error ? fail(new Error(response.error.message)) : ok(response.result)
    })
    socket.send(JSON.stringify(message))
  })
  socket.addEventListener('message', ({ data }) => {
    const message = JSON.parse(data)
    if (message.id) {
      pending.get(message.id)?.(message)
      pending.delete(message.id)
    } else if (message.method === 'Runtime.exceptionThrown') {
      summary.errors.push(message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text)
    }
  })
  await command('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: out })
  const { targetId } = await command('Target.createTarget', { url: 'about:blank' })
  const { sessionId } = await command('Target.attachToTarget', { targetId, flatten: true })
  const send = (method, params) => command(method, params, sessionId)
  await Promise.all(['Page', 'Runtime', 'DOM'].map(domain => send(domain + '.enable')))
  await send('Page.addScriptToEvaluateOnNewDocument', { source: '(' + instrument.toString() + ')()' })
  await send('Emulation.setDeviceMetricsOverride', { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false })
  const evaluate = async (fn, ...args) => {
    const result = await send('Runtime.evaluate', { expression: '(' + fn.toString() + ')(...' + JSON.stringify(args) + ')',
      returnByValue: true, awaitPromise: true })
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description ?? result.exceptionDetails.text)
    return result.result.value
  }
  const wait = (fn, label, timeout) => until(() => evaluate(fn), label, timeout)
  const click = selector => evaluate(selector => {
    const control = document.querySelector(selector)
    if (!control || control.disabled) throw new Error('Unavailable control ' + selector)
    control.click()
  }, selector)
  const set = (selector, value) => evaluate((selector, value) => {
    const control = document.querySelector(selector)
    if (control.type === 'range') {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(control, value)
      control.dispatchEvent(new Event('input', { bubbles: true }))
    } else {
      control.value = value
      control.dispatchEvent(new Event('change', { bubbles: true }))
    }
  }, selector, value)
  const enablePlay = () => wait(() => !!document.querySelector('button.play:not(:disabled)'), 'Play enabled')
  async function activate(tab) {
    await click('#tab-' + tab)
    await wait(() => !!document.querySelector('[role=tabpanel]:not([hidden]) .project-button-3d'), '3D workbench')
  }
  async function file(suffix, exclude = []) {
    const name = await until(async () => (await readdir(out)).find(name => name.endsWith(suffix) && !exclude.includes(name)), suffix, 60_000)
    return join(out, name)
  }
  async function pdf(tab, exclude = []) {
    const capturesBefore = await evaluate(() => __qa.pngs.length)
    await click('#panel-' + tab + ' .project-button-3d[aria-busy]')
    await wait(() => !document.querySelector('[role=tabpanel]:not([hidden]) .project-button-3d[aria-busy=true]'), 'report completion', 60_000)
    const alert = await evaluate(() => [...document.querySelectorAll('[role=tabpanel]:not([hidden]) [role=alert]')]
      .map(el => el.textContent).find(text => text.includes('report could not be generated')))
    assert.equal(alert, undefined)
    const path = await file('.pdf', exclude)
    const bytes = await readFile(path)
    const raw = bytes.toString('latin1')
    assert(raw.startsWith('%PDF-1.4\n') && raw.endsWith('%%EOF\n'))
    const pages = Number(raw.match(/\/Type \/Pages \/Count (\d+)/)?.[1])
    assert(pages >= 2 && bytes.length > 50_000, 'Report has A4 pages and render content')
    const blank = await evaluate(async from => {
      const results = []
      for (const url of __qa.pngs.slice(from)) {
        const image = new Image()
        image.src = url
        await image.decode()
        const canvas = document.createElement('canvas')
        canvas.width = canvas.height = 96
        const ctx = canvas.getContext('2d')
        ctx.drawImage(image, 0, 0, 96, 96)
        const pixels = ctx.getImageData(0, 0, 96, 96).data
        const colors = new Set()
        for (let i = 0; i < pixels.length; i += 44) if (pixels[i + 3]) colors.add(pixels.slice(i, i + 4).join(','))
        results.push(colors.size < 2)
      }
      return results
    }, capturesBefore)
    const outcome = { tab, path, pages, bytes: bytes.length, blank }
    summary.pdfs.push(outcome)
    assert.equal(blank[0], false, 'Primary viewport capture is non-blank')
    if (tab === 'implicit') assert.equal(blank.at(-1), false, 'Cutaway capture is non-blank')
    console.log(JSON.stringify(outcome))
    return path
  }

  await send('Page.navigate', { url })
  await wait(() => !!document.querySelector('#tab-planar'), 'app')
  await activate('fem')
  await set('#resolution-3d', '0')
  await set('#maxIter-3d', '16')
  await enablePlay()
  await click('button.play')
  await wait(() => __qa.frames.some(frame => frame.done), 'Fast cantilever completion', 100_000)
  const before = await evaluate(() => ({ frame: __qa.frames.at(-1), telemetry: [...document.querySelectorAll('#panel-fem .telemetry dd')].filter(cell => !cell.textContent.endsWith('ms')).map(cell => cell.textContent) }))
  await click('#panel-fem .verify-button-3d')
  await wait(() => __qa.verified.length || __qa.errors.length, 'Re-FEA', 90_000)
  const verified = await evaluate(() => ({ verified: __qa.verified, errors: __qa.errors }))
  assert.equal(verified.verified.length, 1, JSON.stringify(verified))
  await click('#panel-fem .project-button-3d')
  const projectPath = await file('.topostudio.json')
  const project = JSON.parse(await readFile(projectPath, 'utf8'))
  assert.equal(project.solved.frame.iteration, before.frame.iteration)
  assert(project.solved.verification)
  await wait(() => __qa.surfaceReady, 'FEM CAD surface', 60_000)
  const femPdf = await pdf('fem')
  // Let the verification-triggered autosave settle before reloading.
  await sleep(1800)
  await send('Page.reload', {})
  await wait(() => !!document.querySelector('.recovery-banner-3d'), 'recovery banner')
  async function screenshots(tab) {
    for (const lang of ['EN', 'DE', 'RU']) {
      await evaluate(lang => [...document.querySelectorAll('.language-switcher button')].find(btn => btn.textContent === lang).click(), lang)
      await sleep(220)
      const violations = await evaluate(() => [...document.querySelectorAll(
        '.app-header, .result-header, .result-actions, .project-actions-3d, .recovery-banner-3d, .project-button-3d',
      )].filter(el => el.clientWidth && el.scrollWidth > el.clientWidth)
        .map(el => [el.className, el.scrollWidth, el.clientWidth]))
      const header = await evaluate(() => {
        const banner = document.querySelector('.recovery-banner-3d')
        const header = document.querySelector('.app-header')
        const rect = header.getBoundingClientRect()
        const bannerIsFollowingRow = header.nextElementSibling === banner && banner.getBoundingClientRect().top === rect.bottom
        const languageY = header.querySelector('.language-switcher').getBoundingClientRect().y
        banner.style.display = 'none'
        const withoutBanner = header.getBoundingClientRect().height
        banner.style.removeProperty('display')
        return { withBanner: rect.height, withoutBanner, bannerIsFollowingRow, languageY }
      })
      const path = join(out, tab + '-' + lang + '.png')
      const image = await send('Page.captureScreenshot', { format: 'png' })
      await writeFile(path, Buffer.from(image.data, 'base64'))
      summary.screenshots.push({ tab, lang, path, violations, header })
      assert.deepEqual(violations, [], tab + ' ' + lang)
      assert.equal(header.withBanner, header.withoutBanner, 'Recovery banner does not change the header height')
      assert(header.bannerIsFollowingRow, 'Recovery banner follows the header in its own row')
    }
    await evaluate(() => document.querySelector('.language-switcher button').click())
  }
  await activate('fem')
  await screenshots('fem')
  await activate('implicit')
  await screenshots('implicit')
  await click('.recovery-banner-3d button')
  await wait(() => __qa.restored.length === 1 && document.querySelector('button.play').disabled &&
    !document.querySelector('#panel-fem .verify-button-3d').disabled, 'recovered actions')
  const after = await evaluate(() => ({ iteration: __qa.restores[0].iteration, frames: __qa.frames.length,
    telemetry: [...document.querySelectorAll('#panel-fem .telemetry dd')].filter(cell => !cell.textContent.endsWith('ms')).map(cell => cell.textContent) }))
  assert.equal(after.iteration, before.frame.iteration)
  assert.equal(after.frames, 0)
  assert.deepEqual(after.telemetry, before.telemetry)
  summary.recovery = { before: before.frame.iteration, after: after.iteration, newFrames: after.frames, metricsEqual: true }
  const { root: documentRoot } = await send('DOM.getDocument', {})
  const { nodeId } = await send('DOM.querySelector', { nodeId: documentRoot.nodeId, selector: '#panel-fem .project-file-3d' })
  await send('DOM.setFileInputFiles', { nodeId, files: [projectPath] })
  await wait(() => __qa.restored.length === 2, 'file restore')
  summary.file = { path: projectPath, iteration: project.solved.frame.iteration }
  await activate('implicit')
  await evaluate(() => [...document.querySelectorAll('.implicit-style-3d button')].find(btn => /Shell \+ TPMS/.test(btn.textContent)).click())
  await set('#implicit-quality-3d', '0')
  await enablePlay()
  await click('button.play')
  await wait(() => __qa.frames.some(frame => frame.done) || __qa.errors.length, 'Shell + TPMS completion', 240_000)
  assert(await evaluate(() => __qa.frames.some(frame => frame.done)), JSON.stringify(await evaluate(() => __qa.errors)))
  await wait(() => !!document.querySelector('#panel-implicit .perf-final'), 'final implicit field', 75_000)
  const viewState = () => evaluate(() => ({ finish: document.querySelector('#implicit-finish-3d').value,
    sections: [...document.querySelectorAll('#panel-implicit .section-planes-3d input')].map(input => input.value),
    cutaway: document.querySelector('.section-cutaway-3d').getAttribute('aria-pressed') }))
  const prior = await viewState()
  assert.equal(prior.sections.length, 3)
  await pdf('implicit', [femPdf.split(sep).at(-1)])
  assert.deepEqual(await viewState(), prior)
  summary.implicitViewUnchanged = prior
  assert.deepEqual(summary.errors, [])
} catch (error) {
  summary.failure = String(error.stack)
  console.error(error)
  process.exitCode = 1
} finally {
  if (command && socket?.readyState === WebSocket.OPEN) {
    void command('Browser.close').catch(() => {})
    await Promise.race([new Promise(done => chrome.once('exit', done)), sleep(3000)])
  }
  if (chrome.exitCode === null) chrome.kill()
  socket?.close()
  server.closeAllConnections()
  await new Promise(done => server.close(done))
  await rm(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 })
  await writeFile(join(out, 'summary.json'), JSON.stringify(summary, null, 2))
  console.log(JSON.stringify(summary, null, 2))
}
