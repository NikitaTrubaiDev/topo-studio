import { lazy, Suspense, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { ConvergenceChart, type Sample } from './components/ConvergenceChart'
import { Controls } from './components/Controls'
import { Engineering } from './components/Engineering'
import { LanguageContext, LengthUnitContext, useTranslation } from './i18n'
import { dictionaries, languages, type Language } from './i18n/dictionaries'
import { Viewport, type ViewMode } from './components/Viewport'
import { LoadCases } from './components/LoadCases'
import { Tooltip } from './components/Tooltip'
import { download, ExportDialog, type ContourSettings } from './components/ExportDialog'
import { extractContours } from './solver/contour'
import { initialPhysicalDensity } from './solver/density'
import { addLoadCase, attachmentError, hasFreeLoad, loadCaseIndex, recordDesign, redoDesign, replaceLoadCase, supportError, undoDesign, type Design, type DesignHistory } from './solver/design'
import { defaultParams, makePreset, materials, printableBellcrankPivot } from './solver/presets'
import { getDiagnostic, type Diagnostic } from './solver/diagnostics'
import { loadProject, projectGrid, resolutions, saveProject, type Settings } from './solver/project'
import { DrawingBudgetError, maxDrawingFileBytes } from './solver/drawingLimits'
import { lengthUnits, type LengthUnit } from './solver/lengthUnits'
import { importDrawing2D, rasterizeDrawing2D } from './solver/import2d'
import { ManufacturingDensity } from './solver/manufacturing'
import type { TimedSnapshot, WorkerCommand, WorkerEvent } from './workers/protocol'

import type { openAutosave3D, StoredSession3D } from './project/autosave3d'
import type { Project3D } from './project/project3d'

const initialHistory: DesignHistory = { past: [], future: [] }

function preserveDrawingVoid(design: Design, drawingMask?: Uint8Array): Design {
  if (!drawingMask) return design
  const solid = design.passive?.solid?.map((bit, e) => drawingMask[e] ? 0 : bit)
  const voidMask = drawingMask.map((bit, e) => bit || design.passive?.void?.[e] || 0)
  return { ...design, passive: { solid, void: voidMask } }
}

type RunState = 'ready' | 'running' | 'pausing' | 'paused' | 'stepping' | 'complete' | 'error'

const initialSettings: Settings = {
  preset: 'mbb', resolution: '48 × 16', material: 'steel', widthMm: 120, thicknessMm: 10, params: defaultParams,
}
const languageKey = 'topostudio-language'
const lengthUnitKey = 'topostudio-length-unit'
const Workbench3D = lazy(() => import('./components/Workbench3D'))
const ImplicitWorkbench3D = lazy(() => import('./components/ImplicitWorkbench3D'))
const workbenchTabs = [
  ['planar', 'tab2d', 'app', 'hint3dMode2d'],
  ['fem', 'tabFem3d', 'app3d', 'hint3dMode3d'],
  ['implicit', 'tabImplicit3d', 'appImplicit3d', 'hint3dModeImplicit'],
] as const
type WorkbenchTab = typeof workbenchTabs[number][0]

export type WorkbenchProps = {
  active: boolean
  header: (transport: ReactNode) => ReactNode
  solverBlocked?: boolean
  onSolverBusyChange?: (busy: boolean) => void
  projectRequest?: { id: number; project: Project3D }
  onProjectConsumed?: (id: number) => void
  openProject?: (project: Project3D) => void
  autosave?: boolean
}

export default function App() {
  const [tab, setTab] = useState<WorkbenchTab>('planar')
  const [projectRequest, setProjectRequest] = useState<WorkbenchProps['projectRequest']>()
  const nextProject = useRef(0)
  const [recovery, setRecovery] = useState<StoredSession3D>()
  const [recoveryReady, setRecoveryReady] = useState(false)
  const recoveryStore = useRef<ReturnType<typeof openAutosave3D> | undefined>(undefined)
  const projectTab = (project: Project3D) => project.mode === 'fem3d' ? 'fem' : 'implicit'
  function openProject(project: Project3D) {
    setProjectRequest({ id: ++nextProject.current, project })
    setTab(projectTab(project))
  }
  useEffect(() => {
    let alive = true
    void import('./project/autosave3d').then(({ openAutosave3D: open }) => {
      if (!alive) return
      const store = recoveryStore.current = open()
      return store.read()
    }).then(session => {
      if (alive) {
        setRecovery(session)
        setRecoveryReady(true)
      }
    })
    return () => { alive = false }
  }, [])
  const [visited, setVisited] = useState<WorkbenchTab[]>(['planar'])
  const [solverOwner, setSolverOwner] = useState<WorkbenchTab>()
  const [transportSlot, setTransportSlot] = useState<HTMLDivElement | null>(null)
  const busyHandlers = useMemo(() => {
    const track = (mode: WorkbenchTab) => (busy: boolean) =>
      setSolverOwner(owner => busy ? mode : owner === mode ? undefined : owner)
    return { planar: track('planar'), fem: track('fem'), implicit: track('implicit') }
  }, [])
  const solverBlocked = solverOwner !== undefined && solverOwner !== tab
  const description = workbenchTabs.find(([mode]) => mode === tab)![2]
  const [language, setLanguage] = useState<Language>(() => {
    try {
      const saved = localStorage.getItem(languageKey)
      return languages.find(value => value === saved) ?? 'en'
    } catch {
      return 'en'
    }
  })
  const [lengthUnit, setLengthUnit] = useState<LengthUnit>(() => {
    try {
      const saved = localStorage.getItem(lengthUnitKey)
      return lengthUnits.find(value => value === saved) ?? 'mm'
    } catch { return 'mm' }
  })
  useEffect(() => {
    try { localStorage.setItem(lengthUnitKey, lengthUnit) } catch { /* Storage may be disabled. */ }
  }, [lengthUnit])
  useEffect(() => {
    document.documentElement.lang = language
    document.title = `TopoStudio · ${dictionaries[language][description]}`
    try { localStorage.setItem(languageKey, language) } catch { /* Storage may be disabled. */ }
  }, [language, description])
  useEffect(() => {
    if (!solverBlocked && !visited.includes(tab)) setVisited(modes => [...modes, tab])
  }, [solverBlocked, tab, visited])

  const workbenches = { planar: Workbench, fem: Workbench3D, implicit: ImplicitWorkbench3D }
  return <LanguageContext.Provider value={language}><LengthUnitContext.Provider value={lengthUnit}>
    <WorkbenchHeader tab={tab} setTab={setTab} description={description} language={language} setLanguage={setLanguage}
      lengthUnit={lengthUnit} setLengthUnit={setLengthUnit} transport={<div className="transport-slot" ref={setTransportSlot} />} />
    {recovery && <div className="recovery-banner-3d" role="status">
      <span>{dictionaries[language].restoreSession3d} · {dictionaries[language][recovery.mode === 'fem3d' ? 'tabFem3d' : 'tabImplicit3d']}
        {' · '}{recovery.project.model.kind === 'preset' ? dictionaries[language][recovery.project.model.preset] : recovery.title}
        {' · '}{new Intl.DateTimeFormat(language, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(recovery.savedAt))}</span>
      <button type="button" className="tool-button" onClick={() => { openProject(recovery.project); setRecovery(undefined) }}>
        {dictionaries[language].restoreAction3d}</button>
      <button type="button" className="tool-button" onClick={() => {
        setRecovery(undefined)
        setRecoveryReady(false)
        void recoveryStore.current?.clear().finally(() => setRecoveryReady(true))
      }}>{dictionaries[language].dismissAction3d}</button>
    </div>}
    {workbenchTabs.map(([mode]) => {
      const Pane = workbenches[mode]
      const selected = mode === tab
      return <div key={mode} hidden={!selected} role="tabpanel" id={`panel-${mode}`} aria-labelledby={`tab-${mode}`}>
        {selected && solverBlocked && <p className="workbench-switch-note" role="status">{dictionaries[language].waitingForWorkbench}</p>}
        {visited.includes(mode) && <div inert={selected && solverBlocked}>
          <Suspense>
            <Pane active={selected && !solverBlocked} solverBlocked={!selected || solverBlocked} onSolverBusyChange={busyHandlers[mode]}
              projectRequest={selected && projectRequest && projectTab(projectRequest.project) === mode ? projectRequest : undefined}
              onProjectConsumed={id => setProjectRequest(current => current?.id === id ? undefined : current)}
              openProject={openProject} autosave={recoveryReady && !recovery}
              header={transport => selected && transportSlot ? createPortal(transport, transportSlot) : null} />
          </Suspense>
        </div>}
      </div>
    })}
  </LengthUnitContext.Provider></LanguageContext.Provider>
}

function WorkbenchHeader({ tab, setTab, description, language, setLanguage, lengthUnit, setLengthUnit, transport }: {
  tab: WorkbenchTab
  setTab: (value: WorkbenchTab) => void
  description: typeof workbenchTabs[number][2]
  language: Language
  setLanguage: (value: Language) => void
  lengthUnit: LengthUnit
  setLengthUnit: (value: LengthUnit) => void
  transport?: ReactNode
}) {
  const { t } = useTranslation()
  return <header className="app-header">
    <div className="brand">
      <span className="brand-mark" aria-hidden="true">T</span>
      <div><h1>TopoStudio</h1><p>{t(description)}</p></div>
    </div>
    <div className="segmented mode-switcher" role="tablist" aria-label={t('workbenchMode')} onKeyDown={event => {
      const index = workbenchTabs.findIndex(([mode]) => mode === tab)
      const last = workbenchTabs.length - 1
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? last
        : event.key === 'ArrowLeft' ? (index + last) % (last + 1)
        : event.key === 'ArrowRight' ? (index + 1) % (last + 1) : undefined
      if (next === undefined) return
      event.preventDefault()
      const mode = workbenchTabs[next][0]
      setTab(mode)
      event.currentTarget.querySelector<HTMLButtonElement>(`#tab-${mode}`)?.focus()
    }}>
      {workbenchTabs.map(([mode, label, , tip]) => <Tooltip key={mode} message={tip}>
        <button id={`tab-${mode}`} type="button" role="tab" aria-controls={`panel-${mode}`} aria-selected={tab === mode}
          tabIndex={tab === mode ? 0 : -1} onClick={() => setTab(mode)}>{t(label)}</button>
      </Tooltip>)}
    </div>
    {transport}
    <Tooltip message="tipLengthUnit">
      <select className="length-unit-switcher" aria-label={t('lengthUnit')} value={lengthUnit}
        onChange={event => setLengthUnit(event.target.value as LengthUnit)}>
        {lengthUnits.map(unit => <option key={unit} value={unit}>{t(unit)}</option>)}
      </select>
    </Tooltip>
    <div className="segmented language-switcher" role="group" aria-label={t('language')}>
      {languages.map(value => <button key={value} type="button" aria-pressed={language === value}
        onClick={() => setLanguage(value)}>{value.toUpperCase()}</button>)}
    </div>
  </header>
}

function Workbench({ active, header, solverBlocked, onSolverBusyChange }: WorkbenchProps) {
  const { t, diagnostic, number, significant, fixed } = useTranslation()
  const [projectError, setProjectError] = useState<Diagnostic>()
  const [projectRevision, setProjectRevision] = useState(0)
  const loadRequest = useRef(0)
  const projectFile = useRef<HTMLInputElement>(null)
  const [settings, setSettings] = useState(initialSettings)
  const drawingFile = useRef<HTMLInputElement>(null)
  const [drawingStatus, setDrawingStatus] = useState<'cadReading' | 'cadDrawingError' | 'cadDrawingBudget'>()
  const [runState, setRunState] = useState<RunState>('ready')
  const [frame, setFrame] = useState<TimedSnapshot>()
  const [samples, setSamples] = useState<Sample[]>([])
  const [error, setError] = useState<Diagnostic>()
  const [history, setHistory] = useState(initialHistory)
  // Preserve the requested case when it is absent from the current history entry.
  const [selectedCaseId, setSelectedCaseId] = useState<string>()
  const [mode, setMode] = useState<ViewMode>('density')
  const [setupVisible, setSetupVisible] = useState(true)
  const [exportOpen, setExportOpen] = useState(false)
  const [contour, setContour] = useState<ContourSettings>({ threshold: 0.5, smoothing: 3 })
  const workerRef = useRef<Worker | null>(null)
  const paintRequest = useRef<number | undefined>(undefined)
  const queued = useRef<TimedSnapshot | undefined>(undefined)
  const drawing = settings.drawing
  const drawingMask = useMemo(() => drawing ? rasterizeDrawing2D(drawing, resolutions[settings.resolution]).passiveVoid : undefined,
    [drawing, settings.resolution])
  const drawingFraction = useMemo(() => drawingMask
    ? drawingMask.reduce((total, bit) => total + Number(!bit), 0) / drawingMask.length : 1, [drawingMask])
  const presetProblem = useMemo(() => {
    const grid = projectGrid(settings), material = materials[settings.material]
    if (!drawing || !drawingMask) return makePreset(settings.preset, grid, settings.params, material)
    return { grid, material, params: { ...settings.params, symmetry: 'none' as const, volFrac: settings.params.volFrac * drawingFraction },
      supports: [], loadCases: [{ id: 'imported', name: drawing.name, generatedNumber: 1, forces: [] }], passive: { void: drawingMask } }
  }, [settings, drawing, drawingMask, drawingFraction])
  const design = history.present
  const problem = useMemo(() => ({ ...presetProblem, ...design }), [presetProblem, design])
  const activeCase = problem.loadCases[Math.max(0, loadCaseIndex(problem.loadCases, selectedCaseId))]
  const supportIssue = useMemo(() => supportError(problem.grid, problem.supports), [problem])
  const loadIssue = useMemo(() => !hasFreeLoad(problem), [problem])
  const showContours = mode === 'cad' || exportOpen
  const { grid, params, passive } = problem
  const preview = useMemo(() => {
    try {
      const manufacturing = new ManufacturingDensity({ grid, params, passive })
      const { density, diagnostic: volumeIssue } = manufacturing.initialState()
      return { density: Float32Array.from(density), passive: manufacturing.passive,
        volumeIssue, anchors: manufacturing.addedAnchors }
    } catch (cause) {
      const conflict = getDiagnostic(cause)
      if (conflict.code === 'amConflict') {
        const fallback = new ManufacturingDensity({ grid, params: { ...params, overhang: undefined }, passive })
        return { density: Float32Array.from(fallback.initialState().density),
          passive: fallback.passive, conflict, anchors: 0 }
      }
      const density = conflict.code === 'maskConflict'
        ? initialPhysicalDensity({ grid, params, passive }) : new Float32Array(grid.nelx * grid.nely)
      return { density, passive, conflict, anchors: 0 }
    }
  }, [grid, params, passive])
  const initialDensity = preview.density
  const attachmentIssue = useMemo(() => attachmentError(problem, preview.passive?.void), [problem, preview.passive])
  const constraint: Diagnostic | undefined = preview.conflict ?? attachmentIssue ?? supportIssue
    ?? (loadIssue ? { code: 'freeLoad' } : preview.volumeIssue)
  const printablePivot = useMemo(() => {
    if (settings.preset !== 'bellcrank' || preview.conflict?.code !== 'amConflict') return
    const passive = printableBellcrankPivot(problem, preview.conflict.params.cells)
    if (!passive || supportIssue || loadIssue) return
    try {
      const candidate = { ...problem, passive }
      const manufacturing = new ManufacturingDensity(candidate)
      if (!attachmentError(candidate, manufacturing.passive?.void) &&
          !manufacturing.initialState().diagnostic) return passive
    } catch {
      // A separate mask conflict can still block the corrected pivot.
    }
  }, [settings.preset, preview.conflict, problem, supportIssue, loadIssue])
  const density = frame?.density ?? initialDensity
  const loops = useMemo(() => showContours
    ? extractContours(density, grid, contour.threshold, contour.smoothing) : [],
  [showContours, density, grid, contour.threshold, contour.smoothing])

  useEffect(() => () => {
    workerRef.current?.terminate()
    workerRef.current = null
    if (paintRequest.current !== undefined) cancelAnimationFrame(paintRequest.current)
    paintRequest.current = undefined
    queued.current = undefined
  }, [])

  useEffect(() => {
    if (!active && runState === 'running') {
      workerRef.current?.postMessage({ type: 'pause' } satisfies WorkerCommand)
      setRunState('pausing')
    }
  }, [active, runState])

  const solverBusy = runState === 'running' || runState === 'pausing' || runState === 'stepping'
  useEffect(() => onSolverBusyChange?.(solverBusy), [onSolverBusyChange, solverBusy])

  function reset() {
    workerRef.current?.terminate()
    workerRef.current = null
    if (paintRequest.current !== undefined) cancelAnimationFrame(paintRequest.current)
    paintRequest.current = undefined
    queued.current = undefined
    setFrame(undefined)
    setSamples([])
    setError(undefined)
    setRunState('ready')
  }

  function changeSettings(value: Settings) {
    if (value.drawing && value.resolution !== settings.resolution) {
      try { rasterizeDrawing2D(value.drawing, resolutions[value.resolution]) }
      catch (error) {
        setDrawingStatus(error instanceof DrawingBudgetError ? 'cadDrawingBudget' : 'cadDrawingError')
        return
      }
    }
    loadRequest.current++
    setDrawingStatus(undefined)
    reset()
    const next = projectGrid(value)
    if (value.drawing !== drawing || value.preset !== settings.preset || value.resolution !== settings.resolution
      || next.nelx !== grid.nelx || next.nely !== grid.nely) {
      setHistory(initialHistory)
      setSelectedCaseId(undefined)
    }
    setSettings(value)
  }

  async function importProject(file: File) {
    const request = ++loadRequest.current
    setDrawingStatus(undefined)
    try {
      const loaded = loadProject(await file.text())
      if (request !== loadRequest.current) return
      const mask = loaded.settings.drawing && rasterizeDrawing2D(loaded.settings.drawing, resolutions[loaded.settings.resolution]).passiveVoid
      setDrawingStatus(undefined)
      reset()
      setSettings(loaded.settings)
      setProjectRevision(current => current + 1)
      setHistory({ ...initialHistory, present: preserveDrawingVoid(loaded.design, mask) })
      setSelectedCaseId(undefined)
      setMode('density')
      setProjectError(undefined)
    } catch (cause) {
      const issue = getDiagnostic(cause)
      if (request === loadRequest.current) setProjectError(issue.code === 'projectError' ? issue : { code: 'projectError', params: {} })
    }
  }

  async function importDrawing(file: File) {
    const request = ++loadRequest.current
    setDrawingStatus('cadReading')
    try {
      if (file.size > maxDrawingFileBytes) throw new DrawingBudgetError()
      const model = importDrawing2D(file.name, await file.text())
      if (request !== loadRequest.current) return
      rasterizeDrawing2D(model, resolutions[settings.resolution])
      changeSettings({ ...settings, drawing: { ...model, name: file.name }, widthMm: model.widthMm, heightMm: model.heightMm,
        params: { ...settings.params, symmetry: 'none', overhang: undefined } })
      setMode('density')
      setProjectRevision(current => current + 1)
      setProjectError(undefined)
    } catch (error) {
      if (request === loadRequest.current) setDrawingStatus(error instanceof DrawingBudgetError ? 'cadDrawingBudget' : 'cadDrawingError')
    }
  }

  function edit(next: Design) {
    reset()
    setHistory(current => recordDesign(current, presetProblem, preserveDrawingVoid(next, drawingMask)))
  }

  function undo() {
    if (!history.past.length) return
    reset()
    setHistory(current => undoDesign(current, presetProblem))
  }

  function redo() {
    if (!history.future.length) return
    reset()
    setHistory(current => redoDesign(current, presetProblem))
  }

  function send(type: 'start' | 'pause' | 'step') {
    if (type !== 'pause' && (constraint || solverBlocked)) return
    try {
      let worker = workerRef.current
      if (!worker) {
        const instance = new Worker(new URL('./workers/simpWorker.ts', import.meta.url), { type: 'module' })
        workerRef.current = instance
        instance.onmessage = ({ data }: MessageEvent<WorkerEvent>) => {
          if (workerRef.current !== instance) return
          switch (data.type) {
            case 'frame': {
              const { snapshot } = data
              const { iteration, compliance, volFrac, done } = snapshot
              setSamples(current => [...current, { iteration, compliance, volFrac: volFrac / drawingFraction }])
              queued.current = snapshot
              if (paintRequest.current === undefined) {
                paintRequest.current = requestAnimationFrame(() => {
                  setFrame(queued.current)
                  paintRequest.current = undefined
                })
              }
              setRunState(state => done ? 'complete' : state === 'stepping' ? 'paused' : state)
              break
            }
            case 'paused':
              setRunState(state => state === 'complete' || state === 'error' ? state : 'paused')
              break
            case 'done':
              setRunState('complete')
              break
            case 'error':
              setError(data.diagnostic)
              setRunState('error')
              break
          }
        }
        instance.onerror = () => {
          if (workerRef.current !== instance) return
          setError({ code: 'workerError' })
          setRunState('error')
        }
        instance.postMessage({ type: 'init', problem } satisfies WorkerCommand)
        worker = instance
      }
      setRunState(type === 'start' ? 'running' : type === 'pause' ? 'pausing' : 'stepping')
      worker.postMessage({ type } satisfies WorkerCommand)
    } catch (cause) {
      setError(getDiagnostic(cause))
      setRunState('error')
    }
  }

  const canRun = !solverBlocked && drawingStatus !== 'cadReading' && !constraint && (runState === 'ready' || runState === 'paused')
  const metrics = [
    { label: t('iteration'), tip: 'tipIteration', value: number(frame?.iteration), unit: '' },
    { label: t('compliance'), tip: 'tipCompliance', value: significant(frame?.compliance), unit: `${t('N')}·${t('mm')}` },
    { label: t('volume'), tip: 'tipVolume', value: fixed(frame && frame.volFrac * 100 / drawingFraction, 1), unit: '%' },
    { label: t('change'), tip: 'tipChange', value: fixed(frame?.change, 4), unit: '' },
    { label: t('time'), tip: 'tipTime', value: fixed(frame?.iterMs, 1), unit: t('ms') },
    { label: t('peakStress'), tip: 'tipPeakStress', value: significant(frame?.maxVonMises), unit: t('MPa') },
  ] as const
  const telemetry = params.heaviside
    ? [...metrics, { label: 'β', tip: 'tipHeaviside' as const, value: number(frame?.beta ?? 1), unit: '' }] : metrics

  return (
    <div className="antialiased">
      {header(<div className="transport" role="group" aria-label={t('playback')}>
          <button type="button" onClick={() => send('start')} disabled={!canRun} className="play"><span aria-hidden="true">▶</span> {t('play')}</button>
          <button type="button" onClick={() => send('pause')} disabled={runState !== 'running'}><span aria-hidden="true">Ⅱ</span> {t('pause')}</button>
          <button type="button" onClick={() => send('step')} disabled={!canRun}><span aria-hidden="true">▸│</span> {t('step')}</button>
          <button type="button" onClick={reset} disabled={solverBlocked || runState === 'ready'}><span aria-hidden="true">↺</span> {t('reset')}</button>
      </div>)}
      <main className={`workspace${setupVisible ? '' : ' workspace-expanded'}`}>
        <Controls settings={settings} setSettings={changeSettings} hidden={!setupVisible} drawingControls={<>
          <Tooltip message="tipImport2d"><button type="button" className="tool-button" onClick={() => drawingFile.current?.click()}>{t('import2d')}</button></Tooltip>
          <input ref={drawingFile} type="file" accept=".dxf,.svg" hidden onChange={event => {
            const file = event.currentTarget.files?.[0]
            if (file) void importDrawing(file)
            event.currentTarget.value = ''
          }} />
          {drawing && <>
            <p className="hint">{t('cadPlace2d')}</p>
            <Tooltip message="tipClearCad"><button type="button" className="tool-button" onClick={() =>
              changeSettings({ ...settings, drawing: undefined, widthMm: initialSettings.widthMm, heightMm: undefined })}>{t('clearCad')}</button></Tooltip>
          </>}
          {drawingStatus && <p className={drawingStatus === 'cadReading' ? 'hint' : 'error'}
            role={drawingStatus === 'cadReading' ? 'status' : 'alert'}>{t(drawingStatus)}</p>}
        </>}>
          <LoadCases grid={grid} cases={problem.loadCases} active={activeCase} onSelect={setSelectedCaseId}
            onChange={next => { if (next !== activeCase) edit(replaceLoadCase(problem, next)) }}
            onAdd={() => {
              const loadCases = addLoadCase(problem.loadCases)
              edit({ ...problem, loadCases })
              setSelectedCaseId(loadCases.at(-1)!.id)
            }}
            onRemove={() => {
              if (problem.loadCases.length === 1) return
              edit({ ...problem, loadCases: problem.loadCases.filter(load => load.id !== activeCase.id) })
            }}
            onRename={name => edit({
              ...problem, loadCases: problem.loadCases.map(load => load.id === activeCase.id ? { ...load, name, presetName: undefined, generatedNumber: undefined } : load),
            })} />
        </Controls>
        <div className="results">
          <div className="result-header">
            <h2>{drawing?.name ?? t(settings.preset)}</h2>
            <div className="action-row result-actions">
              <span className={`status status-${runState}`} role="status"><i />{t(runState)}</span>
              <button className="tool-button" type="button" aria-expanded={setupVisible} aria-controls="simulation-setup"
                onClick={() => setSetupVisible(value => !value)}>{t(setupVisible ? 'hideSetup' : 'showSetup')}</button>
              <button className="tool-button" type="button" disabled={!history.past.length} onClick={undo}>{t('undo')}</button>
              <button className="tool-button" type="button" disabled={!history.future.length} onClick={redo}>{t('redo')}</button>
              <button className="tool-button" type="button" onClick={() => {
                if (design) edit(presetProblem)
                else reset()
                setSelectedCaseId(undefined)
              }}>{t('presetReset')}</button>
              <button type="button" className="tool-button" onClick={() =>
                download(saveProject(settings, problem), 'json', 'application/json', 'topostudio-project')}>{t('save')}</button>
              <button type="button" className="tool-button" onClick={() => projectFile.current?.click()}>{t('load')}</button>
              <input ref={projectFile} type="file" accept=".json,application/json" hidden onChange={event => {
                const file = event.currentTarget.files?.[0]
                if (file) void importProject(file)
                event.currentTarget.value = ''
              }} />
              <button className="tool-button export-trigger" type="button" onClick={() => {
                setMode('cad')
                setExportOpen(true)
              }}>{t('export')}</button>
            </div>
          </div>
          {projectError && <p role="alert" className="error">{diagnostic(projectError)}</p>}
          {error && <p role="alert" className="error">{diagnostic(error)} {t('resetError')}</p>}
          {constraint && <div className="constraint-warning">
            <p role="alert">{diagnostic(constraint)}</p>
            {constraint.code === 'amConflict' && <div className="action-row">
              <button type="button" className="tool-button" onClick={() =>
                changeSettings({ ...settings, params: { ...settings.params, overhang: undefined } })}>{t('disableOverhang')}</button>
              {printablePivot && <button type="button" className="tool-button" title={t('teardropPivotHelp')} onClick={() =>
                edit({ ...problem, passive: printablePivot })}>{t('teardropPivot')}</button>}
            </div>}
            {attachmentIssue && constraint !== attachmentIssue && <p role="alert">{diagnostic(attachmentIssue)}</p>}
          </div>}
          {preview.anchors > 0 && <p className="anchor-status">{t('amAnchors')} · {number(preview.anchors)}</p>}
          <Viewport key={`${projectRevision}/${settings.preset}/${settings.resolution}`}
            problem={problem} frame={frame} initialDensity={initialDensity} loops={loops} threshold={contour.threshold}
            effectivePassive={preview.passive} attachmentIssue={attachmentIssue}
            blockedCells={preview.conflict?.code === 'amConflict' ? preview.conflict.params.cells : undefined}
            mode={mode} setMode={setMode} activeCase={activeCase} onChange={edit} />
          {exportOpen && <ExportDialog loops={loops} grid={problem.grid} settings={contour}
            setSettings={setContour} onClose={() => setExportOpen(false)} />}
          <section className="panel telemetry" aria-label={t('telemetry')}>
            <dl>{telemetry.map(({ label, tip, value, unit }) => (
              <div key={tip}><dt><Tooltip message={tip} info={label}>{label}</Tooltip></dt><dd>{value}{unit && <span>{unit}</span>}</dd></div>
            ))}</dl>
          </section>
          {!preview.conflict && <Engineering problem={problem} effectivePassive={preview.passive} density={density} frame={frame} />}
          <ConvergenceChart samples={samples} target={settings.params.volFrac} />
        </div>
      </main>
    </div>
  )
}
