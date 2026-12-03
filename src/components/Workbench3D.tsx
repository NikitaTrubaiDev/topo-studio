import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
import { openAutosave3D } from '../project/autosave3d'
import { parseProject3D, ProjectError3D, serializeProject3D, type Project3D, type Solved3D } from '../project/project3d'
import { buildProject3D, projectSlug3D } from '../project/workbenchProject3d'
import type { WorkbenchProps } from '../App'
import { useTranslation } from '../i18n'
import { lengthUnits, type ImportLengthUnit } from '../solver/lengthUnits'
import type { ImportEvent3D, ImportRequest3D, ImportResult3D } from '../workers/cadImport3dWorker'
import type { MaskMode3D, ModelSize3D } from '../solver3d/voxelize3d'
import { materials } from '../solver/presets'
import type { MaterialId } from '../solver/project'
import {
  boundaryHistory3D, brickMasks3D, changeBoundary3D, maxForceMagnitude3D, minForceMagnitude3D, remapBoundary3D,
  rigidRank3D, validForceMagnitude3D, type Boundary3D, type BoundaryHistory3D, type EditTool3D,
} from '../solver3d/design3d'
import { export3mf3D, exportObj3D, exportStl3D } from '../solver3d/export3d'
import { implicitExportResolutions, type ImplicitExportFormat, type ImplicitExportResolution, type ImplicitExportResult } from '../solver3d/implicitExport'
import { defaultImplicitSettings, defaultImplicitThreshold, estimateImplicitFill, isSolidImplicit, shellInfillDefaults, skeletalImplicitThreshold,
  usesSkeletalSolver, type ImplicitFieldInput, type ImplicitSettings, type ImplicitStyle } from '../solver3d/implicitSdf'
import { defaultSurfaceTension3D } from '../solver3d/levelSet3d'
import { boundaryDomain3D, compileSupportRegion3D, compileSurfaceLoad3D, coordinatesMm3D } from '../solver3d/loads3d'
import { maxSmoothingPasses3D } from '../solver3d/marchingCubes'
import { overhangAngles3D, overhangSymmetryConflict3D, type OverhangStatus3D } from '../solver3d/overhang3d'
import { defaultAdaptiveOptions3D, type AdaptiveMesh3D, type AdaptiveOptions3D } from '../solver3d/adaptiveMesh3d'
import { adaptiveResolutions3D, defaultLiquidVolume3D, defaultParams3D, isEngineeringPreset3D,
  makePreset3D, presetAdaptiveOptions3D, presetCoarseSequencingGrid3D, presetLoadCaseCount3D, presets3D, presetSize3D,
  presetStudioGrid3D, presetSymmetry3D, presetVolumeFraction3D, qualityLabels3D, resolutions3D, resolvePresetGrid3D,
  skeletalFilterRadius3D, skeletalParams3D, studioTier3D, type Preset3D } from '../solver3d/presets3d'
import { SurfacePicking3D, stockSurface3D, translatedSurface3D } from '../solver3d/surfacePicking3d'
import { buildDirections3D, cellSize, elementCount, maxCellAspectRatio3D, nodeCount, ProblemError3D, squareFootprint3D,
  type BoundaryTarget3D, type BuildDirection3D, type ElementType3D,
  type Grid3D, type LoadRegion3D, type ProblemIssue3D, type SelectionMode3D, type SimpParams3D, type SimpProblem3D,
  type SupportRegion3D, type Symmetry3D, type Vector3D } from '../solver3d/types3d'
import { norm3D, perpendicular3D, scale3D, unit3D } from '../solver3d/vectors3d'
import type { Preview3D, SurfaceEvent3D, SurfaceInput3D, SurfaceRequest3D, TimedSnapshot3D, WorkerCommand3D, WorkerEvent3D } from '../workers/protocol3d'
import { estimateStructuredBytes, type SolverEngine3D } from '../solver3d/wasmBackend'
import { prolongDesign3D } from '../solver3d/sequencing3d'
import { ConvergenceChart } from './ConvergenceChart'
import { InteriorStress, safetyClass, StressConstraintStatus, VerificationCard3D, type Verification3D } from './Engineering'
import { LengthInput } from './LengthInput'
import { defaultBoundaryDraft3D, LoadsConstraints3D, removeBoundaryEntry3D, requiredSelection3D,
  type BoundaryDraft3D, type BoundaryEntry3D } from './LoadsConstraints3D'
import { download } from './ExportDialog'
import { Tooltip, type TooltipMessage } from './Tooltip'
import { SectionPlanes3D, Viewport3D, type RenderQuality3D, type ViewMode3D, type ViewportCapture3D } from './Viewport3D'
import type { ImplicitColorMode } from './implicitShader'
import { useImplicitExport3D, useImplicitField3D, type ImplicitExportBase3D } from './implicitWorker3D'
import { maxStressLimit3D, solverControlRanges3D } from './workbenchOptions3d'

const elementLabels = { hex8: 'hex8Elements3d', tet4: 'tet4Elements3d', adaptiveTet4: 'adaptiveTet4Elements3d' } as const

type RunState = 'refining' | 'ready' | 'running' | 'pausing' | 'paused' | 'stepping' | 'complete' | 'error'
type SurfaceSettings = { threshold: number; smoothing: number }

type Dimension = 'widthMm' | 'heightMm' | 'depthMm'
const dimensions = [['widthMm', 'width'], ['heightMm', 'height'], ['depthMm', 'depth3d']] as const
export const symmetryLabels3D = {
  none: 'none', x: 'mirrorX', y: 'mirrorY', z: 'mirrorZ3d', xz: 'mirrorXZ3d', yz: 'mirrorYZ3d', xyz: 'mirrorXYZ3d',
  xzDiag: 'mirrorXZDiag3d',
} as const
export const implicitStyleLabels3D = {
  skeletalBionic: 'skeletalBionic3d', organicBionic: 'organicBionic3d', tpmsLattice: 'tpmsLattice3d', shellInfill: 'shellInfill3d',
} as const satisfies Record<ImplicitStyle, string>
/** Lattice fields shared by the TPMS and Shell + TPMS styles; each style remembers its own values. */
const latticeFields3D = ['lattice', 'driver', 'cellSizeMm', 'shellThicknessMm', 'infillDensity'] as const
export const materialIds = Object.keys(materials) as MaterialId[]
export { implicitFinishes3D, renderQualities3D, maxStressLimit3D } from './workbenchOptions3d'
/** Studio may use at most this share of the device memory for solver-owned buffers. */
export const studioMemoryShare3D = 0.35
const fallbackDeviceMemoryGb = 4
const MiB = 2 ** 20

export function deviceMemoryGb3D(): number {
  const memory = typeof navigator === 'undefined' ? undefined : (navigator as Navigator & { deviceMemory?: number }).deviceMemory
  return typeof memory === 'number' && Number.isFinite(memory) && memory > 0 ? memory : fallbackDeviceMemoryGb
}

/** Studio gate: the WASM solver's estimated bytes must fit in 35 % of `navigator.deviceMemory` (4 GB when unknown). */
export function studioMemoryGate3D(grid: Grid3D, elementType: ElementType3D, ramGb = deviceMemoryGb3D()) {
  let bytes = Infinity
  try { bytes = estimateStructuredBytes(grid, elementType) } catch { /* oversized grids are never allowed */ }
  const budget = ramGb * 2 ** 30 * studioMemoryShare3D
  return { needMb: bytes / MiB, budgetMb: budget / MiB, ramGb, allowed: bytes <= budget }
}

/** Bone-branching strength 0..1 maps to the local volume cap alphaMax 0.75 (gentle) .. 0.45 (strong). */
export function branchingAlphaMax3D(strength: number) {
  return 0.75 - 0.30 * Math.min(1, Math.max(0, strength))
}

/** Upper bound of the remaining wall time from the recent iteration time. During the coarse grid-sequencing stage
 * the fine iterations are scaled by the element-count ratio. */
export function estimateEtaMs({ iteration, maxIter, iterMs, stage, sequencing, fineRatio = 1 }: {
  iteration: number; maxIter: number; iterMs?: number; stage?: 'coarse' | 'fine'
  sequencing?: { iterations: number }; fineRatio?: number
}) {
  if (iterMs === undefined || !Number.isFinite(iterMs) || iterMs < 0) return undefined
  if (stage === 'coarse' && sequencing) {
    const coarseLeft = Math.max(0, sequencing.iterations - iteration)
    return (coarseLeft + Math.max(0, maxIter - Math.max(iteration, sequencing.iterations)) * fineRatio) * iterMs
  }
  return Math.max(0, maxIter - iteration) * iterMs
}

export function formatEta3D(ms: number) {
  const seconds = Math.max(0, Math.round(ms / 1000))
  const h = Math.floor(seconds / 3600), m = Math.floor(seconds % 3600 / 60), sec = seconds % 60
  const pad = (value: number) => String(value).padStart(2, '0')
  return h ? `${h}:${pad(m)}:${pad(sec)}` : `${m}:${pad(sec)}`
}

/** Trilinear cell-centre prolongation of a coarse sequencing-stage density onto the fine grid (display only);
 * shares the solver's `prolongDesign3D` so the preview can never diverge from the run. */
export const prolongDisplayDensity3D = prolongDesign3D

export type BranchingControlProps = {
  enabled: boolean
  strength: number
  change: (enabled: boolean, strength: number) => void
  /** Adaptive Tet4 has no structured grid for the local-volume window. */
  unavailable: boolean
}

/** Opt-in bone branching (Wu local volume + MMA): switch plus strength slider. */
export function BoneBranching3D({ id, enabled, strength, change, unavailable }: BranchingControlProps & { id: string }) {
  const { t, number } = useTranslation()
  const alpha = branchingAlphaMax3D(strength)
  const on = enabled && !unavailable
  return <div className="bone-branching-3d">
    <Tooltip message={unavailable ? 'hint3dBoneBranchingAdaptive' : 'hint3dBoneBranching'} info={t('boneBranching3d')}>
      <label className="check-field">
        <input id={`${id}-toggle`} type="checkbox" checked={on} disabled={unavailable}
          onChange={event => change(event.target.checked, strength)} />
        {t('boneBranching3d')}
      </label>
    </Tooltip>
    {on && <>
      <div className="parameter-label">
        <Tooltip message="hint3dBoneBranchingStrength" info={t('boneBranchingStrength3d')}>
          <label htmlFor={`${id}-strength`}>{t('boneBranchingStrength3d')}</label>
        </Tooltip>
        <output>{number(Math.round(alpha * 100))}%</output>
      </div>
      <input id={`${id}-strength`} type="range" min={0} max={1} step={0.05} value={strength}
        aria-valuetext={`${number(Math.round(alpha * 100))}%`} onChange={event => change(true, event.target.valueAsNumber)} />
    </>}
  </div>
}
/** Default allowable stress: yield strength ÷ 1.5, rounded to whole MPa. */
export function defaultStressLimit3D(yieldMPa: number) {
  return Math.max(1, Math.round(yieldMPa / 1.5))
}
/** Further iterations granted to an in-place stress continuation (the worker's default as well). */
export const continueStressIterations3D = 80

export type StressLimitControlProps = {
  enabled: boolean
  /** Allowable von Mises stress in MPa. */
  valueMPa: number
  yieldMPa: number
  /** Toggle the limit or commit a new allowable stress. */
  change: (enabled: boolean, valueMPa?: number) => void
  /** FEM run without Heaviside projection: the relaxed peak of grey designs rarely meets the limit. */
  heavisideHint?: boolean
  /** The limit differs from the paused or finished run: offer to continue that design in place instead of restarting. */
  continuation?: { label: 'continueStress3d' | 'continueNoStress3d'; disabled: boolean; run: () => void }
}

/** Opt-in stress constraint (Le et al. 2010, p-norm + MMA): switch plus the allowable stress in MPa. */
export function StressLimit3D({ id, enabled, valueMPa, yieldMPa, change, heavisideHint, continuation }: StressLimitControlProps & { id: string }) {
  const { t, fixed } = useTranslation()
  return <div className="stress-limit-3d">
    <Tooltip message="hint3dStressLimit" info={t('stressLimit3d')}>
      <label className="check-field">
        <input id={`${id}-toggle`} type="checkbox" checked={enabled} onChange={event => change(event.target.checked)} />
        {t('stressLimit3d')}
      </label>
    </Tooltip>
    {enabled && <div className="stress-limit-value-3d">
      <Tooltip message="hint3dStressLimitValue" info={t('stressLimitValue3d')}>
        <label htmlFor={`${id}-mpa`}>{t('stressLimitValue3d')}</label>
      </Tooltip>
      <span className="stress-limit-input-3d">
        {/* Commit on blur or Enter: every committed value restarts the run. */}
        <input id={`${id}-mpa`} key={valueMPa} className="field-input" type="number" min={1} max={maxStressLimit3D} step={1}
          defaultValue={valueMPa} aria-describedby={`${id}-ratio`}
          onBlur={event => {
            const field = event.currentTarget
            const next = field.valueAsNumber
            if (Number.isFinite(next) && next >= 1 && next <= maxStressLimit3D && next !== valueMPa) change(true, next)
            else field.value = String(valueMPa)
          }}
          onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur() }} />
        <span>{t('MPa')}</span>
      </span>
      <small id={`${id}-ratio`}>{t('stressLimitRatio3d').replace('{ratio}', fixed(yieldMPa / valueMPa, 2))}</small>
    </div>}
    {enabled && heavisideHint && <p className="hint stress-heaviside-hint-3d" role="note">{t('stressHeavisideHint3d')}</p>}
    {continuation && <div className="stress-continue-3d">
      <p className="hint">{t('stressPending3d')}</p>
      <Tooltip message="hint3dContinueStress" info={t(continuation.label)}>
        <button id={`${id}-continue`} type="button" className="tool-button continue-stress-3d" disabled={continuation.disabled}
          onClick={continuation.run}>{t(continuation.label)}</button>
      </Tooltip>
    </div>}
  </div>
}

const buildDirectionLabels3D = {
  '+Y': 'buildUp3d', '-Y': 'buildDown3d', '+X': 'buildPosX3d', '-X': 'buildNegX3d',
  '+Z': 'buildPosZ3d', '-Z': 'buildNegZ3d',
} as const

export type OverhangControlProps = {
  direction?: BuildDirection3D
  requested?: BuildDirection3D
  grid: Grid3D
  symmetry?: Symmetry3D
  unavailable: boolean
  status?: OverhangStatus3D
  change: (direction?: BuildDirection3D) => void
}

export function Overhang3D({ id, direction, requested, grid, symmetry, unavailable, status, change }: OverhangControlProps & { id: string }) {
  const { t, fixed, number } = useTranslation()
  const allowed = buildDirections3D.find(value => !overhangSymmetryConflict3D(value, symmetry, grid))
  const disabled = unavailable || !allowed
  const hint = unavailable ? 'hint3dOverhangUnavailable' : !allowed ? 'hint3dOverhangSymmetry' : undefined
  const conflict = !disabled && requested && !direction
  const hintText = conflict ? t('hint3dOverhangConflict').replace('{direction}', requested) : hint && t(hint)
  const hintId = hintText ? `${id}-hint` : undefined
  const directionId = `${id}-direction`
  const selectedDirection = direction ?? requested
  const angles = direction && (status?.anglesDeg ?? overhangAngles3D(grid, direction))
  return <div className="overhang-3d">
    <Tooltip message={hint ?? 'hint3dOverhang'} info={t('overhang3d')}>
      <label className="check-field">
        <input id={`${id}-toggle`} type="checkbox" checked={!disabled && !!direction} disabled={disabled}
          aria-describedby={hintId}
          onChange={event => change(event.target.checked ? allowed : undefined)} />
        {t('overhang3d')}
      </label>
    </Tooltip>
    {hintText && <p className="hint" id={hintId}>{hintText}</p>}
    {!disabled && selectedDirection &&
      <LabeledControl id={directionId} name={t('buildDirection3d')} tip="hint3dBuildDirection">
        <select id={directionId} value={selectedDirection} aria-describedby={hintId}
          onChange={event => change(event.target.value as BuildDirection3D)}>
          {buildDirections3D.map(value => <option key={value} value={value}
            disabled={overhangSymmetryConflict3D(value, symmetry, grid)}>{t(buildDirectionLabels3D[value])}</option>)}
        </select>
      </LabeledControl>}
    {!disabled && direction && <>
      {status && <p className={`overhang-readout-3d ${status.violationPct <= 2 ? 'ok' : 'warn'}`}>
        {t('unsupportedOverhangs3d').replace('{percent}', fixed(status.violationPct, 1))}
      </p>}
      {!!status?.passiveUnsupported && <p className="hint">
        {t('unsupportedPassive3d').replace('{count}', number(status.passiveUnsupported))}
      </p>}
      {angles && angles.some(angle => Math.abs(angle - 45) > 0.5) && <p className="hint">
        {t('overhangAngles3d').replace('{first}', fixed(angles[0], 1)).replace('{second}', fixed(angles[1], 1))}
      </p>}
    </>}
  </div>
}

const sliders = [
  ['volFrac', 'volumeFraction', 'tipVolumeFraction', ...solverControlRanges3D.volFrac],
  ['rmin', 'radius', 'hint3dRadius', ...solverControlRanges3D.rmin],
  ['penal', 'simpPenalty', 'tipSimpPenalty', ...solverControlRanges3D.penal],
  ['moveLimit', 'moveLimit3d', 'hint3dMoveLimit', ...solverControlRanges3D.moveLimit],
  ['maxIter', 'maxIter3d', 'hint3dMaxIter', ...solverControlRanges3D.maxIter],
  ['changeTol', 'changeTol3d', 'hint3dChangeTol', ...solverControlRanges3D.changeTol],
] as const

/** Whether a symmetry cannot apply to a preset. The 8-way `xzDiag` also needs a footprint that is square in X and Z. */
export function incompatibleSymmetry(preset: Preset3D, value?: Symmetry3D, grid?: Pick<Grid3D, 'nelx' | 'nelz' | 'widthMm' | 'depthMm'>) {
  const incompatible = { lBracket3d: 'xy', aeroBracket: 'y', droneFrame: 'y', suspensionUpright: 'xy', boltBracket3d: 'x' } as const
  const axes = incompatible[preset as keyof typeof incompatible]
  if (value === 'xzDiag' && grid && !squareFootprint3D(grid)) return true
  return value !== 'none' && !!axes && Array.from(axes).some(axis => value?.includes(axis))
}

export function LabeledControl({ id, name, tip, children }: { id: string; name: string; tip: TooltipMessage; children: ReactNode }) {
  return <div className="field-3d">
    <Tooltip message={tip} info={name}><label htmlFor={id}>{name}</label></Tooltip>
    {children}
  </div>
}

type ExportDialogProps = {
  /** CAD: the surface job is running. Implicit: the field is not ready for export yet. */
  pending: boolean
  close: () => void
} & ({
  source: 'cad'
  result?: SurfaceEvent3D
  elementType: ElementType3D
  settings: SurfaceSettings
  change: (next: SurfaceSettings) => void
} | {
  source: 'implicit'
  style: ImplicitSettings['style']
  /** Field, settings and resolution once the field is ready; undefined while it is pending. */
  base?: ImplicitExportBase3D
  failed: boolean
  resolution: ImplicitExportResolution
  setResolution: (resolution: ImplicitExportResolution) => void
})

type DownloadFormat3D = 'stl' | 'obj' | '3mf'
const downloadMime3D = { stl: 'model/stl', obj: 'model/obj', '3mf': 'model/3mf' } as const
/** Dialog button -> single implicit export format, and back. */
export const implicitExportFormat3D = { stl: 'stl', obj: 'obj', '3mf': 'threeMf' } as const satisfies Record<DownloadFormat3D, ImplicitExportFormat>
const implicitDownload3D = { stl: 'stl', obj: 'obj', threeMf: '3mf' } as const satisfies Record<ImplicitExportFormat, DownloadFormat3D>

function ExportDialog3D(props: ExportDialogProps) {
  const { t, number, fixed } = useTranslation()
  const dialog = useRef<HTMLDialogElement>(null)
  const [exportError, setExportError] = useState(false)
  const { pending, close } = props
  const implicit = props.source === 'implicit'
  // Implicit files are serialized one format at a time, on click, and cached until the field,
  // settings or resolution change or the dialog closes (unmounting drops the cache).
  const exporter = useImplicitExport3D(implicit ? props.base : undefined, deliver)
  const result = props.source === 'cad' ? props.result : undefined
  const surface = result?.type === 'surface' ? result.surface : undefined
  const assets = implicit ? exporter.summary : undefined
  const valid = implicit ? assets?.valid : result?.type === 'surface' ? result.valid : undefined
  const issue: { reason?: 'triangle-budget' } | undefined = implicit ? exporter.error ?? (props.failed ? {} : undefined)
    : result?.type === 'error' ? result : undefined
  useLayoutEffect(() => { dialog.current?.showModal() }, [])
  const triangles = assets?.triangles ?? (surface?.triangles.length ?? 0) / 3
  const vertices = assets?.vertices ?? (surface?.vertices.length ?? 0) / 3
  function deliver(format: ImplicitExportFormat, files: ImplicitExportResult) {
    const file = files[format]
    // An invalid precision builds no file; the validity message below explains why.
    if (!file) return
    const extension = implicitDownload3D[format]
    try {
      download(file, extension, downloadMime3D[extension], 'topostudio-implicit')
    } catch {
      setExportError(true)
    }
  }
  function save(format: DownloadFormat3D) {
    setExportError(false)
    if (implicit) {
      const key = implicitExportFormat3D[format]
      const cached = exporter.results[key]
      if (cached) deliver(key, cached)
      else exporter.request(key)
      return
    }
    if (!surface || !(format === 'stl' ? valid?.stl : valid?.obj)) return
    try {
      const data = format === '3mf' ? export3mf3D(surface, true) : format === 'stl' ? exportStl3D(surface, true)
        : props.elementType === 'adaptiveTet4' ? exportObj3D(surface, true, 50) : exportObj3D(surface, true)
      download(data, format, downloadMime3D[format], 'topostudio-3d')
    } catch {
      setExportError(true)
    }
  }
  function adjust(next: SurfaceSettings) {
    setExportError(false)
    if (props.source === 'cad') props.change(next)
  }
  // Validity does not depend on the format: once any file is known, an invalid precision disables its buttons.
  const ready = implicit ? !!props.base && !exporter.pending : true
  const canStl = ready && (implicit ? valid?.stl !== false : !!valid?.stl)
  const canObj = ready && (implicit ? valid?.obj !== false : !!valid?.obj)
  const summary = (surface || assets) && t('meshSummary3d').replace('{vertices}', number(vertices)).replace('{triangles}', number(triangles))
  const status = !implicit ? pending ? t('computingSurface3d') : summary
    : exporter.pending ? t('implicitExportPreparing3d').replace('{format}', `.${implicitDownload3D[exporter.pending].toUpperCase()}`)
    : pending ? t('implicitExportWaiting3d') : summary || (props.base && !issue ? t('implicitExportSingle3d') : undefined)
  const titleId = implicit ? 'implicit-export-title-3d' : 'export-title-3d'
  return <dialog ref={dialog} className="export-dialog panel" onClose={close} aria-labelledby={titleId}>
    <form method="dialog" className="export-header">
      <h2 id={titleId}>{t('exportTitle3d')} · {t(implicit
        ? props.style ? implicitStyleLabels3D[props.style] : 'implicitExport3d' : elementLabels[props.elementType])}</h2>
      <Tooltip message="hint3dClose"><button className="tool-button" autoFocus>{t('close')}</button></Tooltip>
    </form>
    {implicit && <LabeledControl id="implicit-export-resolution-3d" name={t('implicitExportResolution3d')} tip="hint3dImplicitResolution">
      <select id="implicit-export-resolution-3d" value={props.resolution} onChange={event => {
        setExportError(false)
        props.setResolution(Number(event.target.value) as ImplicitExportResolution)
      }}>
        {implicitExportResolutions.map(value => <option key={value} value={value}>{number(value)}</option>)}
      </select>
    </LabeledControl>}
    {!implicit && <>
    <div className="parameter-label">
      <Tooltip message="hint3dThreshold" info={t('threshold')}>
        <label htmlFor="threshold-3d">{t('threshold')}</label>
      </Tooltip>
      <output>{fixed(props.settings.threshold, 2)}</output>
    </div>
    <input id="threshold-3d" type="range" min={0.01} max={0.99} step={0.01} value={props.settings.threshold}
      onChange={event => adjust({ ...props.settings, threshold: event.target.valueAsNumber })} />
    <div className="parameter-label">
      <Tooltip message="hint3dTaubin" info={t('smoothing')}><label htmlFor="taubin-3d">{t('smoothing')}</label></Tooltip>
      <output>{number(props.settings.smoothing)}</output>
    </div>
    <input id="taubin-3d" type="range" min={0} max={maxSmoothingPasses3D} value={props.settings.smoothing}
      onChange={event => adjust({ ...props.settings, smoothing: event.target.valueAsNumber })} />
    </>}
    <p className="contour-summary" aria-live="polite">{status}</p>
    {(surface || assets) && !triangles && <p className="hint">{t('noMaterial')} {!implicit && t('helpThreshold')}</p>}
    {(exportError || issue || (triangles > 0 && (!valid?.obj || !valid?.stl))) &&
      <p className="error" role="alert">{t(issue && issue.reason === 'triangle-budget' ? implicit
        ? props.style === 'shellInfill' ? 'shellInfillBudget3dError' : 'implicitBudget3dError' : 'cadBudget3dError'
        : implicit ? 'implicitMeshError3d' : 'meshError3d')}</p>}
    <div className="action-row export-actions">
      <Tooltip message="hint3dStl"><button type="button" className="tool-button" disabled={!canStl} onClick={() => save('stl')}>{t('download').replace('{format}', '.STL')}</button></Tooltip>
      <Tooltip message="hint3dObj"><button type="button" className="tool-button" disabled={!canObj} onClick={() => save('obj')}>{t('download').replace('{format}', '.OBJ')}</button></Tooltip>
      <Tooltip message="tipExport3mf"><button type="button" className="tool-button" disabled={!canObj} onClick={() => save('3mf')}>{t('download').replace('{format}', '.3MF')}</button></Tooltip>
    </div>
  </dialog>
}

export type ImplicitSetupProps = {
  grid: Grid3D
  preset: Preset3D
  selectPreset: (preset: Preset3D) => void
  material: MaterialId
  changeMaterial: (material: MaterialId) => void
  volFrac: number
  changeVolume: (volume: number) => void
  filterRadius: number
  changeFilterRadius: (radius: number) => void
  symmetry: Symmetry3D
  changeSymmetry: (symmetry: Symmetry3D) => void
  resolution: number
  changeResolution: (resolution: number) => void
  /** Memory gate of the opt-in Studio tier for the current preset. */
  studio: ReturnType<typeof studioMemoryGate3D>
  studioGrid: Grid3D
  settings: ImplicitSettings
  change: (settings: ImplicitSettings) => void
  color: ImplicitColorMode
  changeColor: (color: ImplicitColorMode) => void
  renderQuality: RenderQuality3D
  changeRenderQuality: (quality: RenderQuality3D) => void
  branching: BranchingControlProps
  /** Opt-in stress limit (skeletal runs only). */
  stressLimit: StressLimitControlProps
  overhang: OverhangControlProps
  fill?: number
  frame?: TimedSnapshot3D
  geometry: ReactNode
  importControls: ReactNode
  importedName?: string
  importing: boolean
  surfaceTension: number
  changeSurfaceTension: (tau: number) => void
  threshold: number
  setThreshold: (threshold: number) => void
  status: ReactNode
}

const initialImplicitSettings3D: ImplicitSettings = { ...defaultImplicitSettings, style: 'skeletalBionic', composition: 'carvedLattice' }

export default function Workbench3D({ active, header, solverBlocked, onSolverBusyChange, projectRequest,
  onProjectConsumed, openProject, autosave, implicitSetup: ImplicitSetup }: WorkbenchProps & {
  implicitSetup?: ComponentType<ImplicitSetupProps>
}) {
  const { t, number, fixed, significant, length, lengthLabel, language } = useTranslation()
  const fileInput = useRef<HTMLInputElement>(null)
  const projectSequence = useRef(0)
  const consumedProject = useRef<number | undefined>(undefined)
  const pendingCapture = useRef<{ id: number; finish: (solver?: Solved3D['solver']) => void; promise: Promise<Solved3D['solver']> } | undefined>(undefined)
  const pendingRestore = useRef<Solved3D | undefined>(undefined)
  const [restoring, setRestoring] = useState(false)
  const [loadingProject, setLoadingProject] = useState(false)
  const [restoredComplete, setRestoredComplete] = useState(false)
  const replay = useRef<'start' | 'step' | undefined>(undefined)
  const [saving, setSaving] = useState(false)
  const [reporting, setReporting] = useState(false)
  const [reportNotice, setReportNotice] = useState<'reportSaved3d' | 'reportFailed3d'>()
  const [projectNotice, setProjectNotice] = useState<'projectSaved3d' | 'projectLoaded3d'>()
  const [projectError, setProjectError] = useState<ProjectError3D | 'projectRestoreFailed3d' | 'projectSaveError3d'>()
  const fileRevision = useRef(0)
  const [captureOverride, setCaptureOverride] = useState<{ color?: ImplicitColorMode; sections?: number[]; mode?: ViewMode3D }>()
  const viewportCapture = useRef<ViewportCapture3D | null>(null)
  const autosaveStore = useMemo(() => openAutosave3D(), [])
  const [preset, setPreset] = useState<Preset3D>(ImplicitSetup ? 'boltBracket3d' : 'cantilever3d')
  const [elementType, setElementType] = useState<ElementType3D>('hex8')
  const [resolution, setResolution] = useState(1)
  const [adaptiveOverride, setAdaptive] = useState<AdaptiveOptions3D>()
  const isAdaptive = elementType === 'adaptiveTet4'
  const [history, setHistory] = useState<BoundaryHistory3D>()
  const [selectedCase, selectCase] = useState('')
  const [tool, setTool] = useState<EditTool3D>('orbit')
  const [boundaryMode, setBoundaryMode] = useState<'load' | 'support'>('load')
  const [selection, setSelection] = useState<SelectionMode3D>('face')
  const [draft, setDraft] = useState(defaultBoundaryDraft3D)
  const [radiusMm, setRadiusMm] = useState(0)
  const [placementIssue, setPlacementIssue] = useState<ProblemIssue3D>()
  const [selectedTarget, setSelectedTarget] = useState<BoundaryTarget3D>()
  const [hoveredTarget, setHoveredTarget] = useState<BoundaryTarget3D>()
  const [hoveredLoad, setHoveredLoad] = useState<string>()
  const [hoveredKeepIn, setHoveredKeepIn] = useState<string>()
  const nextCase = useRef(2)
  const nextFeature = useRef(1)
  const nextKeepIn = useRef(1)
  const [size, setSize] = useState<ModelSize3D>(() => presetSize3D(preset))
  const [imported, setImported] = useState<ImportResult3D>()
  const [importUnit, setImportUnit] = useState<ImportLengthUnit>('mm')
  const [maskMode, setMaskMode] = useState<MaskMode3D>('outside')
  const [importStatus, setImportStatus] = useState<'cadReading' | 'cadModelError' | 'cadGridBudget'>()
  const importFile = useRef<HTMLInputElement>(null)
  const maskFile = useRef<HTMLInputElement>(null)
  const importWorker = useRef<Worker | null>(null)
  const importing = importStatus === 'cadReading'
  const [material, setMaterial] = useState<MaterialId>('steel')
  const [params, setParams] = useState<SimpParams3D>(() => ImplicitSetup ? {
    ...defaultParams3D, ...skeletalParams3D, volFrac: presetVolumeFraction3D(preset, true), symmetry: presetSymmetry3D(preset, true),
  } : defaultParams3D)
  const [state, setState] = useState<RunState>('ready')
  const requestedEngine = useRef<SolverEngine3D>('wasm')
  const [engine, setEngine] = useState<SolverEngine3D>()
  const [frame, setFrame] = useState<TimedSnapshot3D>()
  const [refinedMesh, setRefinedMesh] = useState<AdaptiveMesh3D>()
  const [samples, setSamples] = useState<Solved3D['samples']>([])
  const [error, setError] = useState<{ issue: ProblemIssue3D | 'workerError'; relativeResidual?: number; recoverable?: boolean }>()
  const [mode, setMode] = useState<ViewMode3D>('auto')
  const [exportOpen, setExportOpen] = useState(false)
  const [implicitSettings, setImplicitSettings] = useState<ImplicitSettings>(initialImplicitSettings3D)
  const latticeMemory = useRef<Partial<Record<ImplicitStyle, Partial<ImplicitSettings>>>>({})
  const [surfaceTension, setSurfaceTension] = useState(defaultSurfaceTension3D)
  const [implicitColor, setImplicitColor] = useState<ImplicitColorMode>('titanium')
  const [renderQuality, setRenderQuality] = useState<RenderQuality3D>('auto')
  const [branchingOn, setBranchingOn] = useState(false)
  const [branchingStrength, setBranchingStrength] = useState(0.5)
  const [stressLimitOn, setStressLimitOn] = useState(false)
  const [overhang, setOverhang] = useState<BuildDirection3D>()
  // Until edited, the allowable stress follows the material (yield / 1.5).
  const [stressLimitManual, setStressLimitManual] = useState<number>()
  // In-place stress continuation: while the selected limit differs from a paused or finished run, the problem keeps
  // the run's limit (`heldStress`) so the worker and its design survive; `continuedStress` is what a continuation applied.
  const [heldStress, setHeldStress] = useState<{ maxStressMPa?: number }>()
  const [continuedStress, setContinuedStress] = useState<{ maxStressMPa?: number; maxIter: number }>()
  const [verification, setVerification] = useState<Verification3D>()
  const verifyRequest = useRef(0)
  // Until the user drags the slider, the skeletal filter follows the tier (mm floor included).
  const [rminManual, setRminManual] = useState(false)
  // Lite frames carry no stress; keep the newest full frame for the stress map and safety metrics.
  const [stressFrame, setStressFrame] = useState<TimedSnapshot3D>()
  const [perf, setPerf] = useState<{ iteration: number; iterMs: number; ema: number }>()
  const stateRef = useRef<RunState>('ready')
  const [implicitResolution, setImplicitResolution] = useState<ImplicitExportResolution>(96)
  const [sections, setSections] = useState([1, 1, 1])
  // Half height crosses the aerospace bracket's paired ribs. Half depth runs between them.
  const cutawaySections = !imported && preset === 'aeroBracket' ? [1, 0.5, 1] : [1, 1, 0.5]
  const cutaway = sections.every((value, axis) => value === cutawaySections[axis])
  const [settings, setSettings] = useState<SurfaceSettings>({ threshold: ImplicitSetup ? defaultImplicitThreshold : 0.5, smoothing: 4 })
  const worker = useRef<Worker | null>(null)
  const previewRequest = useRef(0)
  const surfaceRequest = useRef(0)
  const [restart, setRestart] = useState(0)
  // A lazy-loaded tab may finish loading after the user has already left it.
  // Once initialized, keep its worker around so a paused solve can resume.
  const [canPrepare, setCanPrepare] = useState(!solverBlocked)
  const [previewResult, setPreviewResult] = useState<{
    problem: SimpProblem3D; restart: number; preview?: Preview3D; failed?: boolean
  }>()
  const [surfaceResult, setSurfaceResult] = useState<{ input: SurfaceInput3D; result: SurfaceEvent3D; frame?: TimedSnapshot3D }>()
  const fitted = useMemo(() => resolvePresetGrid3D(preset, resolution, isAdaptive, size), [preset, isAdaptive, resolution, size])
  const grid = imported?.grid ?? fitted.grid
  const adaptive = useMemo(() => adaptiveOverride ?? (imported ? defaultAdaptiveOptions3D : presetAdaptiveOptions3D(preset, grid)),
    [adaptiveOverride, imported, preset, grid])
  // The 8-way diagonal symmetry needs a square X-Z footprint; fall back to the 4-way mirror when the grid stops being square.
  useEffect(() => {
    if (params.symmetry === 'xzDiag' && !squareFootprint3D(grid)) setParams(current => ({ ...current, symmetry: 'xz' }))
  }, [grid, params.symmetry])
  const domainDensity = useMemo(() => imported && Float64Array.from(imported.passiveVoid, bit => Number(!bit)), [imported])
  const domainFraction = useMemo(() => domainDensity
    ? domainDensity.reduce((total, bit) => total + bit, 0) / domainDensity.length : 1, [domainDensity])
  const showImportedDomain = !!imported && (tool !== 'orbit' || (!frame && (!!ImplicitSetup || mode === 'auto')))
  const organic = !!ImplicitSetup && isSolidImplicit(implicitSettings.style)
  // Skeletal Bionic and Shell + TPMS share the skeletal SIMP solve and its field.
  const skeletal = !!ImplicitSetup && usesSkeletalSolver(implicitSettings.style)
  const liquid = !!ImplicitSetup && implicitSettings.style === 'organicBionic'
  const levelSet = useMemo(() => liquid ? { surfaceTension } : undefined, [liquid, surfaceTension])
  const mountingFace = !imported && preset === 'boltBracket3d'
  // Phase 16 solver options derived from the UI state: the tier-aware skeletal filter (mm floor), grid
  // sequencing for the fine tiers, and the opt-in local-volume branching (not available on Adaptive Tet4).
  const branchingAllowed = !isAdaptive && (!ImplicitSetup || skeletal)
  // The stress constraint runs on Hex8, Tet4 and Adaptive Tet4, but only on SIMP runs (FEM and skeletal).
  const stressLimitAllowed = !ImplicitSetup || skeletal
  const overhangAllowed = elementType === 'hex8' && (!ImplicitSetup || skeletal)
  const activeOverhang = overhangAllowed && overhang && !overhangSymmetryConflict3D(overhang, params.symmetry, grid)
    ? overhang : undefined
  const yieldMPa = materials[material].yieldMPa
  const stressLimitMPa = stressLimitManual ?? defaultStressLimit3D(yieldMPa)
  const stressLimitActive = stressLimitOn && stressLimitAllowed
  const selectedStressMPa = stressLimitActive ? stressLimitMPa : undefined
  const problemStressMPa = heldStress ? heldStress.maxStressMPa : selectedStressMPa
  const solverParams = useMemo<SimpParams3D>(() => {
    let next = params
    if (skeletal && !rminManual) next = { ...next, rmin: skeletalFilterRadius3D(grid) }
    if (skeletal && !imported && !isAdaptive) {
      const sequencing = presetCoarseSequencingGrid3D(preset, grid)
      if (sequencing) next = { ...next, sequencing }
    }
    if (branchingOn && branchingAllowed) {
      next = { ...next, branching: { radiusMm: 3 * next.rmin * Math.min(...cellSize(grid)), alphaMax: branchingAlphaMax3D(branchingStrength) } }
    }
    if (problemStressMPa !== undefined) next = { ...next, stressConstraint: { maxStressMPa: problemStressMPa } }
    if (activeOverhang) next = { ...next, overhang: activeOverhang }
    return next
  }, [params, skeletal, rminManual, grid, imported, isAdaptive, preset, branchingOn, branchingAllowed, branchingStrength,
    problemStressMPa, activeOverhang])
  // The limit the solver actually runs with, after any in-place continuation.
  const runStressMPa = continuedStress ? continuedStress.maxStressMPa : problemStressMPa
  const presetProblem = useMemo<SimpProblem3D>(() => imported ? {
    grid, elementType, material: materials[material], params: { ...solverParams, volFrac: solverParams.volFrac * domainFraction, symmetry: 'none' },
    supports: [], loadCases: [{ id: 'case-1', forces: [] }], passive: { void: imported.passiveVoid },
  } : makePreset3D(preset, grid, solverParams, materials[material], elementType),
  [preset, grid, solverParams, material, elementType, imported, domainFraction])
  const design = history?.present ?? presetProblem
  const problem = useMemo(() => ({ ...presetProblem, supports: design.supports, supportRegions: design.supportRegions,
    keepInRegions: design.keepInRegions, loadCases: design.loadCases,
    ...(isAdaptive && { adaptive }) }), [presetProblem, design, isAdaptive, adaptive])
  const activeCase = problem.loadCases.find(load => load.id === selectedCase) ?? problem.loadCases[0]
  const stable = useMemo(() => !!design.supportRegions?.length || rigidRank3D(grid, design.supports) === 6,
    [grid, design.supports, design.supportRegions])
  const currentPreview = previewResult?.problem === problem && previewResult.restart === restart ? previewResult : undefined
  const preview = currentPreview?.preview
  const pendingPreview = !currentPreview
  const waitingForEngine = !!ImplicitSetup && !engine && !error && !currentPreview?.failed
  // Coarse grid-sequencing frames live on a coarser grid: prolong them for display instead of
  // handing a mismatched array to the viewport, SDF builder or surface worker.
  const frameDensity = useMemo(() => {
    if (!frame) return undefined
    const frameGrid = frame.grid
    if (!frameGrid || (frameGrid.nelx === grid.nelx && frameGrid.nely === grid.nely && frameGrid.nelz === grid.nelz)) return frame.density
    return frame.density.length === elementCount(frameGrid) ? prolongDisplayDensity3D(frameGrid, grid, frame.density) : undefined
  }, [frame, grid])
  const density = frameDensity ?? preview?.density ?? domainDensity
  const mesh = refinedMesh ?? preview?.mesh
  const boundaryPassive = problem.passive
  const boundarySymmetry = problem.params.symmetry
  const analyticalFeatures = problem.analyticalFeatures
  const domainProblem = useMemo(() => ({ grid, params: { ...defaultParams3D, symmetry: boundarySymmetry }, passive: boundaryPassive }),
    [grid, boundarySymmetry, boundaryPassive])
  const getPicker = useMemo(() => {
    let workspace: SurfacePicking3D | undefined
    return () => workspace ??= new SurfacePicking3D(imported && !imported.mask
      ? translatedSurface3D(imported.source.mesh, imported.origin ?? [0, 0, 0])
      : stockSurface3D(grid, brickMasks3D(domainProblem).voidMask), grid, analyticalFeatures)
  }, [domainProblem, grid, imported, analyticalFeatures])
  const resolveTarget = useMemo(() => {
    let domain: ReturnType<typeof boundaryDomain3D> | undefined
    return (target: BoundaryTarget3D) => (domain ??= boundaryDomain3D(domainProblem, mesh))(target)
  }, [domainProblem, mesh])
  const meshStats = mesh?.stats
  const viewportProblem = useMemo(() => showImportedDomain ? { ...problem, elementType: 'hex8' as const }
    : mesh ? { ...problem, mesh } : problem, [problem, mesh, showImportedDomain])
  const displayedMode = captureOverride?.mode ?? mode
  const view = showImportedDomain ? 'voxels' : ImplicitSetup ? 'implicit'
    : displayedMode === 'auto' ? frame && (state === 'paused' || state === 'complete') ? 'cad' : 'voxels' : displayedMode
  const buildSurface = active && !ImplicitSetup && (view === 'cad' || view === 'stress' || exportOpen)
  const passive = preview?.passive
  const implicitPassive = passive ?? problem.passive
  const phi = frame?.phi ?? preview?.phi
  // Only a full display frame of the current (fine) grid carries a usable stress field.
  const stressSource = stressFrame && stressFrame.vonMises.length === elementCount(grid) ? stressFrame : undefined
  const implicitInput = useMemo<ImplicitFieldInput | undefined>(() =>
    active && ImplicitSetup && density && (!liquid || phi) ? {
      density, grid, elementType, passive: implicitPassive, threshold: skeletal ? skeletalImplicitThreshold : settings.threshold,
      phi: liquid ? phi : undefined, analyticalFeatures, skeletalIteration: skeletal ? frame?.iteration ?? 0 : undefined,
      stress: stressSource?.vonMises, stressReference: stressSource?.p95VonMises || stressSource?.maxVonMises,
    } : undefined, [active, ImplicitSetup, density, grid, elementType, implicitPassive, settings.threshold, frame, liquid, phi, skeletal,
    analyticalFeatures, stressSource])
  // Pause/done settle the field: W3 then builds the 3-4x final-quality SDF immediately instead of waiting for idle.
  const implicit = useImplicitField3D(implicitInput, state === 'paused' || state === 'complete')
  const implicitFill = useMemo(() => organic && frame ? frame.volFrac / domainFraction
    : implicit.field && estimateImplicitFill(implicit.field, implicitSettings, 4096),
  [organic, frame, domainFraction, implicit.field, implicitSettings])
  const solverBusy = state === 'running' || state === 'pausing' || state === 'stepping' || state === 'refining'
  const verifying = verification?.status === 'pending'
  // A new identity (field, settings or resolution) drops every cached single-format export.
  const implicitExportBase = useMemo<ImplicitExportBase3D | undefined>(() =>
    active && ImplicitSetup && exportOpen && !solverBusy && implicit.current && implicit.field ? {
      field: implicit.field, settings: implicitSettings, resolution: implicitResolution,
    } : undefined, [active, ImplicitSetup, exportOpen, solverBusy, implicit.current, implicit.field, implicitSettings, implicitResolution])
  const surfaceInput = useMemo<SurfaceInput3D | undefined>(() => density &&
    { density, grid, ...settings, passive, elementType, mesh, cad: true }, [density, grid, settings, passive, elementType, mesh])
  const exported = surfaceResult && surfaceResult.input === surfaceInput ? surfaceResult.result : undefined
  // Preserve the last surface for this run while a newer worker result is
  // pending. Keep stress colors tied to the frame that produced the geometry.
  const matchingSurface = frame && surfaceResult?.frame && surfaceResult.input.grid === grid
    && surfaceResult.input.elementType === elementType && surfaceResult.input.passive === passive && surfaceResult.input.mesh === mesh
    && surfaceResult.input.threshold === settings.threshold && surfaceResult.input.smoothing === settings.smoothing
  const display = exported || matchingSurface ? surfaceResult : undefined
  const renderData = display?.result.type === 'surface' ? display.result.render : undefined
  const surface = display?.result.type === 'surface' ? display.result.surface : undefined

  useEffect(() => {
    if (!solverBlocked) setCanPrepare(true)
  }, [solverBlocked])

  useEffect(() => () => importWorker.current?.terminate(), [])

  useEffect(() => {
    if (!canPrepare) return
    const requestId = ++previewRequest.current
    setEngine(undefined)
    clearVerification()
    const saved = pendingRestore.current
    // Keep restore/capture request IDs disjoint from the independent verification sequence.
    const restoreId = saved ? --projectSequence.current : undefined
    function failRestore() {
      if (!saved || pendingRestore.current !== saved) return
      pendingRestore.current = undefined
      setRestoring(false)
      clearRun()
      setProjectNotice(undefined)
      setProjectError('projectRestoreFailed3d')
    }
    let instance: Worker | undefined
    try {
      instance = new Worker(new URL('../workers/simp3dWorker.ts', import.meta.url), { type: 'module' })
      worker.current = instance
      instance.onmessage = ({ data }: MessageEvent<WorkerEvent3D>) => {
        if (instance !== worker.current || requestId !== previewRequest.current) return
        if (data.type === 'captured') {
          if (data.requestId === pendingCapture.current?.id) pendingCapture.current.finish(data.solver)
        } else if (data.type === 'restored') {
          if (saved && data.requestId === restoreId && pendingRestore.current === saved) {
            pendingRestore.current = undefined
            setRestoring(false)
            setEngine(data.engine)
            if (saved.verification) setVerification({ ...saved.verification, status: 'done', requestId: ++verifyRequest.current })
          }
        } else if (data.type === 'engine') setEngine(data.engine)
        else if (data.type === 'preview') {
          if (data.requestId === requestId) {
            setPreviewResult({ problem, restart, preview: data })
            if (data.issue) replay.current = undefined
          }
        } else if (data.type === 'refined') {
          clearVerification()
          setRefinedMesh(data.mesh)
          setFrame(data.snapshot)
          if (data.snapshot.vonMises.length) setStressFrame(data.snapshot)
          setSamples(values => [...values.slice(0, -1), { iteration: data.snapshot.iteration,
            compliance: data.snapshot.compliance, volFrac: data.snapshot.volFrac / domainFraction,
            maxVonMises: data.snapshot.vonMises.length ? data.snapshot.maxVonMises : undefined }])
          setState(data.snapshot.done ? 'complete' : 'paused')
        } else if (data.type === 'frame') {
          // Any new step supersedes the verified design.
          clearVerification()
          const { snapshot } = data
          setFrame(snapshot)
          if (snapshot.vonMises.length) setStressFrame(snapshot)
          // A display frame repeats the iteration of the lite frame it upgrades: keep that frame's iteration time.
          setPerf(prior => prior?.iteration === snapshot.iteration ? prior : { iteration: snapshot.iteration,
            iterMs: snapshot.iterMs, ema: prior ? 0.7 * prior.ema + 0.3 * snapshot.iterMs : snapshot.iterMs })
          const sample = { iteration: snapshot.iteration, compliance: snapshot.compliance, volFrac: snapshot.volFrac / domainFraction,
            maxVonMises: snapshot.vonMises.length ? snapshot.maxVonMises : undefined }
          setSamples(values => values.at(-1)?.iteration === sample.iteration ? [...values.slice(0, -1), sample] : [...values, sample])
          if (snapshot.done) setState('complete')
        } else if (data.type === 'paused') setState(prior => prior === 'complete' || prior === 'error' ? prior : 'paused')
        else if (data.type === 'done') setState('complete')
        else if (data.type === 'verified') {
          const { requestId: verified, result } = data
          if (verified === verifyRequest.current) {
            setVerification(prior => prior?.requestId === verified ? { requestId: verified, threshold: prior.threshold, status: 'done', result } : prior)
          }
        } else if (data.type === 'error') {
          // A2 review F2: a request-scoped (verification) error is recoverable and belongs to that request only.
          // It must never raise the run error banner, pause the run or touch the optimization state.
          if (data.requestId !== undefined) {
            const failed = data.requestId
            if (failed === restoreId) failRestore()
            else if (failed === pendingCapture.current?.id) pendingCapture.current.finish()
            else if (failed === verifyRequest.current) {
              setVerification(prior => prior?.requestId === failed ? { requestId: failed, threshold: prior.threshold, status: 'error',
                issue: data.issue, ...(data.relativeResidual !== undefined && { relativeResidual: data.relativeResidual }) } : prior)
            }
            return
          }
          setError(data)
          setState(data.recoverable ? 'paused' : 'error')
        }
      }
      instance.onerror = () => {
        if (instance !== worker.current || requestId !== previewRequest.current) return
        failRestore()
        setPreviewResult(previous => previous?.problem === problem && previous.restart === restart
          ? previous : { problem, restart, failed: true })
        setError({ issue: 'workerError' })
        setState('error')
      }
      instance.postMessage({ type: 'preview', requestId, problem, engine: requestedEngine.current,
        ...(levelSet && { levelSet }) } satisfies WorkerCommand3D)
      if (saved && restoreId !== undefined) instance.postMessage({
        type: 'restore', requestId: restoreId, frame: { iteration: saved.frame.iteration, done: saved.frame.done,
          density: saved.frame.density, vonMises: saved.frame.vonMises },
        solver: saved.solver, mesh: saved.refinedMesh, phi: saved.frame.phi,
        runStress: { maxStressMPa: saved.runStressMPa },
      } satisfies WorkerCommand3D)
    } catch {
      failRestore()
      setPreviewResult({ problem, restart, failed: true })
      setState('error')
    }
    return () => {
      if (worker.current === instance) {
        worker.current = null
        pendingCapture.current?.finish()
      }
      instance?.terminate()
    }
  }, [canPrepare, problem, restart, levelSet, domainFraction])

  useEffect(() => {
    if (!buildSurface || !surfaceInput || exported) return
    const input = surfaceInput
    const requestId = ++surfaceRequest.current
    let instance: Worker | undefined
    function receive(result: SurfaceEvent3D) {
      if (requestId === surfaceRequest.current && result.requestId === requestId) {
        setSurfaceResult({ input, result, frame })
      }
    }
    try {
      instance = new Worker(new URL('../workers/surface3dWorker.ts', import.meta.url), { type: 'module' })
      instance.onmessage = ({ data }: MessageEvent<SurfaceEvent3D>) => receive(data)
      instance.onerror = () => receive({ type: 'error', requestId })
      instance.postMessage({ ...input, requestId } satisfies SurfaceRequest3D)
    } catch {
      receive({ type: 'error', requestId })
    }
    return () => {
      surfaceRequest.current++
      instance?.terminate()
    }
  }, [buildSurface, surfaceInput, exported, frame])

  useEffect(() => {
    if (!active && state === 'running') {
      worker.current?.postMessage({ type: 'pause' } satisfies WorkerCommand3D)
      setState('pausing')
    }
  }, [active, state])

  const solverOccupied = solverBusy || verifying || restoring || (canPrepare && (pendingPreview || waitingForEngine))
  useEffect(() => onSolverBusyChange?.(solverOccupied), [onSolverBusyChange, solverOccupied])

  /** Invalidate a verification in flight and drop the shown result. */
  function clearVerification() {
    verifyRequest.current++
    setVerification(undefined)
  }

  function clearRun() {
    pendingRestore.current = undefined
    setRestoring(false)
    clearVerification()
    replay.current = undefined
    setRestoredComplete(false)
    setHeldStress(undefined)
    setContinuedStress(undefined)
    setFrame(undefined)
    setStressFrame(undefined)
    setPerf(undefined)
    setRefinedMesh(undefined)
    setSamples([])
    setError(undefined)
    setState('ready')
  }

  function reset() {
    clearRun()
    setRestart(current => current + 1)
  }

  function setParam(key: keyof SimpParams3D, value: SimpParams3D[keyof SimpParams3D]) {
    clearRun()
    if (key === 'rmin') setRminManual(true)
    setParams(current => ({ ...current, [key]: value }))
  }

  function changeBranching(enabled: boolean, strength: number) {
    clearRun()
    setBranchingOn(enabled)
    setBranchingStrength(strength)
  }

  function changeOverhang(direction?: BuildDirection3D) {
    clearRun()
    setOverhang(direction)
  }

  function changeStressLimit(enabled: boolean, valueMPa?: number) {
    // A paused or finished fine-grid SIMP design is kept: the change is offered as an in-place continuation.
    // Anything else (no run yet, running, coarse sequencing stage, an error) restarts with the built-in warm-up.
    if (canContinueStress) setHeldStress(prior => prior ?? { maxStressMPa: problemStressMPa })
    else clearRun()
    setStressLimitOn(enabled)
    if (valueMPa !== undefined) setStressLimitManual(valueMPa)
  }

  function resetBoundaryHistory(caseCount = 1) {
    setHistory(undefined)
    selectCase('')
    setSelectedTarget(undefined)
    highlightFeature()
    setPlacementIssue(undefined)
    nextCase.current = caseCount + 1
  }

  function changeBoundary(next: Boundary3D | 'undo' | 'redo') {
    clearRun()
    setSelectedTarget(undefined)
    highlightFeature()
    setPlacementIssue(undefined)
    setHistory(current => changeBoundary3D(current ?? boundaryHistory3D(presetProblem), next))
  }

  function chooseTool(next: EditTool3D) {
    setTool(next)
    setPlacementIssue(undefined)
    setSelectedTarget(undefined)
    if (next === 'orbit' || next === 'keepIn') return
    setBoundaryMode(next)
    const required = requiredSelection3D(next, draft)
    if (required) setSelection(required)
  }

  function changeDraft(next: BoundaryDraft3D, mode?: 'load' | 'support') {
    setDraft(next)
    setPlacementIssue(undefined)
    if (!mode) return
    const required = requiredSelection3D(mode, next)
    if (required) setSelection(required)
  }

  function placeFeature(mode: Exclude<EditTool3D, 'orbit'>, target?: BoundaryTarget3D) {
    if (mode === 'keepIn') {
      if (!target) throw new ProblemError3D('region3dError')
      resolveTarget(target)
      const number = nextKeepIn.current++
      changeBoundary({ ...design, keepInRegions: [...design.keepInRegions ?? [], { id: `keep-in-${number}`, number, target }] })
      return
    }
    const id = `boundary-${nextFeature.current}`
    if (mode === 'support') {
      if (!target || (draft.support === 'pin' && target.kind !== 'bore')) throw new ProblemError3D('region3dError')
      const support: SupportRegion3D = draft.support === 'roller' ? { id, kind: 'roller', target, axis: draft.rollerAxis }
        : draft.support === 'pin' && target.kind === 'bore' ? { id, kind: 'pin', target, restraint: draft.pin }
        : { id, kind: 'fixed', target }
      compileSupportRegion3D(support, resolveTarget(target))
      changeBoundary({ ...design, supportRegions: [...design.supportRegions ?? [], support] })
    } else {
      let load: LoadRegion3D
      if (draft.load === 'gravity') {
        if (!validForceMagnitude3D(norm3D(draft.gravity))) throw new ProblemError3D('forceMagnitude3dError')
        load = { id, kind: 'gravity', acceleration: draft.gravity }
      } else {
        if (!target) throw new ProblemError3D('region3dError')
        switch (draft.load) {
          case 'force':
            load = { id, kind: 'force', target, vector: draft.force }
            break
          case 'torque':
            if (target.kind === 'point' && !target.radiusMm) target = { ...target, radiusMm: 1.5 * Math.max(...cellSize(grid)) }
            load = { id, kind: 'torque', target, axis: draft.torqueAxis, momentNm: draft.moment }
            break
          case 'pressure':
            if (target.kind !== 'face') throw new ProblemError3D('region3dError')
            load = { id, kind: 'pressure', target, pressureMPa: draft.pressure }
            break
          case 'bearing': {
            if (target.kind !== 'bore') throw new ProblemError3D('region3dError')
            const radial = perpendicular3D(draft.bearing, unit3D(target.axis))
            if (draft.projectBearing && norm3D(radial) < 1e-8 * norm3D(draft.bearing)) throw new ProblemError3D('direction3dError')
            load = { id, kind: 'bearing', target, vector: draft.projectBearing ? scale3D(unit3D(radial), norm3D(draft.bearing)) : draft.bearing }
            break
          }
        }
        compileSurfaceLoad3D(load, resolveTarget(target))
      }
      changeBoundary({ ...design, loadCases: design.loadCases.map(loadCase => loadCase.id === activeCase.id
        ? { ...loadCase, loads: [...loadCase.loads ?? [], load] } : loadCase) })
    }
    nextFeature.current++
    setSelectedTarget(target)
  }

  function editPlacement(place: () => void) {
    try { place() }
    catch (error) { setPlacementIssue(error instanceof ProblemError3D ? error.code : 'region3dError') }
  }

  function applyAt(mode: 'load' | 'support', selection: SelectionMode3D, point: Vector3D, radius: number) {
    editPlacement(() => {
      if (mode === 'load' && draft.load === 'gravity') { placeFeature(mode); return }
      const target = coordinatesMm3D(point, radius, 'mm', grid)
      const resolved = selection === 'point' ? target : selection === 'face'
        ? getPicker().faceNear(target.center, target.radiusMm) : getPicker().boreNear(target.center, target.radiusMm)
      placeFeature(mode, resolved)
    })
  }

  function removeFeature(entry: BoundaryEntry3D) {
    changeBoundary(removeBoundaryEntry3D(design, entry))
  }

  function highlightFeature(target?: BoundaryTarget3D, loadId?: string, keepInId?: string) {
    setHoveredTarget(target)
    setHoveredLoad(loadId)
    setHoveredKeepIn(keepInId)
  }

  function remeshBoundary(nextGrid: Grid3D, voidMask: Uint8Array) {
    setSelectedTarget(undefined)
    highlightFeature()
    setHistory(current => current && boundaryHistory3D(remapBoundary3D(current.present, grid, nextGrid, voidMask)))
  }

  function remeshPreset(nextSize: ModelSize3D, nextResolution: number, nextType: ElementType3D) {
    if (!history) return
    const nextGrid = resolvePresetGrid3D(preset, nextResolution, nextType === 'adaptiveTet4', nextSize).grid
    const nextPreset = makePreset3D(preset, nextGrid, params, materials[material], nextType)
    remeshBoundary(nextGrid, brickMasks3D(nextPreset).voidMask)
  }

  function selectPreset(next: Preset3D) {
    fileRevision.current++
    importWorker.current?.terminate()
    importWorker.current = null
    setImportStatus(undefined)
    const engineering = isEngineeringPreset3D(next)
    const engineeringSwitch = engineering || isEngineeringPreset3D(preset)
    if (imported || engineeringSwitch) {
      setSize(presetSize3D(next))
      setSections([1, 1, 1])
      setAdaptive(undefined)
    }
    setImported(undefined)
    clearRun()
    // Engineering presets ship 3-6 load cases; the next user case continues after them (never a duplicate id).
    resetBoundaryHistory(presetLoadCaseCount3D(next))
    setRminManual(false)
    setPreset(next)
    setParams(current => ({
      ...current,
      volFrac: ImplicitSetup ? skeletal ? presetVolumeFraction3D(next, true) : defaultLiquidVolume3D
        : engineeringSwitch ? presetVolumeFraction3D(next) : current.volFrac,
      symmetry: ImplicitSetup || engineering || incompatibleSymmetry(next, current.symmetry,
        resolvePresetGrid3D(next, resolution, isAdaptive, engineeringSwitch || imported ? presetSize3D(next) : size).grid)
        ? presetSymmetry3D(next, !!ImplicitSetup) : current.symmetry,
      preserveBoundaryMaterial: ImplicitSetup && engineeringSwitch ? !(skeletal && engineering) : current.preserveBoundaryMaterial,
    }))
  }

  function requestImport(source: ImportRequest3D['source'], mask: ImportRequest3D['mask'], nextResolution: number,
    nextElement: ElementType3D, replaceModel = false) {
    importWorker.current?.terminate()
    importWorker.current = null
    setImportStatus('cadReading')
    const adaptive = nextElement === 'adaptiveTet4'
    // Studio (index 4) is implicit-only; CAD voxelization has just the four structured tiers.
    const tiers = adaptive ? adaptiveResolutions3D : resolutions3D
    const level = Math.max(0, Math.min(nextResolution, tiers.length - 1))
    const tier = tiers[level]
    try {
      const job = new Worker(new URL('../workers/cadImport3dWorker.ts', import.meta.url), { type: 'module' })
      importWorker.current = job
      function receive(data: ImportEvent3D) {
        if (importWorker.current !== job) return
        job.terminate()
        importWorker.current = null
        if (data.type === 'error') {
          setImportStatus(data.budget ? 'cadGridBudget' : 'cadModelError')
          return
        }
        const { result } = data
        clearRun()
        if (replaceModel) {
          resetBoundaryHistory()
          setMode('auto')
          setSections([1, 1, 1])
          chooseTool('support')
          setSelection('face')
          setParams(current => ({ ...current, symmetry: 'none', preserveBoundaryMaterial: true }))
        } else {
          remeshBoundary(result.grid, result.passiveVoid)
        }
        if (result.mask) setMaskMode(result.mask.mode)
        setImported(result)
        setResolution(level)
        setElementType(nextElement)
        setImportStatus(undefined)
      }
      job.onmessage = ({ data }: MessageEvent<ImportEvent3D>) => receive(data)
      job.onerror = () => receive({ type: 'error', budget: false })
      job.postMessage({ source, mask, tier, adaptive } satisfies ImportRequest3D)
    } catch {
      importWorker.current?.terminate()
      importWorker.current = null
      setImportStatus('cadModelError')
    }
  }

  function changeResolution(value: number) {
    if (imported) requestImport(imported.source, imported.mask, value, elementType)
    else { clearRun(); remeshPreset(size, value, elementType); setResolution(value) }
  }

  function changeSize(key: Dimension, value: number) {
    clearRun()
    const next = { ...size, [key]: value }
    const nextGrid = resolvePresetGrid3D(preset, resolution, isAdaptive, next).grid
    if (design.supportRegions?.length || design.loadCases.some(load => load.loads?.length)
      || nextGrid.nelx !== grid.nelx || nextGrid.nely !== grid.nely || nextGrid.nelz !== grid.nelz) {
      remeshPreset(next, resolution, elementType)
    }
    setSize(next)
  }
  function changeMaterial(value: MaterialId) { clearRun(); setMaterial(value) }
  function changeImplicit(next: ImplicitSettings) {
    const previous = implicitSettings.style
    if (next.style !== previous) {
      // The TPMS and Shell + TPMS styles keep their own lattice, cell, grading and shell values.
      const latticeOf = (source: ImplicitSettings) =>
        Object.fromEntries(latticeFields3D.map(key => [key, source[key]])) as Partial<ImplicitSettings>
      if (previous) latticeMemory.current[previous] = latticeOf(implicitSettings)
      const remembered = next.style && latticeMemory.current[next.style]
      next = { ...next, ...(remembered ?? (next.style === 'shellInfill' ? shellInfillDefaults : latticeOf(initialImplicitSettings3D))) }
    }
    // Skeletal Bionic <-> Shell + TPMS: the same solve and field, so the run (frame, stress, density) is kept.
    if (next.style !== previous && !(usesSkeletalSolver(previous) && usesSkeletalSolver(next.style))) {
      clearRun()
      const useSimp = usesSkeletalSolver(next.style)
      setRminManual(false)
      // Disarm the skeletal constraints and print filter when changing solver styles.
      if (!useSimp) {
        setBranchingOn(false)
        setStressLimitOn(false)
        setOverhang(undefined)
      }
      // Rebuild from the defaults instead of spreading `current`: the Phase 16 skeletal fields
      // (betaMax, continuation, penalStart, solveTolerance, liteFrames, sequencing, branching)
      // would otherwise survive in the liquid and TPMS parameters. Only the symmetry carries over.
      setParams(current => ({
        ...defaultParams3D, ...(useSimp ? skeletalParams3D : { heaviside: false }),
        symmetry: current.symmetry,
        volFrac: useSimp ? presetVolumeFraction3D(preset, true) : defaultLiquidVolume3D,
        preserveBoundaryMaterial: !useSimp || !!imported || !isEngineeringPreset3D(preset),
      }))
    }
    setImplicitSettings(next)
  }
  function setThreshold(threshold: number) { setSettings(current => ({ ...current, threshold })) }

  function openExport() {
    if (state === 'running') send('pause')
    setExportOpen(true)
  }

  // The stress map needs full display frames; lite frames (every iteration except every fifth) defer stress.
  const wantsDisplay = skeletal && implicitColor === 'stress'
  const displaySent = useRef(false)
  useEffect(() => { stateRef.current = state }, [state])
  useEffect(() => {
    // Switching to or from the stress map mid-run upgrades or relaxes the frame cadence in place.
    if (stateRef.current !== 'running' || !worker.current) return
    displaySent.current = wantsDisplay
    worker.current.postMessage({ type: 'start', display: wantsDisplay } satisfies WorkerCommand3D)
  }, [wantsDisplay])
  // A fresh worker starts with lite cadence.
  useEffect(() => { displaySent.current = false }, [canPrepare, problem, restart, levelSet])

  function send(type: 'start' | 'pause' | 'step' | 'refine') {
    if (!worker.current || restoring || loadingProject || (solverBlocked && type !== 'pause')) return
    if (restoredComplete && !stressPending && state === 'complete' && (type === 'start' || type === 'step')) {
      reset()
      replay.current = type
      return
    }
    if (error?.recoverable) setError(undefined)
    try {
      if (type === 'start' || type === 'step') chooseTool('orbit')
      if ((type === 'start' || type === 'step') && stressPending && frame) {
        setRestoredComplete(false)
        // Continue the current design in place under the selected limit, then run or step it.
        worker.current.postMessage({ type: 'continue', extraIterations: continueStressIterations3D,
          ...(selectedStressMPa !== undefined && { stressConstraint: { maxStressMPa: selectedStressMPa } }) } satisfies WorkerCommand3D)
        clearVerification()
        setContinuedStress({ maxStressMPa: selectedStressMPa,
          maxIter: Math.max(continuedStress?.maxIter ?? solverParams.maxIter, frame.iteration + continueStressIterations3D) })
      }
      setState(type === 'start' ? 'running' : type === 'pause' ? 'pausing' : type === 'refine' ? 'refining' : 'stepping')
      // Pause and manual steps always publish a full frame; only the running cadence needs the flag.
      const display = type === 'start' && (wantsDisplay || displaySent.current) ? { display: wantsDisplay } : undefined
      if (display) displaySent.current = wantsDisplay
      worker.current.postMessage({ type, ...(type === 'refine' && { threshold: settings.threshold }), ...display } satisfies WorkerCommand3D)
    } catch {
      setError({ issue: 'workerError' })
      setState('error')
    }
  }

  // Re-FEA uses the solver's solid topology for both skeletal styles, at their shared iso-level.
  const verifyThreshold = !ImplicitSetup ? settings.threshold : skeletal ? skeletalImplicitThreshold : liquid ? 0.5 : settings.threshold
  const canVerify = !!frame && (state === 'paused' || state === 'complete') && !verifying && !restoring && !loadingProject && !solverBlocked
  function verify() {
    if (!worker.current || !canVerify) return
    const requestId = ++verifyRequest.current
    const threshold = verifyThreshold
    setVerification({ requestId, threshold, status: 'pending' })
    try {
      worker.current.postMessage({ type: 'verify', requestId, threshold } satisfies WorkerCommand3D)
    } catch {
      setVerification({ requestId, threshold, status: 'error', issue: 'workerError' })
    }
  }

  function toggleEngine() {
    if (!worker.current || !engine) return
    requestedEngine.current = engine === 'wasm' ? 'js' : 'wasm'
    setEngine(undefined)
    worker.current.postMessage({ type: 'engine', engine: requestedEngine.current } satisfies WorkerCommand3D)
  }

  const issue = !stable ? 'support3dError' : preview?.issue ?? (error?.recoverable ? undefined : error?.issue) ?? (currentPreview?.failed ? 'workerError' : undefined)
  const canContinueStress = !!frame && (state === 'paused' || state === 'complete') && frame.stage !== 'coarse' && stressLimitAllowed
    && !verifying && !restoring && !loadingProject && !solverBlocked && !issue && !!worker.current
  const stressPending = !!(heldStress || continuedStress) && runStressMPa !== selectedStressMPa
  const canRun = !solverBlocked && !importing && (!!imported || !fitted.impossible) && !pendingPreview && !waitingForEngine && !issue && !verifying && !restoring && !loadingProject
    && (state === 'ready' || state === 'paused' || (restoredComplete && state === 'complete'))
  useEffect(() => {
    if (!replay.current || !canRun || !engine) return
    const action = replay.current
    replay.current = undefined
    send(action)
  }, [canRun, engine])
  const forceMagnitudeError = t('forceMagnitude3dError')
    .replace('{min}', significant(minForceMagnitude3D)).replace('{max}', number(maxForceMagnitude3D))
  const displayedIssue = issue ?? error?.issue
  const issueText = !imported && fitted.impossible ? t('cadGridBudget') : displayedIssue === 'forceMagnitude3dError' ? forceMagnitudeError
    : displayedIssue && t(displayedIssue).replace('{limit}', number(maxCellAspectRatio3D))
  const symmetryNote = preset === 'lBracket3d' ? 'lBracketSymmetry3d' : preset === 'aeroBracket' ? 'aeroBracketSymmetry3d' : undefined
  const meshElements = isAdaptive ? meshStats?.elements : elementCount(grid, elementType)
  const meshNodes = isAdaptive ? meshStats?.nodes : nodeCount(grid)
  const filterRadiusMm = solverParams.rmin * Math.min(...cellSize(grid))
  const studioGrid = useMemo(() => presetStudioGrid3D(preset, size), [preset, size])
  const studio = useMemo(() => studioMemoryGate3D(studioGrid, elementType), [studioGrid, elementType])
  // A preset, size or element-type change can push an already selected Studio tier over the memory budget:
  // step back to Ultra so an over-budget run can never start.
  useEffect(() => {
    if (resolution !== studioTier3D || studio.allowed || imported) return
    clearRun()
    remeshPreset(size, studioTier3D - 1, elementType)
    setResolution(studioTier3D - 1)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studio.allowed, resolution])
  const branchingControl: BranchingControlProps = { enabled: branchingOn, strength: branchingStrength,
    change: changeBranching, unavailable: !branchingAllowed && !ImplicitSetup }
  const stressLimitControl: StressLimitControlProps = { enabled: stressLimitActive, valueMPa: stressLimitMPa, yieldMPa,
    change: changeStressLimit, heavisideHint: !ImplicitSetup && !params.heaviside,
    ...(stressPending && { continuation: { label: selectedStressMPa === undefined ? 'continueNoStress3d' : 'continueStress3d',
      disabled: !canContinueStress, run: () => send('start') } }) }
  const overhangControl: OverhangControlProps = { direction: activeOverhang, requested: overhang, grid, symmetry: params.symmetry,
    unavailable: !overhangAllowed, status: frame?.overhang ?? preview?.overhang, change: changeOverhang }
  // Lite frames defer stress: keep showing the safety factors of the latest full frame instead of blanking them.
  const metricFrame = useMemo(() => frame && stressFrame && !frame.vonMises.length ? { ...frame,
    maxVonMises: stressFrame.maxVonMises, p95VonMises: stressFrame.p95VonMises,
    metrics: { ...frame.metrics, safetyFactor: stressFrame.metrics.safetyFactor, p95SafetyFactor: stressFrame.metrics.p95SafetyFactor,
      interiorMaxVonMises: stressFrame.metrics.interiorMaxVonMises, interiorSafetyFactor: stressFrame.metrics.interiorSafetyFactor,
      peakNearBoundary: stressFrame.metrics.peakNearBoundary },
    // Lite frames defer the stress-limit measurement as well.
    stressConstraint: frame.stressConstraint ?? stressFrame.stressConstraint,
  } : frame, [frame, stressFrame])
  // Perf HUD: the stage grid (coarse frames carry their own), a kernel-memory estimate and an ETA upper bound.
  const stageGrid = frame?.grid ?? grid
  const kernelMb = useMemo(() => {
    if (elementType === 'adaptiveTet4') return undefined
    try { return estimateStructuredBytes(stageGrid, elementType) / MiB } catch { return undefined }
  }, [stageGrid, elementType])
  const etaMs = frame && state === 'running' ? estimateEtaMs({
    iteration: frame.iteration, maxIter: continuedStress?.maxIter ?? solverParams.maxIter, iterMs: perf?.ema, stage: frame.stage,
    sequencing: solverParams.sequencing, fineRatio: elementCount(grid) / Math.max(1, elementCount(stageGrid)),
  }) : undefined
  const metrics = [
    ['elementCount3d', 'hint3dElementCount', number(meshElements), ''],
    ['iteration', 'tipIteration', number(frame?.iteration), ''],
    ['compliance', 'tipCompliance', significant(frame?.compliance), `${t('N')}·${t('mm')}`],
    ['volume', 'tipVolume', fixed(frame && frame.volFrac * 100 / domainFraction, 1), '%'],
    ['change', 'tipChange', fixed(frame?.change, 4), ''],
    ['time', 'tipTime', fixed(frame?.iterMs, 1), t('ms')],
    ['peakStress', 'hint3dStress', significant(frame?.maxVonMises), t('MPa')],
  ] as const
  const title = imported?.source.name ?? t(preset)
  const projectMode = ImplicitSetup ? 'implicit3d' : 'fem3d'
  const projectBusy = solverBusy || verifying || importing || restoring || loadingProject
  const canSave = !projectBusy && !saving && !reporting
  const canReport = canSave && !!metricFrame

  function captureSolver(): Promise<Solved3D['solver']> {
    if (!worker.current || !frame || frame.stage === 'coarse' || (state !== 'paused' && state !== 'complete')) {
      return Promise.resolve(undefined)
    }
    if (pendingCapture.current) return pendingCapture.current.promise
    const id = --projectSequence.current
    let complete!: (solver?: Solved3D['solver']) => void
    const promise = new Promise<Solved3D['solver']>(resolve => { complete = resolve })
    const finish = (solver?: Solved3D['solver']) => {
      clearTimeout(timer)
      pendingCapture.current = undefined
      complete(solver)
    }
    const timer = setTimeout(finish, 4000)
    pendingCapture.current = { id, finish, promise }
    try { worker.current.postMessage({ type: 'capture', requestId: id } satisfies WorkerCommand3D) }
    catch { finish() }
    return promise
  }

  async function snapshotProject() {
    const solver = await captureSolver()
    return buildProject3D({
      mode: projectMode, title: imported?.source.name ?? preset,
      model: imported ? { kind: 'cad', ...imported } : { kind: 'preset', preset, size },
      mesh: { elementType, resolution, adaptive: adaptiveOverride },
      material, params,
      controls: { rminManual, branching: { enabled: branchingOn, strength: branchingStrength },
        stressLimit: { enabled: stressLimitOn, manualMPa: stressLimitManual }, overhang },
      ...(ImplicitSetup && { implicit: { settings: implicitSettings, latticeMemory: { ...latticeMemory.current },
        surfaceTension, color: implicitColor, exportResolution: implicitResolution } }),
      view: { mode, sections: [sections[0], sections[1], sections[2]], ...settings, renderQuality },
      boundary: history?.present,
    }, { state, frame: metricFrame, stressFrame, samples, solver, refinedMesh, runStressMPa, verification })
  }

  function applyProject(project: Project3D) {
    fileRevision.current++
    importWorker.current?.terminate()
    importWorker.current = null
    setImportStatus(undefined)
    pendingCapture.current?.finish()
    clearRun()
    resetBoundaryHistory()
    chooseTool('orbit')
    setExportOpen(false)
    setReportNotice(undefined)
    setProjectError(undefined)
    setProjectNotice('projectLoaded3d')
    const { model, mesh, controls, implicit, view, boundary, solved } = project
    if (model.kind === 'preset') {
      setImported(undefined)
      setPreset(model.preset)
      setSize(model.size)
    } else {
      const { kind: _kind, origin, ...cad } = model
      setImported({ ...cad, passiveVoid: cad.passiveVoid.slice(), origin: [...origin] })
      setMaskMode(cad.mask?.mode ?? 'outside')
    }
    setElementType(mesh.elementType)
    setResolution(mesh.resolution)
    setAdaptive(mesh.adaptive)
    setMaterial(project.material)
    setParams(project.params)
    setRminManual(controls.rminManual)
    setBranchingOn(controls.branching.enabled)
    setBranchingStrength(controls.branching.strength)
    setStressLimitOn(controls.stressLimit.enabled)
    setStressLimitManual(controls.stressLimit.manualMPa)
    setOverhang(controls.overhang)
    if (implicit) {
      setImplicitSettings(implicit.settings)
      latticeMemory.current = { ...implicit.latticeMemory }
      setSurfaceTension(implicit.surfaceTension)
      setImplicitColor(implicit.color)
      setImplicitResolution(implicit.exportResolution)
    }
    setMode(view.mode)
    setSections(view.sections)
    setSettings({ threshold: view.threshold, smoothing: view.smoothing })
    setRenderQuality(view.renderQuality)
    const suffix = (ids: readonly string[], prefix: string, initial: number) => ids.reduce((next, id) => {
      const match = id.startsWith(prefix) ? Number(id.slice(prefix.length)) : 0
      return Number.isSafeInteger(match) && match < Number.MAX_SAFE_INTEGER ? Math.max(next, match + 1) : next
    }, initial)
    if (boundary) {
      setHistory(boundaryHistory3D(boundary))
      nextCase.current = suffix(boundary.loadCases.map(load => load.id), 'case-', 2)
      nextFeature.current = suffix([...(boundary.supportRegions ?? []), ...boundary.loadCases.flatMap(load => load.loads ?? [])]
        .map(feature => feature.id), 'boundary-', 1)
      nextKeepIn.current = suffix((boundary.keepInRegions ?? []).map(region => region.id), 'keep-in-', 1)
      for (const region of boundary.keepInRegions ?? []) nextKeepIn.current = Math.max(nextKeepIn.current, region.number + 1)
    } else if (model.kind === 'preset') nextCase.current = presetLoadCaseCount3D(model.preset) + 1
    pendingRestore.current = solved
    setRestoring(!!solved)
    setLoadingProject(false)
    setRestoredComplete(solved?.state === 'complete')
    if (solved) {
      const selected = controls.stressLimit.enabled ? controls.stressLimit.manualMPa ?? defaultStressLimit3D(materials[project.material].yieldMPa) : undefined
      const maxIter = solved.solver?.kind === 'simp' ? solved.solver.maxIter : project.params.maxIter
      if (maxIter > project.params.maxIter || solved.runStressMPa !== selected) {
        setContinuedStress({ maxStressMPa: solved.runStressMPa, maxIter })
      }
      const restored = { ...solved.frame, displacements: [], iterMs: 0 }
      setFrame(restored)
      if (restored.vonMises.length) setStressFrame(restored)
      setSamples(solved.samples)
      setRefinedMesh(solved.refinedMesh)
      setState(solved.state)
    }
    setRestart(revision => revision + 1)
  }

  useEffect(() => {
    if (!active || !projectRequest || consumedProject.current === projectRequest.id) return
    consumedProject.current = projectRequest.id
    applyProject(projectRequest.project)
    onProjectConsumed?.(projectRequest.id)
  }, [active, projectRequest, onProjectConsumed])

  const snapshotRef = useRef(snapshotProject)
  useLayoutEffect(() => { snapshotRef.current = snapshotProject })
  useEffect(() => {
    if (!autosave || !active || projectBusy || pendingPreview || typeof window === 'undefined' ||
      (frame && state !== 'paused' && state !== 'complete')) return
    try { if (!window.indexedDB) return } catch { return }
    let cancelled = false
    const timer = setTimeout(async () => {
      const project = await snapshotRef.current()
      if (!cancelled) await autosaveStore.write(project)
    }, 1200)
    return () => { cancelled = true; clearTimeout(timer) }
  }, [autosave, active, projectBusy, pendingPreview, frame, state, problem, implicitSettings, implicitColor, sections, settings,
    renderQuality, implicitResolution, verification, restart, autosaveStore])

  async function saveProject() {
    setSaving(true)
    setProjectError(undefined)
    setProjectNotice(undefined)
    try {
      const project = await snapshotProject()
      download(serializeProject3D(project), 'topostudio.json', 'application/json', 'topostudio-' + projectSlug3D(title))
      setProjectNotice('projectSaved3d')
    } catch { setProjectError('projectSaveError3d') }
    finally { setSaving(false) }
  }

  async function loadProject(file?: File) {
    if (!file) return
    const revision = ++fileRevision.current
    setLoadingProject(true)
    try {
      const project = parseProject3D(await file.text())
      if (fileRevision.current !== revision) return
      if (project.mode === projectMode) applyProject(project)
      else if (openProject) openProject(project)
      else throw new ProjectError3D('mode')
    } catch (error) {
      if (fileRevision.current === revision) {
        setProjectNotice(undefined)
        setProjectError(error instanceof ProjectError3D ? error : new ProjectError3D('json'))
      }
    } finally { if (fileRevision.current === revision) setLoadingProject(false) }
  }

  async function report() {
    if (!metricFrame || !canReport) return
    setReporting(true)
    setReportNotice(undefined)
    try {
      const { buildReportData3D, generateReport3D, captureReportImage3D, afterPaint3D } = await import('../export/report3d')
      const timestamp = new Date()
      const capture = () => viewportCapture.current?.capture()
      const primary = await captureReportImage3D(capture)
      const secondaryKind = ImplicitSetup && implicitSettings.style === 'shellInfill' ? 'cutaway'
        : (ImplicitSetup ? skeletal && stressSource : surface?.triangles.length && (frame?.vonMises.length || stressFrame?.vonMises.length))
          ? 'stress' : undefined
      let secondary: string | undefined
      if (secondaryKind) {
        try {
          flushSync(() => setCaptureOverride(secondaryKind === 'cutaway' ? { sections: cutawaySections }
            : ImplicitSetup ? { color: 'stress' } : { mode: 'stress' }))
          await afterPaint3D()
          secondary = await captureReportImage3D(capture)
        } finally { flushSync(() => setCaptureOverride(undefined)) }
      }
      const data = buildReportData3D({ title, timestamp, elementType, grid, nodes: meshNodes, elements: meshElements,
        material, params, solverParams: { ...problem.params, maxIter: continuedStress?.maxIter ?? problem.params.maxIter },
        filterRadiusMm, boundary: design, implicit: ImplicitSetup ? implicitSettings : undefined, cutaway,
        frame: { ...metricFrame, stage: metricFrame.stage === 'fine' ? 'fine' : undefined }, samples, domainFraction,
        engine, runStressMPa, verification: verification?.status === 'done' ? verification : undefined,
        secondary: secondaryKind, stressReference: ImplicitSetup ? implicit.field?.stressReference
          : metricFrame.p95VonMises || metricFrame.maxVonMises }, language)
      await generateReport3D(data, { primary, secondary }, timestamp)
      setReportNotice('reportSaved3d')
    } catch { setReportNotice('reportFailed3d') }
    finally { setReporting(false) }
  }

  const projectReason = { json: 'projectErrorJson3d', format: 'projectErrorFormat3d', version: 'projectErrorVersion3d',
    mode: 'projectModeMismatch3d', dimensions: 'projectErrorDimensions3d', field: 'projectErrorField3d' } as const
  const projectActions = <>
    <input ref={fileInput} className="project-file-3d" type="file" hidden accept=".json,.topostudio.json,application/json"
      onChange={event => {
        const file = event.currentTarget.files?.[0]
        event.currentTarget.value = ''
        void loadProject(file)
      }} />
    <Tooltip message="hint3dSaveProject"><button type="button" className="tool-button project-button-3d"
      title={t('saveProject3d')} disabled={!canSave} onClick={saveProject}>{t('saveProject3d')}</button></Tooltip>
    <Tooltip message="hint3dLoadProject"><button type="button" className="tool-button project-button-3d"
      title={t('loadProject3d')} disabled={!canSave} onClick={() => fileInput.current?.click()}>{t('loadProject3d')}</button></Tooltip>
    <Tooltip message="hint3dReportPdf"><button type="button" className="tool-button project-button-3d"
      title={t('reportPdf3d')} aria-busy={reporting} disabled={!canReport} onClick={report}>
      {t(reporting ? 'reportGenerating3d' : 'reportPdf3d')}</button></Tooltip>
  </>

  const kpi = metricFrame?.metrics
  const safety = kpi?.safetyFactor
  const editorId = ImplicitSetup ? 'implicit-3d' : '3d'
  const geometry = <section className={ImplicitSetup ? 'implicit-dimensions-3d' : undefined}>
    <h3>{t('geometry')}</h3>
    {dimensions.map(([key, label]) => <LabeledControl key={key} id={`${key}-${editorId}`} name={`${t(label)} (${lengthLabel})`} tip="hint3dDimensions">
      <LengthInput id={`${key}-${editorId}`} value={grid[key]} readOnly={!!imported}
        describedBy={`aspect-ratio-${editorId}`} onChange={value => changeSize(key, value)} />
    </LabeledControl>)}
    <Tooltip message="tipProportionalGrid" info={t('resolution')}>
      <span id={`aspect-ratio-${editorId}`} className="hint">{imported || fitted.adjusted
        ? t('proportionalGrid').replace('{grid}', [grid.nelx, grid.nely, grid.nelz].join(' × '))
        : t('aspectRatioHint3d').replace('{limit}', number(maxCellAspectRatio3D))}</span>
    </Tooltip>
  </section>
  const importControls = <>
    <LabeledControl id={`file-units-${editorId}`} name={t('cadFileUnit')} tip="tipCadFileUnit">
      <select id={`file-units-${editorId}`} value={importUnit} onChange={event => setImportUnit(event.target.value as ImportLengthUnit)}>
        {[...lengthUnits, 'in' as const].map(unit => <option key={unit} value={unit}>{t(unit)}</option>)}
      </select>
    </LabeledControl>
    <Tooltip message="tipImport3d"><button type="button" className="tool-button" disabled={importing}
      onClick={() => importFile.current?.click()}>{t('import3d')}</button></Tooltip>
    <input ref={importFile} type="file" accept=".step,.stp,.stl,.obj" hidden onChange={event => {
      const file = event.currentTarget.files?.[0]
      if (file) requestImport({ name: file.name, file, unit: importUnit }, undefined, resolution, elementType, true)
      event.currentTarget.value = ''
    }} />
    {imported && <>
      <p className="hint">{dimensions.map(([key]) => length(grid[key])).join(' × ')} {lengthLabel}</p>
      <p className="hint">{t('cadPlace3d')}</p>
      <LabeledControl id={`cad-mask-${editorId}`} name={t('cadMaskMode')} tip="tipCadMask">
        <select id={`cad-mask-${editorId}`} value={maskMode} disabled={importing} onChange={event => {
          const mode = event.target.value as MaskMode3D
          if (imported.mask) requestImport(imported.source, { ...imported.mask, mode }, resolution, elementType)
          else setMaskMode(mode)
        }}>
          <option value="outside">{t('cadKeepOut')}</option>
          <option value="inside">{t('cadKeepIn')}</option>
        </select>
      </LabeledControl>
      <div className="action-row">
        <Tooltip message="tipCadMask"><button type="button" className="tool-button" disabled={importing}
          onClick={() => maskFile.current?.click()}>{t('importCadMask')}</button></Tooltip>
        {imported.mask && <Tooltip message="tipClearCadMask"><button type="button" className="tool-button" disabled={importing}
          onClick={() => requestImport(imported.source, undefined, resolution, elementType)}>{t('clearCadMask')}</button></Tooltip>}
        <Tooltip message="tipClearCad"><button type="button" className="tool-button" onClick={() => selectPreset(preset)}>{t('clearCad')}</button></Tooltip>
      </div>
      {imported.mask && <p className="hint">{imported.mask.source.name}</p>}
      <input ref={maskFile} type="file" accept=".step,.stp,.stl,.obj" hidden onChange={event => {
        const file = event.currentTarget.files?.[0]
        if (file) requestImport(imported.source, { source: { name: file.name, file, unit: importUnit }, mode: maskMode }, resolution, elementType)
        event.currentTarget.value = ''
      }} />
    </>}
    {importStatus && <p className={importing ? 'hint' : 'error'} role={importing ? 'status' : 'alert'}>{t(importStatus)}</p>}
  </>
  // A finished run either converged or ran out of iterations (possibly with an unmet stress limit): never claim convergence then.
  const budgetReached = state === 'complete' && !!frame?.done && frame.converged === false
  const runLabel = budgetReached ? 'budgetReached3d' : state === 'complete' && frame?.converged ? 'converged3d' : state
  const status = <span className={`status status-${state}${budgetReached ? ' status-budget' : ''}`} role="status"><i />
    {pendingPreview ? t('computingPreview3d') : waitingForEngine ? t('loadingEngine3d') : t(runLabel)}
    {ImplicitSetup && frame && <> · {t('iteration')} {number(frame.iteration)}</>}</span>

  return <div className="antialiased">
    {header(<div className="transport" role="group" aria-label={t('playback')}>
      <Tooltip message={ImplicitSetup ? 'hint3dImplicitPlay' : 'hint3dPlay'}><button type="button" onClick={() => send('start')} disabled={!canRun} className="play"><span aria-hidden="true">▶</span> {t('play')}</button></Tooltip>
      <Tooltip message="hint3dPause"><button type="button" onClick={() => send('pause')} disabled={state !== 'running'}><span aria-hidden="true">Ⅱ</span> {t('pause')}</button></Tooltip>
      <Tooltip message="hint3dStep"><button type="button" onClick={() => send('step')} disabled={!canRun}><span aria-hidden="true">▸│</span> {t('step')}</button></Tooltip>
      <Tooltip message="hint3dReset"><button type="button" onClick={reset} disabled={solverBlocked || state === 'ready'}><span aria-hidden="true">↺</span> {t('reset')}</button></Tooltip>
      {ImplicitSetup && <Tooltip message="hint3dImplicitExport"><button type="button" className="export-trigger"
        disabled={solverBlocked} onClick={openExport}>{t('implicitExportButton3d')}</button></Tooltip>}
    </div>)}
    <main className={`workspace workspace-3d${ImplicitSetup ? ' workspace-implicit-3d' : ''}`}>
      <aside className="controls panel" aria-label={t('setup')}>
        {ImplicitSetup ? <>
          <ImplicitSetup grid={grid} preset={preset} selectPreset={selectPreset} material={material} changeMaterial={changeMaterial}
            volFrac={params.volFrac} changeVolume={value => setParam('volFrac', value)} resolution={resolution} changeResolution={changeResolution}
            studio={studio} studioGrid={studioGrid}
            filterRadius={solverParams.rmin} changeFilterRadius={value => setParam('rmin', value)}
            symmetry={params.symmetry ?? 'none'} changeSymmetry={value => setParam('symmetry', value)}
            settings={implicitSettings} change={changeImplicit} color={implicitColor} changeColor={setImplicitColor}
            renderQuality={renderQuality} changeRenderQuality={setRenderQuality} branching={branchingControl} stressLimit={stressLimitControl}
            overhang={overhangControl}
            fill={implicitFill} frame={metricFrame} threshold={settings.threshold} setThreshold={setThreshold} status={status} geometry={geometry}
            importControls={importControls} importedName={imported?.source.name} importing={importing}
            surfaceTension={surfaceTension} changeSurfaceTension={value => { reset(); setSurfaceTension(value) }} />
          <section>
            <div className="section-header-3d">
              <h3>{t('sections3d')}</h3>
              <Tooltip message="hint3dSectionCutaway"><button type="button" className="tool-button section-cutaway-3d"
                aria-pressed={cutaway} onClick={() => setSections(cutaway ? [1, 1, 1] : cutawaySections)}>
                {t('sectionCutaway3d')}</button></Tooltip>
            </div>
            <SectionPlanes3D sections={sections} setSections={setSections} grid={grid} />
          </section>
        </> : <>
        <h2>{t('setup')}</h2>
        <section>
          <LabeledControl id="solver-engine-3d" name={t('solverEngine3d')} tip="hint3dSolverEngine">
            <button type="button" id="solver-engine-3d" className="solver-engine-badge"
              data-engine={engine} aria-pressed={engine === 'wasm'} onClick={toggleEngine}
              disabled={!engine || !worker.current}>
              {t(engine === 'wasm' ? 'wasmEngine3d' : engine === 'js' ? 'jsEngine3d' : 'loadingEngine3d')}
            </button>
          </LabeledControl>
          <LabeledControl id="preset-3d" name={t('preset')} tip="hint3dPreset">
            <select id="preset-3d" value={imported ? 'imported' : preset} onChange={event => selectPreset(event.target.value as Preset3D)}>
              {imported && <option value="imported">{imported.source.name}</option>}
              {presets3D.map(value => <option key={value} value={value}>{t(value)}</option>)}
            </select>
          </LabeledControl>
          {!imported && <p className="hint">{t(`${preset}Detail`)}</p>}
          {importControls}
          <LabeledControl id="element-type-3d" name={t('elementType3d')} tip="hint3dElementType">
            <select id="element-type-3d" value={elementType} disabled={importing} onChange={event => {
              const next = event.target.value as ElementType3D
              if (imported) {
                requestImport(imported.source, imported.mask, isAdaptive !== (next === 'adaptiveTet4') ? 0 : resolution, next)
                return
              }
              clearRun()
              if (isAdaptive !== (next === 'adaptiveTet4')) {
                remeshPreset(size, 0, next)
                setResolution(0)
                setMode('auto')
              }
              setElementType(next)
            }}>
              {(Object.keys(elementLabels) as ElementType3D[]).map(value => <option key={value} value={value}>{t(elementLabels[value])}</option>)}
            </select>
          </LabeledControl>
          <LabeledControl id="resolution-3d" name={t('resolution')} tip={isAdaptive ? 'hint3dAdaptiveResolution' : 'hint3dResolution'}>
            <select id="resolution-3d" value={resolution} disabled={importing} onChange={event => changeResolution(Number(event.target.value))}>
              {(isAdaptive ? adaptiveResolutions3D : resolutions3D).map((value, i) => {
                const { nelx, nely, nelz } = resolvePresetGrid3D(preset, i, isAdaptive, size).grid
                const divisions = imported ? value : isAdaptive ? [nelx / 2, nely / 2, nelz / 2] : [nelx, nely, nelz]
                return <option key={i} value={i}>{t(qualityLabels3D[i])} · {divisions.join(' × ')}</option>
              })}
            </select>
          </LabeledControl>
          {meshElements !== undefined && meshNodes !== undefined && <Tooltip message="hint3dFrameMemory"><output className="resolution-badge-3d">
            {number(meshElements)} {t('elements')} · {t('frameMemory3d').replace('{size}',
              fixed((16 * meshElements + 24 * meshNodes * problem.loadCases.length) / 2 ** 20, 1))}
          </output></Tooltip>}
        </section>
        {isAdaptive && <section className="adaptive-mesh-3d">
          <h3>{t('adaptiveMeshing3d')}</h3>
          {([['refineLoads', 'adaptiveLoads3d', 'hint3dAdaptiveLoads'], ['refineFeatures', 'adaptiveFeatures3d', 'hint3dAdaptiveFeatures']] as const)
            .map(([key, label, tip]) => <Tooltip key={key} message={tip}><label className="check-field">
              <input type="checkbox" checked={adaptive[key]} onChange={event => {
                clearRun(); setAdaptive({ ...adaptive, [key]: event.target.checked })
              }} />{t(label)}
            </label></Tooltip>)}
          <LabeledControl id="adaptive-depth-3d" name={t('adaptiveDepth3d')} tip="hint3dAdaptiveDepth">
            <select id="adaptive-depth-3d" value={adaptive.maxLevel} onChange={event => {
              clearRun(); setAdaptive({ ...adaptive, maxLevel: event.target.value === '1' ? 1 : 2 })
            }}><option value={1}>{t('adaptiveLevelOne3d')}</option><option value={2}>{t('adaptiveLevelTwo3d')}</option></select>
          </LabeledControl>
          <div className="segmented adaptive-actions-3d">
            <Tooltip message="hint3dGenerateMesh"><button type="button" disabled={pendingPreview || restoring || state === 'refining'}
              onClick={() => { setMode('density'); reset() }}>{t('generateMesh3d')}</button></Tooltip>
            <Tooltip message="hint3dAdaptiveRefine"><button type="button" disabled={!frame || !!issue || restoring || !['paused', 'complete'].includes(state)}
              onClick={() => { setMode('density'); send('refine') }}>{t('adaptiveRefine3d')}</button></Tooltip>
          </div>
          {meshStats && <Tooltip message="hint3dMeshStats"><dl className="mesh-stats-3d" aria-label={t('meshStats3d')}>
            <dt>{t('meshNodes3d')}</dt><dd>{number(meshStats.nodes)}</dd>
            <dt>{t('elementCount3d')}</dt><dd>{number(meshStats.elements)}</dd>
            {(['meshCoarse3d', 'meshMedium3d', 'meshFine3d'] as const).map((key, i) => <div key={key}>
              <dt>{t(key)}</dt><dd>{number(meshStats.levelCounts[i])}</dd>
            </div>)}
            <dt>{t('meshEdges3d')}</dt><dd>{length(meshStats.minEdgeMm)}–{length(meshStats.maxEdgeMm)} {lengthLabel}</dd>
          </dl></Tooltip>}
        </section>}
        <section>
          <LabeledControl id="material-3d" name={t('material')} tip="tipMaterial">
            <select id="material-3d" value={material} onChange={event => changeMaterial(event.target.value as MaterialId)}>
              {materialIds.map(value => <option key={value} value={value}>{t(value)}</option>)}
            </select>
          </LabeledControl>
        </section>
        <section>
          <h3>{t('optimization')}</h3>
          {sliders.map(([key, label, tip, min, max, step]) => <div key={key}>
            <div className="parameter-label">
              <Tooltip message={tip} info={t(label)}><label htmlFor={`${key}-3d`}>{t(label)}</label></Tooltip>
              <output>{key === 'volFrac' ? `${number(Math.round(params[key] * 100))}%`
                : key === 'rmin' ? `${length(filterRadiusMm)} ${lengthLabel}` : number(params[key])}</output>
            </div>
            <input id={`${key}-3d`} type="range" min={min} max={max} step={step} value={params[key]}
              aria-valuetext={key === 'rmin' ? `${length(filterRadiusMm)} ${lengthLabel}` : undefined}
              onChange={event => setParam(key, event.target.valueAsNumber)} />
          </div>)}
          <Tooltip message="tipHeaviside" info={t('heaviside')}><label className="check-field">
            <input type="checkbox" checked={!!params.heaviside} onChange={event => setParam('heaviside', event.target.checked)} />
            {t('heaviside')}
          </label></Tooltip>
          <BoneBranching3D id="bone-branching-3d" {...branchingControl} />
          <StressLimit3D id="stress-limit-3d" {...stressLimitControl} />
          <Overhang3D id="overhang-3d" {...overhangControl} />
          <LabeledControl id="symmetry-3d" name={t('symmetry')} tip="hint3dSymmetry">
            <select id="symmetry-3d" value={params.symmetry} disabled={!!imported} aria-describedby={symmetryNote ? 'symmetry-note-3d' : undefined}
              onChange={event => setParam('symmetry', event.target.value as Symmetry3D)}>
              {(Object.keys(symmetryLabels3D) as Symmetry3D[]).map(value => <option key={value} value={value}
                disabled={incompatibleSymmetry(preset, value, grid) ||
                  !!activeOverhang && overhangSymmetryConflict3D(activeOverhang, value, grid)}>{t(symmetryLabels3D[value])}</option>)}
            </select>
          </LabeledControl>
          {symmetryNote && <p id="symmetry-note-3d" className="hint">{t(symmetryNote)}</p>}
        </section>
        {geometry}
        </>}
      </aside>
      <div className="results">
        <div className="result-header">
          <h2>{imported?.source.name ?? t(preset)}</h2>
          {activeOverhang && <span className="build-chip-3d">{t('buildCue3d').replace('{direction}', activeOverhang)}</span>}
          {ImplicitSetup && frame && <Tooltip message="hint3dPerfHud"><dl className="perf-hud-3d" aria-label={t('perfHud3d')}>
            <div><dt>{t('perfIterMs3d')}</dt><dd>{fixed(perf?.iterMs, 0)} {t('ms')}</dd></div>
            {kernelMb !== undefined && <div><dt>{t('perfKernel3d')}</dt><dd>≈{number(Math.round(kernelMb))} {t('MB')}</dd></div>}
            {frame.stage && <div><dt>{t('perfStage3d')}</dt><dd>{t(frame.stage === 'coarse' ? 'perfStageCoarse3d' : 'perfStageFine3d')}</dd></div>}
            {etaMs !== undefined && <div><dt>{t('perfEta3d')}</dt><dd>≤{formatEta3D(etaMs)}</dd></div>}
            {implicit.final && <div className="perf-final"><dd>{t('perfFinalField3d')}</dd></div>}
          </dl></Tooltip>}
          {ImplicitSetup && <div className="action-row project-actions-3d">{projectActions}</div>}
          {!ImplicitSetup && <div className="action-row result-actions">
            {status}
            <Tooltip message="hint3dExport"><button type="button" className="tool-button export-trigger" onClick={openExport}>{t('export')}</button></Tooltip>
            {projectActions}
          </div>}
        </div>
        {projectNotice && <p role="status">{t(projectNotice)}</p>}
        {projectError && <p className="error" role="alert">{typeof projectError === 'string' ? t(projectError)
          : `${t('projectLoadError3d')} ${t(projectReason[projectError.code]).replace('{field}', projectError.field ?? '—')}`}</p>}
        {reportNotice && <p className={reportNotice === 'reportFailed3d' ? 'error' : undefined}
          role={reportNotice === 'reportFailed3d' ? 'alert' : 'status'}>{t(reportNotice)}</p>}
        {issueText && <p className="error" role="alert">{issueText}{error?.relativeResidual !== undefined &&
          ` ${t('solveResidual3d').replace('{residual}', significant(error.relativeResidual))}`} {error && !error.recoverable && t('resetError')}</p>}
        {(view === 'cad' || view === 'stress') && exported?.type === 'error' && exported.reason === 'triangle-budget' &&
          <p className="error" role="alert">{t('cadBudget3dError')}</p>}
        <div className="boundary-layout-3d">
        <Viewport3D active={active} captureRef={viewportCapture} viewSections={sections} onSectionsChange={setSections} problem={viewportProblem} density={showImportedDomain ? domainDensity : density} importedModel={!!imported}
          showMountingFace={mountingFace} mode={displayedMode} setMode={setMode}
          view={!ImplicitSetup && displayedMode === 'auto' && !surface?.triangles.length ? 'voxels' : view}
          surface={surface} frame={view === 'stress' ? display?.frame?.vonMises.length ? display.frame : metricFrame && { ...metricFrame,
            vonMises: stressFrame?.iteration === frame?.iteration ? stressFrame?.vonMises ?? metricFrame.vonMises : metricFrame.vonMises } : frame} renderData={renderData}
          renderQuality={renderQuality}
          implicit={ImplicitSetup ? { field: implicit.field, settings: implicitSettings, color: captureOverride?.color ?? implicitColor, sections: captureOverride?.sections ?? sections,
            failed: implicit.failed, pending: pendingPreview || (!!implicitInput && !implicit.field && !implicit.failed) } : undefined}
          editor={{ tool, setTool: chooseTool, force: { fx: draft.force[0], fy: draft.force[1], fz: draft.force[2] }, caseId: activeCase.id,
            regions: { selection, select: setSelection, getPicker, radiusMm, highlighted: hoveredTarget ?? selectedTarget, hoveredLoad, hoveredKeepIn,
              gravity: draft.load === 'gravity', place: target => {
                if (tool !== 'orbit') editPlacement(() => placeFeature(tool, target))
              }, remove: removeFeature } }}
          threshold={settings.threshold} setThreshold={setThreshold} />
        <LoadsConstraints3D grid={grid} design={design} preset={presetProblem} activeCase={activeCase} selectCase={selectCase}
          nextCase={() => `case-${nextCase.current++}`} mode={boundaryMode} setTool={chooseTool} draft={draft} changeDraft={changeDraft}
          radiusMm={radiusMm} setRadiusMm={setRadiusMm} change={changeBoundary} undo={!!history?.past.length} redo={!!history?.future.length}
          preserveBoundaryMaterial={params.preserveBoundaryMaterial !== false}
          setPreserveBoundaryMaterial={preserve => setParam('preserveBoundaryMaterial', preserve)}
          applyAt={applyAt} remove={removeFeature} highlight={highlightFeature} issue={placementIssue} magnitudeError={forceMagnitudeError} />
        </div>
        {exportOpen && (ImplicitSetup
          ? <ExportDialog3D source="implicit" style={implicitSettings.style} base={implicitExportBase} failed={implicit.failed}
              resolution={implicitResolution} setResolution={setImplicitResolution}
              pending={pendingPreview || (!!implicitInput && !implicitExportBase && !implicit.failed)} close={() => setExportOpen(false)} />
          : <ExportDialog3D source="cad" result={exported} settings={settings} change={setSettings} elementType={elementType}
              pending={pendingPreview || (!!density && !exported)} close={() => setExportOpen(false)} />)}
        {!ImplicitSetup && <>
        <section className="panel telemetry" aria-label={t('telemetry')}>
          <dl>{metrics.map(([label, tip, value, unit]) => (
            <div key={label}><dt><Tooltip message={tip} info={t(label)}>{t(label)}</Tooltip></dt><dd>{value}{unit && <span>{unit}</span>}</dd></div>
          ))}</dl>
        </section>
        <section className="panel engineering" aria-label={t('engineering')}>
          <h2>{t('engineering')}</h2>
          <dl>
            <div><dt><Tooltip message="tipMass" info={t('mass')}>{t('mass')}</Tooltip></dt>
              <dd>{significant(kpi?.initialMass)} → {significant(kpi?.mass)} {t('g')}</dd>
              {kpi && <small>{significant(kpi.saved)}% {t('saved')}</small>}</div>
            <div><dt><Tooltip message="hint3dDeflection" info={t('deflection')}>{t('deflection')}</Tooltip></dt>
              <dd>{length(kpi?.maxDeflection)} {lengthLabel}</dd></div>
            <div><dt><Tooltip message="hint3dSafety" info={t('safety')}>{t('safety')}</Tooltip></dt>
              <dd className={safetyClass(safety)}>{significant(safety)}</dd>
              <small><Tooltip message="hint3dP95Safety" info={t('p95Safety')}>{t('p95Safety')} · {significant(kpi?.p95SafetyFactor)}</Tooltip></small>
              <InteriorStress metrics={kpi} limitMPa={runStressMPa} />
              <small>{t('simpSafetyEstimate3d')}</small></div>
            {frame?.overhang && <div>
              <dt>{t('printability3d').replace('{direction}', frame.overhang.direction)}</dt>
              <dd>{fixed(frame.overhang.violationPct, 1)} %</dd>
            </div>}
          </dl>
          <StressConstraintStatus status={metricFrame?.stressConstraint} />
        </section>
        </>}
        {frame && <VerificationCard3D verification={verification} canVerify={canVerify} verify={verify} threshold={verifyThreshold}
          designFraction={frame.volFrac} domainFraction={domainFraction} limitMPa={runStressMPa}
          thresholdLabel={skeletal ? 'sdfIsoLevel3d' : 'threshold'} />}
        <ConvergenceChart samples={samples} target={params.volFrac} />
      </div>
    </main>
  </div>
}
