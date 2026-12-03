import { cloneElement, memo, useId, useState, type ReactElement, type ReactNode } from 'react'
import { useTranslation } from '../i18n'
import { fromMillimeters, toMillimeters } from '../solver/lengthUnits'
import { addCase3D, caseColor3D, caseNumber, deleteCase3D, deleteForce3D, directions3D, forceMagnitude3D,
  setForce3D, validForceMagnitude3D, type Boundary3D, type EditTool3D, type ForceVector3D } from '../solver3d/design3d'
import { standardGravity3D } from '../solver3d/loads3d'
import { nodePosition, type Axis3D, type BoundaryTarget3D, type Grid3D, type LoadCase3D, type LoadRegion3D,
  type ProblemIssue3D, type SelectionMode3D, type SupportRegion3D, type Vector3D } from '../solver3d/types3d'
import { norm3D, scale3D, xyz3D } from '../solver3d/vectors3d'
import { Tooltip, type TooltipMessage } from './Tooltip'

export const loadOptions3D = {
  force: ['boundaryForce3d', 'hint3dBoundaryForce', 'N'],
  torque: ['boundaryTorque3d', 'hint3dBoundaryTorque', 'N·m'],
  pressure: ['boundaryPressure3d', 'hint3dBoundaryPressure', 'MPa'],
  bearing: ['boundaryBearing3d', 'hint3dBoundaryBearing', 'N'],
  gravity: ['boundaryGravity3d', 'hint3dBoundaryGravity', 'm/s²'],
} as const

export const supportOptions3D = {
  fixed: ['fixedSupport3d', 'hint3dBoundaryFixed'],
  pin: ['boundaryPin3d', 'hint3dBoundaryPin'],
  roller: ['boundaryRoller3d', 'hint3dBoundaryRoller'],
} as const

export const selectionModes3D = [
  ['face', 'boundaryFace3d', 'hint3dBoundaryFace'],
  ['bore', 'boundaryBore3d', 'hint3dBoundaryBore'],
  ['point', 'boundaryNode3d', 'hint3dBoundaryNode'],
] as const

export type BoundaryEntry3D =
  | { kind: 'load'; id: string; caseId: string }
  | { kind: 'support'; id: string }
  | { kind: 'keepIn'; id: string }
  | { kind: 'nodalLoad'; caseId: string; index: number }
  | { kind: 'nodalSupport'; node: number }

export type BoundaryDraft3D = {
  load: LoadRegion3D['kind']
  support: SupportRegion3D['kind']
  force: Vector3D
  bearing: Vector3D
  gravity: Vector3D
  moment: number
  pressure: number
  torqueAxis: Axis3D
  rollerAxis: Exclude<Axis3D, 'bore'>
  pin: 'radial' | 'xyz'
  accelerationUnit: 'm/s²' | 'g'
  projectBearing: boolean
}

export const defaultBoundaryDraft3D: BoundaryDraft3D = {
  load: 'force', support: 'fixed', force: [0, -100, 0], bearing: [0, -100, 0], gravity: [0, -9.81, 0],
  moment: 25, pressure: 2.5, torqueAxis: 'z', rollerAxis: 'normal', pin: 'radial', accelerationUnit: 'm/s²', projectBearing: true,
}

export const requiredSelection3D = (mode: 'load' | 'support', draft: BoundaryDraft3D): SelectionMode3D | undefined => {
  if (mode === 'support') {
    if (draft.support === 'pin') return 'bore'
    if (draft.support === 'roller' && draft.rollerAxis === 'normal') return 'face'
  } else {
    if (draft.load === 'bearing' || (draft.load === 'torque' && draft.torqueAxis === 'bore')) return 'bore'
    if (draft.load === 'pressure' || (draft.load === 'torque' && draft.torqueAxis === 'normal')) return 'face'
  }
}

function Field({ label, tip, children }: { label: string; tip: TooltipMessage; children: ReactElement<{ id?: string }> }) {
  const id = useId()
  return <Tooltip message={tip}><div className="boundary-field-3d">
    <label htmlFor={id}>{label}</label>{cloneElement(children, { id })}
  </div></Tooltip>
}

function ForceInput({ label, value, apply, magnitude = false, tip }: {
  label: string; value: number; apply: (value: number) => boolean; magnitude?: boolean; tip?: TooltipMessage
}) {
  return <Tooltip message={tip ?? (magnitude ? 'hint3dMagnitude' : 'hint3dComponent')}>
    <label className="force-input-3d">{label}
      <input key={value} className="field-input" type="number" step="any" min={magnitude ? 0 : undefined} defaultValue={value}
        onBlur={event => {
          if (!apply(event.currentTarget.valueAsNumber)) event.currentTarget.value = String(value)
        }}
        onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur() }} />
    </label>
  </Tooltip>
}

type Props = {
  grid: Grid3D
  design: Boundary3D
  preset: Boundary3D
  activeCase: LoadCase3D
  selectCase: (id: string) => void
  nextCase: () => string
  mode: 'load' | 'support'
  setTool: (tool: EditTool3D) => void
  draft: BoundaryDraft3D
  changeDraft: (draft: BoundaryDraft3D, mode?: 'load' | 'support') => void
  radiusMm: number
  setRadiusMm: (value: number) => void
  change: (next: Boundary3D | 'undo' | 'redo') => void
  undo: boolean
  redo: boolean
  preserveBoundaryMaterial: boolean
  setPreserveBoundaryMaterial: (preserve: boolean) => void
  applyAt: (mode: 'load' | 'support', target: SelectionMode3D, coords: Vector3D, radius: number) => void
  remove: (entry: BoundaryEntry3D) => void
  highlight: (target?: BoundaryTarget3D, loadId?: string, keepInId?: string) => void
  issue?: ProblemIssue3D
  magnitudeError: string
}

const axes = ['X', 'Y', 'Z'] as const
const forceKeys = ['fx', 'fy', 'fz'] as const
const axisOptions = ['x', 'y', 'z', 'normal', 'bore'] as const

const nodalLoadLimit = 60

export const LoadsConstraints3D = memo(function LoadsConstraints3D(props: Props) {
  const { grid, design, preset, activeCase, selectCase, draft, changeDraft, mode, setTool, change, remove, highlight } = props
  const { t, number, length, lengthLabel, lengthUnit, significant } = useTranslation()
  const id = useId()
  const [coordsMm, setCoordsMm] = useState<Vector3D>([0, 0, 0])
  const [coordinateSelection, setCoordinateSelection] = useState<SelectionMode3D>('point')
  const [invalidInput, setInvalidInput] = useState(false)
  const [supportsOpen, setSupportsOpen] = useState(false)
  const [expandedCases, setExpandedCases] = useState<ReadonlySet<string>>(() => new Set())
  const coordinateMode = requiredSelection3D(mode, draft) ?? coordinateSelection
  const gravity = mode === 'load' && draft.load === 'gravity'
  const unitFactor = draft.accelerationUnit === 'g' ? standardGravity3D : 1
  const loadType = draft.load
  const loadMeta = loadOptions3D[loadType]
  const supportMeta = supportOptions3D[draft.support]
  const axisName = (axis: Axis3D) => axis === 'normal' ? t('boundaryFaceNormal3d') : axis === 'bore' ? t('boundaryBoreAxis3d') : axis.toUpperCase()

  function accept(value: number, apply: () => void, zero = false) {
    const valid = (zero && value === 0) || validForceMagnitude3D(Math.abs(value))
    setInvalidInput(!valid)
    if (valid) apply()
    return valid
  }

  function loadUnit(kind: LoadRegion3D['kind']) {
    return kind === 'force' || kind === 'bearing' ? t('N') : kind === 'pressure' ? t('MPa') : loadOptions3D[kind][2]
  }

  function axisSelect(value: Axis3D, tip: TooltipMessage, allowBore: boolean, update: (axis: Axis3D) => void) {
    return <Field label={t('boundaryAxis3d')} tip={tip}>
      <select value={value} onChange={event => update(event.target.value as Axis3D)}>
        {axisOptions.filter(axis => allowBore || axis !== 'bore').map(axis => <option key={axis} value={axis}>{axisName(axis)}</option>)}
      </select>
    </Field>
  }

  function vectorEditor(kind: 'force' | 'bearing' | 'gravity') {
    const vector = scale3D(draft[kind], kind === 'gravity' ? 1 / unitFactor : 1)
    const length = norm3D(vector)
    const unit = kind === 'gravity' ? draft.accelerationUnit : loadUnit(kind)
    const set = (next: Vector3D) => changeDraft({ ...draft, [kind]: scale3D(next, kind === 'gravity' ? unitFactor : 1) })
    return <>
      <div className="segmented force-directions-3d" role="group" aria-label={t('forceDirections')}>
        {directions3D.map(([label, key, axis, sign]) => <Tooltip key={key} message="hint3dDirection">
          <button type="button" aria-label={t(key)} onClick={() => {
            setInvalidInput(false)
            set(xyz3D(forceKeys.map(name => name === axis ? sign * (length || 1) : 0)))
          }}>{label}</button>
        </Tooltip>)}
      </div>
      <ForceInput magnitude label={`${t(kind === 'force' ? 'forceMagnitude' : 'boundaryMagnitude3d')} (${unit})`}
        value={length} apply={value => accept(value, () => set(length ? scale3D(vector, value / length) : [0, -value, 0]), true)} />
      <div className="force-components-3d">
        {axes.map((axis, i) => <ForceInput key={axis} label={`${kind === 'gravity' ? 'a' : 'F'}${axis.toLowerCase()} (${unit})`}
          value={vector[i]} apply={value => {
            const next = xyz3D(vector.map((previous, j) => j === i ? value : previous))
            return accept(norm3D(next), () => set(next), true)
          }} />)}
      </div>
    </>
  }

  function targetLabel(target: BoundaryTarget3D) {
    const label = selectionModes3D.find(([kind]) => kind === target.kind)![1]
    const axis = target.kind === 'face' ? target.normal.findIndex(value => Math.abs(value) > .99999) : -1
    const direction = target.kind === 'face' && axis >= 0 ? ` ${target.normal[axis] < 0 ? '−' : '+'}${axes[axis]}` : ''
    return `${t(label)}${direction} (${target.center.map(value => length(value)).join(', ')} ${lengthLabel})`
  }

  function loadLabel(load: LoadRegion3D) {
    const value = load.kind === 'torque' ? `${significant(load.momentNm)} ${loadUnit(load.kind)} · ${axisName(load.axis)}`
      : load.kind === 'pressure' ? `${significant(load.pressureMPa)} ${t('MPa')}`
      : `(${(load.kind === 'gravity' ? load.acceleration : load.vector).map(v => significant(v)).join(', ')}) ${loadUnit(load.kind)}`
    return `${t(loadOptions3D[load.kind][0])} ${value}${load.kind === 'gravity' ? '' : ` · ${targetLabel(load.target)}`}`
  }

  function feature(label: string, entry: BoundaryEntry3D, target?: BoundaryTarget3D, children?: ReactNode) {
    const show = () => highlight(target, entry.kind === 'load' ? entry.id : undefined, entry.kind === 'keepIn' ? entry.id : undefined)
    return <li key={'id' in entry ? entry.id : entry.kind === 'nodalSupport' ? entry.node : entry.index}
      onPointerEnter={show} onPointerLeave={() => highlight()}
      onFocus={show} onBlur={() => highlight()}>
      <div className="load-row-3d"><span>{label}</span>
        <button type="button" className="tool-button" aria-label={t('boundaryRemove3d').replace('{feature}', label)}
          onClick={() => remove(entry)}>×</button></div>
      {children}
    </li>
  }

  const supportRegions = design.supportRegions ?? []
  const loads = activeCase.loads ?? []
  const otherCases = design.loadCases.filter(load => load.id !== activeCase.id && (load.forces.length || load.loads?.length))
  const axisLabel = (axis: string) => `F${axis[1]} (${t('N')})`
  function visibleForces(load: LoadCase3D) {
    return expandedCases.has(load.id) ? load.forces : load.forces.slice(0, nodalLoadLimit)
  }
  function showAll(load: LoadCase3D) {
    if (load.forces.length <= nodalLoadLimit) return null
    const expanded = expandedCases.has(load.id)
    return <button type="button" className="tool-button" aria-expanded={expanded} onClick={() => setExpandedCases(prior => {
      const next = new Set(prior)
      if (next.has(load.id)) next.delete(load.id)
      else next.add(load.id)
      return next
    })}>{expanded ? t('showFewerLoads3d') : t('showAllLoads3d').replace('{count}', number(load.forces.length))}</button>
  }
  return <section className="panel controls boundary-editor-3d" aria-labelledby={id}>
    <h2 id={id}>{t('boundaryStudio3d')}</h2>
    <Tooltip message="hint3dPreserveBoundaryMaterial"><label className="boundary-preserve-3d">
      <input type="checkbox" checked={props.preserveBoundaryMaterial}
        onChange={event => props.setPreserveBoundaryMaterial(event.target.checked)} />
      {t('preserveBoundaryMaterial3d')}
    </label></Tooltip>
    <div className="segmented" role="group" aria-label={t('drawTools')}>
      <button type="button" aria-pressed={mode === 'load'} onClick={() => { setInvalidInput(false); setTool('load') }}>{t('boundaryLoad3d')}</button>
      <button type="button" aria-pressed={mode === 'support'} onClick={() => { setInvalidInput(false); setTool('support') }}>{t('support')}</button>
    </div>
    <div className="case-select-3d">
      <span aria-hidden="true" style={{ background: caseColor3D(caseNumber(activeCase.id) - 1) }} />
      <Field label={t('activeCase')} tip="hint3dCase">
        <select value={activeCase.id} onChange={event => selectCase(event.target.value)}>
          {design.loadCases.map(load => <option key={load.id} value={load.id}>{t('case')} {number(caseNumber(load.id))}</option>)}
        </select>
      </Field>
    </div>
    <div className="action-row boundary-actions-3d">
      <Tooltip message="hint3dAddCase"><button className="tool-button" type="button" onClick={() => {
        const id = props.nextCase()
        change(addCase3D(design, id))
        selectCase(id)
      }}>{t('addCase')}</button></Tooltip>
      <Tooltip message="hint3dRemoveCase"><button className="tool-button" type="button" disabled={design.loadCases.length < 2}
        onClick={() => change(deleteCase3D(design, activeCase.id))}>{t('remove')}</button></Tooltip>
    </div>
    {mode === 'load' ? <>
      <Field label={t('boundaryLoadType3d')} tip={loadMeta[1]}>
        <select value={loadType} onChange={event => { setInvalidInput(false); changeDraft({ ...draft, load: event.target.value as BoundaryDraft3D['load'] }, mode) }}>
          {(Object.keys(loadOptions3D) as BoundaryDraft3D['load'][]).map(kind =>
            <option key={kind} value={kind}>{t(loadOptions3D[kind][0])} ({loadUnit(kind)})</option>)}
        </select>
      </Field>
      {loadType === 'gravity' && <Field label={t('boundaryAccelerationUnit3d')} tip={loadMeta[1]}>
        <select value={draft.accelerationUnit} onChange={event => changeDraft({ ...draft, accelerationUnit: event.target.value as BoundaryDraft3D['accelerationUnit'] })}>
          <option value="m/s²">m/s²</option><option value="g">g</option>
        </select>
      </Field>}
      {(loadType === 'force' || loadType === 'bearing' || loadType === 'gravity') && vectorEditor(loadType)}
      {loadType === 'bearing' && <Tooltip message="hint3dBoundaryBearingProject"><label className="boundary-bearing-project-3d">
        <input type="checkbox" checked={draft.projectBearing} onChange={event => changeDraft({ ...draft, projectBearing: event.target.checked })} />
        {t('boundaryBearingProject3d')}
      </label></Tooltip>}
      {loadType === 'torque' && <>
        <ForceInput label={`${t('boundaryTorque3d')} (N·m)`} tip={loadMeta[1]} value={draft.moment}
          apply={value => accept(value, () => changeDraft({ ...draft, moment: value }))} />
        {axisSelect(draft.torqueAxis, loadMeta[1], true, axis => changeDraft({ ...draft, torqueAxis: axis }, mode))}
      </>}
      {loadType === 'pressure' && <ForceInput label={`${t('boundaryPressure3d')} (${t('MPa')})`} tip={loadMeta[1]} value={draft.pressure}
        apply={value => accept(value, () => changeDraft({ ...draft, pressure: value }))} />}
    </> : <>
      <Field label={t('boundarySupportType3d')} tip={supportMeta[1]}>
        <select value={draft.support} onChange={event => changeDraft({ ...draft, support: event.target.value as BoundaryDraft3D['support'] }, mode)}>
          {(Object.keys(supportOptions3D) as BoundaryDraft3D['support'][]).map(kind =>
            <option key={kind} value={kind}>{t(supportOptions3D[kind][0])}</option>)}
        </select>
      </Field>
      {draft.support === 'pin' && <Field label={t('boundaryPinMode3d')} tip={supportMeta[1]}>
        <select value={draft.pin} onChange={event => changeDraft({ ...draft, pin: event.target.value as BoundaryDraft3D['pin'] })}>
          <option value="radial">{t('boundaryRadial3d')}</option><option value="xyz">XYZ</option>
        </select>
      </Field>}
      {draft.support === 'roller' && axisSelect(draft.rollerAxis, supportMeta[1], false,
        axis => changeDraft({ ...draft, rollerAxis: axis as BoundaryDraft3D['rollerAxis'] }, mode))}
    </>}
    {gravity ? <button type="button" className="tool-button boundary-apply-3d" disabled={invalidInput}
      onClick={() => props.applyAt(mode, 'point', coordsMm, 0)}>{t('boundaryAddGravity3d')}</button>
      : <form className="boundary-coordinates-3d" noValidate onSubmit={event => {
        event.preventDefault()
        if (!invalidInput) props.applyAt(mode, coordinateMode, coordsMm, props.radiusMm)
      }}>
        <Tooltip message="hint3dBoundaryCoordinates" info={t('boundaryCoordinates3d')}><h3>{t('boundaryCoordinates3d')} ({lengthLabel})</h3></Tooltip>
        <Field label={t('boundaryCoordinateTarget3d')} tip="hint3dBoundaryCoordinates">
          <select value={coordinateMode} disabled={!!requiredSelection3D(mode, draft)}
            onChange={event => setCoordinateSelection(event.target.value as SelectionMode3D)}>
            {selectionModes3D.map(([kind, label]) => <option key={kind} value={kind}>{t(label)}</option>)}
          </select>
        </Field>
        <div className="boundary-coordinates-grid-3d">
          {axes.map((axis, i) => <Field key={axis} label={axis} tip="hint3dBoundaryCoordinates">
            <input name={axis.toLowerCase()} type="number" step="any" value={Number.isFinite(coordsMm[i]) ? fromMillimeters(coordsMm[i], lengthUnit) : ''}
              onChange={event => setCoordsMm(xyz3D(coordsMm.map((v, j) => j === i ? toMillimeters(event.target.valueAsNumber, lengthUnit) : v)))} />
          </Field>)}
          <Field label={t('boundaryRadius3d')} tip="hint3dBoundaryRadius">
            <input name="radius" type="number" min={0} step="any" value={Number.isFinite(props.radiusMm) ? fromMillimeters(props.radiusMm, lengthUnit) : ''}
              onChange={event => props.setRadiusMm(toMillimeters(event.target.valueAsNumber, lengthUnit))} />
          </Field>
        </div>
        <button type="submit" className="tool-button boundary-apply-3d" disabled={invalidInput}>{t('boundaryApplyAt3d')}</button>
      </form>}
    {invalidInput && <p className="error" role="alert">{props.magnitudeError}</p>}
    {props.issue && <p className="error" role="alert">{props.issue === 'forceMagnitude3dError' ? props.magnitudeError : t(props.issue)}</p>}
    <h3>{t('boundaryApplied3d')}</h3>
    {!activeCase.forces.length && !loads.length && <p className="hint">{t('noLoads')}</p>}
    <ul className="load-list-3d">
      {loads.map(load => feature(loadLabel(load), { kind: 'load', id: load.id, caseId: activeCase.id }, load.kind === 'gravity' ? undefined : load.target))}
      {visibleForces(activeCase).map((load, index) => {
        const target = { kind: 'point' as const, center: nodePosition(grid, load.node) }
        return feature(targetLabel(target), { kind: 'nodalLoad', caseId: activeCase.id, index }, target,
          <div className="force-components-3d">{forceKeys.map(axis => <ForceInput key={axis} label={axisLabel(axis)}
            value={load[axis]} apply={value => {
              const updated: ForceVector3D = { ...load, [axis]: value }
              return accept(forceMagnitude3D(updated), () => {
                if (value !== load[axis]) change(setForce3D(design, activeCase.id, load.node, updated))
              }, true)
            }} />)}</div>)
      })}
    </ul>
    {showAll(activeCase)}
    {otherCases.map(load => <div key={load.id} className="boundary-other-case-3d">
      <h3>{t('case')} {number(caseNumber(load.id))}</h3>
      <ul className="load-list-3d">
        {load.loads?.map(region => feature(loadLabel(region), { kind: 'load', id: region.id, caseId: load.id },
          region.kind === 'gravity' ? undefined : region.target))}
        {visibleForces(load).map((force, index) => {
          const target = { kind: 'point' as const, center: nodePosition(grid, force.node) }
          const components = [force.fx, force.fy, force.fz].map(value => significant(value)).join(', ')
          return feature(`${t('boundaryForce3d')} (${components}) ${t('N')} · ${targetLabel(target)}`,
            { kind: 'nodalLoad', caseId: load.id, index }, target)
        })}
      </ul>
      {showAll(load)}
    </div>)}
    {!supportRegions.length && !design.supports.length && <p className="hint">{t('boundaryNoSupports3d')}</p>}
    <ul className="load-list-3d">
      {supportRegions.map(support => {
        const direction = support.kind === 'roller' ? ` (${axisName(support.axis)})`
          : support.kind === 'pin' ? ` (${support.restraint === 'xyz' ? 'XYZ' : t('boundaryRadial3d')})` : ''
        return feature(`${t(supportOptions3D[support.kind][0])}${direction} · ${targetLabel(support.target)}`,
          { kind: 'support', id: support.id }, support.target)
      })}
    </ul>
    {!!design.supports.length && <details open={supportsOpen} onToggle={event => setSupportsOpen(event.currentTarget.open)}>
      <summary>{t('boundaryNodalSupports3d').replace('{count}', number(design.supports.length))}</summary>
      {supportsOpen && <ul className="load-list-3d">{design.supports.map(support => {
        const target = { kind: 'point' as const, center: nodePosition(grid, support.node) }
        const flags = [support.fixX, support.fixY, support.fixZ].flatMap((fixed, i) => fixed ? [axes[i]] : []).join('')
        return feature(`${t('support')} ${flags} · ${targetLabel(target)}`, { kind: 'nodalSupport', node: support.node }, target)
      })}</ul>}
    </details>}
    {!!design.keepInRegions?.length && <>
      <h3>{t('boundaryKeepInRegions3d')}</h3>
      <ul className="load-list-3d">
        {design.keepInRegions.map(({ id, number: index, target }) => feature(
          `${t('boundaryKeepIn3d')} ${number(index)} · ${targetLabel(target)}`, { kind: 'keepIn', id }, target))}
      </ul>
    </>}
    <div className="action-row boundary-actions-3d">
      <Tooltip message="hint3dClearLoads"><button type="button" className="tool-button" disabled={!activeCase.forces.length && !loads.length}
        onClick={() => change({ ...design, loadCases: design.loadCases.map(load =>
          load.id === activeCase.id ? { ...load, forces: [], loads: [] } : load) })}>{t('clearCaseLoads3d')}</button></Tooltip>
      <Tooltip message="hint3dClearAllLoads"><button type="button" className="tool-button"
        disabled={!design.loadCases.some(load => load.forces.length || load.loads?.length)}
        onClick={() => change({ ...design, loadCases: design.loadCases.map(load => ({ ...load, forces: [], loads: [] })) })}>
        {t('clearAllLoads3d')}</button></Tooltip>
      <Tooltip message="hint3dClearSupports"><button type="button" className="tool-button" disabled={!design.supports.length && !supportRegions.length}
        onClick={() => change({ ...design, supports: [], supportRegions: [] })}>{t('clearSupports')}</button></Tooltip>
      <Tooltip message="hint3dUndo"><button type="button" className="tool-button" disabled={!props.undo} onClick={() => change('undo')}>{t('undo')}</button></Tooltip>
      <Tooltip message="hint3dRedo"><button type="button" className="tool-button" disabled={!props.redo} onClick={() => change('redo')}>{t('redo')}</button></Tooltip>
      <Tooltip message="hint3dResetPreset"><button type="button" className="tool-button" disabled={design === preset}
        onClick={() => { selectCase(''); change(preset) }}>{t('resetPreset3d')}</button></Tooltip>
    </div>
  </section>
})

export function removeBoundaryEntry3D(design: Boundary3D, entry: BoundaryEntry3D): Boundary3D {
  switch (entry.kind) {
    case 'load': return { ...design, loadCases: design.loadCases.map(load => load.id === entry.caseId
      ? { ...load, loads: load.loads?.filter(region => region.id !== entry.id) } : load) }
    case 'support': return { ...design, supportRegions: design.supportRegions?.filter(region => region.id !== entry.id) }
    case 'keepIn': return { ...design, keepInRegions: design.keepInRegions?.filter(region => region.id !== entry.id) }
    case 'nodalLoad': return deleteForce3D(design, entry.caseId, entry.index)
    case 'nodalSupport': return { ...design, supports: design.supports.filter(support => support.node !== entry.node) }
  }
}

export function eraseBoundaryEntries3D(design: Boundary3D, entries: readonly BoundaryEntry3D[]): Boundary3D {
  if (!entries.length) return design
  const nodes = new Set<number>(), supports = new Set<string>(), keepIns = new Set<string>()
  const nodalLoads = new Map<string, Set<number>>(), regionLoads = new Map<string, Set<string>>()
  function add<K>(map: Map<string, Set<K>>, caseId: string, value: K) {
    const set = map.get(caseId)
    if (set) set.add(value)
    else map.set(caseId, new Set([value]))
  }
  for (const entry of entries) {
    switch (entry.kind) {
      case 'nodalSupport':
        nodes.add(entry.node)
        break
      case 'support':
        supports.add(entry.id)
        break
      case 'keepIn':
        keepIns.add(entry.id)
        break
      case 'nodalLoad':
        add(nodalLoads, entry.caseId, entry.index)
        break
      case 'load':
        add(regionLoads, entry.caseId, entry.id)
        break
    }
  }
  function retain<T>(items: readonly T[], test: (item: T, index: number) => boolean) {
    const kept = items.filter(test)
    return kept.length === items.length ? items : kept
  }
  const nextNodes = nodes.size ? retain(design.supports, support => !nodes.has(support.node)) : design.supports
  const nextSupports = supports.size && design.supportRegions
    ? retain(design.supportRegions, region => !supports.has(region.id)) : design.supportRegions
  const nextKeepIns = keepIns.size && design.keepInRegions
    ? retain(design.keepInRegions, region => !keepIns.has(region.id)) : design.keepInRegions
  const cases = design.loadCases.map(loadCase => {
    const indices = nodalLoads.get(loadCase.id), ids = regionLoads.get(loadCase.id)
    const forces = indices ? retain(loadCase.forces, (_, i) => !indices.has(i)) : loadCase.forces
    const loads = ids && loadCase.loads ? retain(loadCase.loads, load => load.kind === 'gravity' || !ids.has(load.id)) : loadCase.loads
    return forces === loadCase.forces && loads === loadCase.loads ? loadCase : { ...loadCase, forces, loads }
  })
  const nextCases = cases.some((loadCase, i) => loadCase !== design.loadCases[i]) ? cases : design.loadCases
  return nextNodes === design.supports && nextSupports === design.supportRegions && nextKeepIns === design.keepInRegions && nextCases === design.loadCases
    ? design : { ...design, supports: nextNodes, supportRegions: nextSupports, keepInRegions: nextKeepIns, loadCases: nextCases }
}
