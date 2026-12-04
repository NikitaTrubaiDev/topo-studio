import { useMemo } from 'react'
import type { WorkbenchProps } from '../App'
import { fromMillimeters, toMillimeters } from '../solver/lengthUnits'
import { useTranslation } from '../i18n'
import { materials } from '../solver/presets'
import { presets3D, qualityLabels3D, resolutions3D, resolvePresetGrid3D, skeletalMinFilterMm3D, studioTier3D,
  type Preset3D } from '../solver3d/presets3d'
import { isSolidImplicit, shellInfillLimits, shellInfillWalls, usesSkeletalSolver, type ImplicitSettings } from '../solver3d/implicitSdf'
import { cellSize, symmetries3D, type Symmetry3D } from '../solver3d/types3d'
import { overhangSymmetryConflict3D } from '../solver3d/overhang3d'
import Workbench3D, { BoneBranching3D, implicitFinishes3D, implicitStyleLabels3D, incompatibleSymmetry, LabeledControl, materialIds,
  Overhang3D, renderQualities3D, StressLimit3D, symmetryLabels3D, type ImplicitSetupProps } from './Workbench3D'
import { PeakBoundaryBadge, safetyClass, StressConstraintStatus } from './Engineering'
import { Tooltip } from './Tooltip'

const styles = [
  ['skeletalBionic', 'hint3dSkeletalBionic'],
  ['organicBionic', 'hint3dLiquidLevelSet'],
  ['tpmsLattice', 'hint3dImplicitType'],
  ['shellInfill', 'hint3dShellInfill'],
] as const
const latticeOptions = [['gyroid', 'gyroid3d'], ['diamond', 'diamond3d'], ['schwarzP', 'schwarzP3d'], ['lidinoid', 'lidinoid3d']] as const

export default function ImplicitWorkbench3D(props: WorkbenchProps) {
  return <Workbench3D {...props} implicitSetup={ImplicitSetup3D} />
}

function ImplicitSetup3D({ preset, selectPreset, grid, material, changeMaterial, volFrac, changeVolume,
  filterRadius, changeFilterRadius, symmetry, changeSymmetry,
  resolution, changeResolution, studio, studioGrid, settings, change, color, changeColor, renderQuality, changeRenderQuality,
  branching, stressLimit, overhang, fill, frame, threshold, setThreshold, status,
  geometry, surfaceTension, changeSurfaceTension, importControls, importedName, importing }: ImplicitSetupProps) {
  const { t, number, significant, fixed, length, lengthLabel, lengthUnit } = useTranslation()
  // Shell + TPMS runs the skeletal solve and shows the solid-style controls, plus its own lattice section.
  const infill = settings.style === 'shellInfill'
  const organic = isSolidImplicit(settings.style) || infill
  const skeletal = usesSkeletalSolver(settings.style)
  const liquid = settings.style === 'organicBionic'
  const filterMm = filterRadius * Math.min(...cellSize(grid))
  // The cone radius is the thinnest member the filter can produce; warn below 1.2 x the smallest printable strut.
  const unprintable = skeletal && filterMm < skeletalMinFilterMm3D - 1e-6
  const studioSelected = resolution === studioTier3D
  const studioNumbers = { need: number(Math.round(studio.needMb)), budget: number(Math.round(studio.budgetMb)), ram: number(studio.ramGb) }
  const fill3d = (message: string) => message.replace('{need}', studioNumbers.need).replace('{budget}', studioNumbers.budget)
    .replace('{ram}', studioNumbers.ram)
  const { widthMm, heightMm, depthMm, nelx, nely, nelz } = grid
  const tierDivisions = useMemo(() => {
    if (importedName) return resolutions3D
    const size = { widthMm, heightMm, depthMm }
    return qualityLabels3D.map((_, i) => {
      const resolved = i === resolution ? { nelx, nely, nelz } : resolvePresetGrid3D(preset, i, false, size).grid
      return [resolved.nelx, resolved.nely, resolved.nelz] as const
    })
  }, [importedName, preset, resolution, widthMm, heightMm, depthMm, nelx, nely, nelz])
  const size = [widthMm, heightMm, depthMm]
  const metrics = frame?.metrics
  const estimate = fill === undefined ? undefined : fill * size[0] * size[1] * size[2] * materials[material].densityKgM3 / 1e6
  const mass = organic && !infill ? metrics?.mass ?? estimate : estimate
  const saved = metrics && mass !== undefined ? metrics.initialMass - mass : undefined
  const savedPercent = infill ? saved !== undefined && metrics?.initialMass ? 100 * saved / metrics.initialMass : undefined : metrics?.saved
  const safety = metrics?.safetyFactor
  return <>
    <section className="implicit-shape-3d">
      <div className="field-3d">
        <Tooltip message="hint3dImplicitStyle" info={t('implicitStyle3d')}><span id="implicit-style-3d">{t('implicitStyle3d')}</span></Tooltip>
        <div className="segmented implicit-style-3d" role="group" aria-labelledby="implicit-style-3d">
          {styles.map(([style, tip]) => <Tooltip key={style} message={tip}>
            <button type="button" aria-pressed={settings.style === style} onClick={() => change({ ...settings, style })}>
              {t(implicitStyleLabels3D[style])}
            </button>
          </Tooltip>)}
        </div>
      </div>
      <LabeledControl id="implicit-preset-3d" name={t('implicitShape3d')} tip="hint3dImplicitPreset">
        <select id="implicit-preset-3d" value={importedName ? 'imported' : preset} onChange={event => selectPreset(event.target.value as Preset3D)}
          aria-describedby={importedName ? undefined : 'implicit-shape-detail-3d'}>
          {importedName && <option value="imported">{importedName}</option>}
          {presets3D.map(value => <option key={value} value={value}>{t(value)}</option>)}
        </select>
      </LabeledControl>
      {!importedName && <p className="hint" id="implicit-shape-detail-3d">{t(`${preset}Detail`)}</p>}
      {importControls}
      <LabeledControl id="implicit-quality-3d" name={t('implicitQuality3d')} tip="hint3dImplicitQuality">
        <select id="implicit-quality-3d" value={resolution} disabled={importing} onChange={event => changeResolution(Number(event.target.value))}>
          {qualityLabels3D.map((label, i) => (
            <option key={label} value={i}>{t(label)} {tierDivisions[i].join('×')}</option>
          ))}
          {!importedName && <option value={studioTier3D} disabled={!studio.allowed}>
            {t('implicitStudio3d')} {[studioGrid.nelx, studioGrid.nely, studioGrid.nelz].join('×')}
          </option>}
        </select>
      </LabeledControl>
      {!importedName && (!studio.allowed || studioSelected) && <p id="implicit-studio-note-3d" className={studio.allowed ? 'hint' : 'hint studio-blocked-3d'}
        role={studio.allowed ? undefined : 'note'}>{fill3d(t(studio.allowed ? 'studioNote3d' : 'studioBlocked3d'))}</p>}
    </section>
    {geometry}
    <section className="implicit-controls-3d">
      <LabeledControl id="implicit-material-3d" name={t('material')} tip="tipMaterial">
        <select id="implicit-material-3d" value={material}
          onChange={event => changeMaterial(event.target.value as ImplicitSetupProps['material'])}>
          {materialIds.map(value => <option key={value} value={value}>{t(value)}</option>)}
        </select>
      </LabeledControl>
      <div className="field-3d">
        <div className="parameter-label">
          <Tooltip message={liquid ? 'hint3dOrganicVolume' : 'tipVolumeFraction'} info={t('implicitTargetVolume3d')}>
            <label htmlFor="implicit-volfrac-3d">{t('implicitTargetVolume3d')}</label>
          </Tooltip>
          <output>{number(Math.round(volFrac * 100))}%</output>
        </div>
        <input id="implicit-volfrac-3d" type="range" min={skeletal ? 0.08 : liquid ? 0.12 : 0.02} max={liquid ? 0.60 : 1} step={0.01} value={volFrac}
          aria-valuetext={`${number(Math.round(volFrac * 100))}%`} onChange={event => changeVolume(event.target.valueAsNumber)} />
      </div>
      {skeletal && <div className="field-3d">
        <div className="parameter-label">
          <Tooltip message="hint3dRadius" info={t('implicitFilterRadius3d')}>
            <label htmlFor="implicit-filter-radius-3d">{t('implicitFilterRadius3d')}</label>
          </Tooltip>
          <output>{length(filterMm)} {lengthLabel}</output>
        </div>
        <input id="implicit-filter-radius-3d" type="range" min={1.05} max={Math.max(3.5, filterRadius)} step={0.05} value={filterRadius}
          aria-valuetext={`${length(filterMm)} ${lengthLabel}`} onChange={event => changeFilterRadius(event.target.valueAsNumber)} />
        {unprintable && <Tooltip message="hint3dStrutPrintable">
          <span className="printable-warning-3d" role="note" id="implicit-strut-warning-3d">
            {t('strutBelowPrintable3d').replace('{min}', `${length(skeletalMinFilterMm3D)} ${lengthLabel}`)}
          </span>
        </Tooltip>}
      </div>}
      {skeletal && <BoneBranching3D id="implicit-bone-branching-3d" {...branching} />}
      {skeletal && <StressLimit3D id="implicit-stress-limit-3d" {...stressLimit} />}
      <Overhang3D id="implicit-overhang-3d" {...overhang} />
      {organic && !importedName && <LabeledControl id="implicit-symmetry-3d" name={t('symmetry')} tip="hint3dSymmetry">
        <select id="implicit-symmetry-3d" value={symmetry} onChange={event => changeSymmetry(event.target.value as Symmetry3D)}>
          {symmetries3D.map(value => <option key={value} value={value} disabled={incompatibleSymmetry(preset, value, grid) ||
            !!overhang.direction && overhangSymmetryConflict3D(overhang.direction, value, grid)}>
            {t(symmetryLabels3D[value])}
          </option>)}
        </select>
      </LabeledControl>}
      {liquid &&
        <div className="field-3d">
          <div className="parameter-label">
            <Tooltip message="hint3dSurfaceTension" info={t('surfaceTension3d')}>
              <label htmlFor="implicit-surface-tension-3d">{t('surfaceTension3d')}</label>
            </Tooltip>
            <output>{fixed(surfaceTension, 2)}</output>
          </div>
          <input id="implicit-surface-tension-3d" type="range" min={0.02} max={1.5} step={0.01} value={surfaceTension}
            aria-valuetext={fixed(surfaceTension, 2)} onChange={event => changeSurfaceTension(event.target.valueAsNumber)} />
        </div>
      }
      {organic &&
        <div className="field-3d">
          <div className="parameter-label">
            <Tooltip message="hint3dOrganicBlend" info={t('implicitBlend3d')}>
              <label htmlFor="implicit-blendMm-3d">{t('implicitBlend3d')}</label>
            </Tooltip>
            <output>{length(settings.blendMm)} {lengthLabel}</output>
          </div>
          <input id="implicit-blendMm-3d" type="range" min={0} max={fromMillimeters(Math.max(settings.blendMm, Math.max(...size) / 20), lengthUnit)} step="any"
            value={fromMillimeters(settings.blendMm, lengthUnit)}
            aria-valuetext={`${length(settings.blendMm)} ${lengthLabel}`}
            onChange={event => change({ ...settings, blendMm: toMillimeters(event.target.valueAsNumber, lengthUnit) })} />
        </div>
      }
      <LabeledControl id="implicit-finish-3d" name={t('surfaceFinish3d')} tip="hint3dSurfaceFinish">
        <select id="implicit-finish-3d" value={color} onChange={event => changeColor(event.target.value as ImplicitSetupProps['color'])}>
          {implicitFinishes3D.map(([value, label]) => <option key={value} value={value}>{t(label)}</option>)}
        </select>
      </LabeledControl>
      <LabeledControl id="implicit-render-quality-3d" name={t('renderQuality3d')} tip="hint3dRenderQuality">
        <select id="implicit-render-quality-3d" value={renderQuality}
          onChange={event => changeRenderQuality(event.target.value as ImplicitSetupProps['renderQuality'])}>
          {renderQualities3D.map(([value, label]) => <option key={value} value={value}>{t(label)}</option>)}
        </select>
      </LabeledControl>
    </section>
    {!organic && <ImplicitControls3D settings={settings} change={change}
      span={Math.max(...size)} fill={fill} threshold={threshold} setThreshold={setThreshold} />}
    {infill && <ShellInfillControls3D settings={settings} change={change} />}
    <section className="implicit-engineering-3d">
        <h3>{t('engineering')}</h3>
        <dl>
          <div><dt><Tooltip message={infill ? 'hint3dShellInfillMass' : organic ? 'hint3dOrganicMass' : 'hint3dImplicitMass'}
            info={t('currentMass3d')}>{t('currentMass3d')}</Tooltip></dt>
            <dd>{significant(mass)} {t('g')}</dd></div>
          {organic && <>
            <div><dt><Tooltip message="tipMass" info={t('mass')}>{t('mass')}</Tooltip></dt>
              <dd>{significant(saved)} {t('g')} · {fixed(savedPercent, 1)}%</dd></div>
            <div><dt><Tooltip message="tipVolume" info={t('volume')}>{t('volume')}</Tooltip></dt>
              <dd>{fixed(fill === undefined ? undefined : fill * 100, 1)}%</dd></div>
            <div><dt><Tooltip message="tipCompliance" info={t('compliance')}>{t('compliance')}</Tooltip></dt>
              <dd>{significant(frame?.compliance)} {t('N')}·{t('mm')}</dd></div>
          </>}
          <div><dt><Tooltip message="hint3dDeflection" info={t('deflection')}>{t('deflection')}</Tooltip></dt>
            <dd>{length(metrics?.maxDeflection)} {lengthLabel}</dd></div>
          <div><dt><Tooltip message="hint3dSafety" info={t('safety')}>{t('safety')}</Tooltip></dt>
            <dd className={safetyClass(safety)}>{significant(safety)}</dd></div>
          {metrics?.interiorSafetyFactor !== undefined && <div>
            <dt><Tooltip message="tipInteriorSafety" info={t('interiorSafety')}>{t('interiorSafety')}</Tooltip></dt>
            <dd className={safetyClass(metrics.interiorSafetyFactor)}>{significant(metrics.interiorSafetyFactor)}</dd></div>}
          {organic && <div><dt><Tooltip message="hint3dOrganicP95" info={t('p95Safety')}>{t('p95Safety')}</Tooltip></dt>
            <dd>{significant(metrics?.p95SafetyFactor)}</dd></div>}
        </dl>
        {infill && <p className="hint" id="shell-infill-note-3d">{t('shellInfillNote3d')}</p>}
        {metrics?.peakNearBoundary && <PeakBoundaryBadge />}
        <StressConstraintStatus status={frame?.stressConstraint} />
        {status}
    </section>
  </>
}

function ImplicitControls3D({ settings, change, span, fill, threshold, setThreshold }: {
  settings: ImplicitSettings
  change: (settings: ImplicitSettings) => void
  threshold: number
  setThreshold: (threshold: number) => void
  span: number
  fill?: number
}) {
  const { t, fixed, language, length, lengthLabel, lengthUnit } = useTranslation()
  const selects = [
    ['lattice', 'implicitType3d', 'hint3dImplicitType', [['gyroid', 'gyroid3d'], ['schwarzP', 'schwarzP3d'], ['diamond', 'diamond3d'], ['lidinoid', 'lidinoid3d']]],
    ['composition', 'implicitComposition3d', 'hint3dImplicitComposition', [['carvedLattice', 'carvedLattice3d'], ['hybridCore', 'hybridCore3d'], ['gradedLattice', 'gradedLattice3d']]],
    ['driver', 'implicitDriver3d', 'hint3dImplicitDriver', [['density', 'implicitDensity3d'], ['stress', 'implicitStress3d'], ['uniform', 'uniform3d']]],
  ] as const
  const limits = [
    ['cellSizeMm', 'implicitCell3d', 'hint3dImplicitCell', Math.min(settings.cellSizeMm, span / 12), Math.max(settings.cellSizeMm, span / 2)],
    ['minWallMm', 'implicitMinWall3d', 'hint3dImplicitMinWall', Math.min(settings.minWallMm, span / 320), settings.maxWallMm],
    ['maxWallMm', 'implicitMaxWall3d', 'hint3dImplicitMaxWall', settings.minWallMm, Math.max(settings.maxWallMm, settings.cellSizeMm / 3)],
    ['shellThicknessMm', 'implicitShell3d', 'hint3dImplicitShell', 0, Math.max(settings.shellThicknessMm, settings.cellSizeMm / 3)],
    ['blendMm', 'implicitBlend3d', 'hint3dImplicitBlend', 0, Math.max(settings.blendMm, settings.cellSizeMm / 5)],
  ] as const
  return <section className="implicit-controls-3d" aria-labelledby="implicit-title-3d">
    <h3 id="implicit-title-3d">{t('implicitControls3d')}</h3>
    {selects.map(([key, label, hint, options]) => <LabeledControl key={key} id={`implicit-${key}-3d`} name={t(label)} tip={hint}>
      <select id={`implicit-${key}-3d`} value={settings[key]} onChange={event => change({ ...settings, [key]: event.target.value })}>
        {options.map(([value, message]) => <option key={value} value={value}>{t(message)}</option>)}
      </select>
    </LabeledControl>)}
    {limits.map(([key, label, hint, min, max]) => <div key={key} className="field-3d">
      <div className="parameter-label">
        <Tooltip message={hint} info={t(label)}><label htmlFor={`implicit-${key}-3d`}>{t(label)}</label></Tooltip>
        <output>{length(settings[key])} {lengthLabel}</output>
      </div>
      <input id={`implicit-${key}-3d`} type="range" min={fromMillimeters(min, lengthUnit)} max={fromMillimeters(max, lengthUnit)} step="any" value={fromMillimeters(settings[key], lengthUnit)}
        aria-valuetext={`${length(settings[key])} ${lengthLabel}`}
        onChange={event => {
          const value = toMillimeters(event.target.valueAsNumber, lengthUnit)
          if (Number.isFinite(value)) change({ ...settings, [key]: Math.min(max, Math.max(min, value)) })
        }} />
    </div>)}
    <div className="field-3d">
      <div className="parameter-label">
        <Tooltip message="hint3dImplicitThreshold" info={t('implicitThreshold3d')}>
          <label htmlFor="implicit-threshold-3d">{t('implicitThreshold3d')}</label>
        </Tooltip>
        <output>{fixed(threshold, 2)}</output>
      </div>
      <input id="implicit-threshold-3d" type="range" min={0.01} max={0.99} step={0.01} value={threshold}
        disabled={settings.composition === 'gradedLattice'} aria-valuetext={fixed(threshold, 2)}
        onChange={event => setThreshold(event.target.valueAsNumber)} />
    </div>
    <div className="parameter-label implicit-fill-3d">
      <Tooltip message="hint3dImplicitFill" info={t('implicitFill3d')}><span>{t('implicitFill3d')}</span></Tooltip>
      <output aria-live="polite">{fill === undefined ? fixed(undefined, 1) : new Intl.NumberFormat(language, {
        style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1,
      }).format(fill)}</output>
    </div>
  </section>
}

/** Shell + TPMS controls: skin thickness, lattice type, cell size, grading and baseline infill density. */
function ShellInfillControls3D({ settings, change }: { settings: ImplicitSettings; change: (settings: ImplicitSettings) => void }) {
  const { t, number, length, lengthLabel, lengthUnit } = useTranslation()
  const walls = shellInfillWalls(settings)
  const percent = Math.round(100 * walls.baseFraction)
  const lengths = [
    ['shellThicknessMm', 'shellThickness3d', 'hint3dShellThickness', ...shellInfillLimits.skinMm],
    ['cellSizeMm', 'implicitCell3d', 'hint3dImplicitCell', shellInfillLimits.cellMm[0], shellInfillLimits.cellMm[1]],
  ] as const
  const slider = ([key, label, hint, low, high]: typeof lengths[number]) => {
    const min = Math.min(low, settings[key]), max = Math.max(high, settings[key])
    return <div key={key} className="field-3d">
      <div className="parameter-label">
        <Tooltip message={hint} info={t(label)}><label htmlFor={`shell-infill-${key}-3d`}>{t(label)}</label></Tooltip>
        <output>{length(settings[key])} {lengthLabel}</output>
      </div>
      <input id={`shell-infill-${key}-3d`} type="range" min={fromMillimeters(min, lengthUnit)} max={fromMillimeters(max, lengthUnit)} step="any"
        value={fromMillimeters(settings[key], lengthUnit)} aria-valuetext={`${length(settings[key])} ${lengthLabel}`}
        onChange={event => {
          const value = toMillimeters(event.target.valueAsNumber, lengthUnit)
          if (Number.isFinite(value)) change({ ...settings, [key]: Math.min(max, Math.max(min, value)) })
        }} />
    </div>
  }
  return <section className="implicit-controls-3d shell-infill-3d" aria-labelledby="shell-infill-title-3d">
    <h3 id="shell-infill-title-3d">{t('shellInfillControls3d')}</h3>
    {slider(lengths[0])}
    <LabeledControl id="shell-infill-lattice-3d" name={t('implicitType3d')} tip="hint3dImplicitType">
      <select id="shell-infill-lattice-3d" value={settings.lattice}
        onChange={event => change({ ...settings, lattice: event.target.value as ImplicitSettings['lattice'] })}>
        {latticeOptions.map(([value, label]) => <option key={value} value={value}>{t(label)}</option>)}
      </select>
    </LabeledControl>
    {slider(lengths[1])}
    <LabeledControl id="shell-infill-grading-3d" name={t('infillGrading3d')} tip="hint3dInfillGrading">
      <select id="shell-infill-grading-3d" value={settings.driver === 'stress' ? 'stress' : 'uniform'}
        onChange={event => change({ ...settings, driver: event.target.value === 'stress' ? 'stress' : 'uniform' })}>
        <option value="stress">{t('infillStressDriven3d')}</option>
        <option value="uniform">{t('uniform3d')}</option>
      </select>
    </LabeledControl>
    <div className="field-3d">
      <div className="parameter-label">
        <Tooltip message="hint3dInfillDensity" info={t('infillDensity3d')}><label htmlFor="shell-infill-density-3d">{t('infillDensity3d')}</label></Tooltip>
        <output>{number(percent)}%</output>
      </div>
      <input id="shell-infill-density-3d" type="range" min={100 * shellInfillLimits.infill[0]} max={100 * shellInfillLimits.infill[1]} step={1}
        value={percent} aria-valuetext={`${number(percent)}%`}
        onChange={event => change({ ...settings, infillDensity: event.target.valueAsNumber / 100 })} />
    </div>
    <Tooltip message="hint3dInfillWalls">
      <output className="hint shell-infill-walls-3d" aria-live="polite">{t('infillWalls3d')
        .replace('{min}', length(walls.minWallMm)).replace('{max}', length(walls.maxWallMm)).replace('{unit}', lengthLabel)}</output>
    </Tooltip>
  </section>
}
