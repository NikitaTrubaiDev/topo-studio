import type { ReactNode } from 'react'
import type { WorkbenchProps } from '../App'
import { useTranslation } from '../i18n'
import { materials } from '../solver/presets'
import { presets3D, resolutions3D, type Preset3D } from '../solver3d/presets3d'
import type { ImplicitSettings } from '../solver3d/implicitSdf'
import Workbench3D, { LabeledControl, materialIds, type ImplicitSetupProps } from './Workbench3D'
import { Tooltip } from './Tooltip'

const qualities = ['implicitFast3d', 'implicitBalanced3d', 'implicitHigh3d'] as const

export default function ImplicitWorkbench3D(props: WorkbenchProps) {
  return <Workbench3D {...props} implicitSetup={ImplicitSetup3D} />
}

function ImplicitSetup3D({ preset, selectPreset, grid, material, changeMaterial, volFrac, changeVolume,
  resolution, changeResolution, settings, change, color, changeColor, fill, metrics, threshold, setThreshold, status }: ImplicitSetupProps) {
  const { t, number, significant } = useTranslation()
  const size = [grid.widthMm, grid.heightMm, grid.depthMm]
  const mass = fill === undefined ? undefined
    : fill * grid.widthMm * grid.heightMm * grid.depthMm * materials[material].densityKgM3 / 1e6
  const safety = metrics?.safetyFactor
  const safetyClass = safety === undefined ? undefined : safety < 1 ? 'fail' : safety < 1.5 ? 'caution' : 'safe'
  return <>
    <section className="implicit-shape-3d">
      <LabeledControl id="implicit-preset-3d" name={t('implicitShape3d')} tip="hint3dImplicitPreset">
        <select id="implicit-preset-3d" value={preset} onChange={event => selectPreset(event.target.value as Preset3D)}
          aria-describedby="implicit-shape-detail-3d implicit-dimensions-3d">
          {presets3D.map(value => <option key={value} value={value}>{t(value)}</option>)}
        </select>
      </LabeledControl>
      <p className="hint" id="implicit-shape-detail-3d">{t(`${preset}Detail`)}</p>
      <p className="implicit-dimensions-3d" id="implicit-dimensions-3d">{size.map(value => number(value)).join(' × ')} {t('mm')}</p>
      <LabeledControl id="implicit-material-3d" name={t('material')} tip="tipMaterial">
        <select id="implicit-material-3d" value={material}
          onChange={event => changeMaterial(event.target.value as ImplicitSetupProps['material'])}>
          {materialIds.map(value => <option key={value} value={value}>{t(value)}</option>)}
        </select>
      </LabeledControl>
      <div className="field-3d">
        <div className="parameter-label">
          <Tooltip message="tipVolumeFraction" info={t('implicitTargetVolume3d')}>
            <label htmlFor="implicit-volfrac-3d">{t('implicitTargetVolume3d')}</label>
          </Tooltip>
          <output>{number(Math.round(volFrac * 100))}%</output>
        </div>
        <input id="implicit-volfrac-3d" type="range" min={0.02} max={1} step={0.01} value={volFrac}
          aria-valuetext={`${number(Math.round(volFrac * 100))}%`} onChange={event => changeVolume(event.target.valueAsNumber)} />
      </div>
      <LabeledControl id="implicit-quality-3d" name={t('implicitQuality3d')} tip="hint3dImplicitQuality">
        <select id="implicit-quality-3d" value={resolution} onChange={event => changeResolution(Number(event.target.value))}>
          {qualities.map((label, i) => <option key={label} value={i}>{t(label)} {resolutions3D[i].join('×')}</option>)}
        </select>
      </LabeledControl>
    </section>
    <ImplicitControls3D settings={settings} change={change} color={color} changeColor={changeColor}
      span={Math.max(...size)} fill={fill} threshold={threshold} setThreshold={setThreshold}>
      <div className="implicit-engineering-3d">
        <h3>{t('engineering')}</h3>
        <dl>
          <div><dt><Tooltip message="hint3dImplicitMass" info={t('mass')}>{t('mass')}</Tooltip></dt>
            <dd>{significant(mass)} {t('g')}</dd></div>
          <div><dt><Tooltip message="hint3dDeflection" info={t('deflection')}>{t('deflection')}</Tooltip></dt>
            <dd>{significant(metrics?.maxDeflection)} {t('mm')}</dd></div>
          <div><dt><Tooltip message="hint3dSafety" info={t('safety')}>{t('safety')}</Tooltip></dt>
            <dd className={safetyClass}>{significant(safety)}</dd></div>
        </dl>
        <p className="hint">{t('implicitEngineeringNote3d')}</p>
        {status}
      </div>
    </ImplicitControls3D>
  </>
}

function ImplicitControls3D({ settings, change, color, changeColor, span, fill, threshold, setThreshold, children }: {
  settings: ImplicitSettings
  change: (settings: ImplicitSettings) => void
  color: ImplicitSetupProps['color']
  changeColor: ImplicitSetupProps['changeColor']
  threshold: number
  setThreshold: (threshold: number) => void
  children: ReactNode
  span: number
  fill?: number
}) {
  const { t, fixed, language } = useTranslation()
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
    <div className="field-3d">
      <Tooltip message="hint3dImplicitColor" info={t('implicitColor3d')}><span id="implicit-color-3d">{t('implicitColor3d')}</span></Tooltip>
      <div className="segmented implicit-color-3d" role="group" aria-labelledby="implicit-color-3d">
        {([['titanium', 'titanium3d'], ['stress', 'stressMap3d']] as const).map(([value, label]) =>
          <button key={value} type="button" aria-pressed={color === value} onClick={() => changeColor(value)}>{t(label)}</button>)}
      </div>
    </div>
    {limits.map(([key, label, hint, min, max]) => <div key={key} className="field-3d">
      <div className="parameter-label">
        <Tooltip message={hint} info={t(label)}><label htmlFor={`implicit-${key}-3d`}>{t(label)}</label></Tooltip>
        <output>{fixed(settings[key], 2)} {t('mm')}</output>
      </div>
      <input id={`implicit-${key}-3d`} type="range" min={min} max={max} step="any" value={settings[key]}
        aria-valuetext={`${fixed(settings[key], 2)} ${t('mm')}`}
        onChange={event => {
          const value = event.target.valueAsNumber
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
    {children}
  </section>
}
