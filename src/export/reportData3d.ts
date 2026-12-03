import { dictionaries, type Language } from '../i18n/dictionaries'
import { materials } from '../solver/presets'
import { shellInfillDefaults } from '../solver3d/implicitSdf'
import type { SimpParams3D, Grid3D, LoadRegion3D } from '../solver3d/types3d'
import type { SolverEngine3D } from '../solver3d/wasmBackend'
import type { Project3D, Solved3D } from '../project/project3d'
import { appVersion } from '../version'

export type RichText = string | readonly { text: string; sub?: true }[]
type Row = [RichText, string]
type Tone = 'good' | 'warn' | 'bad' | 'neutral'

export interface ReportInput3D {
  title: string
  timestamp: Date
  elementType: Project3D['mesh']['elementType']
  grid: Grid3D
  nodes?: number
  elements?: number
  material: Project3D['material']
  params: SimpParams3D
  solverParams: SimpParams3D
  filterRadiusMm: number
  boundary: Project3D['boundary']
  implicit?: NonNullable<Project3D['implicit']>['settings']
  cutaway?: boolean
  frame: Solved3D['frame']
  samples: Solved3D['samples']
  domainFraction: number
  engine?: SolverEngine3D
  runStressMPa?: number
  verification?: Solved3D['verification']
  secondary?: 'stress' | 'cutaway'
  stressReference?: number
}

const loadInfo = {
  force: ['reportForce3d', 'N'], bearing: ['reportBearing3d', 'N'], torque: ['reportTorque3d', 'N·m'],
  pressure: ['reportPressure3d', 'MPa'], gravity: ['reportGravity3d', 'm/s²'],
} as const
const symmetryKeys = { none: 'none', x: 'mirrorX', y: 'mirrorY', z: 'mirrorZ3d', xz: 'mirrorXZ3d',
  yz: 'mirrorYZ3d', xyz: 'mirrorXYZ3d', xzDiag: 'mirrorXZDiag3d' } as const
const sigma = (sub: string) => [{ text: 'σ' }, { text: sub, sub: true }] as const
const ms = (value: string): RichText => [{ text: value + ' · σ' }, { text: 'vM', sub: true }]
const loadMagnitude = (load: LoadRegion3D) => {
  switch (load.kind) {
    case 'gravity': return Math.hypot(...load.acceleration)
    case 'pressure': return Math.abs(load.pressureMPa)
    case 'torque': return Math.abs(load.momentNm)
    default: return Math.hypot(...load.vector)
  }
}

export function buildReportData3D(input: ReportInput3D, language: Language) {
  const d = dictionaries[language]
  const number = new Intl.NumberFormat(language, { maximumSignificantDigits: 4 })
  const n = (value?: number) => value !== undefined && Number.isFinite(value) ? number.format(value) : '—'
  const unit = (value: number | undefined, symbol: string) => value === undefined ? n() : n(value) + ' ' + symbol
  const pct = (value: number) => unit(100 * value, '%')
  const on = (value?: boolean) => d[value ? 'reportOn3d' : 'reportOff3d']
  const engineName = (engine?: SolverEngine3D) => engine === undefined ? '—' :
    d[engine === 'wasm' ? 'reportWasmEngine3d' : 'reportReferenceEngine3d']
  const { grid, frame, verification, implicit, solverParams, boundary, timestamp } = input
  const { metrics, stressConstraint, overhang } = frame
  const mat = materials[input.material]
  const styles = { skeletalBionic: 'skeletalBionic3d', shellInfill: 'shellInfill3d', tpmsLattice: 'tpmsLattice3d',
    organicBionic: 'organicBionic3d' } as const
  const mode = implicit ? d[styles[implicit.style ?? 'tpmsLattice']] : d.reportFemMode3d
  const element = { hex8: 'Hex8 QM6', tet4: 'Tet4', adaptiveTet4: d.reportAdaptive3d }[input.elementType]
  const sizes = [grid.widthMm, grid.heightMm, grid.depthMm]
  const actualVolume = frame.volFrac / input.domainFraction
  const material: Row[] = [[d.material, d[input.material]], ['E', unit(mat.E0 / 1000, 'GPa')], ['ν', n(mat.nu)],
    ['ρ', unit(mat.densityKgM3, 'kg/m³')], [sigma('y'), unit(mat.yieldMPa, 'MPa')]]
  const rows: Row[] = [
    [d.symmetry, d[symmetryKeys[solverParams.symmetry ?? 'none']]],
    [d.radius, unit(input.filterRadiusMm, 'mm')],
    [d.heaviside + ' · β', solverParams.heaviside ? n(solverParams.betaMax ?? 8) : d.reportOff3d],
    [d.simpPenalty, n(solverParams.penal)],
    [d.maxIter3d, n(solverParams.maxIter)],
    [d.boneBranching3d, solverParams.branching ? pct(solverParams.branching.alphaMax) : d.reportOff3d],
    [sigma('allow'), input.runStressMPa === undefined ? d.reportOff3d : unit(input.runStressMPa, 'MPa')],
    [d.overhang3d, overhang ? `${overhang.direction} · ${unit(overhang.violationPct, '%')} (≤ 2 %)`
      : solverParams.overhang ?? d.reportOff3d],
  ]
  if (stressConstraint) rows.push([d.stressLimitValue3d, `${n(stressConstraint.peakMPa)} / ${unit(stressConstraint.limitMPa, 'MPa')} · ${
    d[stressConstraint.satisfied ? 'reportSatisfied3d' : stressConstraint.active ? 'reportExceeded3d' : 'reportPending3d']}`])
  const lattice: Row[] = implicit?.style === 'shellInfill' ? [
    [d.shellThickness3d, unit(implicit.shellThicknessMm, 'mm')],
    [d.tpmsLattice3d, d[`${implicit.lattice}3d`]],
    [d.implicitCell3d, unit(implicit.cellSizeMm, 'mm')],
    [d.infillDensity3d, pct(implicit.infillDensity ?? shellInfillDefaults.infillDensity)],
    [d.infillGrading3d, d[implicit.driver === 'stress' ? 'infillStressDriven3d' : 'uniform3d']],
    [d.reportCutaway3d, on(input.cutaway)],
  ] : []
  const forces = boundary?.loadCases.flatMap(loadCase => loadCase.forces) ?? []
  const regions = boundary?.loadCases.flatMap(loadCase => loadCase.loads ?? []) ?? []
  function magnitudes(values: number[], symbol: string) {
    if (!values.length) return n(0)
    const min = values.reduce((a, b) => Math.min(a, b))
    const max = values.reduce((a, b) => Math.max(a, b))
    return `${n(values.length)} · ${min === max ? '' : n(min) + '–'}${unit(max, symbol)}`
  }
  const loads: Row[] = [
    [d.reportNodalSupports3d, n(boundary?.supports.length ?? 0)],
    [d.reportRegionalSupports3d, n(boundary?.supportRegions?.length ?? 0)],
    [d.reportCases3d, n(boundary?.loadCases.length ?? 0)],
    [d.reportNodalForces3d, magnitudes(forces.map(force => Math.hypot(force.fx, force.fy, force.fz)), 'N')],
    ...Object.entries(loadInfo).flatMap(([kind, [label, symbol]]): Row[] => {
      const values = regions.filter(load => load.kind === kind).map(loadMagnitude)
      return values.length ? [[d[label], magnitudes(values, symbol)]] : []
    }),
  ]
  const safety = (value?: number): Tone => value === undefined ? 'neutral' : value < 1 ? 'bad' : value < 1.5 ? 'warn' : 'good'
  const kpis: { label: RichText; value: string; tone: Tone }[] = [
    { label: d.reportVolume3d, value: pct(input.params.volFrac) + ' → ' + pct(actualVolume), tone: 'neutral' },
    { label: d.reportMass3d, value: n(metrics.initialMass / 1000) + ' → ' + unit(metrics.mass / 1000, 'kg'), tone: 'neutral' },
    { label: d.mass, value: unit(metrics.saved, '%'), tone: 'good' },
    { label: d.deflection, value: unit(metrics.maxDeflection, 'mm'), tone: 'neutral' },
    { label: ms(d.interiorStress), value: unit(metrics.interiorMaxVonMises, 'MPa'), tone: safety(metrics.interiorSafetyFactor) },
    { label: ms(d.peakStress), value: unit(frame.maxVonMises, 'MPa'), tone: safety(metrics.safetyFactor) },
    { label: d.safety, value: n(metrics.safetyFactor), tone: safety(metrics.safetyFactor) },
    { label: d.interiorSafety, value: n(metrics.interiorSafetyFactor), tone: safety(metrics.interiorSafetyFactor) },
  ]
  if (overhang) kpis.push({ label: d.overhang3d, value: `${overhang.direction} · ${unit(overhang.violationPct, '%')}`,
    tone: overhang.violationPct <= 2 ? 'good' : 'warn' })
  if (stressConstraint) kpis.push({ label: sigma('allow'), value: unit(stressConstraint.limitMPa, 'MPa'),
    tone: stressConstraint.satisfied ? 'good' : stressConstraint.active ? 'bad' : 'neutral' })

  const v = verification?.result
  const verified: Row[] = v ? [
    [d.currentMass3d, unit(v.mass / 1000, 'kg')], [d.deflection, unit(v.maxDeflection, 'mm')],
    [ms(d.interiorStress), unit(v.interiorMaxVonMises, 'MPa')], [ms(d.verifiedPeak3d), unit(v.maxVonMises, 'MPa')],
    [d.safety, n(v.safetyFactor)], [d.interiorSafety, n(v.interiorSafetyFactor)], [d.solidFraction3d, pct(v.solidFraction)],
    [d.reportThreshold3d, n(verification?.threshold)],
    [d.overhang3d, v.overhang ? `${v.overhang.direction} · ${unit(v.overhang.violationPct, '%')} (≤ 2 %)` : '—'],
    [d.verifyResidual3d, `${n(v.relativeResidual)} · ${n(v.iterations)} ${d.verifyIterations3d} · ${engineName(v.engine)}`],
    [d.reportPruned3d, `${n(v.disconnectedRemoved)} / ${n(v.unstableRemoved)}`],
  ] : []

  return {
    number: n,
    header: { heading: d.reportTitle3d, title: input.title, timestamp: new Intl.DateTimeFormat(language, {
      dateStyle: 'medium', timeStyle: 'short',
    }).format(timestamp), mode, element, mesh: d.reportMesh3d.replace('{elements}', n(input.elements)).replace('{nodes}', n(input.nodes)),
    bounds: sizes.map(n).join(' × ') + ' mm', grid: [grid.nelx, grid.nely, grid.nelz].map(n).join(' × '),
    volume: unit(sizes.reduce((a, b) => a * b) * input.domainFraction, 'mm³') },
    visual: { primary: d.reportPrimary3d, secondary: input.secondary === 'stress' ? d.stressMap3d
      : input.secondary === 'cutaway' ? d.reportCutaway3d : undefined,
    placeholder: d.reportMissingImage3d,
    stress: input.secondary === 'stress' && input.stressReference !== undefined ? {
      label: [...sigma('vM'), { text: ' · ' + d.reportStressColorScale3d }] as RichText,
      upper: '≥ ' + unit(input.stressReference, 'MPa'),
    } : undefined },
    kpiTitle: d.reportKpis3d, kpis,
    tableTitle: d.reportParameters3d, groups: [
      { title: d.material, rows: material }, { title: d.reportBoundary3d, rows: loads }, { title: d.reportConstraints3d, rows },
      ...(lattice.length ? [{ title: d.shellInfill3d, rows: lattice }] : []),
    ],
    chart: { title: d.reportConvergence3d, x: d.iteration, left: d.compliance, right: d.volumeFraction + ' (%)',
      stress: input.runStressMPa === undefined ? undefined : {
        limit: input.runStressMPa, reference: sigma(d.reportStressAllowSubscript3d),
        label: [...sigma(d.reportStressPeakSubscript3d), { text: ' / ' }, ...sigma(d.reportStressAllowSubscript3d)] as RichText,
      }, empty: d.reportChartEmpty3d, samples: input.samples },
    verification: { title: d.verifyTitle3d, rows: verified, note: d.reportNotVerified3d },
    footer: { page: d.reportPage3d, engine: `TopoStudio ${appVersion} · ${engineName(input.engine)}`, disclaimer: d.reportDisclaimer3d },
  }
}
export type ReportData3D = ReturnType<typeof buildReportData3D>
