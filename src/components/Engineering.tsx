import { useMemo, type ReactNode } from 'react'
import { useTranslation } from '../i18n'
import { Tooltip, type TooltipMessage } from './Tooltip'
import { engineeringMetrics } from '../solver/engineering'
import type { IterationSnapshot, PassiveMasks, SimpProblem } from '../solver/types'
import type { ProblemIssue3D, StressConstraintStatus3D } from '../solver3d/types3d'
import type { VerificationResult3D } from '../solver3d/verify3d'

/** Peak below 1 fails, below 1.5 needs caution. */
export function safetyClass(safety?: number) {
  return safety === undefined ? undefined : safety < 1 ? 'fail' : safety < 1.5 ? 'caution' : 'safe'
}

export type InteriorStressMetrics = { interiorMaxVonMises?: number; interiorSafetyFactor?: number; peakNearBoundary?: boolean }

/** Honest notice that the global peak sits on an element touching a load or support (a singular, mesh-dependent value). */
export function PeakBoundaryBadge() {
  const { t } = useTranslation()
  return <Tooltip message="tipPeakNearBoundary">
    <span className="peak-boundary-badge" role="note" tabIndex={0}>{t('peakNearBoundary')}</span>
  </Tooltip>
}

/** Interior safety factor (elements away from loads and supports) and the boundary-peak notice, when the solver reports them. */
export function InteriorStress({ metrics, limitMPa }: { metrics?: InteriorStressMetrics; limitMPa?: number }) {
  const { t, significant } = useTranslation()
  if (!metrics || (metrics.interiorSafetyFactor === undefined && !metrics.peakNearBoundary)) return null
  return <>
    {metrics.interiorSafetyFactor !== undefined && <small className="interior-stress">
      <Tooltip message="tipInteriorSafety" info={t('interiorSafety')}>
        <span>{t('interiorSafety')} · <b className={safetyClass(metrics.interiorSafetyFactor)}>{significant(metrics.interiorSafetyFactor)}</b>
          {metrics.interiorMaxVonMises !== undefined && <> ({significant(metrics.interiorMaxVonMises)} {t('MPa')}
            {limitMPa !== undefined && <> / σ<sub>allow</sub> {significant(limitMPa)} {t('MPa')}</>})</>}</span>
      </Tooltip>
    </small>}
    {metrics.peakNearBoundary && <small><PeakBoundaryBadge /></small>}
  </>
}

/** Phase of a stress-constrained run, from the solver's live `frame.stressConstraint` telemetry. */
export function stressStatusKind3D(status: StressConstraintStatus3D) {
  return status.coverage === 0 ? 'unavailable' : !status.active ? 'warmup' : status.satisfied ? 'satisfied' : 'notMet'
}

const stressStatusLabels = { unavailable: 'stressUnavailable3d', warmup: 'stressWarmup3d', satisfied: 'stressSatisfied3d',
  notMet: 'stressNotMet3d' } as const

/** Live stress-limit pill: warm-up, satisfied, not yet met or unavailable, with the measured interior relaxed peak vs σ_allow. */
export function StressConstraintStatus({ status }: { status?: StressConstraintStatus3D }) {
  const { t, significant } = useTranslation()
  if (!status) return null
  const kind = stressStatusKind3D(status)
  return <div className={`stress-status-3d ${kind}`} data-stress-status={kind}>
    <Tooltip message="hint3dStressStatus" info={t(stressStatusLabels[kind])}>
      <span className="stress-status-pill-3d" role="note" tabIndex={0}>{t(stressStatusLabels[kind])}</span>
    </Tooltip>
    {kind !== 'unavailable' && <small className="stress-status-peak-3d">
      {t('stressRelaxedPeak3d')} · <b>{significant(status.peakMPa)}</b> / σ<sub>allow</sub> {significant(status.limitMPa)} {t('MPa')}
    </small>}
    {kind === 'notMet' && status.subproblemConverged === false &&
      <small className="stress-status-warning-3d">{t('stressDualWarning3d')}</small>}
  </div>
}

export function Engineering({ problem, density, frame, effectivePassive }: {
  problem: SimpProblem; density: Float32Array; frame?: IterationSnapshot; effectivePassive?: PassiveMasks
}) {
  const { t, length, lengthLabel, significant: format } = useTranslation()
  const metrics = useMemo(() => engineeringMetrics({ ...problem, passive: effectivePassive }, density, frame), [problem, effectivePassive, density, frame])
  const { initialMass, mass, saved, maxDeflection, safetyFactor, p95SafetyFactor, peak, status } = metrics
  return (
    <section className="panel engineering" aria-label={t('engineering')}>
      <h2>{t('engineering')}</h2>
      <dl>
        <div><dt><Tooltip message="tipMass" info={t('mass')}>{t('mass')}</Tooltip></dt><dd>{format(initialMass)} → {format(mass)} {t('g')}</dd>
          <small>{format(saved)}% {t('saved')}</small></div>
        <div><dt><Tooltip message="tipDeflection" info={t('deflection')}>{t('deflection')}</Tooltip></dt><dd>{length(maxDeflection)} {lengthLabel}</dd></div>
        <div><dt><Tooltip message="tipSafety" info={t('safety')}>{t('safety')}</Tooltip></dt><dd className={status}>{format(safetyFactor)}</dd>
          <small><Tooltip message="tipP95Safety" info={t('p95Safety')}>{t('p95Safety')} · {format(p95SafetyFactor)}</Tooltip></small>
          <small><Tooltip message="tipPeakStress" info={t('peakStress')}>{t('peakStress')} · {format(peak)} {t('MPa')}</Tooltip></small>
          <InteriorStress metrics={frame?.metrics} /></div>
      </dl>
    </section>
  )
}

export type Verification3D = { requestId: number; threshold: number } & (
  | { status: 'pending' }
  | { status: 'done'; result: VerificationResult3D }
  | { status: 'error'; issue: ProblemIssue3D | 'workerError'; relativeResidual?: number }
)

/** Post-optimization binary re-FEA: threshold, prune floating fragments and re-solve at full stiffness. */
export function VerificationCard3D({ verification, canVerify, verify, threshold, designFraction, domainFraction = 1, limitMPa,
  thresholdLabel = 'threshold' }: {
  verification?: Verification3D
  canVerify: boolean
  verify: () => void
  /** Threshold the next verification will use (matches the displayed part). */
  threshold: number
  /** Optimization volume fraction of the full box, for the solid-fraction comparison. */
  designFraction?: number
  /** Share of the box that belongs to the design domain (imported CAD); fractions are shown relative to it. */
  domainFraction?: number
  limitMPa?: number
  /** Name of the verified level: the density threshold (FEM, TPMS, liquid) or the skeletal SDF iso-level. */
  thresholdLabel?: 'threshold' | 'sdfIsoLevel3d'
}) {
  const { t, fixed, significant, length, lengthLabel, number } = useTranslation()
  const pending = verification?.status === 'pending'
  const result = verification?.status === 'done' ? verification.result : undefined
  const pruned = result ? result.disconnectedRemoved + result.unstableRemoved : 0
  const percent = (fraction?: number) => fixed(fraction === undefined ? undefined : 100 * fraction / domainFraction, 1)
  const row = (label: string, tip: TooltipMessage, value: ReactNode, extra?: ReactNode) =>
    <div><dt><Tooltip message={tip} info={label}>{label}</Tooltip></dt><dd>{value}</dd>{extra}</div>
  return <section className="panel verification-3d" aria-label={t('verifyTitle3d')}>
    <div className="verification-header-3d">
      <h2>{t('verifyTitle3d')}</h2>
      <Tooltip message="hint3dVerify">
        <button type="button" className="tool-button verify-button-3d" disabled={!canVerify || pending} onClick={verify}>
          {t(pending ? 'verifying3d' : 'verifyButton3d')}
        </button>
      </Tooltip>
    </div>
    {!verification && <p className="hint">{t('verifyIdle3d').replace('{threshold}', fixed(threshold, 2))}</p>}
    {pending && <p className="hint" role="status">{t('verifying3d')} {t(thresholdLabel)} {fixed(verification.threshold, 2)}</p>}
    {verification?.status === 'error' && <p className="error verify-error-3d" role="alert">
      {t('verifyFailed3d')} {t(verification.issue)}
      {verification.relativeResidual !== undefined && ` ${t('solveResidual3d').replace('{residual}', significant(verification.relativeResidual))}`}
    </p>}
    {result && <dl>
      {row(t('verifiedPeak3d'), 'hint3dVerifiedPeak', <>{significant(result.maxVonMises)} {t('MPa')}</>,
        <small>{t('safety')} · <b className={safetyClass(result.safetyFactor)}>{significant(result.safetyFactor)}</b></small>)}
      {row(t('interiorStress'), 'tipInteriorSafety', <>{significant(result.interiorMaxVonMises)} {t('MPa')}</>, <>
        <small>{t('interiorSafety')} · <b className={safetyClass(result.interiorSafetyFactor)}>{significant(result.interiorSafetyFactor)}</b>
          {limitMPa !== undefined && <> · σ<sub>allow</sub> {significant(limitMPa)} {t('MPa')}</>}</small>
        {result.peakNearBoundary && <small><PeakBoundaryBadge /></small>}
      </>)}
      {row(t('deflection'), 'hint3dDeflection', <>{length(result.maxDeflection)} {lengthLabel}</>)}
      {row(t('solidFraction3d'), 'hint3dSolidFraction', <>{percent(result.solidFraction)}%</>,
        designFraction !== undefined && <small>{t('verifyDesign3d')} · {percent(designFraction)}% · {t(thresholdLabel)} {fixed(verification!.threshold, 2)}</small>)}
      {row(t('currentMass3d'), 'hint3dVerifiedMass', <>{significant(result.mass)} {t('g')}</>)}
      {result.overhang && row(t('printability3d').replace('{direction}', result.overhang.direction),
        'hint3dOverhangReadout', <>{fixed(result.overhang.violationPct, 1)} %</>)}
      {row(t('verifyResidual3d'), 'hint3dVerifyResidual', significant(result.relativeResidual, 3),
        <small>{number(result.iterations)} {t('verifyIterations3d')} · {t(result.engine === 'wasm' ? 'wasmEngine3d' : 'jsEngine3d')}</small>)}
      {pruned > 0 && row(t('prunedFragments3d'), 'hint3dPrunedFragments',
        <>{number(pruned)} {t('elements')}</>,
        <small>{t('prunedDetail3d').replace('{floating}', number(result.disconnectedRemoved)).replace('{unstable}', number(result.unstableRemoved))}</small>)}
    </dl>}
  </section>
}
