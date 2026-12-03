import { fixtureGrid, fixtureRun } from '../../project/__tests__/fixtures3d'
import { defaultImplicitSettings, shellInfillDefaults } from '../../solver3d/implicitSdf'
import { defaultParams3D, makePreset3D } from '../../solver3d/presets3d'
import type { ReportInput3D } from '../reportData3d'

export function reportFixture(): ReportInput3D {
  const run = fixtureRun(96)
  const problem = makePreset3D('cantilever3d', fixtureGrid)
  return {
    title: 'Bracket 01', elementType: 'hex8', grid: fixtureGrid, nodes: 175, elements: 96, material: 'steel',
    timestamp: new Date('2026-12-03T10:00:00Z'), params: defaultParams3D,
    solverParams: { ...defaultParams3D, heaviside: true, betaMax: 32 }, filterRadiusMm: 18,
    frame: { ...run.frame, overhang: { direction: '+Y', violationPct: 1.25, unsupported: 1,
      solidAbovePlate: 80, passiveUnsupported: 0, anglesDeg: [45, 45] },
    stressConstraint: { active: true, coverage: 22, peakMPa: 8, pNormMPa: 12, limitMPa: 10, satisfied: true } },
    boundary: { supports: problem.supports, supportRegions: problem.supportRegions, loadCases: problem.loadCases },
    implicit: { ...defaultImplicitSettings, ...shellInfillDefaults, style: 'shellInfill' },
    cutaway: false, secondary: 'stress', stressReference: 12, engine: 'wasm', runStressMPa: 10,
    samples: [{ ...run.samples[0], maxVonMises: 25, stressPeakMPa: 8 }, { ...run.samples[1], maxVonMises: 12 }],
    domainFraction: 1,
    verification: run.verification,
  }
}
