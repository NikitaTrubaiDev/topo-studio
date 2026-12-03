import { expect, it } from 'vitest'
import { dictionaries, languages, type Message } from '../../i18n/dictionaries'
import { buildReportData3D } from '../reportData3d'
import { reportFixture } from './reportFixture3d'

it.each(languages)('localizes a complete report in %s with engineering symbols', language => {
  const data = buildReportData3D(reportFixture(), language)
  const serialized = JSON.stringify(data)
  expect(data.header.heading).toBe(dictionaries[language].reportTitle3d)
  expect(data.header.mode).toBe(dictionaries[language].shellInfill3d)
  for (const symbol of ['σ', 'ν', 'ρ', 'β', '45°', '≤', 'mm³', '×']) expect(serialized).toContain(symbol)
  expect(serialized).not.toMatch(/"(report\w+3d|shellInfill3d|heaviside)"/)
  if (language === 'de') expect(serialized).toMatch(/[äöüß]/i)
  if (language === 'ru') expect(serialized).toMatch(/[а-яё]/i)
  expect(data.verification.rows.length).toBeGreaterThan(8)
  expect(data.kpis.some(kpi => kpi.tone === 'good' && kpi.value.includes('MPa'))).toBe(true)
})

it('localizes the not-run note and handles omitted stress and printability', () => {
  const input = reportFixture()
  input.verification = input.frame.overhang = input.frame.stressConstraint = undefined
  const report = buildReportData3D(input, 'de')
  expect(report.verification.rows).toEqual([])
  expect(report.verification.note).toBe(dictionaries.de.reportNotVerified3d)
  expect(report.kpis).toHaveLength(8)
})

it('ships non-empty strings for all Phase 18.3 keys in every locale', () => {
  const keys = ["saveProject3d","loadProject3d","reportPdf3d","reportGenerating3d","reportSaved3d","reportFailed3d","projectSaved3d","projectSaveError3d","projectLoaded3d","projectLoadError3d","projectErrorJson3d","projectErrorFormat3d","projectErrorVersion3d","projectErrorDimensions3d","projectErrorField3d","projectRestoreFailed3d","projectModeMismatch3d","restoreSession3d","restoreAction3d","dismissAction3d","hint3dSaveProject","hint3dLoadProject","hint3dReportPdf","reportFemMode3d","reportTitle3d","reportPrimary3d","reportCutaway3d","reportMissingImage3d","reportKpis3d","reportParameters3d","reportBoundary3d","reportConstraints3d","reportMesh3d","reportVolume3d","reportMass3d","reportReferenceEngine3d","reportWasmEngine3d","reportPage3d","reportDisclaimer3d","reportNotVerified3d","reportConvergence3d","reportAdaptive3d","reportNodalSupports3d","reportRegionalSupports3d","reportCases3d","reportNodalForces3d","reportForce3d","reportTorque3d","reportPressure3d","reportBearing3d","reportGravity3d","reportOn3d","reportOff3d","reportSatisfied3d","reportExceeded3d","reportPending3d","reportPruned3d","reportChartEmpty3d","reportStressPeakSubscript3d","reportStressAllowSubscript3d","reportStressColorScale3d","reportThreshold3d"] satisfies Message[]
  for (const language of languages) for (const key of keys) expect(dictionaries[language][key].trim(), key).not.toBe('')
})
