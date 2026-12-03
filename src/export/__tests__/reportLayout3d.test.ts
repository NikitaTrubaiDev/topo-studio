import { expect, it, vi } from 'vitest'
import { dictionaries, languages } from '../../i18n/dictionaries'
import { buildReportData3D } from '../reportData3d'
import { a4Height, a4Width, layoutReport3D, type ReportContext2D } from '../reportLayout3d'
import { reportFixture } from './reportFixture3d'

it.each(languages)('renders two pages with bounded text and placeholders in %s', language => {
  const pages: { text: string; x: number; y: number; w: number }[][] = []
  const result = layoutReport3D(buildReportData3D(reportFixture(), language), {}, () => {
    const calls: typeof pages[number] = []
    pages.push(calls)
    const context = {
      font: '',
      measureText(text: string) { return { width: 0.55 * parseFloat(this.font.split(' ')[1]) * [...text].length } },
      fillText(text: string, x: number, y: number) { calls.push({ text, x, y, w: this.measureText(text).width }) },
      fillRect: vi.fn(), beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), setLineDash: vi.fn(),
    }
    return context as unknown as ReportContext2D
  })
  expect(result.pages).toBe(2)
  pages.forEach((page, i) => {
    expect(page.map(call => call.text)).toContain(dictionaries[language].reportPage3d.replace('{page}', String(i + 1)).replace('{pages}', '2'))
    for (const { x, y, w } of page) {
      expect(x).toBeGreaterThanOrEqual(0)
      expect(x + w).toBeLessThanOrEqual(a4Width)
      expect(y).toBeGreaterThanOrEqual(0)
      expect(y).toBeLessThanOrEqual(a4Height)
    }
  })
  expect(pages[0].map(call => call.text)).toContain(dictionaries[language].reportMissingImage3d)
  expect(pages[0].map(call => call.text)).toContain(dictionaries[language].reportTitle3d)
  expect(pages[0].map(call => call.text)).toContain(' · ' + dictionaries[language].reportStressColorScale3d)
  expect(pages[0].map(call => call.text)).toContain('≥ 12 MPa')
})

it.each([false, true])('draws the stress ratio and allowable reference only with an active limit (%s)', active => {
  const input = reportFixture()
  if (!active) input.runStressMPa = undefined
  const strokes: { points: number[][]; dash: number[]; width: number; color: string }[] = []
  const labels: string[] = []
  layoutReport3D(buildReportData3D(input, 'en'), {}, () => {
    let dash: number[] = [], points: number[][] = []
    return {
      lineWidth: 0, strokeStyle: '',
      measureText: (text: string) => ({ width: text.length * 5 }), fillRect: vi.fn(),
      fillText: (text: string) => labels.push(text),
      setLineDash: (value: number[]) => { dash = value },
      beginPath: () => { points = [] },
      moveTo: (x: number, y: number) => points.push([x, y]),
      lineTo: (x: number, y: number) => points.push([x, y]),
      stroke(this: { lineWidth: number; strokeStyle: string }) {
        strokes.push({ points, dash, width: this.lineWidth, color: this.strokeStyle })
      },
    } as unknown as ReportContext2D
  })
  const series = strokes.filter(stroke => stroke.width === 1.25)
  const reference = strokes.find(stroke => stroke.dash.length && stroke.points[1][0] - stroke.points[0][0] > 100)
  expect(series).toHaveLength(active ? 3 : 2)
  expect(labels.includes('peak')).toBe(active)
  expect(!!reference).toBe(active)
  if (active && reference) {
    const [[left, allowedY], [right, endY]] = reference.points
    const grid = strokes.filter(stroke => stroke.color !== reference.color &&
      stroke.points[0][0] === left && stroke.points[1][0] === right && stroke.points[0][1] === stroke.points[1][1])
    const bottom = Math.max(...grid.map(stroke => stroke.points[0][1]))
    expect(endY).toBe(allowedY)
    const ratio = (y: number) => (bottom - y) / (bottom - allowedY)
    const peak = series[2].points
    expect(ratio(peak[0][1])).toBeCloseTo(0.8, 10) // Constrained sample takes precedence over 25 MPa.
    expect(ratio(peak.at(-1)![1])).toBeCloseTo(1.2, 10) // Old sample falls back to maxVonMises.
  }
})
