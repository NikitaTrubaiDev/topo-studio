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
      fillRect: vi.fn(), beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(),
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
})
