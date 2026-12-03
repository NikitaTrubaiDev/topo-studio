import { deflateSync, inflateSync } from 'node:zlib'
import { expect, it } from 'vitest'
import { writePdf, type PdfPage } from '../pdfWriter'

it.each([1, 3])('writes %i A4 pages with exact offsets, lengths and UTF-16BE metadata', count => {
  const title = 'Отчёт σ ν β'
  const pixels = Buffer.from([255, 0, 0, 120, 122, 200])
  const pages: PdfPage[] = Array.from({ length: count }, (_, i) => ({
    widthPt: 595.28, heightPt: 841.89,
    image: { width: 2, height: 1, data: i === 1 ? Uint8Array.of(255, 216, 255, 217) : deflateSync(pixels),
      filter: i === 1 ? 'DCTDecode' : 'FlateDecode' },
  }))
  const pdf = Buffer.from(writePdf(pages, { title, creationDate: new Date('2026-03-08T17:02:55Z') }))
  const text = pdf.toString('latin1')
  expect(pdf.subarray(0, 15)).toEqual(Buffer.from([37, 80, 68, 70, 45, 49, 46, 52, 10, 37, 226, 227, 207, 211, 10]))
  expect(text.endsWith('%%EOF\n')).toBe(true)
  expect(text).toContain('/CreationDate (D:20260308170255Z)')
  expect(text).toContain(`/Type /Pages /Count ${count}`)
  const titleHex = text.match(/\/Title <FEFF([0-9a-f]+)>/)![1]
  expect(Buffer.from(titleHex, 'hex').swap16().toString('utf16le')).toBe(title)
  const xref = Number(text.match(/startxref\n(\d+)/)![1])
  expect(text.slice(xref, xref + 4)).toBe('xref')
  const rows = [...text.slice(xref).matchAll(/^(\d{10}) 00000 n \n/gm)]
  expect(rows).toHaveLength(3 + 3 * count)
  rows.forEach((row, i) => expect(text.slice(Number(row[1]))).toMatch(new RegExp(`^${i + 1} 0 obj`)))
  const streams = [...text.matchAll(/<< ([^\n]*?)\/Length (\d+) >>\nstream\n/g)]
  expect(streams).toHaveLength(count * 2)
  streams.forEach((match, i) => {
    const start = match.index! + match[0].length, length = Number(match[2])
    expect(text.slice(start + length, start + length + 11)).toBe('\nendstream\n')
    if (i % 2) {
      expect(match[1]).toContain('/Subtype /Image')
      expect(match[1]).toContain('/Filter /' + pages[Math.floor(i / 2)].image.filter)
      if (match[1].includes('/FlateDecode')) expect(inflateSync(pdf.subarray(start, start + length))).toEqual(pixels)
    }
  })
})

it('rejects invalid image dimensions or an empty stream', () => {
  const info = { title: 'Test', creationDate: new Date() }
  const image = { width: 0, height: 1, data: Uint8Array.of(1), filter: 'FlateDecode' as const }
  expect(() => writePdf([{ widthPt: 595, heightPt: 842, image }], info)).toThrow(RangeError)
  expect(() => writePdf([{ widthPt: 595, heightPt: 842, image: { ...image, width: 1, data: new Uint8Array() } }], info)).toThrow(RangeError)
})
