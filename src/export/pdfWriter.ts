import { appVersion } from '../version'

export type PdfPage = { widthPt: number; heightPt: number; image: {
  width: number; height: number; filter: 'FlateDecode' | 'DCTDecode'; data: Uint8Array
} }

function pdfTitle(title: string) {
  let hex = 'FEFF'
  for (let i = 0; i < title.length; i++) hex += title.charCodeAt(i).toString(16).padStart(4, '0')
  return hex
}

export function writePdf(pages: PdfPage[], info: { title: string; creationDate: Date }): Uint8Array<ArrayBuffer> {
  if (!pages.length || !Number.isFinite(info.creationDate.getTime())) throw new RangeError('Invalid PDF metadata')
  const chunks: Uint8Array[] = []
  const offsets = [0]
  const encoder = new TextEncoder()
  let offset = 0
  const add = (data: string | Uint8Array) => {
    const bytes = typeof data === 'string' ? encoder.encode(data) : data
    chunks.push(bytes)
    offset += bytes.length
  }
  function object(id: number, dictionary: string, stream?: Uint8Array) {
    offsets[id] = offset
    add(`${id} 0 obj\n${dictionary}\n`)
    if (stream) {
      add('stream\n')
      add(stream)
      add('\nendstream\n')
    }
    add('endobj\n')
  }

  add('%PDF-1.4\n%')
  add(Uint8Array.of(0xe2, 0xe3, 0xcf, 0xd3, 10))
  object(1, '<< /Type /Catalog /Pages 2 0 R >>')
  object(2, `<< /Type /Pages /Count ${pages.length} /Kids [${pages.map((_, i) => `${4 + 3 * i} 0 R`).join(' ')}] >>`)
  const date = info.creationDate.toISOString().slice(0, 19).replace(/\D/g, '')
  const title = pdfTitle(info.title)
  object(3, `<< /Title <${title}> /Producer (TopoStudio ${appVersion}) /CreationDate (D:${date}Z) >>`)
  let hash = 2166136261
  for (const [i, { widthPt, heightPt, image }] of pages.entries()) {
    if (![widthPt, heightPt].every(n => Number.isFinite(n) && n > 0) ||
      ![image.width, image.height].every(n => Number.isSafeInteger(n) && n > 0) ||
      !['FlateDecode', 'DCTDecode'].includes(image.filter) || !image.data.length) throw new RangeError('Invalid PDF page')
    const page = 4 + 3 * i
    object(page, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${widthPt} ${heightPt}] /Resources << /XObject << /Im0 ${page + 2} 0 R >> >> /Contents ${page + 1} 0 R >>`)
    const content = encoder.encode(`q ${widthPt} 0 0 ${heightPt} 0 0 cm /Im0 Do Q`)
    object(page + 1, `<< /Length ${content.length} >>`, content)
    object(page + 2, `<< /Type /XObject /Subtype /Image /ColorSpace /DeviceRGB /BitsPerComponent 8 /Width ${image.width} /Height ${image.height} /Filter /${image.filter} /Length ${image.data.length} >>`, image.data)
    for (const byte of image.data) hash = Math.imul(hash ^ byte, 16777619)
  }
  if (offset >= 10 ** 10) throw new RangeError('PDF exceeds xref offset range')
  const xref = offset
  const id = (hash >>> 0).toString(16).padStart(8, '0') + date.padStart(24, '0')
  add(`xref\n0 ${offsets.length}\n0000000000 65535 f \n`)
  for (const position of offsets.slice(1)) add(`${String(position).padStart(10, '0')} 00000 n \n`)
  add(`trailer\n<< /Size ${offsets.length} /Root 1 0 R /Info 3 0 R /ID [<${id}><${id}>] >>\nstartxref\n${xref}\n%%EOF\n`)
  const pdf = new Uint8Array(offset)
  let cursor = 0
  for (const bytes of chunks) { pdf.set(bytes, cursor); cursor += bytes.length }
  return pdf
}
