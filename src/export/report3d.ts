import { download } from '../components/ExportDialog'
import { projectSlug3D } from '../project/workbenchProject3d'
import { imageLooksBlank } from './captureCheck3d'
import type { ReportData3D } from './reportData3d'
import { a4Height, a4Width, layoutReport3D } from './reportLayout3d'
import { writePdf, type PdfPage } from './pdfWriter'

export { buildReportData3D } from './reportData3d'

export function afterPaint3D() {
  return new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
}

async function load(url?: string) {
  if (!url || url === 'data:,') return undefined
  try {
    const image = new Image()
    image.src = url
    await image.decode()
    return image
  } catch { return undefined }
}

export async function captureReportImage3D(capture: () => string | undefined) {
  for (let attempt = 0; attempt < 2; attempt++) {
    const url = capture()
    const image = await load(url)
    if (image) {
      const canvas = document.createElement('canvas')
      canvas.width = 96
      canvas.height = Math.max(1, Math.round(96 * image.height / image.width))
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (context) {
        context.drawImage(image, 0, 0, canvas.width, canvas.height)
        if (!imageLooksBlank(context.getImageData(0, 0, canvas.width, canvas.height).data, 11)) return url
      }
    }
    if (!attempt) await afterPaint3D()
  }
  return undefined
}

async function encode(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D): Promise<PdfPage> {
  const { width, height } = canvas
  const page = { widthPt: a4Width, heightPt: a4Height }
  if (typeof CompressionStream === 'function') {
    try {
      const rgba = ctx.getImageData(0, 0, width, height).data
      const rgb = new Uint8Array(width * height * 3)
      for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
        rgb[j] = rgba[i]
        rgb[j + 1] = rgba[i + 1]
        rgb[j + 2] = rgba[i + 2]
      }
      const stream = new Blob([rgb]).stream().pipeThrough(new CompressionStream('deflate'))
      const data = new Uint8Array(await new Response(stream).arrayBuffer())
      return { ...page, image: { width, height, filter: 'FlateDecode', data } }
    } catch { /* JPEG is also supported by the PDF writer. */ }
  }
  const data = Uint8Array.from(atob(canvas.toDataURL('image/jpeg', 0.92).split(',')[1]), c => c.charCodeAt(0))
  return { ...page, image: { width, height, filter: 'DCTDecode', data } }
}

export function reportFilenameStamp3D(timestamp: Date) {
  const pad = (value: number) => String(value).padStart(2, '0')
  const year = String(timestamp.getFullYear()).padStart(4, '0')
  return year + pad(timestamp.getMonth() + 1) + pad(timestamp.getDate()) +
    '-' + pad(timestamp.getHours()) + pad(timestamp.getMinutes())
}

export async function generateReport3D(data: ReportData3D, images: { primary?: string; secondary?: string }, timestamp: Date) {
  const [primary, secondary] = await Promise.all([load(images.primary), load(images.secondary)])
  const canvases: { canvas: HTMLCanvasElement; context: CanvasRenderingContext2D }[] = []
  layoutReport3D(data, { primary, secondary }, () => {
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(a4Width * 200 / 72)
    canvas.height = Math.round(a4Height * 200 / 72)
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('Canvas 2D unavailable')
    context.scale(200 / 72, 200 / 72)
    canvases.push({ canvas, context })
    return context
  })
  const pages = await Promise.all(canvases.map(({ canvas, context }) => encode(canvas, context)))
  const bytes = writePdf(pages, { title: data.header.title + ' · ' + data.header.heading, creationDate: timestamp })
  const stamp = reportFilenameStamp3D(timestamp)
  download(bytes, 'pdf', 'application/pdf', `topostudio-report-${projectSlug3D(data.header.title)}-${stamp}`)
}
