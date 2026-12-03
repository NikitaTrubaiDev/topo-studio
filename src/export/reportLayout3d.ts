import { implicitStressPalette } from '../components/implicitShader'
import type { ReportData3D, RichText } from './reportData3d'

export type ReportContext2D = Pick<CanvasRenderingContext2D, 'fillRect' | 'strokeRect' | 'fillText' | 'measureText' |
  'beginPath' | 'moveTo' | 'lineTo' | 'stroke' | 'fill' | 'arc' | 'closePath' | 'setLineDash' | 'drawImage' | 'save' |
  'restore' | 'scale' | 'translate' | 'rect' | 'clip' | 'font' | 'fillStyle' | 'strokeStyle' | 'lineWidth' |
  'textAlign' | 'textBaseline' | 'globalAlpha'>
export type ReportImage = CanvasImageSource & { width: number; height: number }
export type ReportImages = { primary?: ReportImage; secondary?: ReportImage }

export const a4Width = 595.28
export const a4Height = 841.89
const margin = 36
const width = a4Width - 2 * margin
const fonts = '"Segoe UI", "Noto Sans", Roboto, "Helvetica Neue", Arial, "DejaVu Sans", sans-serif'
const ink = '#172831', muted = '#48606c', accent = '#0e7490', line = '#d7e3e7', paper = '#f2f7f8'
const tones = { good: ['#e7f5eb', '#20643c'], warn: ['#fdf4dd', '#805000'], bad: ['#fdeceb', '#a42c32'], neutral: [paper, ink] }

export function wrapText(ctx: ReportContext2D, text: string, width: number): string[] {
  const lines: string[] = []
  let current = ''
  for (const word of text.split(/\s+/)) {
    const next = current ? current + ' ' + word : word
    if (current && ctx.measureText(next).width > width) { lines.push(current); current = word }
    else current = next
  }
  if (current) lines.push(current)
  return lines
}

function painter(ctx: ReportContext2D) {
  function font(size: number, weight = 400) { ctx.font = `${weight} ${size}px ${fonts}` }
  function text(value: RichText, x: number, y: number, max: number, size = 10, color = ink, weight = 400) {
    ctx.fillStyle = color
    ctx.textAlign = 'left'
    ctx.textBaseline = 'alphabetic'
    const segments = typeof value === 'string' ? [{ text: value, sub: false }] : value
    const measure = (ratio: number) => segments.reduce((sum, segment) => {
      font(size * ratio * (segment.sub ? 0.72 : 1), weight)
      return sum + ctx.measureText(segment.text).width
    }, 0)
    const ratio = Math.min(1, max / (measure(1) || 1))
    for (const segment of segments) {
      font(size * ratio * (segment.sub ? 0.72 : 1), weight)
      ctx.fillText(segment.text, x, y + (segment.sub ? 2 * ratio : 0))
      x += ctx.measureText(segment.text).width
    }
  }
  function rect(x: number, y: number, w: number, h: number, color: string) {
    ctx.fillStyle = color
    ctx.fillRect(x, y, w, h)
  }
  function rule(x: number, y: number, x2: number, y2: number, color = line) {
    ctx.beginPath()
    ctx.strokeStyle = color
    ctx.lineWidth = 0.65
    ctx.moveTo(x, y)
    ctx.lineTo(x2, y2)
    ctx.stroke()
  }
  return { ctx, text, rect, rule, font }
}

type Painter = ReturnType<typeof painter>

function picture(p: Painter, image: ReportImage | undefined, placeholder: string, x: number, y: number, w: number, h: number) {
  p.rect(x, y, w, h, paper)
  if (image?.width && image.height) {
    const scale = Math.min(w / image.width, h / image.height)
    p.ctx.drawImage(image, x + (w - image.width * scale) / 2, y + (h - image.height * scale) / 2,
      image.width * scale, image.height * scale)
  } else {
    p.text(placeholder, x + 12, y + h / 2 + 3, w - 24, 11, muted)
  }
}

function cover(p: Painter, data: ReportData3D, images: ReportImages) {
  const { header, visual } = data
  p.rect(margin, 37, 26, 4, accent)
  p.text(header.heading, margin, 69, width, 16, accent, 650)
  p.font(29, 650)
  const titleLines = wrapText(p.ctx, header.title, width)
  const title = titleLines.length > 2 ? [titleLines[0], titleLines.slice(1).join(' ')] : titleLines
  title.forEach((value, i) => p.text(value, margin, 109 + i * 31, width, 29, ink, 650))
  const y = 124 + (title.length - 1) * 31
  p.rect(margin, y, width, 27, paper)
  p.text(`${header.mode}   ·   ${header.element}`, margin + 10, y + 17, width * 0.63, 10, accent, 650)
  p.text(header.timestamp, margin + width * 0.68, y + 17, width * 0.30, 9, muted)
  p.text(`${header.mesh}   ·   ${header.grid}`, margin, y + 45, width, 10)
  p.text(`${header.bounds}   ·   ${header.volume}`, margin, y + 61, width, 10, muted)

  const top = y + 76
  picture(p, images.primary, visual.placeholder, margin, top, width, 244)
  p.text(visual.primary, margin, top + 258, width, 10, muted)
  if (visual.secondary) {
    const secondaryWidth = width * 0.67
    picture(p, images.secondary, visual.placeholder, margin, top + 272, secondaryWidth, 142)
    p.text(visual.secondary, margin, top + 428, secondaryWidth, 10, muted)
    if (visual.stress) {
      const x = margin + secondaryWidth + 18, bar = width - secondaryWidth - 18
      p.text(visual.stress.label, x, top + 316, bar, 10, ink, 650)
      for (let i = 0; i < 100; i++) {
        const color = i / 99 * (implicitStressPalette.length - 1)
        const left = Math.floor(color)
        const hex = implicitStressPalette[left].clone()
          .lerp(implicitStressPalette[Math.min(left + 1, implicitStressPalette.length - 1)], color - left).getHexString()
        p.rect(x + i * bar / 100, top + 328, bar / 100 + 0.2, 9, '#' + hex)
      }
      p.text('0', x, top + 351, 12, 9, muted)
      p.text(visual.stress.upper, x + 18, top + 351, bar - 18, 9, muted)
    }
  }

  const kpiY = top + (visual.secondary ? 449 : 303)
  p.text(data.kpiTitle, margin, kpiY, width, 13, ink, 650)
  const cols = Math.ceil(data.kpis.length / 2), card = (width - (cols - 1) * 6) / cols
  data.kpis.forEach(({ label, value, tone }, i) => {
    const x = margin + (i % cols) * (card + 6), y = kpiY + 9 + Math.floor(i / cols) * 49
    const [bg, color] = tones[tone]
    p.rect(x, y, card, 43, bg)
    p.text(label, x + 6, y + 14, card - 12, 9, color)
    p.text(value, x + 6, y + 32, card - 12, 14, color, 650)
  })
}

type Group = ReportData3D['groups'][number]
const rowHeight = 15
function table(p: Painter, group: Group, x: number, y: number, w: number) {
  p.rect(x, y, w, 20, paper)
  p.text(group.title, x + 6, y + 14, w - 12, 10, accent, 650)
  y += 20
  for (const [label, value] of group.rows) {
    const labelWidth = w * 0.49
    p.text(label, x + 6, y + 11, labelWidth - 12, 9, muted)
    p.text(value, x + labelWidth, y + 11, w - labelWidth - 6, 9)
    p.rule(x, y + rowHeight, x + w, y + rowHeight)
    y += rowHeight
  }
  return y + 11
}

function chart(p: Painter, data: ReportData3D, y: number) {
  const { chart, number } = data
  p.text(chart.title, margin, y + 12, width, 13, ink, 650)
  const colors = [accent, '#975a15', '#9543a3']
  if (!chart.samples.length) {
    p.text(chart.empty, margin, y + 33, width, 10, muted)
    return y + 50
  }
  const { stress } = chart
  const stressRatio = (sample: typeof chart.samples[number]) => {
    const peak = sample.stressPeakMPa ?? sample.maxVonMises
    return stress && peak !== undefined ? peak / stress.limit : undefined
  }
  const maxRatio = chart.samples.reduce((max, sample) => Math.max(max, stressRatio(sample) ?? 0), 1)
  const maxComp = chart.samples.reduce((max, sample) => Math.max(max, sample.compliance), 1e-12)
  const maxVol = Math.max(100, chart.samples.reduce((max, sample) => Math.max(max, 100 * sample.volFrac), 0))
  const l = margin + 42, r = a4Width - margin - 36, top = y + 49, bottom = y + 133
  const start = chart.samples[0].iteration, end = chart.samples.at(-1)!.iteration
  const atX = (i: number) => l + (i - start) / Math.max(1, end - start) * (r - l)
  // Keep the 0–1 grid and leave room above the allowable stress for any overshoot.
  const atY = (value: number) => bottom - value / maxRatio * (bottom - top)
  p.text(chart.left, margin, top - 8, width / 2, 9, colors[0])
  p.text(chart.right, margin + width * 0.69, top - 8, width * 0.31, 9, colors[1])
  for (let i = 0; i <= 4; i++) {
    const t = i / 4, yy = atY(t)
    p.rule(l, yy, r, yy)
    p.text(number(maxComp * t), margin, yy + 3, 37, 8, muted)
    p.text(number(maxVol * t), r + 5, yy + 3, 30, 8, muted)
    const iteration = Math.round(start + t * (end - start))
    if (i === 0 || iteration > Math.round(start + (i - 1) / 4 * (end - start))) {
      p.text(number(iteration), atX(iteration) - 5, bottom + 12, 35, 8, muted)
    }
  }
  p.text(chart.x, margin + width / 2 - 35, bottom + 25, 115, 8, muted)
  if (stress) {
    p.ctx.setLineDash([4, 3])
    p.rule(l, atY(1), r, atY(1), colors[2])
    p.ctx.setLineDash([])
  }
  const series = [
    { label: chart.left, value: (sample: typeof chart.samples[number]) => sample.compliance / maxComp },
    { label: chart.right, value: (sample: typeof chart.samples[number]) => 100 * sample.volFrac / maxVol },
    ...(stress ? [{ label: stress.label, value: stressRatio }] : []),
  ]
  const legendWidth = width / (stress ? 4 : 3)
  series.forEach(({ label, value }, i) => {
    p.ctx.beginPath()
    p.ctx.strokeStyle = colors[i]
    p.ctx.lineWidth = 1.25
    let first = true
    for (const sample of chart.samples) {
      const v = value(sample)
      if (v === undefined) continue
      const x = atX(sample.iteration), yy = atY(v)
      if (first) { p.ctx.moveTo(x, yy); first = false }
      p.ctx.lineTo(x, yy)
    }
    p.ctx.stroke()
    const x = margin + i * legendWidth
    p.rule(x, bottom + 37, x + 13, bottom + 37, colors[i])
    p.text(label, x + 17, bottom + 40, legendWidth - 21, 8, colors[i])
  })
  if (stress) {
    const x = margin + 3 * legendWidth
    p.ctx.setLineDash([4, 3])
    p.rule(x, bottom + 37, x + 13, bottom + 37, colors[2])
    p.ctx.setLineDash([])
    p.text(stress.reference, x + 17, bottom + 40, legendWidth - 21, 8, colors[2])
  }
  return bottom + 55
}

export function layoutReport3D(data: ReportData3D, images: ReportImages, createPage: () => ReportContext2D) {
  const pages: Painter[] = []
  function page() {
    const p = painter(createPage())
    p.rect(0, 0, a4Width, a4Height, '#ffffff')
    pages.push(p)
    return p
  }
  cover(page(), data, images)
  let p = page()
  p.text(data.tableTitle, margin, 51, width, 16, accent, 650)
  const column = (width - 16) / 2
  let left = 64, right = 64
  data.groups.forEach((group, i) => {
    if (i < 2) left = table(p, group, margin, left, column)
    else right = table(p, group, margin + column + 16, right, column)
  })
  let y = chart(p, data, Math.max(left, right) + 2)
  const v = data.verification
  const space = v.rows.length ? 20 + 11 + rowHeight * v.rows.length : 32
  if (y + space > a4Height - 70) { p = page(); y = 41 }
  if (v.rows.length) table(p, { title: v.title, rows: v.rows }, margin, y, width)
  else {
    p.text(v.title, margin, y + 12, width, 13, ink, 650)
    p.text(v.note, margin, y + 29, width, 9, muted)
  }
  pages.forEach((p, i) => {
    const y = a4Height - 44
    p.rule(margin, y - 10, a4Width - margin, y - 10)
    p.text(data.footer.engine, margin, y, width - 122, 8, muted)
    p.text(data.footer.page.replace('{page}', data.number(i + 1)).replace('{pages}', data.number(pages.length)),
      a4Width - margin - 110, y, 110, 8, muted)
    p.text(data.footer.disclaimer, margin, y + 14, width, 8, muted)
  })
  return { pages: pages.length }
}
