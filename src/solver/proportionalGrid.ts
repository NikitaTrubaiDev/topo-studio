/** Find the finest approximately uniform pitch within the selected brick/quad budget. */
export function proportionalCounts(spans: readonly number[], budget: number, aspectLimit = 4, multiple = 1) {
  if (spans.some(span => !Number.isFinite(span) || span <= 0)) return undefined
  const shortest = Math.min(...spans)
  const count = (counts: readonly number[]) => counts.reduce((total, cells) => total * cells, 1)
  // At least one cell per axis is required. These are also the minimum counts
  // capable of meeting the aspect limit when the shortest axis has one cell.
  const minimum = spans.map(span => multiple * Math.max(1, Math.ceil(span / (aspectLimit * shortest))))
  if (count(minimum) > budget) return undefined

  let low = 0, high = Math.max(...spans)
  const atPitch = (pitch: number) => spans.map((span, axis) =>
    Math.max(minimum[axis], multiple * Math.round(span / (pitch * multiple))))
  for (let iteration = 0; iteration < 48; iteration++) {
    const pitch = (low + high) / 2
    if (count(atPitch(pitch)) > budget) low = pitch
    else high = pitch
  }
  const counts = atPitch(high)
  const pitch = spans.map((span, axis) => span / counts[axis])
  return Math.max(...pitch) / Math.min(...pitch) <= aspectLimit ? counts : minimum
}
