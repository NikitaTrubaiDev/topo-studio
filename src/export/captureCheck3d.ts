export function imageLooksBlank(data: Uint8ClampedArray, stride = 97): boolean {
  const step = 4 * (Number.isSafeInteger(stride) && stride > 0 ? stride : 97)
  let first = -1
  for (let i = 0; i + 3 < data.length; i += step) {
    if (!data[i + 3]) continue
    if (first === -1) first = i
    else if (data[i] !== data[first] || data[i + 1] !== data[first + 1] ||
      data[i + 2] !== data[first + 2] || data[i + 3] !== data[first + 3]) return false
  }
  return true
}
