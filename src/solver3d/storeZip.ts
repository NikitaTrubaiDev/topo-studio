const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
  for (let bit = 0; bit < 8; bit++) value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0)
  return value
})

function crc32(data: Uint8Array) {
  let crc = 0xffffffff
  for (const byte of data) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255]
  return (crc ^ 0xffffffff) >>> 0
}

/** Single-disk ZIP32 archive with uncompressed UTF-8 entries and a central directory. */
export function storeZip(files: readonly (readonly [string, string])[]) {
  const encoder = new TextEncoder()
  const entries = files.map(([name, text]) => ({ name: encoder.encode(name), data: encoder.encode(text) }))
  const size = 22 + entries.reduce((sum, { name, data }) => sum + 76 + 2 * name.length + data.length, 0)
  const buffer = new ArrayBuffer(size), bytes = new Uint8Array(buffer), view = new DataView(buffer)
  const word = (offset: number, value: number) => view.setUint16(offset, value, true)
  const long = (offset: number, value: number) => view.setUint32(offset, value, true)
  const directoryStart = size - 22 - entries.reduce((sum, { name }) => sum + 46 + name.length, 0)
  let local = 0, central = directoryStart
  for (const { name, data } of entries) {
    const crc = crc32(data)
    long(local, 0x04034b50)
    word(local + 4, 20)
    word(local + 6, 0x0800)
    word(local + 12, 0x0021) // 1980-01-01 in DOS date format
    long(local + 14, crc)
    long(local + 18, data.length)
    long(local + 22, data.length)
    word(local + 26, name.length)
    bytes.set(name, local + 30)
    bytes.set(data, local + 30 + name.length)

    long(central, 0x02014b50)
    word(central + 4, 20)
    word(central + 6, 20)
    word(central + 8, 0x0800)
    word(central + 14, 0x0021)
    long(central + 16, crc)
    long(central + 20, data.length)
    long(central + 24, data.length)
    word(central + 28, name.length)
    long(central + 42, local)
    bytes.set(name, central + 46)
    local += 30 + name.length + data.length
    central += 46 + name.length
  }
  long(central, 0x06054b50)
  word(central + 8, entries.length)
  word(central + 10, entries.length)
  long(central + 12, central - directoryStart)
  long(central + 16, directoryStart)
  return buffer
}
