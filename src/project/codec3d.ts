import { ProjectError3D } from './projectError3d'

export type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }
const constructors = { f64: Float64Array, f32: Float32Array, u8: Uint8Array, u32: Uint32Array, i32: Int32Array } as const
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1

function swapBytes(bytes: Uint8Array, size: number) {
  for (let offset = 0; offset < bytes.length; offset += size) bytes.subarray(offset, offset + size).reverse()
}

function base64(bytes: Uint8Array) {
  const chunks: string[] = []
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    chunks.push(String.fromCharCode(...bytes.subarray(offset, offset + 0x8000)))
  }
  return btoa(chunks.join(''))
}

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && Object.getPrototypeOf(value) === Object.prototype
}

export function encodeValue(value: unknown): JsonValue {
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return { $num: String(value) }
    return Object.is(value, -0) ? { $num: '-0' } : value
  }
  for (const [kind, Type] of Object.entries(constructors)) {
    if (value instanceof Type) {
      let bytes = new Uint8Array(value.buffer, value.byteOffset, value.byteLength)
      if (!littleEndian && Type.BYTES_PER_ELEMENT > 1) {
        bytes = bytes.slice()
        swapBytes(bytes, Type.BYTES_PER_ELEMENT)
      }
      return { $typed: kind, length: value.length, data: base64(bytes) }
    }
  }
  if (Array.isArray(value)) return value.map(encodeValue)
  if (object(value)) return Object.fromEntries(Object.entries(value).filter(([, entry]) => entry !== undefined)
    .map(([key, entry]) => [key, encodeValue(entry)]))
  throw new ProjectError3D('field')
}

export function decodeValue(json: unknown, path = ''): unknown {
  if (Array.isArray(json)) return json.map((entry, index) => decodeValue(entry, `${path}[${index}]`))
  if (!object(json)) return json
  if (Object.hasOwn(json, '$num')) {
    if (Object.keys(json).length !== 1) throw new ProjectError3D('field', path)
    switch (json.$num) {
      case 'Infinity': return Infinity
      case '-Infinity': return -Infinity
      case 'NaN': return NaN
      case '-0': return -0
      default: throw new ProjectError3D('field', path)
    }
  }
  if (Object.hasOwn(json, '$typed')) {
    const { $typed, length, data } = json
    if (typeof $typed !== 'string' || !Object.hasOwn(constructors, $typed) || typeof data !== 'string' ||
      Object.keys(json).length !== 3) throw new ProjectError3D('field', path)
    const Type = constructors[$typed as keyof typeof constructors]
    const size = Type.BYTES_PER_ELEMENT
    const byteLength = typeof length === 'number' ? length * size : NaN
    if (!Number.isSafeInteger(length) || !Number.isSafeInteger(byteLength) || byteLength < 0 ||
      data.length !== 4 * Math.ceil(byteLength / 3)) throw new ProjectError3D('dimensions', path)
    const padding = (3 - byteLength % 3) % 3
    if (!data.endsWith('='.repeat(padding)) || /[^A-Za-z0-9+/]/.test(data.slice(0, data.length - padding))) {
      throw new ProjectError3D('field', path)
    }
    try {
      const binary = atob(data)
      if (binary.length !== byteLength) throw new ProjectError3D('dimensions', path)
      const bytes = new Uint8Array(byteLength)
      for (let i = 0; i < byteLength; i++) bytes[i] = binary.charCodeAt(i)
      if (!littleEndian && size > 1) swapBytes(bytes, size)
      return new Type(bytes.buffer)
    } catch (error) {
      if (error instanceof ProjectError3D) throw error
      throw new ProjectError3D('dimensions', path)
    }
  }
  return Object.fromEntries(Object.entries(json).map(([key, entry]) => [key, decodeValue(entry, path ? `${path}.${key}` : key)]))
}
