import { useEffect, useMemo, useRef, useState } from 'react'
import { estimateImplicitFill, type ImplicitField, type ImplicitSettings } from '../solver3d/implicitSdf'
import type { Preview3D } from '../workers/protocol3d'

function equalArray(a?: Float64Array | Uint8Array, b?: Float64Array | Uint8Array): boolean {
  if (a === b) return true
  if (!a || !b || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}

export function stablePreview3D(previous: Preview3D | undefined, next: Preview3D): Preview3D {
  if (!previous || previous.mesh || next.mesh || !equalArray(previous.density, next.density) ||
      !equalArray(previous.phi, next.phi) || !equalArray(previous.passive?.solid, next.passive?.solid) ||
      !equalArray(previous.passive?.void, next.passive?.void)) return next
  return { ...next, density: previous.density, phi: previous.phi, passive: previous.passive }
}

export function useImplicitFill3D(field: ImplicitField | undefined, settings: ImplicitSettings, running: boolean,
  organicFill: number | undefined) {
  const exact = useMemo(() => running ? undefined : organicFill ?? (field && estimateImplicitFill(field, settings, 4096)),
    [field, settings, running, organicFill])
  const last = useRef<number | undefined>(undefined)
  const input = useRef({ field, settings })
  const [coarse, setCoarse] = useState<number>()
  useEffect(() => { input.current = { field, settings } }, [field, settings])
  useEffect(() => {
    if (!running) {
      last.current = exact
      setCoarse(undefined)
    }
  }, [running, exact])
  const sampling = running && !!field && organicFill === undefined
  useEffect(() => {
    if (!sampling) return
    let timer: ReturnType<typeof setTimeout>
    const refresh = () => {
      const { field, settings } = input.current
      if (field) setCoarse(estimateImplicitFill(field, settings, 1024))
      timer = setTimeout(refresh, 1000)
    }
    timer = setTimeout(refresh, 1000)
    return () => clearTimeout(timer)
  }, [sampling])
  return organicFill ?? (running ? coarse ?? last.current : exact)
}
