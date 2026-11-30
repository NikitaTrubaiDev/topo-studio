export const lengthUnits = ['mm', 'cm', 'm'] as const
export type LengthUnit = typeof lengthUnits[number]
export type ImportLengthUnit = LengthUnit | 'in'

const millimeters: Record<ImportLengthUnit, number> = { mm: 1, cm: 10, m: 1000, in: 25.4 }
export const dimensionBounds = { min: 1, max: 10_000 } as const
export const toMillimeters = (value: number, unit: ImportLengthUnit) => value * millimeters[unit]
export const fromMillimeters = (value: number, unit: LengthUnit) => value / millimeters[unit]
