import { useTranslation } from '../i18n'
import { dimensionBounds, fromMillimeters, toMillimeters } from '../solver/lengthUnits'

export function LengthInput({ id, value, onChange, readOnly, describedBy }: {
  id: string
  value: number
  onChange: (millimeters: number) => void
  readOnly?: boolean
  describedBy?: string
}) {
  const { lengthUnit } = useTranslation()
  const display = fromMillimeters(value, lengthUnit)
  return <input id={id} key={`${lengthUnit}/${value}`} className="field-input" type="number" step="any"
    min={fromMillimeters(dimensionBounds.min, lengthUnit)} max={fromMillimeters(dimensionBounds.max, lengthUnit)}
    defaultValue={display} readOnly={readOnly} aria-describedby={describedBy}
    onBlur={event => {
      const field = event.currentTarget
      const next = toMillimeters(field.valueAsNumber, lengthUnit)
      if (!readOnly && next >= dimensionBounds.min && next <= dimensionBounds.max && next !== value) onChange(next)
      else field.value = String(display)
    }}
    onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur() }} />
}
