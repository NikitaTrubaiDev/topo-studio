export const maxDrawingFileBytes = 8 * 1024 * 1024
export const maxDrawingPoints = 200_000
export const maxDrawingCrossings = 2_000_000

export class DrawingBudgetError extends RangeError {
  constructor() { super('Drawing exceeds the import budget') }
}

export function drawingPointBudget() {
  let remaining = maxDrawingPoints
  return (count: number) => {
    remaining -= count
    if (remaining < 0) throw new DrawingBudgetError()
  }
}
