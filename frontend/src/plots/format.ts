// Numbers in the plots.

/** A value with 3 or 4 significant digits, for the cursor readout. */
export function formatValue(value: number): string {
  const size = Math.abs(value);
  if (size >= 100) {
    return value.toFixed(1);
  }
  if (size >= 1) {
    return value.toFixed(2);
  }
  return value.toPrecision(3);
}
