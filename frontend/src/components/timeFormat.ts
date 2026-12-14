// One time format for the whole interface. A time is in seconds with its
// unit: "4.0 s". A range is "4.0–22.0 s". Use 2 decimals only where the step
// is finer than 0.1 s, for example a zoom range below 2 s.

/** A time in seconds: `formatSeconds(4) === '4.0 s'`. */
export function formatSeconds(seconds: number, digits = 1): string {
  return `${seconds.toFixed(digits)} s`;
}

/** A time range in seconds: `formatRange(4, 22) === '4.0–22.0 s'`. */
export function formatRange(start: number, end: number, digits = 1): string {
  return `${start.toFixed(digits)}–${end.toFixed(digits)} s`;
}

/** Number of decimals for the times of a range: 2 below a 2 s span, else 1. */
export function rangeDigits(span: number): number {
  return span < 2 ? 2 : 1;
}
