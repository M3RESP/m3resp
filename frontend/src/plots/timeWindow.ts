// The time window that a stack of signal plots shows, and the zoom steps.
// All times are in seconds.

export interface TimeWindow {
  start: number;
  end: number;
}

/**
 * Fit a window inside `full`, with a span of at least `minSpan`.
 * A window that sticks out moves back inside; it keeps its span when it can.
 */
export function fitWindow(
  start: number,
  end: number,
  full: TimeWindow,
  minSpan: number,
): TimeWindow {
  const fullSpan = full.end - full.start;
  const span = Math.min(fullSpan, Math.max(minSpan, end - start));
  const first = Math.max(full.start, Math.min(full.end - span, start));
  return { start: first, end: first + span };
}

/**
 * Zoom by `factor` around a point of the window: `factor` < 1 zooms in.
 * `anchor` is the place of that point, from 0 (left edge) to 1 (right edge);
 * the point stays at the same place on the screen.
 */
export function zoomWindow(
  window: TimeWindow,
  factor: number,
  anchor: number,
  full: TimeWindow,
  minSpan: number,
): TimeWindow {
  const span = window.end - window.start;
  const anchorTime = window.start + span * anchor;
  const fullSpan = full.end - full.start;
  const newSpan = Math.min(fullSpan, Math.max(minSpan, span * factor));
  const start = anchorTime - newSpan * anchor;
  return fitWindow(start, start + newSpan, full, minSpan);
}

/** True when two windows are the same to 1 µs. */
export function sameWindow(a: TimeWindow, b: TimeWindow): boolean {
  return Math.abs(a.start - b.start) < 1e-6 && Math.abs(a.end - b.end) < 1e-6;
}
