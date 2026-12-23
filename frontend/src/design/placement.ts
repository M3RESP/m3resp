// Places on the canvas: a free place for a new step, places for steps that
// get another size, and the next step in the direction of an arrow key.

export interface Place {
  x: number;
  y: number;
}

export interface Size {
  width: number;
  height: number;
}

export type Box = Place & Size;

/** Smallest space beside and below a step for a new step, in px. The names need the space beside. */
const GAP_BESIDE = 48;
const GAP_BELOW = 16;
/** Usual space between two columns and between two steps of a column, in px. */
export const COLUMN_GAP = 64;
export const STEP_GAP = 24;
/** Distance between the places that the search tries, in px. */
const SEARCH_STEP = 24;
const SEARCH_ROUNDS = 80;

/** True when two boxes cover each other. */
export function overlaps(a: Box, b: Box): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

/** True when two boxes are nearer to each other than the smallest space. */
function tooNear(a: Box, b: Box): boolean {
  return (
    a.x < b.x + b.width + GAP_BESIDE &&
    b.x < a.x + a.width + GAP_BESIDE &&
    a.y < b.y + b.height + GAP_BELOW &&
    b.y < a.y + a.height + GAP_BELOW
  );
}

/**
 * The free place that is nearest to the wanted place.
 *
 * @param wanted The new step at its wanted place.
 * @param taken The steps on the canvas.
 */
export function freePlace(wanted: Box, taken: Box[]): Place {
  for (let round = 0; round <= SEARCH_ROUNDS; round += 1) {
    let best: (Place & { distance: number }) | null = null;
    for (let i = -round; i <= round; i += 1) {
      for (const [dx, dy] of [
        [i, round],
        [i, -round],
        [round, i],
        [-round, i],
      ] as const) {
        const place = { x: wanted.x + dx * SEARCH_STEP, y: wanted.y + dy * SEARCH_STEP };
        const distance = Math.hypot(dx, dy);
        if (
          (best === null || distance < best.distance) &&
          !taken.some((box) => tooNear({ ...wanted, ...place }, box))
        ) {
          best = { ...place, distance };
        }
      }
    }
    if (best !== null) {
      return { x: best.x, y: best.y };
    }
  }
  return { x: wanted.x, y: wanted.y };
}

/** A step that gets another size. */
export interface Resized {
  id: string;
  before: Box;
  after: Size;
}

/** How much the distances grow or shrink with the steps, across and down. */
export function growth(steps: Resized[]): { across: number; down: number } {
  const ratio = (side: 'width' | 'height', gap: number) => {
    const total = (sizes: Size[]) => sizes.reduce((sum, size) => sum + size[side] + gap, 0);
    return steps.length === 0
      ? 1
      : total(steps.map((step) => step.after)) / total(steps.map((step) => step.before));
  };
  return { across: ratio('width', COLUMN_GAP), down: ratio('height', STEP_GAP) };
}

/**
 * New places for steps that all get another size: the distances grow or
 * shrink with the steps, and no step covers another one.
 */
export function resizeSteps(steps: Resized[]): Map<string, Place> {
  const { across, down } = growth(steps);
  const taken: Box[] = [];
  const places = new Map<string, Place>();
  for (const { id, before, after } of [...steps].sort(
    (a, b) => a.before.x - b.before.x || a.before.y - b.before.y,
  )) {
    const wanted = {
      x: Math.round(before.x * across),
      y: Math.round(before.y * down),
      ...after,
    };
    const place = freePlace(wanted, taken);
    taken.push({ ...wanted, ...place });
    places.set(id, place);
  }
  return places;
}

export type Direction = 'left' | 'right' | 'up' | 'down';

/** A way across the arrow counts twice, so the next step is one in its direction. */
const SIDEWAYS_WEIGHT = 2;

/**
 * The step that an arrow key goes to, or null when there is none.
 *
 * Right follows a link to a step that uses the data, left goes back to a
 * step that the data comes from. Without a link, and for up and down, it is
 * the nearest step in that direction.
 *
 * @param from Id of the present step.
 * @param steps The places of all steps by id.
 * @param links The data links between the steps.
 */
export function stepInDirection(
  from: string,
  direction: Direction,
  steps: ReadonlyMap<string, Place>,
  links: { source: string; target: string }[],
): string | null {
  const start = steps.get(from);
  if (start === undefined) {
    return null;
  }
  const sideways = direction === 'left' || direction === 'right';
  const sign = direction === 'right' || direction === 'down' ? 1 : -1;
  const linked = new Set(
    links.flatMap(({ source, target }) => {
      if (direction === 'right' && source === from) {
        return [target];
      }
      return direction === 'left' && target === from ? [source] : [];
    }),
  );
  let best: { id: string; cost: number } | null = null;
  for (const [id, place] of steps) {
    if (id === from) {
      continue;
    }
    const ahead = (sideways ? place.x - start.x : place.y - start.y) * sign;
    const across = Math.abs(sideways ? place.y - start.y : place.x - start.x);
    if (linked.size > 0 ? !linked.has(id) : ahead <= 0) {
      continue;
    }
    const cost = Math.abs(ahead) + SIDEWAYS_WEIGHT * across;
    if (best === null || cost < best.cost) {
      best = { id, cost };
    }
  }
  return best?.id ?? null;
}
