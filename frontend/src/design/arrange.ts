// "Arrange": places for all steps of a workflow.
//
// The steps stand in columns from left to right: a step is always to the
// right of the steps that it gets data from. Each modality has its own lane,
// a horizontal band: EIT, EMG, ventilator and general steps, from top to
// bottom. Inside a lane, a few passes over the columns look for the order with
// few crossing links, few links behind a step, and a low picture.

import type { GraphNodeView, WorkflowGraphView } from '../api/generated';
import {
  arrowArea,
  BOX_SIZE,
  boxesWithSteps,
  frameAround,
  type ItemPlaces,
  itemKey,
  readArrows,
  readBoxes,
  readNotes,
  savedPlace,
  type SizeOf,
} from './picture';
import {
  type Box,
  COLUMN_GAP,
  freePlace,
  growth,
  type Place,
  type Resized,
  resizeSteps,
  type Size,
  STEP_GAP,
} from './placement';

export interface ArrangeStep {
  id: string;
  width: number;
  height: number;
  /** Number of the lane, counted from the top. */
  lane: number;
}

export interface ArrangeLink {
  source: string;
  target: string;
}

/** Space in px between two lanes. */
const LANE_GAP = 56;
/** The largest space between two columns, and the width of a canvas divided by its height. */
const WIDEST_COLUMN_GAP = 140;
const SCREEN_SHAPE = 1.5;
/** Number of passes over the columns that look for fewer crossings. */
const PASSES = 24;
/** This much more height in px counts as one crossing. */
const HEIGHT_PER_CROSSING = 25;
const ROUNDS = 6;
/** Moves of one step that the search tries, in step heights. */
const SHIFTS = [-1, -0.6, 0.6, 1];
/** A link behind a step counts as this many crossings. */
const BEHIND_STEP = 3;

interface Item extends ArrangeStep {
  column: number;
  /** Middle of the step, in px from the top. */
  y: number;
  before: Item[];
  after: Item[];
}

function mean(values: number[]): number {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** The columns: one more than the last step that a step gets data from. */
function setColumns(items: Item[]): void {
  const waiting = new Map(items.map((item) => [item, item.before.length]));
  const ready = items.filter((item) => item.before.length === 0);
  for (let item = ready.shift(); item !== undefined; item = ready.shift()) {
    for (const next of item.after) {
      next.column = Math.max(next.column, item.column + 1);
      const left = (waiting.get(next) ?? 0) - 1;
      waiting.set(next, left);
      if (left === 0) {
        ready.push(next);
      }
    }
  }
  // A step without inputs stands just before the first step that uses its data.
  for (const item of items) {
    if (item.before.length === 0 && item.after.length > 0) {
      item.column = Math.min(...item.after.map((next) => next.column)) - 1;
    }
  }
}

/**
 * Set the middles of the steps of one stack as near as possible to the wanted
 * middles, without a change of the order and without overlap.
 */
function spread(stack: Item[], wanted: number[]): void {
  // Without the heights and gaps above it, a step may not be above the one before it.
  const groups: { sum: number; count: number }[] = [];
  const offsets: number[] = [];
  let offset = 0;
  stack.forEach((item, index) => {
    offset += item.height / 2;
    offsets.push(offset);
    let group = { sum: (wanted[index] ?? 0) - offset, count: 1 };
    offset += item.height / 2 + STEP_GAP;
    // Steps that would overlap form one group at their common mean.
    for (
      let last = groups.at(-1);
      last !== undefined && last.sum / last.count >= group.sum / group.count;
      last = groups.at(-1)
    ) {
      groups.pop();
      group = { sum: last.sum + group.sum, count: last.count + group.count };
    }
    groups.push(group);
  });
  const starts = groups.flatMap(({ sum, count }) => Array<number>(count).fill(sum / count));
  stack.forEach((item, index) => {
    item.y = (starts[index] ?? 0) + (offsets[index] ?? 0);
  });
}

/** Where a step wants to be: at the mean height of its neighbours in the same lane. */
function wantedPlace(item: Item, side: 'before' | 'after'): number {
  const inLane = (neighbours: Item[]) => neighbours.filter((other) => other.lane === item.lane);
  const near = inLane(item[side]);
  const neighbours = near.length > 0 ? near : inLane([...item.before, ...item.after]);
  return neighbours.length === 0 ? item.y : mean(neighbours.map((other) => other.y));
}

interface Line {
  from: Item;
  to: Item;
}

/** The height of a link at a column, when the link is a straight line. */
function heightAt({ from, to }: Line, column: number): number {
  return from.y + ((to.y - from.y) * (column - from.column)) / (to.column - from.column);
}

/**
 * How hard the picture is to read: links that cross, links that go behind a
 * step, and the height, because a high picture shows the steps small.
 */
function tangle(items: Item[]): number {
  const lines = items.flatMap((from) => from.after.map((to) => ({ from, to })));
  const top = Math.min(...items.map((item) => item.y));
  const bottom = Math.max(...items.map((item) => item.y));
  let count = (bottom - top) / HEIGHT_PER_CROSSING;
  lines.forEach((a, index) => {
    for (const b of lines.slice(index + 1)) {
      const start = Math.max(a.from.column, b.from.column);
      const end = Math.min(a.to.column, b.to.column);
      if (start < end) {
        const atStart = heightAt(a, start) - heightAt(b, start);
        const atEnd = heightAt(a, end) - heightAt(b, end);
        count += atStart * atEnd < 0 ? 1 : 0;
      }
    }
    for (const item of items) {
      if (item.column > a.from.column && item.column < a.to.column) {
        const distance = Math.abs(heightAt(a, item.column) - item.y);
        count += distance < item.height / 2 ? BEHIND_STEP : 0;
      }
    }
  });
  return count;
}

/**
 * Find a place for each step.
 *
 * @param steps The steps in run order.
 * @param links The links between the steps. They make no loops.
 * @returns The top-left corner of each step in px, by step id.
 */
export function arrangeSteps(steps: ArrangeStep[], links: ArrangeLink[]): Map<string, Place> {
  const items = new Map<string, Item>(
    steps.map((step) => [step.id, { ...step, column: 0, y: 0, before: [], after: [] }]),
  );
  for (const { source, target } of links) {
    const [from, to] = [items.get(source), items.get(target)];
    if (from !== undefined && to !== undefined && !from.after.includes(to)) {
      from.after.push(to);
      to.before.push(from);
    }
  }
  const all = [...items.values()];
  setColumns(all);

  // One stack for each column of each lane.
  const lanes = [...new Set(all.map((item) => item.lane))].sort((a, b) => a - b);
  const laneStacks = lanes.map((lane) => {
    const stacks: Item[][] = [];
    for (const item of all) {
      if (item.lane === lane) {
        (stacks[item.column] ??= []).push(item);
      }
    }
    return stacks.filter((stack) => stack.length > 0);
  });

  /** Put the lanes under each other, each as high as its steps need. */
  function stackLanes(): void {
    let top = 0;
    for (const stacks of laneStacks) {
      const inLane = stacks.flat();
      const highest = Math.min(...inLane.map((item) => item.y - item.height / 2));
      const lowest = Math.max(...inLane.map((item) => item.y + item.height / 2));
      for (const item of inLane) {
        item.y += top - highest;
      }
      top += lowest - highest + LANE_GAP;
    }
  }

  for (const stack of laneStacks.flat()) {
    spread(
      stack,
      stack.map(() => 0),
    );
  }
  stackLanes();
  let best = { score: tangle(all), places: all.map((item) => item.y) };
  for (let pass = 0; pass < PASSES; pass += 1) {
    const side = pass % 2 === 0 ? 'before' : 'after';
    for (const stacks of laneStacks) {
      for (const stack of side === 'before' ? stacks : [...stacks].reverse()) {
        const wanted = new Map(stack.map((item) => [item, wantedPlace(item, side)]));
        const place = (item: Item) => wanted.get(item) ?? 0;
        stack.sort((a, b) => place(a) - place(b));
        spread(stack, stack.map(place));
      }
    }
    stackLanes();
    const score = tangle(all);
    if (score < best.score) {
      best = { score, places: all.map((item) => item.y) };
    }
  }

  // Then change single stacks as long as this helps: two steps change places,
  // or one step moves up or down, away from a link behind it.
  const restore = () => {
    all.forEach((item, index) => {
      item.y = best.places[index] ?? 0;
    });
  };
  const improves = (stack: Item[], wanted: number[]) => {
    spread(stack, wanted);
    stackLanes();
    const score = tangle(all);
    if (score >= best.score) {
      restore();
      return false;
    }
    best = { score, places: all.map((item) => item.y) };
    return true;
  };
  restore();
  for (let round = 0, better = true; better && round < ROUNDS; round += 1) {
    better = false;
    for (const stack of laneStacks.flat()) {
      stack.sort((a, b) => a.y - b.y);
      for (const [index, item] of stack.entries()) {
        for (const other of stack.slice(index + 1)) {
          const swapped = stack.map((each) =>
            each === item ? other : each === other ? item : each,
          );
          if (
            improves(
              swapped,
              stack.map((each) => each.y),
            )
          ) {
            stack.splice(0, stack.length, ...swapped);
            better = true;
            break;
          }
        }
        for (const shift of SHIFTS) {
          const wanted = stack.map((each) => each.y + (each === item ? shift * item.height : 0));
          better = improves(stack, wanted) || better;
        }
      }
    }
  }

  const columnWidths: number[] = [];
  for (const item of all) {
    columnWidths[item.column] = Math.max(columnWidths[item.column] ?? 0, item.width);
  }
  // A high picture gets more space between the columns, up to the shape of the screen.
  const height = Math.max(...best.places) - Math.min(...best.places);
  const width = columnWidths.reduce((sum, each) => sum + each, 0);
  const gap = Math.round(
    Math.min(
      WIDEST_COLUMN_GAP,
      Math.max(COLUMN_GAP, (height * SCREEN_SHAPE - width) / Math.max(1, columnWidths.length - 1)),
    ),
  );
  const lefts: number[] = [];
  let left = 0;
  for (let column = 0; column < columnWidths.length; column += 1) {
    lefts.push(left);
    left += (columnWidths[column] ?? -gap) + gap;
  }
  return new Map(
    all.map((item, index) => [
      item.id,
      {
        x: lefts[item.column] ?? 0,
        y: Math.round((best.places[index] ?? 0) - item.height / 2),
      },
    ]),
  );
}

type LaneOf = (step: GraphNodeView) => number;

/**
 * The places of Arrange for a workflow: steps and boxes. Notes and arrows
 * stay where they are.
 *
 * The steps of a box are arranged inside the box. The box itself is one thing
 * among the other steps, in the lane of its steps. A box with steps of more
 * lanes stands in the middle one.
 *
 * @param sizeOf The size of a step in the present view.
 * @param laneOf The number of the lane of a step, counted from the top.
 */
export function arrangeWorkflow(
  workflow: WorkflowGraphView,
  sizeOf: SizeOf,
  laneOf: LaneOf,
): ItemPlaces {
  const steps = [...workflow.nodes].sort((a, b) => a.position - b.position);
  const links = workflow.edges.map((edge) => ({
    source: edge.source_node,
    target: edge.target_node,
  }));
  const places: ItemPlaces = {};
  /** The key of the box, or of the step itself, for each step. */
  const outerKey = new Map(steps.map((step) => [step.id, step.id]));
  const outer: (ArrangeStep & { order: number })[] = [];

  const boxes = boxesWithSteps(workflow).map(({ box, steps: members }) => {
    const key = itemKey('box', box.id);
    const ids = new Set(members.map((step) => step.id));
    const inside = [...members]
      .sort((a, b) => a.position - b.position)
      .map((step) => ({ id: step.id, ...sizeOf(step), lane: laneOf(step) }));
    const inner = arrangeSteps(
      inside,
      links.filter((link) => ids.has(link.source) && ids.has(link.target)),
    );
    const frame = frameAround(
      inside.map((step) => ({ ...step, ...(inner.get(step.id) ?? { x: 0, y: 0 }) })),
    );
    for (const id of ids) {
      outerKey.set(id, key);
    }
    outer.push({
      id: key,
      ...(box.closed ? BOX_SIZE : { width: frame.width, height: frame.height }),
      lane: Math.round(mean([...new Set(inside.map((step) => step.lane))])),
      order: mean(members.map((step) => step.position)),
    });
    return { key, inner, frame };
  });
  for (const step of steps) {
    if (outerKey.get(step.id) === step.id) {
      outer.push({ id: step.id, ...sizeOf(step), lane: laneOf(step), order: step.position });
    }
  }
  outer.sort((a, b) => a.order - b.order);

  // Two boxes can use data of each other. Only the links in the order of the run count.
  const rank = new Map(outer.map((item, index) => [item.id, index]));
  const outerPlaces = arrangeSteps(
    outer,
    links
      .map((link) => ({
        source: outerKey.get(link.source) ?? '',
        target: outerKey.get(link.target) ?? '',
      }))
      .filter(({ source, target }) => (rank.get(source) ?? 0) < (rank.get(target) ?? -1)),
  );
  for (const [key, place] of outerPlaces) {
    places[key] = place;
  }
  for (const { key, inner, frame } of boxes) {
    const corner = outerPlaces.get(key) ?? { x: 0, y: 0 };
    for (const [id, place] of inner) {
      places[id] = { x: place.x + corner.x - frame.x, y: place.y + corner.y - frame.y };
    }
  }
  return places;
}

/**
 * Places for the steps and closed boxes that have none, for example a step
 * that was written into the file by hand. Everything else keeps its place.
 *
 * A new place has the same distance to the nearest neighbour as in the
 * picture that Arrange would make. Without any places, this is that picture.
 */
export function placeMissing(
  workflow: WorkflowGraphView,
  sizeOf: SizeOf,
  laneOf: LaneOf,
): ItemPlaces {
  const arranged = arrangeWorkflow(workflow, sizeOf, laneOf);
  const goal = (key: string): Place => arranged[key] ?? { x: 0, y: 0 };
  const boxes = boxesWithSteps(workflow);
  const closed = boxes.filter(({ box }) => box.closed);
  const areaOf = (step: GraphNodeView): Box[] => {
    const place = savedPlace(step);
    return place === null ? [] : [{ ...place, ...sizeOf(step) }];
  };
  const frames = boxes
    .filter(({ box }) => !box.closed)
    .map(({ box, steps }) => ({ id: box.id, areas: steps.flatMap(areaOf) }))
    .filter(({ areas }) => areas.length > 0)
    .map(({ id, areas }) => ({ id, area: frameAround(areas) }));

  const places: ItemPlaces = {};
  /** Place the things that share the canvas, or the inside of one closed box. */
  const fill = (things: { key: string; size: Size; area: Box | undefined; box?: unknown }[]) => {
    const standing = things.flatMap(({ key, area }) => (area === undefined ? [] : [{ key, area }]));
    for (const { key, size, area, box } of things) {
      if (area !== undefined) {
        continue;
      }
      const { x, y } = goal(key);
      const distance = (other: string) => Math.hypot(goal(other).x - x, goal(other).y - y);
      const [near] = [...standing].sort((a, b) => distance(a.key) - distance(b.key));
      const wanted = {
        x: x + (near === undefined ? 0 : near.area.x - goal(near.key).x),
        y: y + (near === undefined ? 0 : near.area.y - goal(near.key).y),
        ...size,
      };
      const place = freePlace(wanted, [
        ...standing.map((other) => other.area),
        ...frames.filter(({ id }) => id !== box).map((frame) => frame.area),
      ]);
      places[key] = place;
      standing.push({ key, area: { ...wanted, ...place } });
    }
  };

  const thing = (step: GraphNodeView) => ({
    key: step.id,
    size: sizeOf(step),
    area: areaOf(step)[0],
    box: step.ui.group,
  });
  const hidden = new Set(closed.flatMap(({ steps }) => steps));
  fill([
    ...workflow.nodes.filter((step) => !hidden.has(step)).map(thing),
    ...closed.map(({ box: { id, x, y } }) => ({
      key: itemKey('box', id),
      size: BOX_SIZE,
      area: x === undefined || y === undefined ? undefined : { x, y, ...BOX_SIZE },
    })),
  ]);
  for (const { steps } of closed) {
    fill(steps.map(thing));
  }
  return places;
}

/** True when every step and closed box stands where Arrange puts it. */
export function isArranged(workflow: WorkflowGraphView, sizeOf: SizeOf, laneOf: LaneOf): boolean {
  const arranged = arrangeWorkflow(workflow, sizeOf, laneOf);
  const stands = (key: string, place: Partial<Place> | null) =>
    arranged[key]?.x === place?.x && arranged[key]?.y === place?.y;
  return (
    workflow.nodes.every((step) => stands(step.id, savedPlace(step))) &&
    readBoxes(workflow)
      .filter((box) => box.closed)
      .every((box) => stands(itemKey('box', box.id), box))
  );
}

/**
 * New places when all steps get another size, for example as cards. The
 * things keep their places to each other, with more or less space between.
 */
export function resizeWorkflow(
  workflow: WorkflowGraphView,
  before: SizeOf,
  after: SizeOf,
): ItemPlaces {
  const resized = (step: GraphNodeView): Resized => ({
    id: step.id,
    before: { ...(savedPlace(step) ?? { x: 0, y: 0 }), ...before(step) },
    after: after(step),
  });
  const closed = boxesWithSteps(workflow).filter(({ box }) => box.closed);
  const hidden = new Set(closed.flatMap(({ steps }) => steps.map((step) => step.id)));
  const visible = [
    ...workflow.nodes.filter((step) => !hidden.has(step.id)).map(resized),
    ...closed.map(({ box }) => ({
      id: itemKey('box', box.id),
      before: { x: box.x ?? 0, y: box.y ?? 0, ...BOX_SIZE },
      after: BOX_SIZE,
    })),
  ];
  const outer = resizeSteps(visible);
  const places: ItemPlaces = Object.fromEntries(outer);
  // The hidden steps of a closed box keep the corner of the box.
  for (const { box, steps } of closed) {
    const members = steps.map(resized);
    const inner = resizeSteps(members);
    const frame = frameAround(
      members.map(({ id, after: size }) => ({ ...size, ...(inner.get(id) ?? { x: 0, y: 0 }) })),
    );
    const corner = outer.get(itemKey('box', box.id)) ?? { x: 0, y: 0 };
    for (const [id, place] of inner) {
      places[id] = { x: place.x + corner.x - frame.x, y: place.y + corner.y - frame.y };
    }
  }
  const { across, down } = growth(visible);
  const scaled = ({ x, y }: Place) => ({ x: Math.round(x * across), y: Math.round(y * down) });
  for (const note of readNotes(workflow)) {
    places[itemKey('note', note.id)] = scaled(note);
  }
  for (const arrow of readArrows(workflow)) {
    places[itemKey('arrow', arrow.id)] = scaled(arrowArea(arrow));
  }
  return places;
}
