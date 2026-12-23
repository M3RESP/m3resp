// The picture of a workflow: the places of the steps, and the notes, arrows
// and boxes around them. The workflow file keeps it under `metadata.ui`, and
// a run does not use it.
//
// - `ui.notes`:  { id, text, x, y, width, height }
// - `ui.arrows`: { id, x1, y1, x2, y2 }; the head is at (x2, y2)
// - `ui.groups`: { id, name, closed, x, y }; a box around the steps whose own
//   `ui.group` holds its id
//
// All places are in px on the canvas. Entries that M3Resp cannot read stay in
// the file and do not show. Every function gives a changed copy.

import type { GraphNodeView, WorkflowGraphView } from '../api/generated';
import { type Box, freePlace, overlaps, type Place, type Size } from './placement';

export interface Note extends Box {
  id: string;
  text: string;
}

export interface Arrow {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** A named box around steps. A closed box shows its name only. */
export interface StepBox {
  id: string;
  name: string;
  closed: boolean;
  /** Place of the closed box, and of the frame of the open box. */
  x?: number;
  y?: number;
}

type PictureUi = WorkflowGraphView['ui'];

/** Size of a closed box, and the space of an open box around its steps, in px. */
export const BOX_SIZE: Size = { width: 200, height: 76 };
const FRAME_PADDING = 24;
const FRAME_HEAD = 34;

// ---- the key of each thing on the canvas ----

/**
 * The key of a note, an arrow or a box among all things on the canvas. The
 * key of a step is its id.
 */
export function itemKey(kind: 'note' | 'arrow' | 'box', id: string): string {
  return `#${kind}:${id}`;
}

/** Places by key. A step can also get a box. */
export type ItemPlaces = Record<string, Place & { group?: string }>;

// ---- read ----

function entries(ui: PictureUi, name: string): object[] {
  const list: unknown = ui[name];
  return Array.isArray(list)
    ? list.filter((entry): entry is object => typeof entry === 'object' && entry !== null)
    : [];
}

function hasNumbers(entry: Record<string, unknown>, names: string[]): boolean {
  return names.every((name) => Number.isFinite(entry[name]));
}

function isNote(entry: object): entry is Note {
  const fields = entry as Record<string, unknown>;
  return (
    typeof fields.id === 'string' &&
    typeof fields.text === 'string' &&
    hasNumbers(fields, ['x', 'y', 'width', 'height'])
  );
}

function isArrow(entry: object): entry is Arrow {
  const fields = entry as Record<string, unknown>;
  return typeof fields.id === 'string' && hasNumbers(fields, ['x1', 'y1', 'x2', 'y2']);
}

function isBox(entry: object): entry is StepBox {
  const fields = entry as Record<string, unknown>;
  return (
    typeof fields.id === 'string' &&
    typeof fields.name === 'string' &&
    typeof fields.closed === 'boolean'
  );
}

export function readNotes(workflow: WorkflowGraphView): Note[] {
  return entries(workflow.ui, 'notes').filter(isNote);
}

export function readArrows(workflow: WorkflowGraphView): Arrow[] {
  return entries(workflow.ui, 'arrows').filter(isArrow);
}

export function readBoxes(workflow: WorkflowGraphView): StepBox[] {
  return entries(workflow.ui, 'groups').filter(isBox);
}

/** The place of a step that the workflow keeps, or null when it has none. */
export function savedPlace(step: GraphNodeView): Place | null {
  const { x, y } = step.ui;
  return typeof x === 'number' && typeof y === 'number' ? { x, y } : null;
}

/** The boxes that have steps, each with its steps. */
export function boxesWithSteps(
  workflow: WorkflowGraphView,
): { box: StepBox; steps: GraphNodeView[] }[] {
  return readBoxes(workflow)
    .map((box) => ({ box, steps: workflow.nodes.filter((step) => step.ui.group === box.id) }))
    .filter(({ steps }) => steps.length > 0);
}

/** The smallest box around boxes. */
export function around(boxes: Box[]): Box {
  const x = Math.min(...boxes.map((box) => box.x));
  const y = Math.min(...boxes.map((box) => box.y));
  return {
    x,
    y,
    width: Math.max(...boxes.map((box) => box.x + box.width)) - x,
    height: Math.max(...boxes.map((box) => box.y + box.height)) - y,
  };
}

/** The frame of an open box around its steps, with space for the name. */
export function frameAround(steps: Box[]): Box {
  const inner = around(steps);
  return {
    x: inner.x - FRAME_PADDING,
    y: inner.y - FRAME_HEAD,
    width: inner.width + 2 * FRAME_PADDING,
    height: inner.height + FRAME_HEAD + FRAME_PADDING,
  };
}

/** The area that an arrow covers. */
export function arrowArea({ x1, y1, x2, y2 }: Arrow): Box {
  return {
    x: Math.min(x1, x2),
    y: Math.min(y1, y2),
    width: Math.abs(x2 - x1),
    height: Math.abs(y2 - y1),
  };
}

// ---- change ----

/** Write the entries of one list. Entries that `known` refuses stay in the list. */
function withList(
  workflow: WorkflowGraphView,
  name: 'notes' | 'arrows' | 'groups',
  known: (entry: object) => boolean,
  next: object[],
): WorkflowGraphView {
  const list: unknown = workflow.ui[name];
  const present: unknown[] = Array.isArray(list) ? list : [];
  const others = present.filter(
    (entry) => typeof entry !== 'object' || entry === null || !known(entry),
  );
  return { ...workflow, ui: { ...workflow.ui, [name]: [...others, ...next] } };
}

export function withNotes(
  workflow: WorkflowGraphView,
  change: (notes: Note[]) => Note[],
): WorkflowGraphView {
  return withList(workflow, 'notes', isNote, change(readNotes(workflow)));
}

export function withArrows(
  workflow: WorkflowGraphView,
  change: (arrows: Arrow[]) => Arrow[],
): WorkflowGraphView {
  return withList(workflow, 'arrows', isArrow, change(readArrows(workflow)));
}

export function withBoxes(
  workflow: WorkflowGraphView,
  change: (boxes: StepBox[]) => StepBox[],
): WorkflowGraphView {
  return withList(workflow, 'groups', isBox, change(readBoxes(workflow)));
}

/** An id that no entry of the list has, for example "2". */
export function freeId(taken: { id: string }[]): string {
  let number = taken.length + 1;
  while (taken.some((entry) => entry.id === String(number))) {
    number += 1;
  }
  return String(number);
}

/**
 * The workflow with new places; the same object when no place differs.
 *
 * The steps in a closed box move with the box, except steps that get a place
 * of their own.
 */
export function withPlaces(workflow: WorkflowGraphView, places: ItemPlaces): WorkflowGraphView {
  const shifts = new Map<string, Place>();
  for (const box of readBoxes(workflow)) {
    const next = places[itemKey('box', box.id)];
    if (next !== undefined && box.closed && box.x !== undefined && box.y !== undefined) {
      shifts.set(box.id, { x: next.x - box.x, y: next.y - box.y });
    }
  }
  const nodes = workflow.nodes.map((step) => {
    const before = savedPlace(step);
    const shift = typeof step.ui.group === 'string' ? shifts.get(step.ui.group) : undefined;
    let place = places[step.id];
    if (place === undefined && before !== null && shift !== undefined) {
      place = { x: before.x + shift.x, y: before.y + shift.y };
    }
    if (
      place === undefined ||
      (before?.x === place.x &&
        before.y === place.y &&
        (place.group === undefined || place.group === step.ui.group))
    ) {
      return step;
    }
    return { ...step, ui: { ...step.ui, ...place } };
  });
  const stepsMoved = nodes.some((step, index) => step !== workflow.nodes[index]);
  let next = stepsMoved ? { ...workflow, nodes } : workflow;

  const moved = (kind: 'note' | 'arrow' | 'box', id: string, before: Partial<Place>) => {
    const place = places[itemKey(kind, id)];
    return place !== undefined && (place.x !== before.x || place.y !== before.y) ? place : null;
  };
  const notes = readNotes(workflow);
  if (notes.some((note) => moved('note', note.id, note) !== null)) {
    next = withNotes(next, (all) =>
      all.map((note) => ({ ...note, ...moved('note', note.id, note) })),
    );
  }
  const boxes = readBoxes(workflow);
  if (boxes.some((box) => moved('box', box.id, box) !== null)) {
    next = withBoxes(next, (all) => all.map((box) => ({ ...box, ...moved('box', box.id, box) })));
  }
  const arrows = readArrows(workflow);
  if (arrows.some((arrow) => moved('arrow', arrow.id, arrowArea(arrow)) !== null)) {
    next = withArrows(next, (all) =>
      all.map((arrow) => {
        const area = arrowArea(arrow);
        const place = moved('arrow', arrow.id, area) ?? area;
        const [dx, dy] = [place.x - area.x, place.y - area.y];
        return {
          ...arrow,
          x1: arrow.x1 + dx,
          y1: arrow.y1 + dy,
          x2: arrow.x2 + dx,
          y2: arrow.y2 + dy,
        };
      }),
    );
  }
  return next;
}

/** The workflow with a new text in a note, or a new name of a box. */
export function withText(
  workflow: WorkflowGraphView,
  key: string,
  text: string,
): WorkflowGraphView {
  const note = readNotes(workflow).find((each) => itemKey('note', each.id) === key);
  if (note !== undefined && note.text !== text) {
    return withNotes(workflow, (notes) =>
      notes.map((each) => (each.id === note.id ? { ...each, text } : each)),
    );
  }
  const name = text.trim();
  const box = readBoxes(workflow).find((each) => itemKey('box', each.id) === key);
  if (box !== undefined && name !== '' && box.name !== name) {
    return withBoxes(workflow, (boxes) =>
      boxes.map((each) => (each.id === box.id ? { ...each, name } : each)),
    );
  }
  return workflow;
}

// ---- boxes ----

/** The size of a step in the present view. */
export type SizeOf = (step: GraphNodeView) => Size;

/** Things that move together: a step, a box with its steps, a note, an arrow. */
interface Unit {
  /** The places of the things now, by key. */
  places: ItemPlaces;
  area: Box;
}

function stepArea(step: GraphNodeView, sizeOf: SizeOf): Box {
  return { ...(savedPlace(step) ?? { x: 0, y: 0 }), ...sizeOf(step) };
}

/** Everything on the canvas, except one box and its steps. */
function unitsWithout(workflow: WorkflowGraphView, boxId: string, sizeOf: SizeOf): Unit[] {
  const units: Unit[] = [];
  const inBox = new Set<string>();
  for (const { box, steps } of boxesWithSteps(workflow)) {
    for (const step of steps) {
      inBox.add(step.id);
    }
    if (box.id === boxId) {
      continue;
    }
    if (box.closed) {
      const place = { x: box.x ?? 0, y: box.y ?? 0 };
      units.push({
        places: { [itemKey('box', box.id)]: place },
        area: { ...place, ...BOX_SIZE },
      });
    } else {
      const areas = steps.map((step) => [step.id, stepArea(step, sizeOf)] as const);
      units.push({
        places: Object.fromEntries(areas.map(([id, { x, y }]) => [id, { x, y }])),
        area: frameAround(areas.map(([, area]) => area)),
      });
    }
  }
  for (const step of workflow.nodes) {
    if (!inBox.has(step.id)) {
      const area = stepArea(step, sizeOf);
      units.push({ places: { [step.id]: { x: area.x, y: area.y } }, area });
    }
  }
  for (const { id, x, y, width, height } of readNotes(workflow)) {
    units.push({ places: { [itemKey('note', id)]: { x, y } }, area: { x, y, width, height } });
  }
  for (const arrow of readArrows(workflow)) {
    const area = arrowArea(arrow);
    units.push({ places: { [itemKey('arrow', arrow.id)]: { x: area.x, y: area.y } }, area });
  }
  return units;
}

/**
 * The free place for a new thing that is nearest to `wanted`. With its middle
 * inside the frame of an open box, the thing gets a place there and the id of
 * the box.
 */
export function placeForNew(
  workflow: WorkflowGraphView,
  wanted: Box,
  sizeOf: SizeOf,
): Place & { group?: string } {
  const x = wanted.x + wanted.width / 2;
  const y = wanted.y + wanted.height / 2;
  const target = boxesWithSteps(workflow)
    .filter(({ box }) => !box.closed)
    .map(({ box, steps }) => ({ box, areas: steps.map((step) => stepArea(step, sizeOf)) }))
    .find(({ areas }) => {
      const frame = frameAround(areas);
      return (
        x >= frame.x && y >= frame.y && x <= frame.x + frame.width && y <= frame.y + frame.height
      );
    });
  const taken = unitsWithout(workflow, target?.box.id ?? '', sizeOf)
    .filter((unit) => !Object.keys(unit.places).some((key) => key.startsWith(itemKey('arrow', ''))))
    .map((unit) => unit.area);
  const place = freePlace(wanted, [...taken, ...(target?.areas ?? [])]);
  return target === undefined ? place : { ...place, group: target.box.id };
}

/**
 * Open or close a box.
 *
 * The box keeps its top-left corner. What stands to the right of it or below
 * it makes space for the open box, and comes back when the box closes.
 */
export function setClosed(
  workflow: WorkflowGraphView,
  boxId: string,
  closed: boolean,
  sizeOf: SizeOf,
): WorkflowGraphView {
  const found = boxesWithSteps(workflow).find(({ box }) => box.id === boxId);
  if (found === undefined || found.box.closed === closed) {
    return workflow;
  }
  const { box, steps } = found;
  const frame = frameAround(steps.map((step) => stepArea(step, sizeOf)));
  const corner = closed ? { x: frame.x, y: frame.y } : { x: box.x ?? frame.x, y: box.y ?? frame.y };
  const before = closed ? { ...frame, ...corner } : { ...corner, ...BOX_SIZE };
  const after = closed ? BOX_SIZE : frame;
  const [wider, higher] = [after.width - before.width, after.height - before.height];

  const places: ItemPlaces = {};
  for (const unit of unitsWithout(workflow, boxId, sizeOf)) {
    const dx = unit.area.x >= before.x + before.width ? wider : 0;
    const dy = unit.area.y >= before.y + before.height ? higher : 0;
    for (const [key, place] of Object.entries(unit.places)) {
      places[key] = { x: place.x + dx, y: place.y + dy };
    }
  }
  for (const step of steps) {
    const area = stepArea(step, sizeOf);
    places[step.id] = { x: area.x + corner.x - frame.x, y: area.y + corner.y - frame.y };
  }
  return withBoxes(withPlaces(workflow, places), (boxes) =>
    boxes.map((each) => (each.id === boxId ? { ...each, ...corner, closed } : each)),
  );
}

/**
 * Put steps into a new closed box.
 *
 * Steps of another box leave it, and a box without steps goes away. When the
 * new box would cover something, it goes to the nearest free place.
 */
export function pack(
  workflow: WorkflowGraphView,
  stepIds: string[],
  boxId: string,
  name: string,
  sizeOf: SizeOf,
): WorkflowGraphView {
  const nodes = workflow.nodes.map((step) =>
    stepIds.includes(step.id) ? { ...step, ui: { ...step.ui, group: boxId } } : step,
  );
  const used = new Set(nodes.map((step) => step.ui.group));
  const packed = setClosed(
    withBoxes({ ...workflow, nodes }, (boxes) => [
      ...boxes.filter((box) => used.has(box.id)),
      { id: boxId, name, closed: false },
    ]),
    boxId,
    true,
    sizeOf,
  );
  const box = readBoxes(packed).find((each) => each.id === boxId);
  if (box?.x === undefined || box.y === undefined) {
    return packed;
  }
  const area = { x: box.x, y: box.y, ...BOX_SIZE };
  const others = unitsWithout(packed, boxId, sizeOf).map((unit) => unit.area);
  return others.some((other) => overlaps(area, other))
    ? withPlaces(packed, { [itemKey('box', boxId)]: freePlace(area, others) })
    : packed;
}

/** Take a box away; its steps stay on the canvas. */
export function unpack(
  workflow: WorkflowGraphView,
  boxId: string,
  sizeOf: SizeOf,
): WorkflowGraphView {
  const opened = setClosed(workflow, boxId, false, sizeOf);
  const nodes = opened.nodes.map((step) => (step.ui.group === boxId ? withoutBox(step) : step));
  return withBoxes({ ...opened, nodes }, (boxes) => boxes.filter((box) => box.id !== boxId));
}

function withoutBox(step: GraphNodeView): GraphNodeView {
  const ui = { ...step.ui };
  delete ui.group;
  return { ...step, ui };
}

/** Take a step out of its box, to the free place that is nearest to the frame. */
export function takeOut(
  workflow: WorkflowGraphView,
  stepId: string,
  sizeOf: SizeOf,
): WorkflowGraphView {
  const step = workflow.nodes.find((each) => each.id === stepId);
  const boxId = step?.ui.group;
  if (step === undefined || typeof boxId !== 'string') {
    return workflow;
  }
  const area = stepArea(step, sizeOf);
  const next = {
    ...workflow,
    nodes: workflow.nodes.map((each) => (each === step ? withoutBox(step) : each)),
  };
  const taken = [
    ...unitsWithout(next, boxId, sizeOf)
      .filter((unit) => !(stepId in unit.places))
      .map((unit) => unit.area),
    ...boxesWithSteps(next)
      .filter(({ box }) => box.id === boxId)
      .map(({ steps }) => frameAround(steps.map((each) => stepArea(each, sizeOf)))),
  ];
  return withPlaces(next, { [stepId]: freePlace(area, taken) });
}
