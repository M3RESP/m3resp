// The picture of a workflow: the places of the steps, and the notes, arrows
// and boxes around them. The workflow file keeps it under `metadata.ui`, and
// a run does not use it.
//
// - `ui.notes`:  { id, text, x, y, width, height }
// - `ui.arrows`: { id, x1, y1, x2, y2 }; the head is at (x2, y2)
// - `ui.groups`: { id, name, closed, x, y, space }; a box around the steps
//   whose own `ui.group` holds its id
//
// All places are in px on the canvas. Entries that M3Resp cannot read, and a
// second entry with the same id, stay in the file and do not show. Every
// function gives a changed copy.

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
  /** How far each thing moved to make space for the open box, by its key. */
  space?: Record<string, Place>;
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

type ListName = 'notes' | 'arrows' | 'groups';

/** All entries of a list in the workflow file. */
function entries(ui: PictureUi, name: ListName): unknown[] {
  const list: unknown = ui[name] ?? [];
  return Array.isArray(list) ? list : [list];
}

/** The entries that M3Resp can read, the first one for each id, and the others. */
function split<Entry extends { id: string }>(
  workflow: WorkflowGraphView,
  name: ListName,
  canRead: (entry: object) => entry is Entry,
): { known: Entry[]; others: unknown[] } {
  const known = new Map<string, Entry>();
  const others: unknown[] = [];
  for (const entry of entries(workflow.ui, name)) {
    if (typeof entry === 'object' && entry !== null && canRead(entry) && !known.has(entry.id)) {
      known.set(entry.id, entry);
    } else {
      others.push(entry);
    }
  }
  return { known: [...known.values()], others };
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

/** A box as the file keeps it; without `closed`, it is open. */
type SavedBox = Omit<StepBox, 'closed'> & { closed?: boolean };

function isBox(entry: object): entry is SavedBox {
  const fields = entry as Record<string, unknown>;
  return (
    typeof fields.id === 'string' &&
    typeof fields.name === 'string' &&
    ['boolean', 'undefined'].includes(typeof fields.closed)
  );
}

export function readNotes(workflow: WorkflowGraphView): Note[] {
  return split(workflow, 'notes', isNote).known;
}

export function readArrows(workflow: WorkflowGraphView): Arrow[] {
  return split(workflow, 'arrows', isArrow).known;
}

export function readBoxes(workflow: WorkflowGraphView): StepBox[] {
  return split(workflow, 'groups', isBox).known.map((box) => ({
    ...box,
    closed: box.closed ?? false,
  }));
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

/** Write the entries of one list, after the entries that M3Resp cannot read. */
function withList(
  workflow: WorkflowGraphView,
  name: ListName,
  others: unknown[],
  next: object[],
): WorkflowGraphView {
  return { ...workflow, ui: { ...workflow.ui, [name]: [...others, ...next] } };
}

export function withNotes(
  workflow: WorkflowGraphView,
  change: (notes: Note[]) => Note[],
): WorkflowGraphView {
  const { others } = split(workflow, 'notes', isNote);
  return withList(workflow, 'notes', others, change(readNotes(workflow)));
}

export function withArrows(
  workflow: WorkflowGraphView,
  change: (arrows: Arrow[]) => Arrow[],
): WorkflowGraphView {
  const { others } = split(workflow, 'arrows', isArrow);
  return withList(workflow, 'arrows', others, change(readArrows(workflow)));
}

export function withBoxes(
  workflow: WorkflowGraphView,
  change: (boxes: StepBox[]) => StepBox[],
): WorkflowGraphView {
  const { others } = split(workflow, 'groups', isBox);
  return withList(workflow, 'groups', others, change(readBoxes(workflow)));
}

/** An id that nothing in the list has, for example "2". A box also needs one that no step names. */
export function freeId(workflow: WorkflowGraphView, name: ListName): string {
  const taken = new Set(
    entries(workflow.ui, name).map((entry) =>
      typeof entry === 'object' && entry !== null && 'id' in entry ? String(entry.id) : '',
    ),
  );
  let number = taken.size + 1;
  if (name === 'groups') {
    for (const step of workflow.nodes) {
      taken.add(String(step.ui.group));
    }
  }
  while (taken.has(String(number))) {
    number += 1;
  }
  return String(number);
}

/**
 * The workflow with new places; the same object when no place differs.
 *
 * The steps in a closed box move with the box, except steps that get a place
 * of their own. A thing with a new place keeps it when an open box closes.
 */
export function withPlaces(workflow: WorkflowGraphView, places: ItemPlaces): WorkflowGraphView {
  const next = placed(workflow, places);
  if (next === workflow || !readBoxes(workflow).some((box) => box.space !== undefined)) {
    return next;
  }
  const settled = new Set(Object.keys(places));
  for (const { box, steps } of boxesWithSteps(workflow)) {
    if (steps.every((step) => settled.has(step.id))) {
      settled.add(itemKey('box', box.id));
    }
  }
  return withBoxes(next, (boxes) =>
    boxes.map(({ space, ...box }) => {
      const left = Object.entries(space ?? {}).filter(([key]) => !settled.has(key));
      return left.length === 0 ? box : { ...box, space: Object.fromEntries(left) };
    }),
  );
}

function placed(workflow: WorkflowGraphView, places: ItemPlaces): WorkflowGraphView {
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
  /** The key of the step, box, note or arrow. */
  key: string;
  /** The places of the things now, by key. */
  places: ItemPlaces;
  area: Box;
}

function stepArea(step: GraphNodeView, sizeOf: SizeOf): Box {
  return { ...(savedPlace(step) ?? { x: 0, y: 0 }), ...sizeOf(step) };
}

/** Everything on the canvas, except one box and its steps. Null leaves nothing out. */
function unitsWithout(workflow: WorkflowGraphView, boxId: string | null, sizeOf: SizeOf): Unit[] {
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
        key: itemKey('box', box.id),
        places: { [itemKey('box', box.id)]: place },
        area: { ...place, ...BOX_SIZE },
      });
    } else {
      const areas = steps.map((step) => [step.id, stepArea(step, sizeOf)] as const);
      units.push({
        key: itemKey('box', box.id),
        places: Object.fromEntries(areas.map(([id, { x, y }]) => [id, { x, y }])),
        area: frameAround(areas.map(([, area]) => area)),
      });
    }
  }
  for (const step of workflow.nodes) {
    if (!inBox.has(step.id)) {
      const area = stepArea(step, sizeOf);
      units.push({ key: step.id, places: { [step.id]: { x: area.x, y: area.y } }, area });
    }
  }
  for (const { id, x, y, width, height } of readNotes(workflow)) {
    const key = itemKey('note', id);
    units.push({ key, places: { [key]: { x, y } }, area: { x, y, width, height } });
  }
  for (const arrow of readArrows(workflow)) {
    const area = arrowArea(arrow);
    const key = itemKey('arrow', arrow.id);
    units.push({ key, places: { [key]: { x: area.x, y: area.y } }, area });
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
  const taken = unitsWithout(workflow, target?.box.id ?? null, sizeOf)
    .filter((unit) => !unit.key.startsWith(itemKey('arrow', '')))
    .map((unit) => unit.area);
  const place = freePlace(wanted, [...taken, ...(target?.areas ?? [])]);
  return target === undefined ? place : { ...place, group: target.box.id };
}

/** The steps and boxes, without notes and arrows, which can lie anywhere. */
function solid(units: Unit[]): Unit[] {
  return units.filter(
    ({ key }) => !key.startsWith(itemKey('note', '')) && !key.startsWith(itemKey('arrow', '')),
  );
}

/** The pairs of steps and boxes that cover each other. */
function coveredPairs(units: Unit[]): Set<string> {
  const all = solid(units);
  return new Set(
    all.flatMap((a, index) =>
      all
        .slice(index + 1)
        .filter((b) => overlaps(a.area, b.area))
        .map((b) => JSON.stringify([a.key, b.key].sort())),
    ),
  );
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
  return closed ? closeBox(workflow, found, sizeOf) : openBox(workflow, found, sizeOf);
}

type BoxAndSteps = ReturnType<typeof boxesWithSteps>[number];

function openBox(
  workflow: WorkflowGraphView,
  { box, steps }: BoxAndSteps,
  sizeOf: SizeOf,
): WorkflowGraphView {
  const frame = frameAround(steps.map((step) => stepArea(step, sizeOf)));
  const corner = { x: box.x ?? frame.x, y: box.y ?? frame.y };
  const wider = Math.max(0, frame.width - BOX_SIZE.width);
  const higher = Math.max(0, frame.height - BOX_SIZE.height);
  const space: Record<string, Place> = {};
  const places: ItemPlaces = {};
  for (const { key, area, places: present } of unitsWithout(workflow, box.id, sizeOf)) {
    const x = area.x >= corner.x + BOX_SIZE.width ? wider : 0;
    const y = area.y >= corner.y + BOX_SIZE.height ? higher : 0;
    if (x !== 0 || y !== 0) {
      space[key] = { x, y };
      Object.assign(places, shifted(present, x, y));
    }
  }
  for (const step of steps) {
    const area = stepArea(step, sizeOf);
    places[step.id] = { x: area.x + corner.x - frame.x, y: area.y + corner.y - frame.y };
  }
  return withBoxes(placed(workflow, places), (boxes) =>
    boxes.map((each) => (each.id === box.id ? { ...each, ...corner, closed: false, space } : each)),
  );
}

function shifted(places: ItemPlaces, dx: number, dy: number): ItemPlaces {
  return Object.fromEntries(
    Object.entries(places).map(([key, { x, y }]) => [key, { x: x + dx, y: y + dy }]),
  );
}

/**
 * Close a box. When something would cover another thing after it came back,
 * for example because the user moved a step in between, all other things stay.
 */
function closeBox(
  workflow: WorkflowGraphView,
  { box, steps }: BoxAndSteps,
  sizeOf: SizeOf,
): WorkflowGraphView {
  const { x, y } = frameAround(steps.map((step) => stepArea(step, sizeOf)));
  const others = unitsWithout(workflow, box.id, sizeOf);
  const closedBox: StepBox = { ...box, x, y, closed: true };
  delete closedBox.space;
  const closed = withBoxes(workflow, (boxes) =>
    boxes.map((each) => (each.id === box.id ? closedBox : each)),
  );
  const back: ItemPlaces = {};
  for (const { key, places } of others) {
    const moved = box.space?.[key];
    if (Number.isFinite(moved?.x) && Number.isFinite(moved?.y)) {
      Object.assign(back, shifted(places, -(moved?.x ?? 0), -(moved?.y ?? 0)));
    }
  }
  // Things that cover each other already do not count, but the closed box is new.
  const before = coveredPairs(others);
  const next = placed(closed, back);
  if ([...coveredPairs(unitsWithout(next, null, sizeOf))].every((pair) => before.has(pair))) {
    return next;
  }
  const area = { x, y, ...BOX_SIZE };
  const taken = solid(others).map((unit) => unit.area);
  return taken.some((other) => overlaps(area, other))
    ? withPlaces(closed, { [itemKey('box', box.id)]: freePlace(area, taken) })
    : closed;
}

/**
 * Put steps into a new closed box.
 *
 * Steps of another box leave it, and a box without steps goes away. The other
 * things stay. When the new box would cover a step or a box, it goes to the
 * nearest free place.
 */
export function pack(
  workflow: WorkflowGraphView,
  stepIds: string[],
  boxId: string,
  name: string,
  sizeOf: SizeOf,
): WorkflowGraphView {
  // The steps of a closed box first get their space beside the other steps.
  const opened = boxesWithSteps(workflow)
    .filter(({ steps }) => steps.some((step) => stepIds.includes(step.id)))
    .reduce((next, { box }) => setClosed(next, box.id, false, sizeOf), workflow);
  const nodes = opened.nodes.map((step) =>
    stepIds.includes(step.id) ? { ...step, ui: { ...step.ui, group: boxId } } : step,
  );
  const used = new Set(nodes.map((step) => step.ui.group));
  // The new box closes, so it gives back the space of the boxes that go away.
  const space: Record<string, Place> = {};
  for (const box of readBoxes(opened).filter(({ id }) => !used.has(id))) {
    for (const [key, { x, y }] of Object.entries(box.space ?? {})) {
      space[key] = { x: x + (space[key]?.x ?? 0), y: y + (space[key]?.y ?? 0) };
    }
  }
  return setClosed(
    withBoxes({ ...opened, nodes }, (boxes) => [
      ...boxes.filter((box) => used.has(box.id)),
      { id: boxId, name, closed: false, space },
    ]),
    boxId,
    true,
    sizeOf,
  );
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
