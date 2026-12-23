// What happens when the user lets go of things that they moved: nothing
// covers a step, and a step that lands inside an open box joins it.

import type { WorkflowDiagram } from './diagram';
import { removalText } from './edits';
import {
  ArrowModel,
  BoxModel,
  type FrameModel,
  type ItemModel,
  NoteModel,
  type NodeView,
  StepNodeModel,
} from './models';
import type { ItemPlaces } from './picture';
import { type Box, freePlace, overlaps, type Place } from './placement';

/** The ids of the steps, and of the steps in the closed boxes, among things on the canvas. */
export function stepsOf(items: ItemModel[]): string[] {
  return items.flatMap((item) => {
    if (item instanceof StepNodeModel) {
      return [item.step.id];
    }
    return item instanceof BoxModel ? item.steps.map((step) => step.id) : [];
  });
}

export function notesOf(items: ItemModel[]): string[] {
  return items.flatMap((item) => (item instanceof NoteModel ? [item.note.id] : []));
}

export function arrowsOf(items: ItemModel[]): string[] {
  return items.flatMap((item) => (item instanceof ArrowModel ? [item.arrow.id] : []));
}

/** The things in words, for example "envelope", "Filter ECG" or "3 steps and 1 note". */
export function itemsText(items: ItemModel[]): string {
  const [first] = items;
  if (items.length === 1 && first instanceof BoxModel) {
    return first.box.name;
  }
  const frame = first instanceof StepNodeModel ? first.frame : null;
  if (
    frame !== null &&
    items.length > 1 &&
    items.length === frame.steps.length &&
    items.every((item) => item instanceof StepNodeModel && item.frame === frame)
  ) {
    return frame.box.name;
  }
  return removalText({ steps: stepsOf(items), notes: notesOf(items), arrows: arrowsOf(items) });
}

function hasMoved(item: ItemModel): boolean {
  const saved = item.saved();
  return saved?.x !== item.getX() || saved.y !== item.getY();
}

function holds(frame: FrameModel, area: Box): boolean {
  const x = area.x + area.width / 2 - frame.area.x;
  const y = area.y + area.height / 2 - frame.area.y;
  return x >= 0 && y >= 0 && x <= frame.area.width && y <= frame.area.height;
}

/** The number of moves with a key that look for a free place behind a step. */
const KEY_ROUNDS = 400;

/**
 * Move things with a key, in one direction.
 *
 * Where a step or a box would cover another one, the things go on to the
 * first free place behind it. A step whose middle comes inside the frame of an
 * open box joins the box.
 *
 * @param by The distance of one move.
 * @returns The new places, by key, and what the change does; null when there
 *   is no free place in this direction.
 */
export function moveByKey(
  diagram: WorkflowDiagram,
  items: ItemModel[],
  by: Place,
  view: NodeView,
): { places: ItemPlaces; label: string } | null {
  const isSolid = (item: ItemModel) => item instanceof StepNodeModel || item instanceof BoxModel;
  const others = [...diagram.items.values()]
    .filter((item) => isSolid(item) && !items.includes(item))
    .map((item) => item.area(view));
  const frames = [...diagram.frames.values()];
  const whole = frames.filter((frame) => frame.steps.every((step) => items.includes(step)));
  const standing = frames.filter((frame) => !whole.includes(frame));
  const moved = items.filter(isSolid).map((item) => ({
    item,
    area: item.area(view),
    own: item instanceof StepNodeModel ? item.frame : null,
  }));

  for (let round = 1; round <= KEY_ROUNDS; round += 1) {
    const at = (area: Box): Box => ({
      ...area,
      x: area.x + round * by.x,
      y: area.y + round * by.y,
    });
    const joins = new Map<ItemModel, FrameModel>();
    const free =
      whole.every((frame) => {
        const area = at(frame.area);
        return ![...others, ...standing.map((each) => each.area)].some((other) =>
          overlaps(area, other),
        );
      }) &&
      moved.every(({ item, area: start, own }) => {
        const area = at(start);
        const met = standing.filter((frame) => frame !== own && overlaps(area, frame.area));
        const target = item instanceof StepNodeModel && met.find((frame) => holds(frame, area));
        if (target) {
          joins.set(item, target);
        }
        return (
          met.every((frame) => frame === target) && !others.some((other) => overlaps(area, other))
        );
      });
    if (free) {
      const places: ItemPlaces = {};
      for (const item of items) {
        const { x, y } = at(item.area(view));
        const group = joins.get(item)?.box.id;
        places[item.key] = group === undefined ? { x, y } : { x, y, group };
      }
      const [joined] = joins.values();
      const label = `Move ${itemsText(items)}`;
      return { places, label: joined === undefined ? label : `${label} into ${joined.box.name}` };
    }
  }
  return null;
}

/**
 * Give the moved things their final places on the canvas.
 *
 * A step or box that covers another one goes to the nearest free place. All
 * steps of an open box that move together stay together. Notes and arrows can
 * lie anywhere.
 *
 * @returns The new places, by key, and what the change does, for the undo
 *   button; null when nothing moved.
 */
export function settleMoves(
  diagram: WorkflowDiagram,
  view: NodeView,
): { places: ItemPlaces; label: string } | null {
  const items = [...diagram.items.values()];
  const moved = items.filter(hasMoved);
  if (moved.length === 0) {
    return null;
  }
  const waiting = new Set(moved);
  const label = `Move ${itemsText(moved)}`;
  const places: ItemPlaces = {};
  const taken = items
    .filter(
      (item) => !waiting.has(item) && (item instanceof StepNodeModel || item instanceof BoxModel),
    )
    .map((item) => item.area(view));
  const frames = [...diagram.frames.values()];
  const whole = frames.filter((frame) => frame.steps.every((step) => waiting.has(step)));
  // The frame of a box that stays, without the steps that leave their place now.
  const standing = new Map(
    frames.filter((frame) => !whole.includes(frame)).map((frame) => [frame, frame.area]),
  );

  const put = (item: ItemModel, x: number, y: number, group?: string) => {
    item.setPosition(x, y);
    places[item.key] = group === undefined ? { x, y } : { x, y, group };
    waiting.delete(item);
  };

  for (const frame of whole) {
    const { area } = frame;
    const place = freePlace(area, [...taken, ...standing.values()]);
    const [dx, dy] = [place.x - area.x, place.y - area.y];
    for (const step of [...frame.steps]) {
      put(step, Math.round(step.getX() + dx), Math.round(step.getY() + dy));
      taken.push(step.area(view));
    }
    standing.set(frame, frame.area);
  }

  let joined: string | null = null;
  for (const item of [...waiting]) {
    const area = item.area(view);
    if (item instanceof NoteModel || item instanceof ArrowModel) {
      put(item, Math.round(area.x), Math.round(area.y));
      continue;
    }
    const own = item instanceof StepNodeModel ? item.frame : null;
    const others = [...standing].filter(([frame]) => frame !== own);
    const target =
      item instanceof StepNodeModel ? others.find(([frame]) => holds(frame, area))?.[0] : undefined;
    const place = freePlace(area, [
      ...taken,
      ...others.filter(([frame]) => frame !== target).map(([, frameArea]) => frameArea),
    ]);
    put(item, place.x, place.y, target?.box.id);
    taken.push({ ...area, ...place });
    joined = target?.box.name ?? joined;
  }
  return { places, label: joined === null ? label : `${label} into ${joined}` };
}
