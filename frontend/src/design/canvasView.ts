// The zoom and the place of the canvas.

import type { DiagramEngine, NodeModel } from '@projectstorm/react-diagrams-core';

import type { CanvasView } from '../app/designSlice';
import type { Box } from './placement';

/** Zoom limits, in percent. */
export const MIN_ZOOM = 15;
export const MAX_ZOOM = 200;

function withinLimits(percent: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, percent));
}

/** Zoom to `percent` and keep the canvas point under (x, y) in its place. */
export function zoomAround(engine: DiagramEngine, percent: number, x: number, y: number): void {
  const model = engine.getModel();
  const before = model.getZoomLevel() / 100;
  const after = withinLimits(percent) / 100;
  const pointX = (x - model.getOffsetX()) / before;
  const pointY = (y - model.getOffsetY()) / before;
  model.setZoomLevel(after * 100);
  model.setOffset(x - pointX * after, y - pointY * after);
  engine.repaintCanvas();
}

/** Apply a saved zoom and place to the canvas. */
export function applyView(engine: DiagramEngine, view: CanvasView): void {
  const model = engine.getModel();
  model.setZoomLevel(withinLimits(view.zoom));
  model.setOffset(view.offsetX, view.offsetY);
  engine.repaintCanvas();
}

/** Space between the steps and the edge of the canvas in "Show all", in px on the screen. */
const FIT_MARGIN = 32;

/** Zoom and move the canvas so that it shows all boxes, at most in their own size. */
export function showBoxes(engine: DiagramEngine, boxes: Box[]): void {
  const canvas = canvasElement(engine);
  if (canvas === null || boxes.length === 0) {
    return;
  }
  const left = Math.min(...boxes.map((box) => box.x));
  const top = Math.min(...boxes.map((box) => box.y));
  const width = Math.max(...boxes.map((box) => box.x + box.width)) - left;
  const height = Math.max(...boxes.map((box) => box.y + box.height)) - top;
  const room = {
    width: Math.max(1, canvas.clientWidth - 2 * FIT_MARGIN),
    height: Math.max(1, canvas.clientHeight - 2 * FIT_MARGIN),
  };
  const percent = 100 * Math.min(1, room.width / width, room.height / height);
  const zoom = withinLimits(percent) / 100;
  const model = engine.getModel();
  model.setZoomLevel(zoom * 100);
  model.setOffset(
    canvas.clientWidth / 2 - (left + width / 2) * zoom,
    canvas.clientHeight / 2 - (top + height / 2) * zoom,
  );
  engine.repaintCanvas();
}

/** The element that draws the canvas, or null before it is on the page. */
export function canvasElement(engine: DiagramEngine): HTMLElement | null {
  const canvas: unknown = engine.getCanvas();
  return canvas instanceof HTMLElement ? canvas : null;
}

/** The canvas point at the middle of the part that the user sees. */
export function middleOfView(engine: DiagramEngine): { x: number; y: number } {
  const model = engine.getModel();
  const zoom = model.getZoomLevel() / 100;
  const canvas = canvasElement(engine);
  return {
    x: ((canvas?.clientWidth ?? 0) / 2 - model.getOffsetX()) / zoom,
    y: ((canvas?.clientHeight ?? 0) / 2 - model.getOffsetY()) / zoom,
  };
}

/** Move the canvas so that the whole node is in view. */
export function revealNode(engine: DiagramEngine, node: NodeModel): void {
  const canvas = canvasElement(engine);
  if (canvas === null) {
    return;
  }
  // Focus scrolls a box with hidden overflow; the canvas places the steps itself.
  canvas.scrollTop = 0;
  canvas.scrollLeft = 0;
  const model = engine.getModel();
  const zoom = model.getZoomLevel() / 100;
  const left = node.getX() * zoom + model.getOffsetX();
  const top = node.getY() * zoom + model.getOffsetY();
  const right = left + node.width * zoom;
  const bottom = top + node.height * zoom;
  if (left >= 0 && top >= 0 && right <= canvas.clientWidth && bottom <= canvas.clientHeight) {
    return;
  }
  model.setOffset(
    canvas.clientWidth / 2 - (node.getX() + node.width / 2) * zoom,
    canvas.clientHeight / 2 - (node.getY() + node.height / 2) * zoom,
  );
  engine.repaintCanvas();
}
