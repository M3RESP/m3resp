// The scroll wheel and the Space key of the canvas.
// - Ctrl or Cmd + scroll zooms around the pointer; scroll alone moves the canvas.
// - While Space is held, a drag moves the canvas.

import type { DiagramEngine } from '@projectstorm/react-diagrams-core';
import { type RefObject, useEffect, useState } from 'react';

import { zoomAround } from './canvasView';

/** Zoom change per px of wheel scroll: one mouse-wheel notch zooms about 20 %. */
const WHEEL_ZOOM_RATE = 0.002;

/** True for an element where Space types text or presses a control. */
function keepsSpace(target: EventTarget | null): boolean {
  // On a thing of the canvas, Space moves the canvas with a drag; Space alone
  // selects the thing.
  if (!(target instanceof HTMLElement) || target.matches('[data-item]')) {
    return false;
  }
  return (
    target.isContentEditable ||
    ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(target.tagName) ||
    ['button', 'listbox'].includes(target.getAttribute('role') ?? '')
  );
}

/**
 * Tell whether Space is held.
 *
 * @param onChange Called when the user presses or releases Space.
 */
export function useSpaceKey(onChange: (down: boolean) => void): boolean {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    const set = (down: boolean) => {
      onChange(down);
      setHeld(down);
    };
    const down = (event: KeyboardEvent) => {
      if (event.code === 'Space' && !keepsSpace(event.target)) {
        event.preventDefault();
        set(true);
      }
    };
    const up = (event: KeyboardEvent) => {
      if (event.code === 'Space') {
        set(false);
      }
    };
    const blur = () => {
      set(false);
    };
    document.addEventListener('keydown', down);
    document.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => {
      document.removeEventListener('keydown', down);
      document.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
    };
  }, [onChange]);
  return held;
}

/**
 * Zoom and move the canvas with the scroll wheel.
 *
 * @param box The element around the canvas.
 * @param onZoom Gets the new zoom in percent.
 */
export function useWheel(
  box: RefObject<HTMLElement | null>,
  engine: DiagramEngine,
  onZoom: (percent: number) => void,
): void {
  useEffect(() => {
    const element = box.current;
    if (element === null) {
      return;
    }
    const onWheel = (event: WheelEvent) => {
      // A list over the canvas scrolls itself.
      if (event.target instanceof Element && event.target.closest('[role="dialog"]') !== null) {
        return;
      }
      event.preventDefault();
      const model = engine.getModel();
      if (event.ctrlKey || event.metaKey) {
        const place = element.getBoundingClientRect();
        // A mouse wheel gives about 100 px per notch, a trackpad pinch many
        // small steps: the zoom follows the size of each step.
        const pixels = event.deltaY * (event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1);
        const factor = Math.min(2, Math.max(0.5, Math.exp(-pixels * WHEEL_ZOOM_RATE)));
        zoomAround(
          engine,
          model.getZoomLevel() * factor,
          event.clientX - place.left,
          event.clientY - place.top,
        );
        onZoom(model.getZoomLevel());
        return;
      }
      const dx = event.shiftKey && event.deltaX === 0 ? event.deltaY : event.deltaX;
      const dy = event.shiftKey && event.deltaX === 0 ? 0 : event.deltaY;
      model.setOffset(model.getOffsetX() - dx, model.getOffsetY() - dy);
      engine.repaintCanvas();
    };
    // The listener is not passive, so the page itself does not zoom or scroll.
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      element.removeEventListener('wheel', onWheel);
    };
  }, [box, engine, onZoom]);
}
