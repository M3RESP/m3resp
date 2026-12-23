// What every step, note, arrow and closed box on the canvas shares: the
// keyboard focus, and Enter and Space.

import type { DiagramEngine } from '@projectstorm/react-diagrams-core';
import {
  type FocusEvent,
  type KeyboardEvent,
  useEffect,
  useRef,
  useSyncExternalStore,
} from 'react';

import type { CanvasStore } from './canvasStore';
import { revealNode } from './canvasView';
import type { ItemModel } from './models';

/** True when the keyboard gave the focus, not a mouse click. */
function isKeyboardFocus(element: Element): boolean {
  try {
    return element.matches(':focus-visible');
  } catch {
    // An old browser without :focus-visible: treat every focus as keyboard focus.
    return true;
  }
}

/**
 * The properties for the element of a thing on the canvas.
 *
 * @param onEnter What Enter does, for example to edit the text of a note.
 *   Without it, Enter selects the thing.
 */
export function useCanvasItem(
  node: ItemModel,
  engine: DiagramEngine,
  store: CanvasStore,
  onEnter?: () => void,
) {
  const { tabStop, focusNext } = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const element = useRef<HTMLDivElement>(null);
  const { key } = node;
  const takesFocus = focusNext === key;
  useEffect(() => {
    if (takesFocus) {
      element.current?.focus({ preventScroll: true });
      store.focusDone();
    }
  }, [takesFocus, store]);

  function toggle() {
    node.setSelected(!node.isSelected());
    engine.repaintCanvas();
  }

  return {
    ref: element,
    'data-item': key,
    tabIndex: tabStop === key ? 0 : -1,
    role: 'button',
    'aria-pressed': node.isSelected(),
    /** Keyboard focus selects the thing and brings it into view. */
    onFocus: (event: FocusEvent<HTMLDivElement>) => {
      store.setTabStop(key);
      if (event.target !== event.currentTarget || !isKeyboardFocus(event.currentTarget)) {
        return;
      }
      if (!node.isSelected()) {
        engine.getModel().clearSelection();
        node.setSelected(true);
        engine.repaintCanvas();
      }
      revealNode(engine, node);
    },
    onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key === 'Enter' && event.target === event.currentTarget) {
        event.preventDefault();
        if (onEnter === undefined) {
          toggle();
        } else {
          onEnter();
        }
      }
    },
    /** Space counts when the user lets go of it, because Space and a drag move the canvas. */
    onKeyUp: (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.key === ' ' && event.target === event.currentTarget && !store.hasPanned()) {
        toggle();
      }
    },
  } as const;
}
