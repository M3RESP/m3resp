// State of the canvas that the node widgets and the page read: the view of
// the steps, the step that takes the keyboard focus, the output that a new
// link starts from, and the message of a refused link. The canvas engine
// changes it outside React, so React reads it through useSyncExternalStore.
// The store also holds what the engine needs at a mouse action.

import type { BoxModel, NodeView, StepNodeModel, StepPortModel } from './models';
import type { Arrow, Note } from './picture';

/** Where the user let go of a new link. */
export interface LinkDrop {
  source: StepPortModel;
  /** The dot, the step or the closed box under the mouse; null on the empty canvas. */
  target: StepPortModel | StepNodeModel | BoxModel | null;
  clientX: number;
  clientY: number;
}

/** What the canvas component does after a mouse action. */
export interface CanvasHandlers {
  /** The user let go of things that they moved. */
  onMoved: () => void;
  onLinkDrop: (drop: LinkDrop) => void;
  /** Open or close the box with this id. */
  onToggleBox: (box: string) => void;
  onNoteResized: (note: Note) => void;
  onArrowChanged: (arrow: Arrow) => void;
  /** The user is done with the text of a note or the name of a box. */
  onText: (edited: EditedText) => void;
}

export interface EditedText {
  /** The key of the note or box. */
  key: string;
  /** The new text, or null when the user gave up. */
  text: string | null;
  /** Counts the text and the change before it as one change. */
  mergeKey: string | undefined;
  /** True when the note or box gets the keyboard focus back. */
  refocus: boolean;
}

export interface CanvasState {
  /** Circles with the name below, or cards with the inputs and outputs. */
  view: NodeView;
  /** The output that a new link starts from, while the user drags the link. */
  connectingFrom: StepPortModel | null;
  /** Why the last link was refused, or null. */
  message: string | null;
  /** The note or box whose text the user changes now, or null. */
  editing: { key: string; mergeKey?: string | undefined } | null;
  /** The one thing that Tab goes to, by key. */
  tabStop: string | null;
  /** The thing that takes the keyboard focus as soon as it is drawn, or null. */
  focusNext: string | null;
}

export class CanvasStore {
  private state: CanvasState;
  private readonly listeners = new Set<() => void>();
  private handlers: CanvasHandlers | null = null;
  private panKeyDown = false;
  private panned = false;

  constructor(view: NodeView = 'compact') {
    this.state = {
      view,
      connectingFrom: null,
      message: null,
      editing: null,
      tabStop: null,
      focusNext: null,
    };
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getSnapshot = (): CanvasState => this.state;

  /** Set what happens after a mouse action. */
  setHandlers(handlers: CanvasHandlers): void {
    this.handlers = handlers;
  }

  getHandlers(): CanvasHandlers | null {
    return this.handlers;
  }

  /** Space is held: a drag moves the canvas. */
  setPanKey(down: boolean): void {
    if (down && !this.panKeyDown) {
      this.panned = false;
    }
    this.panKeyDown = down;
  }

  /** The user moved the canvas. */
  setPanned(): void {
    this.panned = true;
  }

  /** True when the user moved the canvas since Space went down. */
  hasPanned(): boolean {
    return this.panned;
  }

  isPanKeyDown(): boolean {
    return this.panKeyDown;
  }

  setConnecting(port: StepPortModel | null): void {
    this.update({ connectingFrom: port });
  }

  setView(view: NodeView): void {
    this.update({ view });
  }

  setMessage(message: string | null): void {
    this.update({ message });
  }

  setTabStop(key: string | null): void {
    this.update({ tabStop: key });
  }

  /** Give the keyboard focus to a thing on the canvas. */
  focusItem(key: string): void {
    this.update({ tabStop: key, focusNext: key });
  }

  /** Let the user change the text of a note or the name of a box. */
  edit(key: string, mergeKey?: string): void {
    this.update({ editing: { key, mergeKey } });
  }

  /** The text field closes. It can close by Enter and then lose the focus; only the first counts. */
  finishEditing(key: string, text: string | null, refocus = false): void {
    const { editing } = this.state;
    if (editing?.key === key) {
      this.update({ editing: null });
      this.handlers?.onText({ key, text, mergeKey: editing.mergeKey, refocus });
    }
  }

  /** The thing has the focus now. */
  focusDone(): void {
    this.update({ focusNext: null });
  }

  private update(change: Partial<CanvasState>): void {
    const next = { ...this.state, ...change };
    const keys = Object.keys(change) as (keyof CanvasState)[];
    if (keys.every((key) => next[key] === this.state[key])) {
      return;
    }
    this.state = next;
    for (const listener of this.listeners) {
      listener();
    }
  }
}
