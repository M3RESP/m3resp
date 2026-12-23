// State of the canvas that the node widgets and the page read: the view of
// the nodes, the output that a new link starts from, and the message of a
// refused link. The canvas engine changes it outside React, so React reads it
// through useSyncExternalStore.

import type { NodeView, StepPortModel } from './diagram';

export interface CanvasState {
  /** Circles with the name below, or cards with the inputs and outputs. */
  view: NodeView;
  /** The output that a new link starts from, while the user drags the link. */
  connectingFrom: StepPortModel | null;
  /** Why the last link was refused, or null. */
  message: string | null;
}

export class CanvasStore {
  private state: CanvasState;
  private readonly listeners = new Set<() => void>();

  constructor(view: NodeView = 'compact') {
    this.state = { view, connectingFrom: null, message: null };
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  getSnapshot = (): CanvasState => this.state;

  setConnecting(port: StepPortModel | null): void {
    if (port !== this.state.connectingFrom) {
      this.update({ connectingFrom: port, message: port === null ? this.state.message : null });
    }
  }

  setView(view: NodeView): void {
    if (view !== this.state.view) {
      this.update({ view });
    }
  }

  setMessage(message: string | null): void {
    if (message !== this.state.message) {
      this.update({ message });
    }
  }

  private update(change: Partial<CanvasState>): void {
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) {
      listener();
    }
  }
}
