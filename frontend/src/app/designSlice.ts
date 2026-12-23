// The workflow that is open on 2 · Design, with the places of its steps and
// the history of its changes. It stays in the store while the user is on
// another tab. The canvas, the palette and the toolbar all read it from here.

import { createSlice, original, type PayloadAction } from '@reduxjs/toolkit';

import type { WorkflowGraphView } from '../api/generated';
import type { NodeView } from '../design/models';
import { type ItemPlaces, withPlaces } from '../design/picture';

/**
 * Where the open workflow came from: a workflow file, a ready-made workflow,
 * or an empty canvas.
 */
export type WorkflowSource =
  { kind: 'file'; path: string } | { kind: 'template'; id: string } | { kind: 'new' };

/** Zoom and place of the canvas. */
export interface CanvasView {
  /** Zoom in percent. */
  zoom: number;
  /** Place of the canvas origin on the screen, in px. */
  offsetX: number;
  offsetY: number;
}

/** One change in the history. */
export interface HistoryEntry {
  id: number;
  /** What the change did, for example "Add mdn_filter". */
  label: string;
  /** The workflow on the other side of the change: before it for undo, after it for redo. */
  workflow: WorkflowGraphView;
  /** The view of the steps that belongs to the places in this workflow. */
  nodeView: NodeView;
  /** Changes in a row with the same key count as one, for example moves with the keys. */
  mergeKey: string | null;
}

/** The number of changes that the user can undo. */
export const HISTORY_LENGTH = 100;

export interface DesignState {
  workflow: WorkflowGraphView | null;
  /** Circles or cards. The steps have other sizes, and so other places, in each view. */
  nodeView: NodeView;
  source: WorkflowSource | null;
  /** Grows by one each time a workflow opens. */
  openCount: number;
  /** The workflow as it was opened or saved. Another object in `workflow` has unsaved changes. */
  saved: WorkflowGraphView | null;
  past: HistoryEntry[];
  future: HistoryEntry[];
  nextChangeId: number;
  /** The canvas when the user last left the page; null shows all steps. */
  canvasView: CanvasView | null;
}

const initialState: DesignState = {
  workflow: null,
  nodeView: 'compact',
  source: null,
  openCount: 0,
  saved: null,
  past: [],
  future: [],
  nextChangeId: 1,
  canvasView: null,
};

interface ChangeDetails {
  label: string;
  mergeKey?: string;
}

/**
 * Put a changed workflow in the store and add the change to the history.
 *
 * The workflows are compared and kept as the plain objects of `original`, so
 * an undo gives back the same object as before the change.
 */
function record(
  state: DesignState,
  workflow: WorkflowGraphView,
  { label, mergeKey }: ChangeDetails,
  nodeView = state.nodeView,
): void {
  const before = original(state).workflow;
  if (before === null || (before === workflow && nodeView === state.nodeView)) {
    return;
  }
  const last = state.past.at(-1);
  const continues =
    mergeKey !== undefined && last?.mergeKey === mergeKey && state.future.length === 0;
  if (!continues) {
    state.past.push({
      id: state.nextChangeId,
      label,
      workflow: before,
      nodeView: state.nodeView,
      mergeKey: mergeKey ?? null,
    });
    state.nextChangeId += 1;
    if (state.past.length > HISTORY_LENGTH) {
      state.past.shift();
    }
  }
  state.future = [];
  state.workflow = workflow;
  state.nodeView = nodeView;
}

/** Move the last entry of one list to the other list and show its workflow. */
function step(state: DesignState, from: 'past' | 'future', to: 'past' | 'future'): void {
  const before = original(state);
  const entry = before[from].at(-1);
  if (before.workflow === null || entry === undefined) {
    return;
  }
  state[from].pop();
  // A move with the keys after an undo or a redo is a change of its own.
  state[to].push({
    ...entry,
    workflow: before.workflow,
    nodeView: before.nodeView,
    mergeKey: null,
  });
  state.workflow = entry.workflow;
  state.nodeView = entry.nodeView;
}

export const designSlice = createSlice({
  name: 'design',
  initialState,
  reducers: {
    workflowOpened(
      state,
      action: PayloadAction<{ workflow: WorkflowGraphView; source: WorkflowSource }>,
    ) {
      state.workflow = action.payload.workflow;
      state.saved = action.payload.workflow;
      state.nodeView = 'compact';
      state.source = action.payload.source;
      state.openCount += 1;
      state.past = [];
      state.future = [];
      state.canvasView = null;
    },
    /** The service made a change in the steps, links or settings. */
    workflowChanged(state, action: PayloadAction<ChangeDetails & { workflow: WorkflowGraphView }>) {
      record(state, action.payload.workflow, action.payload);
    },
    /** The user moved steps, notes, arrows or boxes. */
    itemsMoved(state, action: PayloadAction<ChangeDetails & { places: ItemPlaces }>) {
      const { workflow } = original(state);
      if (workflow !== null) {
        record(state, withPlaces(workflow, action.payload.places), action.payload);
      }
    },
    /**
     * The user chose circles or cards. When the last change was the change to
     * the present view, everything goes back to its place of before.
     */
    viewChanged(
      state,
      action: PayloadAction<ChangeDetails & { nodeView: NodeView; places: ItemPlaces }>,
    ) {
      const { workflow, past, nodeView: present } = original(state);
      const { nodeView, places } = action.payload;
      if (workflow === null || nodeView === present) {
        return;
      }
      const last = past.at(-1);
      record(
        state,
        last?.nodeView === nodeView ? last.workflow : withPlaces(workflow, places),
        action.payload,
        nodeView,
      );
    },
    /**
     * The canvas placed the steps of a workflow that came without places.
     * This is no change of the user, so it is not in the history.
     */
    itemsPlaced(state, action: PayloadAction<ItemPlaces>) {
      const before = original(state);
      if (before.workflow === null) {
        return;
      }
      const placed = withPlaces(before.workflow, action.payload);
      state.workflow = placed;
      if (before.saved === before.workflow) {
        state.saved = placed;
      }
    },
    undone(state) {
      step(state, 'past', 'future');
    },
    redone(state) {
      step(state, 'future', 'past');
    },
    /** The user left the canvas. */
    canvasLeft(state, action: PayloadAction<CanvasView>) {
      state.canvasView = action.payload;
    },
  },
});

export const {
  workflowOpened,
  workflowChanged,
  itemsMoved,
  itemsPlaced,
  viewChanged,
  undone,
  redone,
  canvasLeft,
} = designSlice.actions;

/** True when the open workflow differs from the one that was opened or saved. */
export function hasUnsavedChanges(state: DesignState): boolean {
  return state.workflow !== state.saved;
}
