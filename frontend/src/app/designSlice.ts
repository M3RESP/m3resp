// The workflow that is open on 2 · Design. It stays in the store while the
// user is on another tab, with the places of its steps and the zoom of the
// canvas, so the canvas looks the same when the user comes back.

import { createSlice, type PayloadAction } from '@reduxjs/toolkit';

import type { WorkflowGraphView } from '../api/generated';
import type { NodeView } from '../design/diagram';

/** Where the open workflow came from: a workflow file, or a ready-made workflow. */
export type WorkflowSource = { kind: 'file'; path: string } | { kind: 'template'; id: string };

/** Zoom, place and view of the canvas. */
export interface CanvasView {
  nodeView: NodeView;
  /** Zoom in percent. */
  zoom: number;
  /** Place of the canvas origin on the screen, in px. */
  offsetX: number;
  offsetY: number;
}

/** Top-left corner of a step on the canvas, in px. */
export interface StepPlace {
  x: number;
  y: number;
}

interface DesignState {
  workflow: WorkflowGraphView | null;
  source: WorkflowSource | null;
  /** The canvas when the user last left the page; null shows all steps. */
  canvasView: CanvasView | null;
}

const initialState: DesignState = { workflow: null, source: null, canvasView: null };

export const designSlice = createSlice({
  name: 'design',
  initialState,
  reducers: {
    workflowOpened(
      state,
      action: PayloadAction<{ workflow: WorkflowGraphView; source: WorkflowSource }>,
    ) {
      state.workflow = action.payload.workflow;
      state.source = action.payload.source;
      state.canvasView = null;
    },
    /**
     * The user left the canvas. The places go into `ui.x` and `ui.y` of each
     * step, where a saved workflow file keeps them too. A place of a step
     * that is not in the workflow is left out.
     */
    canvasLeft(
      state,
      action: PayloadAction<{ places: Record<string, StepPlace>; view: CanvasView }>,
    ) {
      if (state.workflow === null) {
        return;
      }
      for (const step of state.workflow.nodes) {
        const place = action.payload.places[step.id];
        if (place !== undefined && (step.ui.x !== place.x || step.ui.y !== place.y)) {
          step.ui = { ...step.ui, x: place.x, y: place.y };
        }
      }
      state.canvasView = action.payload.view;
    },
  },
});

export const { workflowOpened, canvasLeft } = designSlice.actions;
