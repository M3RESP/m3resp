import { describe, expect, it } from 'vitest';

import { smallGraph } from '../test/workflow';
import { canvasLeft, designSlice, workflowOpened } from './designSlice';

const VIEW = { nodeView: 'detailed' as const, zoom: 80, offsetX: 12, offsetY: -30 };

describe('designSlice', () => {
  it('keeps the places of the steps and the view when the user leaves the canvas', () => {
    let state = designSlice.reducer(
      undefined,
      workflowOpened({ workflow: smallGraph(), source: { kind: 'file', path: '/data/a.yaml' } }),
    );
    expect(state.canvasView).toBeNull();

    state = designSlice.reducer(
      state,
      canvasLeft({
        places: { load: { x: 10, y: 20 }, filter: { x: 200, y: 20 }, load_copy1: { x: 1, y: 1 } },
        view: VIEW,
      }),
    );

    expect(state.workflow?.nodes.map((node) => node.ui)).toEqual([
      { x: 10, y: 20 },
      { x: 200, y: 20 },
      {},
    ]);
    expect(state.canvasView).toEqual(VIEW);
  });

  it('starts a new workflow with no saved view', () => {
    let state = designSlice.reducer(
      undefined,
      workflowOpened({ workflow: smallGraph(), source: { kind: 'template', id: 'eit' } }),
    );
    state = designSlice.reducer(state, canvasLeft({ places: {}, view: VIEW }));

    state = designSlice.reducer(
      state,
      workflowOpened({ workflow: smallGraph(), source: { kind: 'file', path: '/data/b.yaml' } }),
    );

    expect(state.canvasView).toBeNull();
    expect(state.source).toEqual({ kind: 'file', path: '/data/b.yaml' });
  });

  it('keeps the same workflow object when no place changed', () => {
    const workflow = smallGraph();
    for (const node of workflow.nodes) {
      node.ui = { x: 5, y: 6 };
    }
    const state = designSlice.reducer(
      undefined,
      workflowOpened({ workflow, source: { kind: 'file', path: '/data/a.yaml' } }),
    );

    const next = designSlice.reducer(
      state,
      canvasLeft({ places: { load: { x: 5, y: 6 } }, view: VIEW }),
    );

    expect(next.workflow).toBe(state.workflow);
  });
});
