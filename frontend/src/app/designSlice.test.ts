import { describe, expect, it } from 'vitest';

import type { WorkflowGraphView } from '../api/generated';
import { smallGraph } from '../test/workflow';
import {
  canvasLeft,
  designSlice,
  type DesignState,
  hasUnsavedChanges,
  HISTORY_LENGTH,
  redone,
  itemsMoved,
  itemsPlaced,
  undone,
  viewChanged,
  workflowChanged,
  workflowOpened,
} from './designSlice';

const VIEW = { zoom: 80, offsetX: 12, offsetY: -30 };

type Action = Parameters<typeof designSlice.reducer>[1];

function after(state: DesignState, ...actions: Action[]): DesignState {
  return actions.reduce(designSlice.reducer, state);
}

function opened(workflow: WorkflowGraphView = smallGraph()): DesignState {
  return designSlice.reducer(
    undefined,
    workflowOpened({ workflow, source: { kind: 'file', path: '/data/a.yaml' } }),
  );
}

function named(name: string): Action {
  return workflowChanged({ workflow: { ...smallGraph(), name }, label: `Name ${name}` });
}

describe('designSlice', () => {
  it('gives back the same workflow after undo, and the changed one after redo', () => {
    const start = opened();
    const changed = after(start, named('a'), named('b'));
    expect(changed.past.map((entry) => entry.label)).toEqual(['Name a', 'Name b']);
    expect(hasUnsavedChanges(changed)).toBe(true);

    const back = after(changed, undone(), undone());
    expect(back.workflow).toBe(start.workflow);
    expect(hasUnsavedChanges(back)).toBe(false);
    expect(back.future.map((entry) => entry.label)).toEqual(['Name b', 'Name a']);
    // Nothing is left to undo.
    expect(after(back, undone())).toBe(back);

    const again = after(back, redone(), redone());
    expect(again.workflow).toBe(changed.workflow);
    expect(again.past.map((entry) => entry.label)).toEqual(['Name a', 'Name b']);
  });

  it('forgets the undone changes after a new change', () => {
    const state = after(opened(), named('a'), undone(), named('b'));

    expect(state.future).toEqual([]);
    expect(state.past.map((entry) => entry.label)).toEqual(['Name b']);
  });

  it(`keeps the last ${String(HISTORY_LENGTH)} changes`, () => {
    const changes = Array.from({ length: HISTORY_LENGTH + 5 }, (_, index) => named(String(index)));

    const state = after(opened(), ...changes);

    expect(state.past).toHaveLength(HISTORY_LENGTH);
    expect(state.past[0]?.label).toBe('Name 5');
  });

  it('counts moves with the keys in a row as one change', () => {
    const move = (x: number, mergeKey?: string) =>
      itemsMoved({ places: { load: { x, y: 0 } }, label: 'Move load', mergeKey });

    const state = after(opened(), move(1, 'keys'), move(2, 'keys'), move(3, 'keys'));
    expect(state.past).toHaveLength(1);
    expect(state.workflow?.nodes[0]?.ui).toEqual({ x: 3, y: 0 });
    expect(after(state, undone()).workflow?.nodes[0]?.ui).toEqual({});

    // A drag, and a move after an undo, are changes of their own.
    expect(after(state, move(4)).past).toHaveLength(2);
    expect(after(state, move(4, 'keys'), undone(), move(5, 'keys')).past).toHaveLength(1);
  });

  it('keeps the view of the steps together with their places', () => {
    const show = (nodeView: 'compact' | 'detailed', x: number) =>
      viewChanged({ nodeView, places: { load: { x, y: 0 } }, label: `Show ${nodeView}` });
    const start = opened();
    const detailed = after(start, show('detailed', 10));
    expect(detailed.nodeView).toBe('detailed');

    const back = after(detailed, undone());
    expect([back.nodeView, back.workflow]).toEqual(['compact', start.workflow]);
    expect(after(back, redone()).nodeView).toBe('detailed');

    // Nothing changed in between, so everything goes back to its place.
    expect(after(detailed, show('compact', 5)).workflow).toBe(start.workflow);
    expect(after(detailed, named('a'), show('compact', 5)).workflow?.nodes[0]?.ui).toEqual({
      x: 5,
      y: 0,
    });
  });

  it('does not bring removed steps back when the view of an empty canvas changes', () => {
    const empty = workflowChanged({ workflow: { ...smallGraph(), nodes: [] }, label: 'Clear' });
    const show = (nodeView: 'compact' | 'detailed') =>
      viewChanged({ nodeView, places: {}, label: 'Show' });

    const state = after(opened(), empty, show('detailed'), show('compact'));

    expect(state.workflow?.nodes).toEqual([]);
  });

  it('does not count a move to the same place', () => {
    const state = after(opened(), itemsPlaced({ load: { x: 5, y: 6 } }));

    const next = after(state, itemsMoved({ places: { load: { x: 5, y: 6 } }, label: 'Move' }));

    expect(next.workflow).toBe(state.workflow);
    expect(next.past).toEqual([]);
  });

  it('does not count the first layout as a change of the user', () => {
    const state = after(opened(), itemsPlaced({ load: { x: 5, y: 6 }, gone: { x: 0, y: 0 } }));

    expect(state.workflow?.nodes.map((node) => node.ui)).toEqual([{ x: 5, y: 6 }, {}, {}]);
    expect(state.past).toEqual([]);
    expect(hasUnsavedChanges(state)).toBe(false);
  });

  it('starts a new workflow with no history and no saved view', () => {
    const state = after(opened(), named('a'), canvasLeft(VIEW));
    expect(state.canvasView).toEqual(VIEW);

    const next = after(
      state,
      workflowOpened({ workflow: smallGraph(), source: { kind: 'file', path: '/data/b.yaml' } }),
    );

    expect(next.canvasView).toBeNull();
    expect(next.past).toEqual([]);
    expect(next.openCount).toBe(state.openCount + 1);
    expect(hasUnsavedChanges(next)).toBe(false);
  });
});
