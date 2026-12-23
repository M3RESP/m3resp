import { describe, expect, it } from 'vitest';

import type { WorkflowGraphView } from '../api/generated';
import { smallGraph } from '../test/workflow';
import {
  freeId,
  pack,
  placeForNew,
  readBoxes,
  readNotes,
  savedPlace,
  setClosed,
  takeOut,
  unpack,
  withNotes,
  withPlaces,
  withText,
} from './picture';

const sizeOf = () => ({ width: 132, height: 96 });

/** The three steps in one row, 200 px apart. */
function row(ui: WorkflowGraphView['ui'] = {}): WorkflowGraphView {
  const graph = smallGraph();
  return {
    ...graph,
    ui,
    nodes: graph.nodes.map((step, index) => ({ ...step, ui: { x: index * 200, y: 0 } })),
  };
}

function placeOf(graph: WorkflowGraphView, id: string) {
  const step = graph.nodes.find((each) => each.id === id);
  return step === undefined ? undefined : savedPlace(step);
}

const NOTE = { id: '1', text: 'Check this', x: 0, y: 200, width: 180, height: 80 };

describe('notes', () => {
  it('keeps the entries that cannot be read', () => {
    const graph = row({ notes: [{ id: 'old', body: 'other program' }, NOTE] });
    expect(readNotes(graph)).toEqual([NOTE]);

    const next = withNotes(graph, () => []);
    expect(next.ui.notes).toEqual([{ id: 'old', body: 'other program' }]);
  });

  it('changes the text only when it differs', () => {
    const graph = row({ notes: [NOTE] });
    expect(withText(graph, '#note:1', NOTE.text)).toBe(graph);
    expect(readNotes(withText(graph, '#note:1', 'Done'))[0]?.text).toBe('Done');
  });

  it('gives a new entry an id that is free', () => {
    expect(freeId([])).toBe('1');
    expect(freeId([{ id: '2' }])).toBe('3');
  });
});

describe('withPlaces', () => {
  it('gives the same workflow back when nothing moved', () => {
    const graph = row({ notes: [NOTE] });
    expect(withPlaces(graph, { load: { x: 0, y: 0 }, '#note:1': { x: 0, y: 200 } })).toBe(graph);
  });

  it('moves an arrow with both ends, and the steps in a closed box with the box', () => {
    const graph = pack(
      row({ arrows: [{ id: '1', x1: 10, y1: 300, x2: 0, y2: 340 }] }),
      ['filter', 'breaths'],
      'b',
      'Clean',
      sizeOf,
    );
    const [box] = readBoxes(graph);
    const before = placeOf(graph, 'filter');

    const next = withPlaces(graph, {
      '#arrow:1': { x: 5, y: 310 },
      '#box:b': { x: (box?.x ?? 0) + 30, y: (box?.y ?? 0) + 40 },
    });

    expect(next.ui.arrows).toEqual([{ id: '1', x1: 15, y1: 310, x2: 5, y2: 350 }]);
    expect(placeOf(next, 'filter')).toEqual({ x: (before?.x ?? 0) + 30, y: (before?.y ?? 0) + 40 });
  });
});

describe('boxes', () => {
  it('packs steps, and changes no step apart from its picture', () => {
    const graph = row();
    const packed = pack(graph, ['load', 'filter'], '1', 'Read', sizeOf);

    expect(readBoxes(packed)).toMatchObject([{ id: '1', name: 'Read', closed: true }]);
    expect(packed.nodes.map((step) => step.ui.group)).toEqual(['1', '1', undefined]);
    const plain = (each: WorkflowGraphView) => each.nodes.map((step) => ({ ...step, ui: {} }));
    expect(plain(packed)).toEqual(plain(graph));
    expect(packed.edges).toEqual(graph.edges);
  });

  it('makes space when a box opens, and takes it back when it closes', () => {
    const packed = pack(row(), ['load', 'filter'], '1', 'Read', sizeOf);
    const closedAt = placeOf(packed, 'breaths');

    const opened = setClosed(packed, '1', false, sizeOf);
    // The steps in the frame keep their distance, and breaths is right of them.
    expect((placeOf(opened, 'filter')?.x ?? 0) - (placeOf(opened, 'load')?.x ?? 0)).toBe(200);
    expect(placeOf(opened, 'breaths')?.x).toBeGreaterThan(
      (placeOf(opened, 'filter')?.x ?? 0) + 132,
    );

    expect(placeOf(setClosed(opened, '1', true, sizeOf), 'breaths')).toEqual(closedAt);
  });

  it('goes away without its steps, and gives a step back', () => {
    const packed = pack(row(), ['load', 'filter'], '1', 'Read', sizeOf);

    const free = unpack(packed, '1', sizeOf);
    expect(readBoxes(free)).toEqual([]);
    expect(free.nodes).toHaveLength(3);
    expect(free.nodes.some((step) => 'group' in step.ui)).toBe(false);

    const out = takeOut(setClosed(packed, '1', false, sizeOf), 'load', sizeOf);
    expect(out.nodes.map((step) => step.ui.group)).toEqual([undefined, '1', undefined]);
  });

  it('takes a new step in when it lands inside the frame', () => {
    const opened = setClosed(
      pack(row(), ['load', 'filter'], '1', 'Read', sizeOf),
      '1',
      false,
      sizeOf,
    );
    const at = placeOf(opened, 'load') ?? { x: 0, y: 0 };

    expect(placeForNew(opened, { ...at, ...sizeOf() }, sizeOf).group).toBe('1');
    expect(placeForNew(opened, { x: at.x, y: 900, ...sizeOf() }, sizeOf)).toEqual({
      x: at.x,
      y: 900,
    });
  });
});
