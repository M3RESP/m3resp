import { describe, expect, it } from 'vitest';

import type { WorkflowGraphView } from '../api/generated';
import { smallGraph } from '../test/workflow';
import {
  BOX_SIZE,
  frameAround,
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
import { overlaps } from './placement';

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
    expect(freeId(row(), 'notes')).toBe('1');
    expect(freeId(row({ notes: [{ id: '2' }] }), 'notes')).toBe('3');
  });

  it('gives a new box an id that no entry and no step has', () => {
    const graph = row({ groups: [{ id: 2, title: 'other program' }] });
    const [load, ...others] = graph.nodes;
    const nodes = [{ ...load, ui: { group: '3' } } as (typeof graph.nodes)[number], ...others];
    expect(freeId({ ...graph, nodes }, 'groups')).toBe('4');
  });

  it('shows the first of two notes with the same id and keeps the other one', () => {
    const second = { ...NOTE, text: 'Second' };
    const graph = row({ notes: [NOTE, second] });
    expect(readNotes(graph)).toEqual([NOTE]);
    expect(withText(graph, '#note:1', 'Done').ui.notes).toEqual([
      second,
      { ...NOTE, text: 'Done' },
    ]);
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

  it('gives the old places back in any order of opening and closing', () => {
    const graph = row();
    const nodes = ['a', 'b', 'c', 'd', 'e', 'f'].flatMap((id, index) =>
      graph.nodes.slice(0, 1).map((step) => ({
        ...step,
        id,
        position: index,
        // Two boxes above each other, the lower one further right, and two free steps.
        ui:
          [
            { x: 0, y: 0, group: '1' },
            { x: 300, y: 0, group: '1' },
            { x: 100, y: 100, group: '2' },
            { x: 100, y: 400, group: '2' },
            { x: 320, y: 110 },
            { x: 210, y: 220 },
          ][index] ?? {},
      })),
    );
    const start = {
      ...graph,
      nodes,
      ui: {
        groups: [
          { id: '1', name: 'A', closed: true, x: 0, y: 0 },
          { id: '2', name: 'B', closed: true, x: 100, y: 100 },
        ],
      },
    };
    const places = (each: WorkflowGraphView) => [
      readBoxes(each).map(({ x, y }) => ({ x, y })),
      placeOf(each, 'e'),
      placeOf(each, 'f'),
    ];
    const both = setClosed(setClosed(start, '1', false, sizeOf), '2', false, sizeOf);

    for (const order of [
      ['1', '2'],
      ['2', '1'],
    ]) {
      const closed = order.reduce((each, id) => setClosed(each, id, true, sizeOf), both);
      expect(places(closed)).toEqual(places(start));
    }
  });

  it('leaves a moved step where it is, and covers nothing, when the box closes', () => {
    const packed = pack(row(), ['load', 'filter'], '1', 'Read', sizeOf);
    const opened = setClosed(packed, '1', false, sizeOf);
    const moved = withPlaces(opened, { breaths: { x: 900, y: 40 } });

    expect(placeOf(setClosed(moved, '1', true, sizeOf), 'breaths')).toEqual({ x: 900, y: 40 });
  });

  it('leaves the other steps where they are when it packs steps around them', () => {
    const graph = row();
    const packed = pack(graph, ['load', 'breaths'], '1', 'Ends', sizeOf);
    expect(placeOf(packed, 'filter')).toEqual(placeOf(graph, 'filter'));

    // The box stands clear of the step between.
    const [box] = readBoxes(packed);
    const [x, y] = [box?.x ?? 0, box?.y ?? 0];
    expect(x + 200 <= 200 || x >= 332 || y + 76 <= 0 || y >= 96).toBe(true);
  });

  it('stands clear of an open box that some of its steps come from', () => {
    const all = pack(row(), ['load', 'filter', 'breaths'], '1', 'All', sizeOf);
    const opened = setClosed(all, '1', false, sizeOf);

    const packed = pack(opened, ['load', 'breaths'], '2', 'Ends', sizeOf);

    const box = readBoxes(packed).find(({ id }) => id === '2');
    const left = placeOf(packed, 'filter');
    const frame = frameAround([{ x: left?.x ?? 0, y: left?.y ?? 0, ...sizeOf() }]);
    expect(overlaps({ x: box?.x ?? 0, y: box?.y ?? 0, ...BOX_SIZE }, frame)).toBe(false);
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
