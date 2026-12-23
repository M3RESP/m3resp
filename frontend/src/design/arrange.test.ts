import { describe, expect, it } from 'vitest';

import { smallGraph } from '../test/workflow';
import {
  type ArrangeLink,
  arrangeSteps,
  type ArrangeStep,
  arrangeWorkflow,
  isArranged,
  placeMissing,
  resizeWorkflow,
} from './arrange';
import { withPlaces } from './picture';

const [EIT, EMG] = [0, 1];

function step(id: string, lane = EIT, height = 96): ArrangeStep {
  return { id, width: 132, height, lane };
}

function link(text: string): ArrangeLink {
  const [source = '', target = ''] = text.split(' > ');
  return { source, target };
}

function place(places: ReturnType<typeof arrangeSteps>, id: string) {
  const found = places.get(id);
  if (found === undefined) {
    throw new Error(`No place for ${id}`);
  }
  return found;
}

describe('arrangeSteps', () => {
  it('puts each step to the right of the steps that it gets data from', () => {
    const links = ['load > filter', 'filter > breaths', 'load > breaths', 'other > breaths'];

    const places = arrangeSteps(
      ['load', 'filter', 'breaths', 'other'].map((id) => step(id)),
      links.map(link),
    );

    for (const { source, target } of links.map(link)) {
      expect(place(places, source).x).toBeLessThan(place(places, target).x);
    }
    // A step without inputs stands in the column before the step that uses it.
    expect(place(places, 'other').x).toBe(place(places, 'filter').x);
  });

  it('gives each modality its own lane, and no step covers another one', () => {
    const steps = [
      step('eit.load'),
      ...['a', 'b', 'c', 'd'].map((id) => step(`eit.${id}`, EIT, 140)),
      step('emg.load', EMG),
      ...['a', 'b', 'c'].map((id) => step(`emg.${id}`, EMG)),
    ];
    const links = [
      ...['a', 'b', 'c', 'd'].map((id) => link(`eit.load > eit.${id}`)),
      ...['a', 'b', 'c'].map((id) => link(`emg.load > emg.${id}`)),
      link('eit.a > emg.c'),
    ];

    const places = arrangeSteps(steps, links);

    const lowestEit = Math.max(
      ...steps
        .filter(({ lane }) => lane === EIT)
        .map(({ id, height }) => place(places, id).y + height),
    );
    const highestEmg = Math.min(
      ...steps.filter(({ lane }) => lane === EMG).map(({ id }) => place(places, id).y),
    );
    expect(lowestEit).toBeLessThan(highestEmg);
    steps.forEach((a, index) => {
      for (const b of steps.slice(index + 1)) {
        const [first, second] = [place(places, a.id), place(places, b.id)];
        const apart =
          Math.abs(first.x - second.x) >= 132 ||
          first.y + a.height <= second.y ||
          second.y + b.height <= first.y;
        expect(apart, `${a.id} and ${b.id}`).toBe(true);
      }
    });
  });

  it('orders the steps of a column so that links do not cross', () => {
    const places = arrangeSteps(
      ['load', 'up', 'down', 'after_down', 'after_up'].map((id) => step(id)),
      ['load > up', 'load > down', 'down > after_down', 'up > after_up'].map(link),
    );

    const above = place(places, 'up').y < place(places, 'down').y;
    expect(place(places, 'after_up').y < place(places, 'after_down').y).toBe(above);
  });

  it('gives the same places each time, also without links or steps', () => {
    const steps = ['a', 'b', 'c'].map((id) => step(id));

    expect(arrangeSteps(steps, [])).toEqual(arrangeSteps(steps, []));
    expect(new Set([...arrangeSteps(steps, []).values()].map(({ x }) => x)).size).toBe(1);
    expect(arrangeSteps([], [])).toEqual(new Map());
  });
});

describe('arrangeWorkflow', () => {
  const small = () => ({ width: 132, height: 96 });
  const large = () => ({ width: 208, height: 140 });
  const lane = () => EIT;

  function boxed(closed: boolean) {
    const graph = smallGraph();
    return {
      ...graph,
      nodes: graph.nodes.map((node) =>
        node.id === 'load' ? node : { ...node, ui: { group: '1' } },
      ),
      ui: { groups: [{ id: '1', name: 'Clean', closed }] },
    };
  }

  it('places a closed box as one thing, and gives its hidden steps a place too', () => {
    const places = arrangeWorkflow(boxed(true), small, lane);

    expect(Object.keys(places).sort()).toEqual(['#box:1', 'breaths', 'filter', 'load']);
    expect(places['#box:1']?.x).toBeGreaterThan((places.load?.x ?? 0) + 132);
  });

  it('knows whether everything stands where Arrange puts it', () => {
    const graph = boxed(false);
    const arranged = withPlaces(graph, arrangeWorkflow(graph, small, lane));
    expect(isArranged(arranged, small, lane)).toBe(true);
    expect(isArranged(withPlaces(arranged, { load: { x: 1, y: 2 } }), small, lane)).toBe(false);
  });

  it('gives a place only to the steps and boxes that have none', () => {
    const graph = boxed(true);
    const all = arrangeWorkflow(graph, small, lane);
    expect(placeMissing(graph, small, lane)).toEqual(all);

    // Everything 500 px further down, and breaths and the box without a place.
    const down = (key: string) => ({ x: all[key]?.x ?? 0, y: (all[key]?.y ?? 0) + 500 });
    const partly = withPlaces(graph, { load: down('load'), filter: down('filter') });
    expect(placeMissing(partly, small, lane)).toEqual({
      breaths: down('breaths'),
      '#box:1': down('#box:1'),
    });
  });

  it('keeps the order of the steps when they get larger', () => {
    const graph = boxed(false);
    const arranged = withPlaces(graph, arrangeWorkflow(graph, small, lane));
    const places = resizeWorkflow(arranged, small, large);
    expect(places.filter?.x).toBeGreaterThanOrEqual((places.load?.x ?? 0) + 208);
    expect(places.breaths?.x).toBeGreaterThanOrEqual((places.filter?.x ?? 0) + 208);
  });
});
