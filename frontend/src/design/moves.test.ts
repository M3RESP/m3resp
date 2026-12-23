import { describe, expect, it } from 'vitest';

import { capabilityMap, RULES, smallGraph } from '../test/workflow';
import { WorkflowDiagram } from './diagram';
import { moveByKey, settleMoves } from './moves';

/** load alone, and an open box with filter and breaths to the right of it. */
function build() {
  const graph = smallGraph();
  const diagram = new WorkflowDiagram(capabilityMap(), RULES);
  diagram.update(
    {
      ...graph,
      nodes: graph.nodes.map((step, index) => ({
        ...step,
        ui: { x: index * 400, y: 0, ...(step.id === 'load' ? {} : { group: '1' }) },
      })),
      ui: {
        groups: [{ id: '1', name: 'Clean', closed: false }],
        notes: [{ id: '1', text: '', x: 0, y: 300, width: 100, height: 50 }],
      },
    },
    'compact',
  );
  return diagram;
}

describe('settleMoves', () => {
  it('gives null when nothing moved', () => {
    expect(settleMoves(build(), 'compact')).toBeNull();
  });

  it('puts a step that lands in an open box into the box', () => {
    const diagram = build();
    diagram.nodes.get('load')?.setPosition(600, 0);

    expect(settleMoves(diagram, 'compact')).toEqual({
      places: { load: { x: 600, y: 0, group: '1' } },
      label: 'Move load into Clean',
    });
  });

  it('keeps the steps of a moved box together and beside other steps', () => {
    const diagram = build();
    diagram.nodes.get('filter')?.setPosition(50, 0);
    diagram.nodes.get('breaths')?.setPosition(450, 0);

    const settled = settleMoves(diagram, 'compact');

    expect(settled?.label).toBe('Move Clean');
    const { filter, breaths, load } = settled?.places ?? {};
    expect(load).toBeUndefined();
    expect(breaths?.x).toBe((filter?.x ?? 0) + 400);
    expect(breaths?.y).toBe(filter?.y);
    expect([filter?.x, filter?.y]).not.toEqual([50, 0]);
  });

  it('lets a note lie on a step', () => {
    const diagram = build();
    diagram.items.get('#note:1')?.setPosition(10.4, 5);
    expect(settleMoves(diagram, 'compact')).toEqual({
      places: { '#note:1': { x: 10, y: 5 } },
      label: 'Move 1 note',
    });
  });
});

describe('moveByKey', () => {
  function press(diagram: WorkflowDiagram, key: string, x: number) {
    const item = diagram.items.get(key);
    const moved = item && moveByKey(diagram, [item], { x, y: 0 }, 'compact');
    const place = moved?.places[key];
    if (place !== undefined) {
      item?.setPosition(place.x, place.y);
    }
    return moved;
  }

  it('moves a step by one distance on free canvas', () => {
    expect(press(build(), 'load', -8)).toEqual({
      places: { load: { x: -8, y: 0 } },
      label: 'Move load',
    });
  });

  it('goes over a step in the way, and never covers it', () => {
    const diagram = build();
    const before = diagram.nodes.get('breaths')?.getX() ?? 0;
    for (let count = 0; count < 30; count += 1) {
      press(diagram, 'filter', 32);
      const x = diagram.nodes.get('filter')?.getX() ?? 0;
      expect(Math.abs(x - before)).toBeGreaterThanOrEqual(132);
    }
    expect(diagram.nodes.get('filter')?.getX()).toBeGreaterThan(before);
  });

  it('puts a step that comes inside the frame of an open box into the box', () => {
    const diagram = build();
    const labels = Array.from({ length: 12 }, () => press(diagram, 'load', 32)?.label);
    expect(labels).toContain('Move load into Clean');
  });
});
