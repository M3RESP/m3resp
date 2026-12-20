import { describe, expect, it } from 'vitest';

import { smallGraph } from '../test/workflow';
import { withCopies } from './speedTest';

describe('withCopies', () => {
  it('adds copies of the steps up to the total', () => {
    const graph = smallGraph();
    graph.nodes = graph.nodes.map((step) => ({ ...step, ui: { x: 10, y: 10 } }));
    const large = withCopies(graph, 8);
    expect(large.nodes.map((step) => step.id)).toEqual([
      'load',
      'filter',
      'breaths',
      'load_copy1',
      'filter_copy1',
      'breaths_copy1',
      'load_copy2',
      'filter_copy2',
    ]);
    expect(large.nodes.map((step) => step.position)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(large.nodes.every((step) => Object.keys(step.ui).length === 0)).toBe(true);
  });

  it('copies a link only when both of its steps have a copy', () => {
    const large = withCopies(smallGraph(), 8);
    const links = large.edges.map((edge) => `${edge.source_node}>${edge.target_node}`);
    // 4 links of the graph, 4 in round 1, and load_copy2 > filter_copy2 in round 2.
    expect(links).toHaveLength(9);
    expect(links).toContain('load_copy1>filter_copy1');
    expect(links).toContain('load_copy2>filter_copy2');
    expect(links).not.toContain('filter_copy2>breaths_copy2');
  });

  it('keeps a graph that already has the total', () => {
    const graph = smallGraph();
    expect(withCopies(graph, 3).nodes).toHaveLength(3);
    expect(withCopies(graph, 3).edges).toEqual(graph.edges);
  });
});
