// A large workflow for the speed test of the canvas: the steps of a graph
// and copies of them.

import type { WorkflowGraphView } from '../api/generated';

/** Number of steps of the speed test. */
export const SPEED_TEST_STEPS = 75;

/**
 * The graph with copies of its steps and their links added, up to `total`
 * steps. The copies have no saved place, so the canvas arranges all steps.
 */
export function withCopies(graph: WorkflowGraphView, total: number): WorkflowGraphView {
  const nodes = graph.nodes.map((node) => ({ ...node, ui: {} }));
  const copies = new Map<string, string>();
  for (let index = 0; nodes.length < total && graph.nodes.length > 0; index += 1) {
    const original = graph.nodes[index % graph.nodes.length];
    if (original === undefined) {
      break;
    }
    const round = Math.floor(index / graph.nodes.length) + 1;
    const id = `${original.id}_copy${String(round)}`;
    copies.set(`${String(round)}:${original.id}`, id);
    nodes.push({ ...original, id, position: nodes.length, ui: {} });
  }
  const edges = [...graph.edges];
  for (const edge of graph.edges) {
    for (let round = 1; ; round += 1) {
      const source = copies.get(`${String(round)}:${edge.source_node}`);
      const target = copies.get(`${String(round)}:${edge.target_node}`);
      if (source === undefined && target === undefined) {
        break;
      }
      if (source !== undefined && target !== undefined) {
        edges.push({ ...edge, source_node: source, target_node: target });
      }
    }
  }
  return { ...graph, nodes, edges };
}
