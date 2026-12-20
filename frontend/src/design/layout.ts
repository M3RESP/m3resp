// Automatic layout of the canvas with ELK (elkjs): the steps stand in
// columns from left to right in the order of the data, and the links cross
// as little as possible.

export interface LayoutNode {
  id: string;
  width: number;
  height: number;
}

export interface LayoutLink {
  source: string;
  target: string;
}

/** Space between two steps of one column and between two columns, in px. */
const NODE_GAP = 28;
const COLUMN_GAP = 64;

/**
 * Find a place for each step.
 *
 * ELK is loaded the first time the canvas needs a layout, so the other tabs
 * do not wait for it.
 *
 * @returns The top-left corner of each step, by step id.
 */
export async function layoutSteps(
  nodes: LayoutNode[],
  links: LayoutLink[],
): Promise<Map<string, { x: number; y: number }>> {
  const { default: ELK } = await import('elkjs/lib/elk.bundled.js');
  const elk = new ELK();
  const result = await elk.layout({
    id: 'workflow',
    layoutOptions: {
      'elk.algorithm': 'layered',
      'elk.direction': 'RIGHT',
      'elk.edgeRouting': 'SPLINES',
      'elk.spacing.nodeNode': String(NODE_GAP),
      'elk.layered.spacing.nodeNodeBetweenLayers': String(COLUMN_GAP),
      'elk.layered.nodePlacement.strategy': 'BRANDES_KOEPF',
      'elk.layered.crossingMinimization.strategy': 'LAYER_SWEEP',
    },
    children: nodes.map((node) => ({ id: node.id, width: node.width, height: node.height })),
    edges: links.map((link, index) => ({
      id: `link-${String(index)}`,
      sources: [link.source],
      targets: [link.target],
    })),
  });
  const places = new Map<string, { x: number; y: number }>();
  for (const child of result.children ?? []) {
    places.set(child.id, { x: child.x ?? 0, y: child.y ?? 0 });
  }
  return places;
}
