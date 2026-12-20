import { describe, expect, it } from 'vitest';

import { RULES, artifact, capabilityMap, smallGraph } from '../test/workflow';
import { CanvasStore } from './canvasStore';
import { StepLinkModel, buildDiagram, compactDotPlace, type StepNodeModel } from './diagram';

function build(graph = smallGraph()) {
  const store = new CanvasStore();
  return { store, ...buildDiagram(graph, capabilityMap(), RULES, store) };
}

function portNames(node: StepNodeModel | undefined, side: 'in' | 'out') {
  return node?.portsOf(side).map((port) => port.artifactName);
}

function port(node: StepNodeModel | undefined, side: 'in' | 'out', name: string) {
  const found = node?.portsOf(side).find((each) => each.artifactName === name);
  if (found === undefined) {
    throw new Error(`No ${side} port "${name}".`);
  }
  return found;
}

describe('buildDiagram', () => {
  it('makes one node per step', () => {
    const { model, nodes } = build();
    expect(model.getNodes()).toHaveLength(3);
    expect([...nodes.keys()]).toEqual(['load', 'filter', 'breaths']);
    expect(nodes.get('filter')?.capability?.name).toBe('eit.mdn_filter');
  });

  it('shows public and linked data, and hides the session input', () => {
    const { nodes } = build();
    expect(portNames(nodes.get('load'), 'in')).toEqual([]);
    expect(portNames(nodes.get('load'), 'out')).toEqual(['raw_eit']);
    expect(portNames(nodes.get('filter'), 'in')).toEqual(['signal']);
    // filter_captures is not public and has no link.
    expect(portNames(nodes.get('filter'), 'out')).toEqual(['filtered_eit']);
    expect(portNames(nodes.get('breaths'), 'in')).toEqual(['signal', 'breaths']);
  });

  it('links the data and gives the link the colour of the output type', () => {
    const { model, nodes } = build();
    const dataLinks = model
      .getLinks()
      .filter((link) => link instanceof StepLinkModel && link.sharedData.length === 0);
    expect(dataLinks).toHaveLength(2);
    const filterIn = port(nodes.get('filter'), 'in', 'signal');
    const [link] = Object.values(filterIn.getLinks());
    expect(link?.getSourcePort()).toBe(port(nodes.get('load'), 'out', 'raw_eit'));
    expect((link as StepLinkModel).getOptions().color).toBe('var(--type-signal)');
  });

  it('merges the session data of two steps into one locked shared link', () => {
    const { model } = build();
    const shared = model
      .getLinks()
      .filter((link): link is StepLinkModel => link instanceof StepLinkModel)
      .filter((link) => link.sharedData.length > 0);
    expect(shared).toHaveLength(1);
    expect(shared[0]?.sharedData).toEqual(['session.raw.eit', 'session.signals']);
    expect(shared[0]?.isLocked()).toBe(true);
    expect(shared[0]?.getSourcePort().getName()).toBe('shared-out:shared');
    expect(shared[0]?.getTargetPort().getName()).toBe('shared-in:shared');
  });

  it('adds a port of type "any" for a link to data that the step does not list', () => {
    const graph = smallGraph();
    graph.edges.push({
      source_node: 'filter',
      source_handle: 'old_output',
      target_node: 'breaths',
      target_handle: 'breaths',
      context_key: 'old_output',
      kind: 'artifact',
    });
    const { nodes } = build(graph);
    expect(port(nodes.get('filter'), 'out', 'old_output').artifactType).toBe('any');
  });

  it('places the steps only when every step has a saved place', () => {
    expect(build().placed).toBe(false);

    const graph = smallGraph();
    graph.nodes.forEach((step, index) => {
      step.ui = { x: index * 200, y: 40 };
    });
    const { nodes, placed } = build(graph);
    expect(placed).toBe(true);
    expect(nodes.get('filter')?.getPosition()).toMatchObject({ x: 200, y: 40 });

    graph.nodes = graph.nodes.map((step) =>
      step.id === 'filter' ? { ...step, ui: { x: 'left' } } : step,
    );
    expect(build(graph).placed).toBe(false);
  });

  it('gives a card the height of its longest side', () => {
    const { nodes } = build();
    const breaths = nodes.get('breaths');
    expect(breaths?.size('compact')).toEqual({ width: 132, height: 96 });
    // Two inputs: head 48 + padding 14 + 2 rows of 18.
    expect(breaths?.size('detailed')).toEqual({ width: 208, height: 98 });
  });
});

describe('links drawn by the user', () => {
  it('start only at an output', () => {
    const { nodes } = build();
    expect(port(nodes.get('load'), 'out', 'raw_eit').createLinkModel()).toBeInstanceOf(
      StepLinkModel,
    );
    expect(port(nodes.get('filter'), 'in', 'signal').createLinkModel()).toBeNull();
  });

  it('end only at a free input of another step with a type that fits', () => {
    const { nodes, store } = build();
    const rawEit = port(nodes.get('load'), 'out', 'raw_eit');
    const filteredEit = port(nodes.get('filter'), 'out', 'filtered_eit');

    expect(filteredEit.canLinkToPort(rawEit)).toBe(false);
    expect(store.getSnapshot().message).toMatch(/ends at an input/);

    expect(filteredEit.canLinkToPort(port(nodes.get('filter'), 'in', 'signal'))).toBe(false);
    expect(store.getSnapshot().message).toMatch(/its own output/);

    expect(rawEit.canLinkToPort(port(nodes.get('breaths'), 'in', 'signal'))).toBe(false);
    expect(store.getSnapshot().message).toMatch(/"signal" already has a link/);

    expect(filteredEit.canLinkToPort(port(nodes.get('breaths'), 'in', 'breaths'))).toBe(false);
    expect(store.getSnapshot().message).toBe(
      'The output "filtered_eit" (eit_pixel_signal) does not fit the input "breaths" (breaths).',
    );
  });

  it('accept an output whose type the group input takes, and clear the message', () => {
    const { nodes, store } = build();
    // breath_intervals (interval_data) of one breaths step to the breaths
    // input (group type breaths) of a second breaths step.
    const second = build().nodes.get('breaths');
    store.setMessage('An earlier refusal.');
    expect(
      port(nodes.get('breaths'), 'out', 'breath_intervals').canLinkToPort(
        port(second, 'in', 'breaths'),
      ),
    ).toBe(true);
    expect(store.getSnapshot().message).toBeNull();
  });
  it('refuse a link that makes a loop', () => {
    const graph = smallGraph();
    // A second input on load that takes interval_data, so only the loop
    // stops a link from breaths back to load.
    const capabilities = capabilityMap();
    const load = capabilities.get('eit.load');
    if (load === undefined) {
      throw new Error('No eit.load in the test steps.');
    }
    capabilities.set('eit.load', {
      ...load,
      input_artifacts: [...load.input_artifacts, artifact('events', 'interval_data')],
    });
    const store = new CanvasStore();
    const { nodes } = buildDiagram(graph, capabilities, RULES, store);

    const breathIntervals = port(nodes.get('breaths'), 'out', 'breath_intervals');
    expect(breathIntervals.canLinkToPort(port(nodes.get('load'), 'in', 'events'))).toBe(false);
    expect(store.getSnapshot().message).toMatch(/would make a loop/);
  });
});

describe('compactDotPlace', () => {
  it('puts one dot at the middle of its side of the circle', () => {
    expect(compactDotPlace('in', 0, 1)).toEqual({ x: 35, y: 30 });
    expect(compactDotPlace('out', 0, 1)).toEqual({ x: 97, y: 30 });
  });

  it('spreads more dots evenly above and below the middle', () => {
    const top = compactDotPlace('in', 0, 3);
    const middle = compactDotPlace('in', 1, 3);
    const bottom = compactDotPlace('in', 2, 3);
    expect(middle).toEqual({ x: 35, y: 30 });
    expect(top.y).toBeCloseTo(60 - bottom.y, 9);
    expect(top.x).toBeCloseTo(bottom.x, 9);
  });
});
