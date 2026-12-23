import { describe, expect, it } from 'vitest';

import { RULES, artifact, capabilityMap, smallGraph } from '../test/workflow';
import { countLinks, WorkflowDiagram } from './diagram';
import { BoxModel, compactDotPlace, StepLinkModel, type StepNodeModel } from './models';

function build(graph = smallGraph(), capabilities = capabilityMap()) {
  const diagram = new WorkflowDiagram(capabilities, RULES);
  diagram.update(graph, 'compact');
  return diagram;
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

describe('WorkflowDiagram', () => {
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

  it('counts the data links and the pairs of steps with shared data', () => {
    expect(countLinks(smallGraph())).toEqual({ data: 2, shared: 1 });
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

  it('end only at an input of another step with a type that fits', () => {
    const { nodes } = build();
    const rawEit = port(nodes.get('load'), 'out', 'raw_eit');
    const filteredEit = port(nodes.get('filter'), 'out', 'filtered_eit');

    expect(filteredEit.refusalReason(rawEit)).toMatch(/ends at an input/);
    expect(filteredEit.refusalReason(port(nodes.get('filter'), 'in', 'signal'))).toMatch(
      /its own output/,
    );
    // An input with a link takes another one in its place.
    expect(rawEit.refusalReason(port(nodes.get('breaths'), 'in', 'signal'))).toBeNull();
    expect(filteredEit.refusalReason(port(nodes.get('breaths'), 'in', 'breaths'))).toBe(
      'The output "filtered_eit" (eit_pixel_signal) does not fit the input "breaths" (breaths).',
    );
  });

  it('accept an output whose type the group input takes', () => {
    const graph = smallGraph();
    const again = graph.nodes.flatMap((step) =>
      step.id === 'breaths' ? [{ ...step, id: 'again', position: 3 }] : [],
    );
    const { nodes } = build({ ...graph, nodes: [...graph.nodes, ...again] });
    // breath_intervals (interval_data) of one breaths step to the breaths
    // input (group type breaths) of a second breaths step.
    expect(
      port(nodes.get('breaths'), 'out', 'breath_intervals').canLinkToPort(
        port(nodes.get('again'), 'in', 'breaths'),
      ),
    ).toBe(true);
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
    const { nodes } = build(graph, capabilities);

    const breathIntervals = port(nodes.get('breaths'), 'out', 'breath_intervals');
    expect(breathIntervals.refusalReason(port(nodes.get('load'), 'in', 'events'))).toMatch(
      /would make a loop/,
    );
  });
});

describe('WorkflowDiagram after a change', () => {
  it('keeps the steps and links that did not change', () => {
    const graph = smallGraph();
    const diagram = build(graph);
    const load = diagram.nodes.get('load');
    const filter = diagram.nodes.get('filter');
    filter?.setSelected(true);
    const kept = Object.values(port(filter, 'in', 'signal').getLinks())[0];

    diagram.update(
      {
        ...graph,
        nodes: graph.nodes.filter((step) => step.id !== 'breaths'),
        edges: graph.edges.filter((edge) => edge.target_node !== 'breaths'),
      },
      'compact',
    );

    expect([...diagram.nodes.keys()]).toEqual(['load', 'filter']);
    expect(diagram.nodes.get('load')).toBe(load);
    expect(diagram.nodes.get('filter')).toBe(filter);
    expect(filter?.isSelected()).toBe(true);
    expect(diagram.model.getLinks()).toHaveLength(1);
    expect(diagram.model.getLinks()[0]).toBe(kept);
    // The dot for shared data is gone from load, because no step shares data with it.
    expect(load?.portsOf('shared-out')).toEqual([]);

    diagram.update(graph, 'compact');
    expect(diagram.model.getNodes()).toHaveLength(3);
    expect(diagram.model.getLinks()).toHaveLength(3);
  });

  it('moves a step only when its place in the workflow changed', () => {
    const graph = smallGraph();
    graph.nodes = graph.nodes.map((step, index) => ({ ...step, ui: { x: index * 200, y: 0 } }));
    const diagram = build(graph);
    // The user drags two steps at this moment.
    diagram.nodes.get('load')?.setPosition(7, 8);
    diagram.nodes.get('filter')?.setPosition(9, 9);

    diagram.update(
      {
        ...graph,
        nodes: graph.nodes.map((step) =>
          step.id === 'filter' ? { ...step, ui: { x: 500, y: 60 } } : { ...step },
        ),
      },
      'compact',
    );

    expect(diagram.nodes.get('load')?.getPosition()).toMatchObject({ x: 7, y: 8 });
    expect(diagram.nodes.get('filter')?.getPosition()).toMatchObject({ x: 500, y: 60 });
  });

  it('puts a new link at the places of dots that are on the screen', () => {
    const graph = smallGraph();
    const without = {
      ...graph,
      edges: graph.edges.filter((edge) => edge.source_node !== 'filter'),
    };
    const diagram = build(without);
    const from = port(diagram.nodes.get('filter'), 'out', 'filtered_eit');
    from.setPosition(40, 50);
    from.width = 10;
    from.height = 10;
    from.reportedPosition = true;

    diagram.update(graph, 'compact');

    const [link] = Object.values(from.getLinks());
    expect(link?.getFirstPoint().getPosition()).toMatchObject({ x: 45, y: 55 });
  });

  it('follows a renamed step', () => {
    const graph = smallGraph();
    const diagram = build(graph);
    const rename = (id: string) => (id === 'filter' ? 'mdn' : id);

    diagram.update(
      {
        ...graph,
        nodes: graph.nodes.map((step) => ({ ...step, id: rename(step.id) })),
        edges: graph.edges.map((edge) => ({
          ...edge,
          source_node: rename(edge.source_node),
          target_node: rename(edge.target_node),
        })),
      },
      'compact',
    );

    expect([...diagram.nodes.keys()].sort()).toEqual(['breaths', 'load', 'mdn']);
    expect(diagram.model.getLinks()).toHaveLength(3);
  });
});

describe('boxes on the canvas', () => {
  function withBox(closed: boolean) {
    const graph = smallGraph();
    return {
      ...graph,
      nodes: graph.nodes.map((step, index) => ({
        ...step,
        ui: { x: index * 200, y: 0, ...(step.id === 'load' ? {} : { group: '1' }) },
      })),
      ui: { groups: [{ id: '1', name: 'Clean', closed, x: 180, y: -30 }] },
    };
  }

  it('shows a closed box in place of its steps, with one line for all links', () => {
    const diagram = build(withBox(true));

    expect(diagram.keys()).toEqual(['load', '#box:1']);
    expect([...diagram.nodes.keys()]).toEqual(['load']);
    expect(diagram.items.get('#box:1')).toBeInstanceOf(BoxModel);
    expect(diagram.itemLinks()).toEqual([{ source: 'load', target: '#box:1' }]);
    // All links of the workflow stay known, also those inside the box.
    expect(diagram.dataLinks).toHaveLength(2);
  });

  it('shows the steps in a frame after the box opens, and the frame follows them', () => {
    const diagram = build(withBox(true));

    diagram.update(withBox(false), 'compact');

    expect(diagram.keys()).toEqual(['load', 'filter', 'breaths']);
    const frame = diagram.frames.get('1');
    expect(frame?.steps.map((step) => step.key)).toEqual(['filter', 'breaths']);
    const width = frame?.area.width ?? 0;
    diagram.nodes.get('breaths')?.setPosition(600, 0);
    expect(frame?.area.width).toBe(width + 200);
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
