// The canvas model of a workflow graph: one node per step, one port per input
// and output, and one link per data link of the graph.
//
// A step input is a hollow dot on the left of the node, an output a solid dot
// on the right. The colour of a dot is the colour family of its data type.
// Steps that share data through the session also get a "shared" dot at their
// centre, linked with a thin grey line.

import {
  DiagramModel,
  type LinkModel,
  NodeModel,
  PortModel,
  PortModelAlignment,
} from '@projectstorm/react-diagrams-core';
import { DefaultLinkModel } from '@projectstorm/react-diagrams-defaults';

import type {
  ArtifactTypeRules,
  GraphNodeView,
  StepArtifactView,
  StepCapability,
  WorkflowGraphView,
} from '../api/generated';
import { typeColor, typeFits } from './artifactTypes';
import type { CanvasStore } from './canvasStore';

export type PortSide = 'in' | 'out' | 'shared-in' | 'shared-out';

/** Sizes of a node in px, also used by the automatic layout. */
export const NODE_SIZE = {
  compactWidth: 132,
  compactCircle: 60,
  compactHeight: 96,
  cardWidth: 208,
  cardHead: 48,
  cardRow: 18,
  cardPadding: 14,
} as const;

const SESSION_TYPE = 'm3session';

/** Angle in degrees between two dots of one side, and of all dots of a side. */
const DOT_STEP = 26;
const DOT_SPREAD = 76;

/** Place of dot `index` of `count` on one side of the circle, in px from the node corner. */
export function compactDotPlace(
  side: 'in' | 'out',
  index: number,
  count: number,
): { x: number; y: number } {
  const step = count > 1 ? Math.min(DOT_STEP, DOT_SPREAD / (count - 1)) : 0;
  const angle = ((index - (count - 1) / 2) * step * Math.PI) / 180;
  const radius = NODE_SIZE.compactCircle / 2 + 1;
  const dx = Math.cos(angle) * radius;
  return {
    x: NODE_SIZE.compactWidth / 2 + (side === 'out' ? dx : -dx),
    y: NODE_SIZE.compactCircle / 2 + Math.sin(angle) * radius,
  };
}

/**
 * The input at the end of a link, or null while the user still drags it.
 * The library types state that a link always has an end.
 */
export function linkEnd(link: LinkModel): PortModel | null {
  const end: PortModel | null = link.getTargetPort();
  return end;
}

/** True when data flows from step `from` to step `to` through the links. */
function reaches(from: NodeModel, to: NodeModel): boolean {
  const seen = new Set<NodeModel>();
  const next = [from];
  for (let node = next.pop(); node !== undefined; node = next.pop()) {
    if (node === to) {
      return true;
    }
    if (seen.has(node)) {
      continue;
    }
    seen.add(node);
    for (const port of Object.values(node.getPorts())) {
      for (const link of Object.values(port.getLinks())) {
        const target = linkEnd(link);
        if (link.getSourcePort() === port && target !== null) {
          next.push(target.getNode());
        }
      }
    }
  }
  return false;
}

export class StepPortModel extends PortModel {
  /** Name of the input or output in the step; the port name adds the side. */
  readonly artifactName: string;
  readonly side: PortSide;
  readonly artifactType: string;
  readonly description: string;
  private readonly rules: ArtifactTypeRules;
  private readonly store: CanvasStore;

  constructor(options: {
    name: string;
    side: PortSide;
    artifactType: string;
    description: string;
    rules: ArtifactTypeRules;
    store: CanvasStore;
  }) {
    super({
      type: 'step-port',
      name: `${options.side}:${options.name}`,
      alignment: options.side === 'in' ? PortModelAlignment.LEFT : PortModelAlignment.RIGHT,
      locked: options.side === 'shared-in' || options.side === 'shared-out',
    });
    this.artifactName = options.name;
    this.side = options.side;
    this.artifactType = options.artifactType;
    this.description = options.description;
    this.rules = options.rules;
    this.store = options.store;
  }

  /** A new link starts only at an output. */
  createLinkModel() {
    return this.side === 'out' ? new StepLinkModel(typeColor(this.artifactType)) : null;
  }

  /**
   * True when a link from this output may end at `port`. When it may not,
   * the canvas shows the reason.
   */
  canLinkToPort(port: PortModel): boolean {
    const reason = this.refusalReason(port);
    this.store.setMessage(reason);
    return reason === null;
  }

  /** Why a link from this output cannot end at `port`, or null when it can. */
  refusalReason(port: PortModel): string | null {
    if (!(port instanceof StepPortModel) || port.side !== 'in') {
      return 'A link ends at an input: a hollow dot on the left of a step.';
    }
    if (port.getNode() === this.getNode()) {
      return 'A step cannot take its own output.';
    }
    if (Object.keys(port.getLinks()).length > 0) {
      return `The input "${port.artifactName}" already has a link. Remove that link first.`;
    }
    if (reaches(port.getNode(), this.getNode())) {
      return 'This link would make a loop: the step already uses data of that step.';
    }
    if (!typeFits(this.artifactType, port.artifactType, this.rules)) {
      return `The output "${this.artifactName}" (${this.artifactType}) does not fit the input "${port.artifactName}" (${port.artifactType}).`;
    }
    return null;
  }
}

export class StepLinkModel extends DefaultLinkModel {
  /** Names of the session data of a shared link; empty for a data link. */
  readonly sharedData: string[];

  constructor(color: string, sharedData: string[] = []) {
    super({
      type: 'step-link',
      color,
      selectedColor: 'var(--select)',
      width: sharedData.length > 0 ? 1.5 : 2,
      curvyness: 60,
    });
    this.sharedData = sharedData;
  }
}

export class StepNodeModel extends NodeModel {
  readonly step: GraphNodeView;
  readonly capability: StepCapability | undefined;

  constructor(step: GraphNodeView, capability: StepCapability | undefined) {
    super({ type: 'step-node' });
    this.step = step;
    this.capability = capability;
  }

  /** The ports of one side, in their order on the node. */
  portsOf(side: PortSide): StepPortModel[] {
    return Object.values(this.getPorts()).filter(
      (port): port is StepPortModel => port instanceof StepPortModel && port.side === side,
    );
  }

  /** Width and height of the node in one view. */
  size(view: NodeView): { width: number; height: number } {
    if (view === 'compact') {
      return { width: NODE_SIZE.compactWidth, height: NODE_SIZE.compactHeight };
    }
    const rows = Math.max(this.portsOf('in').length, this.portsOf('out').length, 1);
    return {
      width: NODE_SIZE.cardWidth,
      height: NODE_SIZE.cardHead + NODE_SIZE.cardPadding + rows * NODE_SIZE.cardRow,
    };
  }
}

export type NodeView = 'compact' | 'detailed';

export interface BuiltDiagram {
  model: DiagramModel;
  /** The nodes by step id. */
  nodes: Map<string, StepNodeModel>;
  /** True when every step has a place on the canvas saved in the graph. */
  placed: boolean;
}

/** The ports to show: no session input, and only results or linked data. */
function shownArtifacts(artifacts: StepArtifactView[], linked: Set<string>): StepArtifactView[] {
  return artifacts.filter(
    (artifact) =>
      artifact.artifact_type !== SESSION_TYPE && (artifact.public || linked.has(artifact.name)),
  );
}

function savedPlace(step: GraphNodeView): { x: number; y: number } | null {
  const { x, y } = step.ui;
  return typeof x === 'number' && typeof y === 'number' ? { x, y } : null;
}

/**
 * Make the canvas model of a workflow graph.
 *
 * @param graph The graph from the service.
 * @param capabilities The steps of the engine, by name.
 * @param rules The rules of which output types fit which input types.
 * @param store Where a port writes why it refuses a link.
 */
export function buildDiagram(
  graph: WorkflowGraphView,
  capabilities: ReadonlyMap<string, StepCapability>,
  rules: ArtifactTypeRules,
  store: CanvasStore,
): BuiltDiagram {
  const model = new DiagramModel();
  const nodes = new Map<string, StepNodeModel>();
  const linkedInputs = new Map<string, Set<string>>();
  const linkedOutputs = new Map<string, Set<string>>();
  for (const edge of graph.edges) {
    if (edge.kind !== 'artifact') {
      continue;
    }
    const inputs = linkedInputs.get(edge.target_node) ?? new Set<string>();
    inputs.add(edge.target_handle);
    linkedInputs.set(edge.target_node, inputs);
    const outputs = linkedOutputs.get(edge.source_node) ?? new Set<string>();
    outputs.add(edge.source_handle);
    linkedOutputs.set(edge.source_node, outputs);
  }

  const addPort = (node: StepNodeModel, side: PortSide, artifact: StepArtifactView) => {
    const port = new StepPortModel({
      name: artifact.name,
      side,
      artifactType: artifact.artifact_type,
      description: artifact.description,
      rules,
      store,
    });
    node.addPort(port);
    return port;
  };

  let placed = graph.nodes.length > 0;
  for (const step of graph.nodes) {
    const capability = capabilities.get(step.operation_id);
    const node = new StepNodeModel(step, capability);
    const inputs = linkedInputs.get(step.id) ?? new Set<string>();
    const outputs = linkedOutputs.get(step.id) ?? new Set<string>();
    for (const artifact of shownArtifacts(capability?.input_artifacts ?? [], inputs)) {
      addPort(node, 'in', artifact);
    }
    for (const artifact of shownArtifacts(capability?.output_artifacts ?? [], outputs)) {
      addPort(node, 'out', artifact);
    }
    const place = savedPlace(step);
    if (place === null) {
      placed = false;
    } else {
      node.setPosition(place.x, place.y);
    }
    nodes.set(step.id, node);
    model.addNode(node);
  }

  const portOf = (node: StepNodeModel, side: PortSide, name: string): StepPortModel => {
    const found = node.portsOf(side).find((port) => port.artifactName === name);
    return (
      found ??
      addPort(node, side, {
        name,
        artifact_type: rules.any_type,
        description: '',
        required: false,
        default_context_key: null,
        unit: null,
        axes: null,
        shape_hint: null,
        public: false,
        compatibility_only: false,
      })
    );
  };

  const sharedLinks = new Map<string, StepLinkModel>();
  for (const edge of graph.edges) {
    const source = nodes.get(edge.source_node);
    const target = nodes.get(edge.target_node);
    if (source === undefined || target === undefined) {
      continue;
    }
    if (edge.kind === 'artifact') {
      const from = portOf(source, 'out', edge.source_handle);
      const to = portOf(target, 'in', edge.target_handle);
      const link = new StepLinkModel(typeColor(from.artifactType));
      link.setSourcePort(from);
      link.setTargetPort(to);
      model.addLink(link);
    } else if (edge.kind === 'session') {
      const key = `${edge.source_node}\u0000${edge.target_node}`;
      const existing = sharedLinks.get(key);
      if (existing !== undefined) {
        existing.sharedData.push(edge.context_key);
        continue;
      }
      const link = new StepLinkModel('var(--generic)', [edge.context_key]);
      link.setSourcePort(portOf(source, 'shared-out', 'shared'));
      link.setTargetPort(portOf(target, 'shared-in', 'shared'));
      link.setLocked(true);
      sharedLinks.set(key, link);
      model.addLink(link);
    }
  }
  return { model, nodes, placed };
}
