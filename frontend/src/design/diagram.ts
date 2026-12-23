// The canvas model of a workflow: one node per step, note, arrow and closed
// box, a frame per open box, and the links between them. After a change of
// the workflow, the model takes over the differences only, so the other
// things keep their selection, their focus and their place on the screen.
//
// The steps in a closed box are not in the model. Their links to other steps
// go to the box, one line for all links between two things.

import type { LayerModel } from '@projectstorm/react-canvas-core';
import { DiagramModel, NodeLayerModel, type PortModel } from '@projectstorm/react-diagrams-core';

import type {
  ArtifactTypeRules,
  GraphNodeView,
  StepCapability,
  WorkflowGraphView,
} from '../api/generated';
import { typeColor } from './artifactTypes';
import {
  ArrowModel,
  BoxModel,
  type DataLink,
  FrameModel,
  ItemModel,
  NoteModel,
  type NodeView,
  type PortContext,
  type PortSide,
  SESSION_TYPE,
  StepLinkModel,
  StepNodeModel,
  StepPortModel,
} from './models';
import { modalityOf, MODALITIES } from './palette';
import {
  boxesWithSteps,
  itemKey,
  readArrows,
  readNotes,
  savedPlace,
  type StepBox,
} from './picture';

interface PortSpec {
  side: PortSide;
  name: string;
  artifactType: string;
  description: string;
}

/** One end of a line: a dot of a step or of a closed box. */
interface LinkEnd {
  item: string;
  port: string;
}

/** One line to draw. It stands for data links, or for shared session data. */
interface LinkSpec {
  from: LinkEnd;
  to: LinkEnd;
  data: DataLink[];
  sharedData: string[];
}

const SHARED = 'shared';

/**
 * The lines to draw, by a key that stays the same after a change.
 *
 * @param links The data links of the workflow.
 * @param boxOf The key of the closed box that a step is in, or null.
 */
function linkSpecs(
  graph: WorkflowGraphView,
  links: readonly DataLink[],
  boxOf: (step: string) => string | null = () => null,
): Map<string, LinkSpec> {
  const specs = new Map<string, LinkSpec>();
  const add = (kind: string, from: LinkEnd, to: LinkEnd): LinkSpec | null => {
    if (from.item === to.item) {
      return null;
    }
    const key = JSON.stringify([kind, from.item, from.port, to.item, to.port]);
    const spec = specs.get(key) ?? { from, to, data: [], sharedData: [] };
    specs.set(key, spec);
    return spec;
  };
  const end = (step: string, side: 'in' | 'out', port: string): LinkEnd => {
    const box = boxOf(step);
    return box === null ? { item: step, port } : { item: box, port: side };
  };

  const linked = new Set<string>();
  for (const link of links) {
    const from = end(link.source, 'out', `out:${link.output}`);
    const to = end(link.target, 'in', `in:${link.input}`);
    add('data', from, to)?.data.push(link);
    linked.add(JSON.stringify([from.item, to.item]));
  }
  const steps = new Set(graph.nodes.map((step) => step.id));
  for (const edge of graph.edges) {
    if (edge.kind === 'session' && steps.has(edge.source_node) && steps.has(edge.target_node)) {
      const from = end(edge.source_node, 'out', `shared-out:${SHARED}`);
      const to = end(edge.target_node, 'in', `shared-in:${SHARED}`);
      // At a closed box, a data link already shows that the two belong together.
      const atBox = boxOf(edge.source_node) !== null || boxOf(edge.target_node) !== null;
      if (!atBox || !linked.has(JSON.stringify([from.item, to.item]))) {
        add('shared', from, to)?.sharedData.push(edge.context_key);
      }
    }
  }
  return specs;
}

/** The number of data links, and of pairs of steps that share session data. */
export function countLinks(graph: WorkflowGraphView): { data: number; shared: number } {
  const steps = new Set(graph.nodes.map((step) => step.id));
  const edges = graph.edges.filter(
    (edge) => steps.has(edge.source_node) && steps.has(edge.target_node),
  );
  const pairs = edges
    .filter((edge) => edge.kind === 'session')
    .map((edge) => JSON.stringify([edge.source_node, edge.target_node]));
  return {
    data: edges.filter((edge) => edge.kind === 'artifact').length,
    shared: new Set(pairs).size,
  };
}

/** The canvas model of the open workflow. */
export class WorkflowDiagram {
  readonly model = new DiagramModel();
  /** The steps on the canvas by id, without the steps in closed boxes. */
  readonly nodes = new Map<string, StepNodeModel>();
  /** The steps, closed boxes, notes and arrows on the canvas, by key. */
  readonly items = new Map<string, ItemModel>();
  /** The frames of the open boxes, by the id of the box. */
  readonly frames = new Map<string, FrameModel>();
  private readonly capabilities: ReadonlyMap<string, StepCapability>;
  private readonly links = new Map<string, StepLinkModel>();
  private readonly rules: ArtifactTypeRules;
  private readonly context: PortContext;
  /** The layer behind the links, for frames, notes and arrows. */
  private readonly below = new NodeLayerModel();
  private readonly top: NodeLayerModel;
  private view: NodeView = 'compact';
  /** All boxes with steps, open and closed. */
  boxes: StepBox[] = [];
  /** True when every step and every closed box of the workflow has a saved place. */
  placed = true;
  private steps: GraphNodeView[] = [];

  /**
   * @param capabilities The steps of the engine, by name.
   * @param rules The rules of which output types fit which input types.
   */
  constructor(capabilities: ReadonlyMap<string, StepCapability>, rules: ArtifactTypeRules) {
    this.capabilities = capabilities;
    this.rules = rules;
    this.context = { rules, links: [] };
    this.top = this.model.getActiveNodeLayer();
    // The library types make no difference between kinds of layers here.
    const below = this.below as unknown as LayerModel;
    this.model.addLayer(below);
    // The canvas draws the layers in the order of this list.
    const layers = this.model.getLayers();
    layers.unshift(...layers.splice(layers.indexOf(below), 1));
  }

  /** The data links of the workflow, also those inside a closed box. */
  get dataLinks(): readonly DataLink[] {
    return this.context.links;
  }

  /** The lines between the things on the canvas, by key. */
  itemLinks(): { source: string; target: string }[] {
    const lines = [...this.links.values()].filter((link) => link.data.length > 0);
    return lines.flatMap((link) => {
      const source = link.getSourcePort().getNode();
      const target = link.getTargetPort().getNode();
      return source instanceof ItemModel && target instanceof ItemModel
        ? [{ source: source.key, target: target.key }]
        : [];
    });
  }

  /** The ids of the steps in a box. */
  stepsInBox(box: string): string[] {
    return this.steps.filter((step) => step.ui.group === box).map((step) => step.id);
  }

  /** The keys of all things: steps and closed boxes in the order of the run, then the others. */
  keys(): string[] {
    const order = (item: ItemModel): number => {
      if (item instanceof StepNodeModel) {
        return item.step.position;
      }
      return item instanceof BoxModel
        ? Math.min(...item.steps.map((step) => step.position))
        : Number.MAX_SAFE_INTEGER;
    };
    return [...this.items.values()].sort((a, b) => order(a) - order(b)).map((item) => item.key);
  }

  /** Take over the view of the steps, which decides their size. */
  setView(view: NodeView): void {
    this.view = view;
    for (const item of this.items.values()) {
      const { width, height } = item.size(view);
      item.updateDimensions({ width, height });
    }
    for (const frame of this.frames.values()) {
      frame.fit();
    }
  }

  /**
   * Show a workflow: add, change and remove only what differs from the
   * workflow that the model shows now.
   *
   * @param graph The workflow from the service.
   * @param view The view of the steps, for the size of new nodes.
   */
  update(graph: WorkflowGraphView, view: NodeView): void {
    this.view = view;
    this.context.links = this.readLinks(graph);
    const boxes = boxesWithSteps(graph);
    this.steps = graph.nodes;
    this.boxes = boxes.map(({ box }) => box);
    this.placed =
      graph.nodes.every((step) => savedPlace(step) !== null) &&
      this.boxes.every((box) => !box.closed || (box.x !== undefined && box.y !== undefined));
    const boxOf = new Map(
      boxes
        .filter(({ box }) => box.closed)
        .flatMap(({ box, steps }) => steps.map((step) => [step.id, itemKey('box', box.id)])),
    );
    const specs = linkSpecs(graph, this.context.links, (step) => boxOf.get(step) ?? null);
    for (const [key, link] of this.links) {
      const spec = specs.get(key);
      if (spec === undefined) {
        link.remove();
        this.links.delete(key);
      } else {
        link.data = spec.data;
        link.sharedData = spec.sharedData;
      }
    }

    const seen = new Set<string>();
    for (const step of graph.nodes) {
      if (!boxOf.has(step.id)) {
        seen.add(step.id);
        this.updateStep(step, this.portSpecs(step, specs));
      }
    }
    for (const { box, steps } of boxes.filter((each) => each.box.closed)) {
      const node = this.item(itemKey('box', box.id), this.top, () => new BoxModel(box), seen);
      this.takeOver(node, () => {
        node.box = box;
      });
      node.steps = steps;
      const found = new Set(
        steps.map((step) => modalityOf(this.capabilities.get(step.operation_id)?.modality)),
      );
      node.modalities = MODALITIES.filter((modality) => found.has(modality));
    }
    for (const note of readNotes(graph)) {
      const node = this.item(itemKey('note', note.id), this.below, () => new NoteModel(note), seen);
      this.takeOver(node, () => {
        node.note = note;
      });
    }
    for (const arrow of readArrows(graph)) {
      const node = this.item(
        itemKey('arrow', arrow.id),
        this.below,
        () => new ArrowModel(arrow),
        seen,
      );
      this.takeOver(node, () => {
        node.arrow = arrow;
      });
    }
    for (const [key, item] of this.items) {
      if (!seen.has(key)) {
        this.model.removeNode(item);
        this.items.delete(key);
        this.nodes.delete(key);
      }
    }
    this.updateFrames(boxes.filter(({ box }) => !box.closed));

    for (const [key, spec] of specs) {
      if (!this.links.has(key)) {
        this.addLink(key, spec);
      }
    }
  }

  private readLinks(graph: WorkflowGraphView): DataLink[] {
    const steps = new Map(graph.nodes.map((step) => [step.id, step]));
    return graph.edges.flatMap((edge) => {
      const source = steps.get(edge.source_node);
      if (edge.kind !== 'artifact' || source === undefined || !steps.has(edge.target_node)) {
        return [];
      }
      const output = this.capabilities
        .get(source.operation_id)
        ?.output_artifacts.find((artifact) => artifact.name === edge.source_handle);
      return [
        {
          source: edge.source_node,
          output: edge.source_handle,
          artifactType: output?.artifact_type ?? this.rules.any_type,
          target: edge.target_node,
          input: edge.target_handle,
        },
      ];
    });
  }

  /** The thing with this key; a new one when the canvas does not have it yet. */
  private item<Model extends ItemModel>(
    key: string,
    layer: NodeLayerModel,
    make: () => Model,
    seen: Set<string>,
  ): Model {
    seen.add(key);
    const known = this.items.get(key);
    if (known !== undefined) {
      return known as Model;
    }
    const node = make();
    this.items.set(key, node);
    layer.addModel(node);
    const place = node.saved();
    if (place !== null) {
      node.setPosition(place.x, place.y);
    }
    return node;
  }

  /**
   * Give a thing its new content. A thing that the user drags at this moment
   * keeps its place on the screen: only a place that changed in the workflow
   * moves it.
   */
  private takeOver(node: ItemModel, change: () => void): void {
    const before = node.saved();
    change();
    const place = node.saved();
    if (place !== null && (place.x !== before?.x || place.y !== before.y)) {
      node.setPosition(place.x, place.y);
    }
    node.updateDimensions(node.size(this.view));
  }

  private updateStep(step: GraphNodeView, ports: PortSpec[]): void {
    const capability = this.capabilities.get(step.operation_id);
    let node = this.nodes.get(step.id);
    if (node === undefined) {
      node = this.item(step.id, this.top, () => new StepNodeModel(step, capability), new Set());
      this.nodes.set(step.id, node);
    }
    const present = node;
    present.capability = capability;
    this.takeOver(present, () => {
      present.step = step;
    });

    const names = Object.keys(present.getPorts());
    const wanted = ports.map((port) => `${port.side}:${port.name}`);
    if (names.length === wanted.length && names.every((name, i) => name === wanted[i])) {
      return;
    }
    // The links of a port that goes away are gone already. The other ports
    // keep their links, get their new order, and tell their place again.
    const known = present.takePorts();
    for (const port of ports) {
      const kept = known[`${port.side}:${port.name}`];
      const next = kept ?? new StepPortModel({ ...port, context: this.context });
      next.reportedPosition = false;
      present.addPort(next);
    }
    present.updateDimensions(present.size(this.view));
  }

  private updateFrames(open: ReturnType<typeof boxesWithSteps>): void {
    for (const node of this.nodes.values()) {
      node.frame = null;
    }
    const ids = new Set(open.map(({ box }) => box.id));
    for (const [id, frame] of this.frames) {
      if (!ids.has(id)) {
        this.model.removeNode(frame);
        this.frames.delete(id);
      }
    }
    for (const { box, steps } of open) {
      let frame = this.frames.get(box.id);
      if (frame === undefined) {
        frame = new FrameModel(box, () => this.view);
        this.frames.set(box.id, frame);
        this.below.addModel(frame);
      }
      frame.box = box;
      frame.steps = steps.flatMap((step) => this.nodes.get(step.id) ?? []);
      for (const node of frame.steps) {
        node.frame = frame;
      }
      frame.fit();
    }
  }

  /** The ports to show: results and linked data, but no session input. */
  private portSpecs(step: GraphNodeView, links: ReadonlyMap<string, LinkSpec>): PortSpec[] {
    const capability = this.capabilities.get(step.operation_id);
    const linked = { in: new Set<string>(), out: new Set<string>() };
    const shared = { in: false, out: false };
    const SIDES = { in: 'to', out: 'from' } as const;
    for (const link of links.values()) {
      for (const side of ['in', 'out'] as const) {
        const end = link[SIDES[side]];
        if (end.item !== step.id) {
          continue;
        }
        if (link.data.length > 0) {
          linked[side].add(end.port.slice(side.length + 1));
        } else {
          shared[side] = true;
        }
      }
    }
    const ports: PortSpec[] = [];
    for (const side of ['in', 'out'] as const) {
      const artifacts =
        (side === 'in' ? capability?.input_artifacts : capability?.output_artifacts) ?? [];
      const shown = artifacts.filter(
        (artifact) =>
          artifact.artifact_type !== SESSION_TYPE &&
          (artifact.public || linked[side].has(artifact.name)),
      );
      for (const artifact of shown) {
        ports.push({
          side,
          name: artifact.name,
          artifactType: artifact.artifact_type,
          description: artifact.description,
        });
      }
      // Linked data that M3Resp does not list for this step.
      for (const name of linked[side]) {
        if (!shown.some((artifact) => artifact.name === name)) {
          ports.push({ side, name, artifactType: this.rules.any_type, description: '' });
        }
      }
    }
    for (const side of ['in', 'out'] as const) {
      if (shared[side]) {
        ports.push({
          side: `shared-${side}`,
          name: SHARED,
          artifactType: this.rules.any_type,
          description: '',
        });
      }
    }
    return ports;
  }

  private addLink(key: string, spec: LinkSpec): void {
    const shared = spec.data.length === 0;
    const from = this.port(spec.from);
    const to = this.port(spec.to);
    if (from === undefined || to === undefined) {
      return;
    }
    const colors = new Set(spec.data.map((link) => typeColor(link.artifactType)));
    const [color] = colors;
    const link = new StepLinkModel(
      colors.size === 1 && color !== undefined ? color : 'var(--generic)',
      shared,
    );
    link.data = spec.data;
    link.sharedData = spec.sharedData;
    link.setSourcePort(from);
    link.setTargetPort(to);
    link.setLocked(shared);
    // A dot that is on the screen tells its place only once, so a new link
    // takes the place from the dot. Other dots tell it when they are drawn.
    for (const port of [from, to]) {
      if (port.reportedPosition) {
        link.getPointForPort(port).setPosition(port.getCenter());
      }
    }
    this.links.set(key, link);
    this.model.addLink(link);
  }

  private port(end: LinkEnd): PortModel | undefined {
    return this.items.get(end.item)?.getPorts()[end.port];
  }
}
