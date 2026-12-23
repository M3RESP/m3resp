// The things on the canvas: steps, notes, arrows and boxes, with the dots and
// the links of the steps.
//
// A step input is a hollow dot on the left of the node, an output a solid dot
// on the right. The colour of a dot is the colour family of its data type.
// Steps that share data through the session also get a "shared" dot at their
// centre, linked with a thin grey line.

import {
  type LinkModel,
  NodeModel,
  PortModel,
  PortModelAlignment,
} from '@projectstorm/react-diagrams-core';
import { DefaultLinkModel } from '@projectstorm/react-diagrams-defaults';

import type { ArtifactTypeRules, GraphNodeView, StepCapability } from '../api/generated';
import { typeColor, typeFits } from './artifactTypes';
import type { Modality } from './palette';
import {
  type Arrow,
  arrowArea,
  BOX_SIZE,
  frameAround,
  itemKey,
  type Note,
  savedPlace,
  type StepBox,
} from './picture';
import type { Box, Place, Size } from './placement';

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

/** Data type of the shared session, which gets no dot. */
export const SESSION_TYPE = 'm3session';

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

/** One data link of the workflow, between two steps. */
export interface DataLink {
  source: string;
  output: string;
  /** Type of the output. */
  artifactType: string;
  target: string;
  input: string;
}

/** What a dot needs to know about the whole workflow. */
export interface PortContext {
  rules: ArtifactTypeRules;
  /** All data links of the workflow, also those inside a closed box. */
  links: readonly DataLink[];
}

/** True when data flows from step `from` to step `to` through the links. */
function reaches(links: readonly DataLink[], from: string, to: string): boolean {
  const seen = new Set<string>();
  const next = [from];
  for (let step = next.pop(); step !== undefined; step = next.pop()) {
    if (step === to) {
      return true;
    }
    if (!seen.has(step)) {
      seen.add(step);
      next.push(...links.filter((link) => link.source === step).map((link) => link.target));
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
  private readonly context: PortContext;

  constructor(options: {
    name: string;
    side: PortSide;
    artifactType: string;
    description: string;
    context: PortContext;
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
    this.context = options.context;
  }

  /** A new link starts only at an output. */
  createLinkModel() {
    return this.side === 'out' ? new StepLinkModel(typeColor(this.artifactType)) : null;
  }

  canLinkToPort(port: PortModel): boolean {
    return this.refusalReason(port) === null;
  }

  /** The link that an input gets its data from, or null when it has none. */
  linkedOutput(): DataLink | null {
    const step = this.getStep().step.id;
    return (
      this.context.links.find(
        (link) => this.side === 'in' && link.target === step && link.input === this.artifactName,
      ) ?? null
    );
  }

  /** True when an input gets its data from this output. */
  givesTo(input: StepPortModel): boolean {
    const link = input.linkedOutput();
    return link?.source === this.getStep().step.id && link.output === this.artifactName;
  }

  /** The step of this input or output. */
  getStep(): StepNodeModel {
    const node = this.getNode();
    if (!(node instanceof StepNodeModel)) {
      throw new Error('Every dot of the canvas belongs to a step.');
    }
    return node;
  }

  /** Why a link from this output cannot end at `port`, or null when it can. */
  refusalReason(port: PortModel): string | null {
    if (!(port instanceof StepPortModel) || port.side !== 'in') {
      return 'A link ends at an input: a hollow dot on the left of a step.';
    }
    if (port.getNode() === this.getNode()) {
      return 'A step cannot take its own output.';
    }
    if (reaches(this.context.links, port.getStep().step.id, this.getStep().step.id)) {
      return 'This link would make a loop: the step already uses data of that step.';
    }
    if (!typeFits(this.artifactType, port.artifactType, this.context.rules)) {
      return `The output "${this.artifactName}" (${this.artifactType}) does not fit the input "${port.artifactName}" (${port.artifactType}).`;
    }
    return null;
  }
}

/** A line between two things on the canvas. */
export class StepLinkModel extends DefaultLinkModel {
  /** The data links that the line stands for; more than one at a closed box. */
  data: DataLink[] = [];
  /** Names of the session data of a shared link; empty for a data link. */
  sharedData: string[] = [];

  constructor(color: string, shared = false) {
    super({
      type: 'step-link',
      color,
      selectedColor: 'var(--select)',
      width: shared ? 1.5 : 2,
      curvyness: 60,
    });
  }
}

export type NodeView = 'compact' | 'detailed';

/**
 * Width and height of a node.
 *
 * @param rows The larger of the number of inputs and of outputs.
 */
export function nodeSize(view: NodeView, rows: number): Size {
  if (view === 'compact') {
    return { width: NODE_SIZE.compactWidth, height: NODE_SIZE.compactHeight };
  }
  return {
    width: NODE_SIZE.cardWidth,
    height: NODE_SIZE.cardHead + NODE_SIZE.cardPadding + Math.max(rows, 1) * NODE_SIZE.cardRow,
  };
}

/** Width and height of a step of one type. */
export function stepSize(capability: StepCapability | undefined, view: NodeView): Size {
  const count = (artifacts: StepCapability['input_artifacts'] | undefined) =>
    (artifacts ?? []).filter(
      (artifact) => artifact.public && artifact.artifact_type !== SESSION_TYPE,
    ).length;
  return nodeSize(
    view,
    Math.max(count(capability?.input_artifacts), count(capability?.output_artifacts)),
  );
}

/** One thing on the canvas that the user can select and move. */
export abstract class ItemModel extends NodeModel {
  /** The key of the thing, see picture.ts; for a step, its id. */
  abstract readonly key: string;

  /** Width and height in one view of the steps. */
  abstract size(view: NodeView): Size;

  /** The place that the workflow keeps, or null when it has none. */
  abstract saved(): Place | null;

  area(view: NodeView): Box {
    return { x: this.getX(), y: this.getY(), ...this.size(view) };
  }
}

/**
 * A note, an arrow or a closed box. The library draws a node again only when
 * its place, dots or selection changed. These things also show a text or a
 * size, so they are drawn each time.
 */
abstract class PictureModel extends ItemModel {
  abstract size(): Size;

  performanceTune(): boolean {
    return false;
  }

  // The library measures the element on the page, which is empty for an arrow.
  updateDimensions(): void {
    super.updateDimensions(this.size());
  }
}

export class StepNodeModel extends ItemModel {
  /** The step in the workflow; after a change, the changed step. */
  step: GraphNodeView;
  capability: StepCapability | undefined;
  /** The frame of the open box that the step is in. */
  frame: FrameModel | null = null;

  constructor(step: GraphNodeView, capability: StepCapability | undefined) {
    super({ type: 'step-node' });
    this.step = step;
    this.capability = capability;
  }

  get key(): string {
    return this.step.id;
  }

  saved(): Place | null {
    return savedPlace(this.step);
  }

  // The library calls this with a point or with two numbers.
  setPosition(...place: [ReturnType<NodeModel['getPosition']>] | [number, number]): void {
    super.setPosition(...(place as [number, number]));
    this.frame?.fit();
  }

  /** The ports of one side, in their order on the node. */
  portsOf(side: PortSide): StepPortModel[] {
    return Object.values(this.getPorts()).filter(
      (port): port is StepPortModel => port instanceof StepPortModel && port.side === side,
    );
  }

  /** Take all ports off the node; they keep their links. */
  takePorts(): Partial<Record<string, PortModel>> {
    const ports = this.ports;
    this.ports = {};
    return ports;
  }

  /** Width and height of the node in one view. */
  size(view: NodeView): Size {
    return nodeSize(view, Math.max(this.portsOf('in').length, this.portsOf('out').length));
  }
}

export class NoteModel extends PictureModel {
  note: Note;

  constructor(note: Note) {
    super({ type: 'note-node' });
    this.note = note;
  }

  get key(): string {
    return itemKey('note', this.note.id);
  }

  /** Show the note as it is while the user changes its size. */
  show(note: Note): void {
    this.note = note;
    this.updateDimensions();
  }

  size(): Size {
    return { width: this.note.width, height: this.note.height };
  }

  saved(): Place {
    return { x: this.note.x, y: this.note.y };
  }
}

export class ArrowModel extends PictureModel {
  arrow: Arrow;

  constructor(arrow: Arrow) {
    super({ type: 'arrow-node' });
    this.arrow = arrow;
  }

  get key(): string {
    return itemKey('arrow', this.arrow.id);
  }

  /** Show the arrow as it is while the user moves one of its ends. */
  show(arrow: Arrow): void {
    this.arrow = arrow;
    const { x, y } = this.saved();
    this.setPosition(x, y);
    this.updateDimensions();
  }

  size(): Size {
    const { width, height } = arrowArea(this.arrow);
    return { width, height };
  }

  saved(): Place {
    const { x, y } = arrowArea(this.arrow);
    return { x, y };
  }
}

/** The dot of a closed box where links come in or go out. The user cannot link to it. */
export class BoxPortModel extends PortModel {
  constructor(side: 'in' | 'out') {
    super({
      type: 'step-port',
      name: side,
      alignment: side === 'in' ? PortModelAlignment.LEFT : PortModelAlignment.RIGHT,
      locked: true,
    });
  }

  createLinkModel(): null {
    return null;
  }
}

/** A closed box with steps. */
export class BoxModel extends PictureModel {
  box: StepBox;
  steps: GraphNodeView[] = [];
  /** The modalities of the steps, for the colours of the box. */
  modalities: Modality[] = [];
  readonly input = new BoxPortModel('in');
  readonly output = new BoxPortModel('out');

  constructor(box: StepBox) {
    super({ type: 'box-node' });
    this.box = box;
    this.addPort(this.input);
    this.addPort(this.output);
  }

  get key(): string {
    return itemKey('box', this.box.id);
  }

  size(): Size {
    return BOX_SIZE;
  }

  saved(): Place | null {
    const { x, y } = this.box;
    return x === undefined || y === undefined ? null : { x, y };
  }
}

/** The frame of an open box, drawn behind its steps. It follows the steps. */
export class FrameModel extends NodeModel {
  box: StepBox;
  steps: StepNodeModel[] = [];
  area: Box = { x: 0, y: 0, width: 0, height: 0 };
  private readonly view: () => NodeView;

  /** @param view Gives the present view of the steps. */
  constructor(box: StepBox, view: () => NodeView) {
    super({ type: 'frame-node' });
    this.box = box;
    this.view = view;
  }

  // The frame shows a name and a size, so the library draws it each time.
  performanceTune(): boolean {
    return false;
  }

  // The library measures the element on the page, which takes no space.
  updateDimensions(): void {
    super.updateDimensions({ width: this.area.width, height: this.area.height });
  }

  /** Put the frame around its steps. */
  fit(): void {
    if (this.steps.length > 0) {
      this.area = frameAround(this.steps.map((step) => step.area(this.view())));
      this.setPosition(this.area.x, this.area.y);
      this.updateDimensions();
    }
  }
}
