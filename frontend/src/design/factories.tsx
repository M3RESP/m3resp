// The canvas engine draws each node, port and link with the factory of its
// type. These factories draw the things on the canvas, the dots and the links.

import { AbstractReactFactory, type GenerateWidgetEvent } from '@projectstorm/react-canvas-core';
import type { DiagramEngine, NodeModel } from '@projectstorm/react-diagrams-core';
import { DefaultLinkFactory, DefaultLinkWidget } from '@projectstorm/react-diagrams-defaults';

import type { ReactNode } from 'react';

import type { CanvasStore } from './canvasStore';
import styles from './DesignCanvas.module.css';
import {
  type ArrowModel,
  type BoxModel,
  type FrameModel,
  type NoteModel,
  StepLinkModel,
  type StepNodeModel,
  type StepPortModel,
} from './models';
import { LinkName } from './LinkName';
import { ArrowWidget, BoxWidget, FrameWidget, NoteWidget } from './PictureWidgets';
import { StepNodeWidget } from './StepNodeWidget';

type Widget<Model extends NodeModel> = (props: {
  node: Model;
  engine: DiagramEngine;
  store: CanvasStore;
}) => ReactNode;

/** Draws one kind of thing on the canvas with its widget. */
class ItemFactory<Model extends NodeModel> extends AbstractReactFactory<Model, DiagramEngine> {
  private readonly store: CanvasStore;
  private readonly Widget: Widget<Model>;

  constructor(type: string, store: CanvasStore, widget: Widget<Model>) {
    super(type);
    this.store = store;
    this.Widget = widget;
  }

  generateReactWidget({ model }: GenerateWidgetEvent<Model>) {
    const { Widget } = this;
    return <Widget node={model} engine={this.engine} store={this.store} />;
  }

  generateModel(): Model {
    throw new Error('The canvas makes its things from a workflow only.');
  }
}

/** The factories of the steps, notes, arrows, boxes and frames. */
export function itemFactories(store: CanvasStore) {
  return [
    new ItemFactory<StepNodeModel>('step-node', store, StepNodeWidget),
    new ItemFactory<NoteModel>('note-node', store, NoteWidget),
    new ItemFactory<ArrowModel>('arrow-node', store, ArrowWidget),
    new ItemFactory<BoxModel>('box-node', store, BoxWidget),
    new ItemFactory<FrameModel>('frame-node', store, FrameWidget),
  ];
}

export class StepPortFactory extends AbstractReactFactory<StepPortModel, DiagramEngine> {
  constructor() {
    super('step-port');
  }

  generateReactWidget(): React.JSX.Element {
    throw new Error('The step widget draws the dots of its ports.');
  }

  generateModel(): StepPortModel {
    throw new Error('The canvas makes ports from a workflow graph only.');
  }
}

export class StepLinkFactory extends DefaultLinkFactory<StepLinkModel> {
  private readonly store: CanvasStore;

  constructor(store: CanvasStore) {
    super('step-link');
    this.store = store;
  }

  generateReactWidget(event: GenerateWidgetEvent<StepLinkModel>) {
    return (
      <>
        <DefaultLinkWidget link={event.model} diagramEngine={this.engine} />
        <LinkName link={event.model} store={this.store} />
      </>
    );
  }

  generateModel(): StepLinkModel {
    return new StepLinkModel('var(--generic)');
  }

  generateLinkSegment(model: StepLinkModel, selected: boolean, path: string) {
    const shared = model.sharedData.length > 0;
    let title: string | null = null;
    if (shared) {
      title = `Shared session data: ${model.sharedData.join(', ')}`;
    } else if (model.data.length > 1) {
      title = model.data
        .map((link) => `${link.source} → ${link.target}: ${link.output}`)
        .join('\n');
    }
    return (
      <path
        className={shared ? styles.sharedLink : styles.link}
        d={path}
        fill="none"
        // The colour is a CSS variable, so it goes in the style. The width
        // stays an attribute: the engine copies this path as a wide, clear
        // path that takes the mouse, and sets the width of that copy.
        strokeWidth={selected && !shared ? 3 : model.getOptions().width}
        style={{ stroke: selected && !shared ? 'var(--select)' : model.getOptions().color }}
      >
        {title !== null && <title>{title}</title>}
      </path>
    );
  }
}
