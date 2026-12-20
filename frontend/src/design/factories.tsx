// The canvas engine draws each node, port and link with the factory of its
// type. These factories draw the steps, their dots and their links.

import { AbstractReactFactory, type GenerateWidgetEvent } from '@projectstorm/react-canvas-core';
import type { DiagramEngine } from '@projectstorm/react-diagrams-core';
import { DefaultLinkFactory } from '@projectstorm/react-diagrams-defaults';

import type { CanvasStore } from './canvasStore';
import styles from './DesignCanvas.module.css';
import { StepLinkModel, type StepNodeModel, type StepPortModel } from './diagram';
import { StepNodeWidget } from './StepNodeWidget';

export class StepNodeFactory extends AbstractReactFactory<StepNodeModel, DiagramEngine> {
  private readonly store: CanvasStore;

  constructor(store: CanvasStore) {
    super('step-node');
    this.store = store;
  }

  generateReactWidget(event: GenerateWidgetEvent<StepNodeModel>) {
    return <StepNodeWidget node={event.model} engine={this.engine} store={this.store} />;
  }

  generateModel(): StepNodeModel {
    throw new Error('The canvas makes steps from a workflow graph only.');
  }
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
  constructor() {
    super('step-link');
  }

  generateModel(): StepLinkModel {
    return new StepLinkModel('var(--generic)');
  }

  generateLinkSegment(model: StepLinkModel, selected: boolean, path: string) {
    const shared = model.sharedData.length > 0;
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
        {shared && <title>{`Shared session data: ${model.sharedData.join(', ')}`}</title>}
      </path>
    );
  }
}
