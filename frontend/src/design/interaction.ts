// What a mouse press on the canvas does:
// - with Space held, or with the middle button: move the whole canvas (pan);
// - on an output dot: draw a new link;
// - on a step: select it and move it;
// - on the empty canvas: draw a box that selects the steps in it.

import type { MouseEvent } from 'react';

import {
  AbstractDisplacementState,
  type AbstractDisplacementStateEvent,
  Action,
  type ActionEvent,
  type BaseModel,
  InputType,
  SelectionBoxState,
  State,
} from '@projectstorm/react-canvas-core';
import {
  DiagramEngine,
  DragDiagramItemsState,
  DragNewLinkState,
  PortModel,
} from '@projectstorm/react-diagrams-core';

import type { CanvasStore } from './canvasStore';
import { StepPortModel } from './diagram';

const MIDDLE_BUTTON = 1;

/** A drag that moves the whole canvas. */
class PanState extends AbstractDisplacementState<DiagramEngine> {
  private startX = 0;
  private startY = 0;

  constructor() {
    super({ name: 'pan-canvas' });
  }

  activated(previous: State): void {
    super.activated(previous);
    const model = this.engine.getModel();
    this.startX = model.getOffsetX();
    this.startY = model.getOffsetY();
  }

  fireMouseMoved(event: AbstractDisplacementStateEvent): void {
    this.engine
      .getModel()
      .setOffset(this.startX + event.displacementX, this.startY + event.displacementY);
    this.engine.repaintCanvas();
  }
}

export class WorkflowCanvasState extends State<DiagramEngine> {
  private readonly store: CanvasStore;

  /**
   * @param isPanKeyDown Tells whether the key that turns a drag into a pan
   *   (Space) is down.
   * @param store The canvas state that the node widgets read.
   */
  constructor(isPanKeyDown: () => boolean, store: CanvasStore) {
    super({ name: 'workflow-canvas' });
    this.store = store;
    const pan = new PanState();
    const selectBox = new SelectionBoxState();
    const newLink = new DragNewLinkState({ allowLooseLinks: false });
    const moveItems = new DragDiagramItemsState();

    this.registerAction(
      new Action({
        type: InputType.MOUSE_DOWN,
        fire: (anyEvent) => {
          // This action takes mouse presses only.
          const actionEvent = anyEvent as ActionEvent<MouseEvent>;
          const { event } = actionEvent;
          if (isPanKeyDown() || event.button === MIDDLE_BUTTON) {
            event.preventDefault();
            this.transitionWithEvent(pan, actionEvent);
            return;
          }
          // The press is on the empty canvas when no model is under it.
          const element = this.engine
            .getActionEventBus()
            .getModelForEvent(actionEvent) as BaseModel | null;
          if (element === null) {
            this.transitionWithEvent(selectBox, actionEvent);
          } else if (element instanceof PortModel) {
            if (element instanceof StepPortModel && element.side === 'out') {
              store.setConnecting(element);
            }
            this.transitionWithEvent(newLink, actionEvent);
          } else {
            this.transitionWithEvent(moveItems, actionEvent);
          }
        },
      }),
    );
  }

  /** Back from a drag: no link is drawn any more. */
  activated(previous: State): void {
    super.activated(previous);
    this.store.setConnecting(null);
  }
}
