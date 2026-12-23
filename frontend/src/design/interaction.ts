// What a mouse press on the canvas does:
// - with Space held, or with the middle button: move the whole canvas (pan);
// - on an output dot: draw a new link;
// - on a step, note, arrow or closed box: select it and move it; with Shift
//   or Ctrl, add it to the selection or take it out;
// - on the head of an open box: move all steps of the box;
// - on the empty canvas: draw a box that selects the steps in it.
// The right button opens a menu, which the canvas component does.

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
import { DiagramEngine, DragDiagramItemsState, LinkModel } from '@projectstorm/react-diagrams-core';

import type { CanvasStore, LinkDrop } from './canvasStore';
import { BoxModel, FrameModel, StepNodeModel, StepPortModel } from './models';

const MIDDLE_BUTTON = 1;
const RIGHT_BUTTON = 2;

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

/**
 * A drag that draws a line from an output dot to the mouse. The line goes
 * away when the user lets go: the link itself comes from the changed workflow.
 */
class DrawLinkState extends AbstractDisplacementState<DiagramEngine> {
  private source: StepPortModel | null = null;
  private line: LinkModel | null = null;
  private readonly store: CanvasStore;

  constructor(store: CanvasStore) {
    super({ name: 'draw-link' });
    this.store = store;
    this.registerAction(
      new Action({
        type: InputType.MOUSE_DOWN,
        fire: (anyEvent) => {
          const { event } = anyEvent as ActionEvent<MouseEvent>;
          const port = this.engine.getMouseElement(event);
          const line = port instanceof StepPortModel ? port.createLinkModel() : null;
          this.source = null;
          if (!(port instanceof StepPortModel) || line === null) {
            this.eject();
            return;
          }
          this.source = port;
          this.line = line;
          line.setSourcePort(port);
          line.getLastPoint().setPosition(port.getCenter());
          this.engine.getModel().addLink(line);
          port.reportPosition();
          this.store.setConnecting(port);
        },
      }),
    );
    this.registerAction(
      new Action({
        type: InputType.MOUSE_UP,
        // The drag has ended here already: the line is gone, the source is kept.
        fire: (anyEvent) => {
          const { event } = anyEvent as ActionEvent<MouseEvent>;
          if (this.source === null) {
            return;
          }
          this.store.getHandlers()?.onLinkDrop({
            source: this.source,
            target: this.underMouse(event.clientX, event.clientY),
            clientX: event.clientX,
            clientY: event.clientY,
          });
        },
      }),
    );
  }

  /** The dot, step or closed box at a place on the screen. The line itself does not count. */
  private underMouse(x: number, y: number): LinkDrop['target'] {
    for (const element of document.elementsFromPoint(x, y)) {
      const nodeId = element.closest<HTMLElement>('.node[data-nodeid]')?.dataset.nodeid;
      const node = this.engine
        .getModel()
        .getNodes()
        .find((each) => each.getID() === nodeId);
      if (node instanceof StepNodeModel) {
        const name = element.closest<HTMLElement>('.port[data-name]')?.dataset.name;
        const port = name === undefined ? null : node.getPort(name);
        return port instanceof StepPortModel ? port : node;
      }
      if (node instanceof BoxModel) {
        return node;
      }
    }
    return null;
  }

  deactivated(next: State): void {
    super.deactivated(next);
    this.line?.remove();
    this.line = null;
    this.store.setConnecting(null);
    this.engine.repaintCanvas();
  }

  fireMouseMoved(event: AbstractDisplacementStateEvent): void {
    if (this.line === null) {
      return;
    }
    const model = this.engine.getModel();
    const zoom = model.getZoomLevel() / 100;
    this.line
      .getLastPoint()
      .setPosition(
        (this.initialXRelative - model.getOffsetX()) / zoom + event.virtualDisplacementX,
        (this.initialYRelative - model.getOffsetY()) / zoom + event.virtualDisplacementY,
      );
    this.engine.repaintCanvas();
  }
}

export class WorkflowCanvasState extends State<DiagramEngine> {
  private readonly moveItems = new DragDiagramItemsState();
  private readonly store: CanvasStore;

  constructor(store: CanvasStore) {
    super({ name: 'workflow-canvas' });
    this.store = store;
    const pan = new PanState();
    const selectBox = new SelectionBoxState();
    const drawLink = new DrawLinkState(store);

    this.registerAction(
      new Action({
        type: InputType.MOUSE_DOWN,
        fire: (anyEvent) => {
          // This action takes mouse presses only.
          const actionEvent = anyEvent as ActionEvent<MouseEvent>;
          const { event } = actionEvent;
          if (event.button === RIGHT_BUTTON) {
            return;
          }
          store.setMessage(null);
          if (store.isPanKeyDown() || event.button === MIDDLE_BUTTON) {
            event.preventDefault();
            store.setPanned();
            this.transitionWithEvent(pan, actionEvent);
            return;
          }
          const addsToSelection = event.shiftKey || event.ctrlKey || event.metaKey;
          // The press is on the empty canvas when no model is under it.
          const element = this.engine
            .getActionEventBus()
            .getModelForEvent(actionEvent) as BaseModel | null;
          if (element === null) {
            if (!addsToSelection) {
              this.engine.getModel().clearSelection();
              this.engine.repaintCanvas();
            }
            this.transitionWithEvent(selectBox, actionEvent);
          } else if (element instanceof FrameModel) {
            // The frame of an open box: its steps move together.
            this.engine.getModel().clearSelection();
            for (const step of element.steps) {
              step.setSelected(true);
            }
            element.setSelected(true);
            this.transitionWithEvent(this.moveItems, actionEvent);
          } else if (element instanceof StepPortModel) {
            this.transitionWithEvent(drawLink, actionEvent);
          } else if (addsToSelection) {
            element.setSelected(!element.isSelected());
            this.engine.repaintCanvas();
          } else {
            this.transitionWithEvent(this.moveItems, actionEvent);
          }
        },
      }),
    );
  }

  /** Back from a drag. */
  activated(previous: State): void {
    super.activated(previous);
    // The library types state that there is always an earlier state.
    if ((previous as State | undefined) === this.moveItems) {
      this.store.getHandlers()?.onMoved();
    }
  }
}
