// The canvas engine of react-diagrams, set up for workflows.

import {
  type AbstractReactFactory,
  type LayerModel,
  SelectionBoxLayerFactory,
} from '@projectstorm/react-canvas-core';
import {
  DiagramEngine,
  type DiagramModel,
  LinkLayerFactory,
  NodeLayerFactory,
} from '@projectstorm/react-diagrams-core';

import type { CanvasStore } from './canvasStore';
import { itemFactories, StepLinkFactory, StepPortFactory } from './factories';
import { WorkflowCanvasState } from './interaction';

/** Make the engine that draws a canvas model and handles the mouse. */
export function makeEngine(model: DiagramModel, store: CanvasStore): DiagramEngine {
  const engine = new DiagramEngine({
    registerDefaultDeleteItemsAction: false,
    registerDefaultZoomCanvasAction: false,
    registerDefaultPanAndZoomCanvasAction: false,
  });
  // The layers of steps, of links and of the selection box. Each layer
  // factory takes one layer type, a narrower type than the list of layer
  // factories states.
  const layers = [new NodeLayerFactory(), new LinkLayerFactory(), new SelectionBoxLayerFactory()];
  for (const layer of layers) {
    engine
      .getLayerFactories()
      .registerFactory(layer as unknown as AbstractReactFactory<LayerModel>);
  }
  // A click on a link selects it; it adds no bend point.
  engine.setMaxNumberPointsPerLink(0);
  for (const factory of itemFactories(store)) {
    engine.getNodeFactories().registerFactory(factory);
  }
  engine.getPortFactories().registerFactory(new StepPortFactory());
  engine.getLinkFactories().registerFactory(new StepLinkFactory(store));
  engine.getStateMachine().pushState(new WorkflowCanvasState(store));
  engine.setModel(model);
  return engine;
}
