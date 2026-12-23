// The canvas of 2 · Design: the steps of a workflow and the links between
// them, drawn with react-diagrams.
//
// Mouse and keys:
// - Ctrl or Cmd + scroll zooms around the pointer; scroll alone moves the canvas;
// - Space + drag, or a drag with the middle button, moves the canvas;
// - a drag on the empty canvas selects the steps in a box;
// - a drag from an output dot to an input dot makes a link; a link between
//   types that do not fit is refused, and the reason shows above the canvas;
// - Tab goes from step to step; the arrow keys move the focused step.
//
// When the canvas closes, for example when the user opens another tab, it
// gives the places of the steps and its zoom to `onLeave`. With these places
// in the graph and `savedView`, it opens again as the user left it.

import {
  type AbstractReactFactory,
  type BaseEvent,
  type ListenerHandle,
  CanvasWidget,
  type LayerModel,
  SelectionBoxLayerFactory,
} from '@projectstorm/react-canvas-core';
import {
  DiagramEngine,
  DiagramModel,
  LinkLayerFactory,
  type LinkModel,
  NodeLayerFactory,
} from '@projectstorm/react-diagrams-core';
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';

import type { ArtifactTypeRules, StepCapability, WorkflowGraphView } from '../api/generated';
import type { CanvasView, StepPlace } from '../app/designSlice';
import { Button } from '../components/Button';
import { classNames } from '../components/classNames';
import { Icon } from '../components/Icon';
import { CanvasStore } from './canvasStore';
import styles from './DesignCanvas.module.css';
import { buildDiagram, type BuiltDiagram, linkEnd, type NodeView } from './diagram';
import { StepLinkFactory, StepNodeFactory, StepPortFactory } from './factories';
import { WorkflowCanvasState } from './interaction';
import { layoutSteps } from './layout';

/** Zoom limits, in percent. */
const MIN_ZOOM = 20;
const MAX_ZOOM = 200;
const ZOOM_FACTOR = 1.2;
const FIT_MARGIN = 40;
/** Zoom change per px of wheel scroll: one mouse-wheel notch zooms about 20 %. */
const WHEEL_ZOOM_RATE = 0.002;

/** True for an element where Space types text or presses a control. */
function keepsSpace(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  return (
    target.isContentEditable ||
    ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(target.tagName) ||
    target.getAttribute('role') === 'button'
  );
}

/** The event of a link that was added to or removed from the model. */
type LinkUpdate = BaseEvent & { link: LinkModel; isCreated: boolean };

function makeEngine(store: CanvasStore, isPanKeyDown: () => boolean): DiagramEngine {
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
  engine.getNodeFactories().registerFactory(new StepNodeFactory(store));
  engine.getPortFactories().registerFactory(new StepPortFactory());
  engine.getLinkFactories().registerFactory(new StepLinkFactory());
  engine.getStateMachine().pushState(new WorkflowCanvasState(isPanKeyDown, store));
  // The canvas draws at once; the steps of the graph come in an effect.
  engine.setModel(new DiagramModel());
  return engine;
}

/** Zoom to `percent` and keep the canvas point under (x, y) in its place. */
function zoomAround(engine: DiagramEngine, percent: number, x: number, y: number): void {
  const model = engine.getModel();
  const before = model.getZoomLevel() / 100;
  const after = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, percent)) / 100;
  const pointX = (x - model.getOffsetX()) / before;
  const pointY = (y - model.getOffsetY()) / before;
  model.setZoomLevel(after * 100);
  model.setOffset(x - pointX * after, y - pointY * after);
  engine.repaintCanvas();
}

/** Apply a saved zoom and place to the canvas. */
function applyView(engine: DiagramEngine, view: CanvasView): void {
  const model = engine.getModel();
  model.setZoomLevel(Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, view.zoom)));
  model.setOffset(view.offsetX, view.offsetY);
  engine.repaintCanvas();
}

interface DesignCanvasProps {
  graph: WorkflowGraphView;
  capabilities: ReadonlyMap<string, StepCapability>;
  rules: ArtifactTypeRules;
  /** The canvas as the user left it. It applies when every step of the graph has a place. */
  savedView?: CanvasView | null;
  /** Gets the places of the steps and the view when the canvas closes. */
  onLeave?: (places: Record<string, StepPlace>, view: CanvasView) => void;
}

export function DesignCanvas({
  graph,
  capabilities,
  rules,
  savedView = null,
  onLeave,
}: DesignCanvasProps) {
  const [store] = useState(() => new CanvasStore(savedView?.nodeView));
  // Read by the engine at each mouse press, outside React rendering.
  const [panKey] = useState(() => ({ down: false }));
  const [engine] = useState(() => makeEngine(store, () => panKey.down));
  const wrapper = useRef<HTMLDivElement>(null);
  const built = useRef<BuiltDiagram | null>(null);
  // The diagram whose steps have their places on the screen: after the
  // layout, the fit or the saved view. Only these places are worth keeping.
  const shown = useRef<BuiltDiagram | null>(null);
  // The newest props, read by the effects below without running them again.
  const latest = useRef({ savedView, onLeave });
  useEffect(() => {
    latest.current = { savedView, onLeave };
  });
  const { view, message } = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const [zoom, setZoom] = useState(savedView?.zoom ?? 100);
  const [layoutMs, setLayoutMs] = useState<number | null>(null);
  const [panning, setPanning] = useState(false);
  const diagram = useMemo(
    () => buildDiagram(graph, capabilities, rules, store),
    [graph, capabilities, rules, store],
  );
  // Changes when the user adds or removes a link, so the counts below update.
  const [, setLinkChanges] = useState(0);
  useEffect(() => {
    const changed = () => {
      setLinkChanges((count) => count + 1);
    };
    const watched: ListenerHandle[] = [];
    const watch = (link: LinkModel) => {
      watched.push(link.registerListener({ targetPortChanged: changed, entityRemoved: changed }));
    };
    diagram.model.getLinks().forEach(watch);
    watched.push(
      diagram.model.registerListener({
        // The listener type of the library takes a plain event; the model
        // sends the link and whether it was added.
        linksUpdated: (event: BaseEvent) => {
          const { link, isCreated } = event as LinkUpdate;
          if (isCreated) {
            watch(link);
          }
          changed();
        },
      }),
    );
    return () => {
      for (const handle of watched) {
        handle.deregister();
      }
    };
  }, [diagram]);
  // A link that the user still drags has no end yet and does not count.
  const links = diagram.model.getLinks().filter((link) => linkEnd(link) !== null);
  const sharedCount = links.filter((link) => link.isLocked()).length;
  const stats = {
    steps: diagram.nodes.size,
    links: links.length - sharedCount,
    shared: sharedCount,
  };

  const fit = useCallback(() => {
    if (engine.getModel().getNodes().length > 0 && engine.getCanvas() instanceof HTMLElement) {
      engine.zoomToFitNodes({ margin: FIT_MARGIN, maxZoom: 1 });
      setZoom(Math.round(engine.getModel().getZoomLevel()));
    }
  }, [engine]);

  /** Place every step with the automatic layout, then show all steps. */
  const arrange = useCallback(
    async (target: BuiltDiagram, nodeView: NodeView) => {
      const started = performance.now();
      const nodes = [...target.nodes.entries()].map(([id, node]) => ({
        id,
        ...node.size(nodeView),
      }));
      const links = graph.edges
        .filter((edge) => target.nodes.has(edge.source_node) && target.nodes.has(edge.target_node))
        .map((edge) => ({ source: edge.source_node, target: edge.target_node }));
      let places: Map<string, { x: number; y: number }>;
      try {
        places = await layoutSteps(nodes, links);
      } catch {
        if (built.current === target) {
          store.setMessage('The steps could not be arranged. Use Arrange to try again.');
        }
        return;
      }
      if (built.current !== target) {
        return;
      }
      for (const [id, node] of target.nodes) {
        const place = places.get(id);
        if (place !== undefined) {
          node.setPosition(place.x, place.y);
        }
      }
      setLayoutMs(Math.round(performance.now() - started));
      fit();
      shown.current = target;
    },
    [graph.edges, fit, store],
  );

  // A new graph: show its canvas model, and arrange it when the graph has
  // no saved places. A graph with saved places shows the saved view, or
  // else all its steps.
  useEffect(() => {
    built.current = diagram;
    const nodeView = store.getSnapshot().view;
    for (const node of diagram.nodes.values()) {
      node.updateDimensions(node.size(nodeView));
    }
    engine.setModel(diagram.model);
    const saved = latest.current.savedView;
    if (diagram.placed && saved !== null) {
      applyView(engine, saved);
      shown.current = diagram;
      requestAnimationFrame(() => {
        setZoom(Math.round(engine.getModel().getZoomLevel()));
      });
    } else if (diagram.placed) {
      requestAnimationFrame(() => {
        fit();
        shown.current = diagram;
      });
    } else {
      void arrange(diagram, nodeView);
    }
  }, [diagram, store, engine, arrange, fit]);

  // The canvas closes: give the places of the steps and the view to
  // onLeave. A layout that still runs no longer places the steps.
  useEffect(
    () => () => {
      const target = built.current;
      built.current = null;
      if (target === null || shown.current !== target) {
        return;
      }
      const places: Record<string, StepPlace> = {};
      for (const [id, node] of target.nodes) {
        places[id] = { x: node.getX(), y: node.getY() };
      }
      const model = target.model;
      latest.current.onLeave?.(places, {
        nodeView: store.getSnapshot().view,
        zoom: model.getZoomLevel(),
        offsetX: model.getOffsetX(),
        offsetY: model.getOffsetY(),
      });
    },
    [store],
  );

  // Space held: a drag moves the canvas.
  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      if (event.code !== 'Space' || keepsSpace(event.target)) {
        return;
      }
      event.preventDefault();
      if (!panKey.down) {
        panKey.down = true;
        setPanning(true);
      }
    };
    const up = (event: KeyboardEvent) => {
      if (event.code === 'Space') {
        panKey.down = false;
        setPanning(false);
      }
    };
    const blur = () => {
      panKey.down = false;
      setPanning(false);
    };
    document.addEventListener('keydown', down);
    document.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => {
      document.removeEventListener('keydown', down);
      document.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
    };
  }, [panKey]);

  // Scroll: Ctrl or Cmd zooms, else the canvas moves. The listener is not
  // passive, so the page itself does not zoom or scroll.
  useEffect(() => {
    const element = wrapper.current;
    if (element === null) {
      return;
    }
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const model = engine.getModel();
      if (event.ctrlKey || event.metaKey) {
        const box = element.getBoundingClientRect();
        // A mouse wheel gives about 100 px per notch, a trackpad pinch many
        // small steps: the zoom follows the size of each step.
        const pixels = event.deltaY * (event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1);
        const factor = Math.min(2, Math.max(0.5, Math.exp(-pixels * WHEEL_ZOOM_RATE)));
        zoomAround(
          engine,
          model.getZoomLevel() * factor,
          event.clientX - box.left,
          event.clientY - box.top,
        );
        setZoom(Math.round(model.getZoomLevel()));
        return;
      }
      const dx = event.shiftKey && event.deltaX === 0 ? event.deltaY : event.deltaX;
      const dy = event.shiftKey && event.deltaX === 0 ? 0 : event.deltaY;
      model.setOffset(model.getOffsetX() - dx, model.getOffsetY() - dy);
      engine.repaintCanvas();
    };
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      element.removeEventListener('wheel', onWheel);
    };
  }, [engine]);

  function zoomBy(factor: number) {
    const canvas = engine.getCanvas();
    zoomAround(
      engine,
      engine.getModel().getZoomLevel() * factor,
      canvas.clientWidth / 2,
      canvas.clientHeight / 2,
    );
    setZoom(Math.round(engine.getModel().getZoomLevel()));
  }

  function changeView(next: NodeView) {
    store.setView(next);
    for (const node of diagram.nodes.values()) {
      node.updateDimensions(node.size(next));
    }
    void arrange(diagram, next);
  }

  return (
    <div className={styles.frame}>
      <div className={styles.toolbar} role="toolbar" aria-label="Canvas">
        <div className={styles.segment} role="group" aria-label="View of the steps">
          {(['compact', 'detailed'] as const).map((option) => (
            <button
              key={option}
              type="button"
              className={styles.segmentButton}
              aria-pressed={view === option}
              onClick={() => {
                changeView(option);
              }}
            >
              {option === 'compact' ? 'Compact' : 'Detailed'}
            </button>
          ))}
        </div>
        <Button
          onClick={() => {
            void arrange(diagram, view);
          }}
        >
          Arrange
        </Button>
        <div className={styles.zoom}>
          <button
            type="button"
            className={styles.iconButton}
            aria-label="Zoom out"
            aria-disabled={zoom <= MIN_ZOOM}
            onClick={() => {
              zoomBy(1 / ZOOM_FACTOR);
            }}
          >
            <Icon name="minus" />
          </button>
          <span className={styles.zoomValue}>{zoom}%</span>
          <button
            type="button"
            className={styles.iconButton}
            aria-label="Zoom in"
            aria-disabled={zoom >= MAX_ZOOM}
            onClick={() => {
              zoomBy(ZOOM_FACTOR);
            }}
          >
            <Icon name="plus" />
          </button>
          <Button onClick={fit}>Show all</Button>
        </div>
        <span className={styles.stats}>
          {stats.steps} steps · {stats.links} links · {stats.shared} shared
          {layoutMs !== null && ` · layout ${String(layoutMs)} ms`}
        </span>
      </div>
      <div className={styles.message} role="status">
        {message}
      </div>
      <div
        ref={wrapper}
        className={classNames(styles.canvasBox, panning && styles.panning)}
        role="group"
        aria-label="Steps of the workflow"
        onScrollCapture={(event) => {
          // Focus can scroll the canvas box; the canvas places the steps itself.
          if (event.target instanceof HTMLElement) {
            event.target.scrollTop = 0;
            event.target.scrollLeft = 0;
          }
        }}
      >
        <CanvasWidget engine={engine} className={styles.canvas} />
      </div>
    </div>
  );
}
