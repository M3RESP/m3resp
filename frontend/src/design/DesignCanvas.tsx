// The canvas of 2 · Design: the steps of the open workflow, the links between
// them, and the notes, arrows and boxes, drawn with react-diagrams.
//
// The workflow in the store is the only copy. A change goes to the service
// (see edits.ts), and the canvas draws the workflow that comes back.
//
// Mouse:
// - Ctrl or Cmd + scroll zooms; scroll alone, Space + drag, or a drag with
//   the middle button moves the canvas;
// - a drag on the empty canvas selects everything in a rectangle; Shift or
//   Ctrl + click adds a thing to the selection;
// - a drag from an output dot to an input dot, or to a step, makes a link; on
//   the empty canvas, a list of the steps that take the data opens;
// - a double click or a right click on the empty canvas opens the list of
//   steps; a right click on a step, box, note, arrow or link opens its
//   actions;
// - a double click opens a closed box, or the text of a note or name.
//
// Keys:
// - the arrow keys go from step to step along the links, and on to boxes,
//   notes and arrows; with Shift they add it to the selection, with Alt they
//   move the thing;
// - Enter opens a closed box or the text of a note;
// - Shift + F10 opens the actions; Delete removes what is
//   selected; Ctrl + Z and Ctrl + Y undo and redo.

import type { LinkModel } from '@projectstorm/react-diagrams-core';
import { CanvasWidget } from '@projectstorm/react-canvas-core';
import {
  type CSSProperties,
  type DragEvent,
  type KeyboardEvent,
  type MouseEvent,
  type Ref,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';

import type {
  ArtifactTypeRules,
  GraphNodeView,
  StepCapability,
  WorkflowGraphView,
} from '../api/generated';
import { canvasLeft, type CanvasView, type HistoryEntry, itemsPlaced } from '../app/designSlice';
import { useAppDispatch, useAppSelector } from '../app/hooks';
import { classNames } from '../components/classNames';
import { arrangeWorkflow, isArranged, placeMissing, resizeWorkflow } from './arrange';
import { makeEngine } from './canvasEngine';
import { CanvasStore } from './canvasStore';
import {
  applyView,
  canvasElement,
  middleOfView,
  revealNode,
  showBoxes,
  zoomAround,
} from './canvasView';
import { CanvasToolbar } from './CanvasToolbar';
import { inputFor } from './choices';
import styles from './DesignCanvas.module.css';
import { countLinks, WorkflowDiagram } from './diagram';
import {
  changeNodeView,
  type ChangeOptions,
  changeWorkflow,
  type EditPart,
  moveItems,
  redo,
  removeItems,
  undo,
} from './edits';
import { FrameModel, ItemModel, type NodeView, StepLinkModel, stepSize } from './models';
import { arrowsOf, moveByKey, notesOf, settleMoves, stepsOf } from './moves';
import { MODALITIES, modalityOf, shortStepName } from './palette';
import {
  type ItemPlaces,
  itemKey,
  placeForNew,
  readArrows,
  readNotes,
  type SizeOf,
} from './picture';
import { PickList } from './PickList';
import { type Direction, stepInDirection } from './placement';
import { STEP_DRAG_TYPE } from './stepDrag';
import { useSpaceKey, useWheel } from './useCanvasInput';
import { type LinkFrom, useCanvasLists } from './useCanvasLists';
import { useCanvasPicture } from './useCanvasPicture';

const ZOOM_FACTOR = 1.2;
/** Distance in px of one move with the arrow keys; Shift moves four times as far. */
const KEY_STEP = 8;
/** Space between a step and the new step beside it, in px. */
const BESIDE_GAP = 64;

/** Size of the step names in px, and their smallest size on the screen at a small zoom. */
const NAME_SIZE = 12;
const SMALLEST_NAME = 11;

const ARROWS: Partial<Record<string, { direction: Direction; dx: number; dy: number }>> = {
  ArrowLeft: { direction: 'left', dx: -1, dy: 0 },
  ArrowRight: { direction: 'right', dx: 1, dy: 0 },
  ArrowUp: { direction: 'up', dx: 0, dy: -1 },
  ArrowDown: { direction: 'down', dx: 0, dy: 1 },
};

/** What the page can ask the canvas to do. */
export interface CanvasHandle {
  /** Add a step beside the selected step, or else in the middle of the view. */
  addStep: (operationId: string) => void;
}

interface DesignCanvasProps {
  ref?: Ref<CanvasHandle>;
  graph: WorkflowGraphView;
  /** The steps of M3Resp, by name. */
  capabilities: ReadonlyMap<string, StepCapability>;
  rules: ArtifactTypeRules;
  /** The canvas as the user left it. It applies when every step has a place. */
  savedView?: CanvasView | null;
}

export function DesignCanvas({
  ref,
  graph,
  capabilities,
  rules,
  savedView = null,
}: DesignCanvasProps) {
  const dispatch = useAppDispatch();
  const lastChange = useAppSelector((state) => state.design.past.at(-1)?.label ?? null);
  const nextChange = useAppSelector((state) => state.design.future.at(-1)?.label ?? null);
  const nodeView = useAppSelector((state) => state.design.nodeView);

  const [store] = useState(() => new CanvasStore(nodeView));
  const [diagram] = useState(() => {
    const made = new WorkflowDiagram(capabilities, rules);
    made.update(graph, store.getSnapshot().view);
    return made;
  });
  const [engine] = useState(() => makeEngine(diagram.model, store));
  const box = useRef<HTMLDivElement>(null);
  // True after the steps have their places on the screen. Only then the
  // zoom and place of the canvas are worth keeping.
  const shown = useRef(false);
  const mounted = useRef(false);
  /** A new thing to select as soon as it is on the canvas. */
  const nextSelected = useRef<{ key: string; focus: boolean; add: boolean } | null>(null);
  /** The id of a box to show as soon as it is open. */
  const nextFrame = useRef<string | null>(null);
  const { message } = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const [zoom, setZoom] = useState(savedView?.zoom ?? 100);
  const [announcement, setAnnouncement] = useState('');
  const links = useMemo(() => countLinks(graph), [graph]);
  const allSteps = useMemo(() => [...capabilities.values()], [capabilities]);

  /** The size of the steps in a view. */
  const sizeIn = useCallback(
    (view: NodeView): SizeOf =>
      (step) =>
        stepSize(capabilities.get(step.operation_id), view),
    [capabilities],
  );
  const laneOf = useCallback(
    (step: GraphNodeView) =>
      MODALITIES.indexOf(modalityOf(capabilities.get(step.operation_id)?.modality)),
    [capabilities],
  );

  const showZoom = useCallback((percent: number) => {
    setZoom(Math.round(percent));
  }, []);
  const setPanKey = useCallback(
    (down: boolean) => {
      store.setPanKey(down);
    },
    [store],
  );
  const panning = useSpaceKey(setPanKey);
  useWheel(box, engine, showZoom);

  const fit = useCallback(() => {
    const { view } = store.getSnapshot();
    showBoxes(engine, [
      ...[...diagram.items.values()].map((item) => item.area(view)),
      ...[...diagram.frames.values()].map((frame) => frame.area),
    ]);
    showZoom(engine.getModel().getZoomLevel());
  }, [diagram, engine, showZoom, store]);

  /** Select the thing, or show the open box, that waits for it, when it is on the canvas. */
  const showNext = useCallback(() => {
    const next = nextSelected.current;
    const item = next === null ? undefined : diagram.items.get(next.key);
    if (next !== null && item !== undefined) {
      nextSelected.current = null;
      if (!next.add) {
        engine.getModel().clearSelection();
      }
      item.setSelected(true);
      revealNode(engine, item);
      if (next.focus) {
        store.focusItem(next.key);
      }
      engine.repaintCanvas();
    }
    const frame = nextFrame.current === null ? undefined : diagram.frames.get(nextFrame.current);
    const canvas = canvasElement(engine);
    if (frame !== undefined && canvas !== null) {
      nextFrame.current = null;
      const zoom = engine.getModel().getZoomLevel() / 100;
      if (
        frame.area.width * zoom > canvas.clientWidth ||
        frame.area.height * zoom > canvas.clientHeight
      ) {
        showBoxes(engine, [frame.area]);
        showZoom(engine.getModel().getZoomLevel());
      } else {
        revealNode(engine, frame);
      }
      const [first] = frame.steps;
      if (first !== undefined) {
        store.focusItem(first.key);
      }
    }
  }, [diagram, engine, showZoom, store]);

  const goTo = useCallback(
    (key: string, focus = true, add = false) => {
      nextSelected.current = { key, focus, add };
      showNext();
    },
    [showNext],
  );

  const showFrame = useCallback(
    (id: string) => {
      nextFrame.current = id;
      showNext();
    },
    [showNext],
  );

  /** Give the keyboard focus to a thing, or to the canvas when it is not there. */
  const returnFocus = useCallback(
    (key: string | null) => {
      const frame = [...diagram.frames.values()].find(
        (each) => itemKey('box', each.box.id) === key,
      );
      const target = frame?.steps[0]?.key ?? key;
      if (target !== null && diagram.items.has(target)) {
        store.focusItem(target);
      } else {
        box.current?.focus({ preventScroll: true });
      }
    },
    [diagram, store],
  );

  // A changed workflow or view: draw the differences.
  useLayoutEffect(() => {
    const state = store.getSnapshot();
    diagram.update(graph, nodeView);
    if (state.view !== nodeView) {
      store.setView(nodeView);
      diagram.setView(nodeView);
      requestAnimationFrame(() => {
        if (mounted.current) {
          fit();
        }
      });
    }
    if (state.tabStop === null || !diagram.items.has(state.tabStop)) {
      store.setTabStop(diagram.keys()[0] ?? null);
    }
    engine.repaintCanvas();
    showNext();
  }, [graph, nodeView, diagram, engine, fit, store, showNext]);

  /** Give everything its new place, then show all. */
  const place = useCallback(
    (places: ItemPlaces): ItemPlaces => {
      for (const [key, { x, y }] of Object.entries(places)) {
        diagram.items.get(key)?.setPosition(x, y);
      }
      fit();
      return places;
    },
    [diagram, fit],
  );

  // The canvas opens: show the saved view, or else all steps. A workflow
  // without places is arranged first, and a single step without a place gets one. The canvas closes: keep the view.
  const opening = useRef({ savedView, graph, place, sizeIn, laneOf });
  useEffect(() => {
    mounted.current = true;
    const { savedView: saved, graph: opened, place: placeItems, ...how } = opening.current;
    const { view } = store.getSnapshot();
    diagram.setView(view);
    if (diagram.items.size === 0) {
      shown.current = true;
    } else if (!diagram.placed) {
      dispatch(itemsPlaced(placeItems(placeMissing(opened, how.sizeIn(view), how.laneOf))));
      shown.current = true;
    } else if (saved !== null) {
      applyView(engine, saved);
      shown.current = true;
    } else {
      requestAnimationFrame(() => {
        if (mounted.current) {
          fit();
          shown.current = true;
        }
      });
    }
    return () => {
      mounted.current = false;
      if (shown.current) {
        const model = engine.getModel();
        dispatch(
          canvasLeft({
            zoom: model.getZoomLevel(),
            offsetX: model.getOffsetX(),
            offsetY: model.getOffsetY(),
          }),
        );
      }
    };
  }, [diagram, dispatch, engine, fit, store]);

  // ---- changes ----

  /** Give the canvas the focus when the element with the focus is gone. */
  const keepFocus = useCallback(() => {
    requestAnimationFrame(() => {
      if (document.activeElement === document.body) {
        box.current?.focus({ preventScroll: true });
      }
    });
  }, []);

  const change = useCallback(
    async (label: string, parts: EditPart[], options?: ChangeOptions) => {
      const results = await dispatch(changeWorkflow(label, parts, options));
      if (results !== null) {
        setAnnouncement(`Done: ${label}`);
      }
      return results;
    },
    [dispatch],
  );

  /** Undo or redo, and tell what changed. */
  const travel = useCallback(
    (action: typeof undo | typeof redo, word: string) => {
      void dispatch(action()).then((entry: HistoryEntry | null) => {
        if (entry !== null) {
          setAnnouncement(`${word}: ${entry.label}`);
          keepFocus();
        }
      });
    },
    [dispatch, keepFocus],
  );

  /**
   * Add a step at the free place that is nearest to `centre`.
   *
   * @param from The data that the new step reads, or null.
   * @param focus Give the new step the keyboard focus.
   */
  const addStep = useCallback(
    async (
      operationId: string,
      centre: { x: number; y: number },
      from: LinkFrom | null = null,
      focus = true,
    ) => {
      const capability = capabilities.get(operationId);
      const { view } = store.getSnapshot();
      const size = stepSize(capability, view);
      const wanted = {
        x: Math.round(centre.x - size.width / 2),
        y: Math.round(centre.y - size.height / 2),
        ...size,
      };
      const parts: EditPart[] = [
        // The free place comes from the workflow at the turn of this change,
        // so two steps that are added quickly do not cover each other.
        (workflow) => ({
          kind: 'add_step',
          operation_id: operationId,
          ui: { ...placeForNew(workflow, wanted, sizeIn(view)) },
        }),
      ];
      const input =
        from === null || capability === undefined
          ? null
          : inputFor(capability, from.artifactType, rules);
      if (from !== null && input !== null) {
        parts.push((_workflow, added) => ({
          kind: 'link',
          source: from.step,
          output: from.output,
          target: added?.new_step_id ?? '',
          input,
        }));
      }
      const results = await change(`Add ${shortStepName(operationId)}`, parts);
      const id = results?.[0]?.new_step_id;
      if (id != null) {
        goTo(id, focus);
      }
    },
    [capabilities, change, goTo, rules, sizeIn, store],
  );

  function selected(): ItemModel[] {
    return [...diagram.items.values()].filter((item) => item.isSelected());
  }

  /** The middle of a new step beside a thing on the canvas. */
  function besideNode(item: ItemModel): { x: number; y: number } {
    const { x, y, width, height } = item.area(nodeView);
    return { x: x + width * 1.5 + BESIDE_GAP, y: y + height / 2 };
  }

  useImperativeHandle(ref, () => ({
    addStep: (operationId) => {
      const last = selected().at(-1);
      const centre = last === undefined ? middleOfView(engine) : besideNode(last);
      void addStep(operationId, centre, null, false);
    },
  }));

  function remove(...args: Parameters<typeof removeItems>) {
    void dispatch(removeItems(...args)).then((done) => {
      if (done) {
        keepFocus();
      }
    });
  }

  /** Remove everything that is selected as one change. The links of a removed step go with it. */
  function removeSelection() {
    const items = selected();
    const steps = stepsOf(items);
    const links = engine
      .getModel()
      .getLinks()
      .filter((link): link is StepLinkModel => link instanceof StepLinkModel && link.isSelected())
      .flatMap((link) => link.data)
      .filter(({ source, target }) => !steps.includes(source) && !steps.includes(target));
    const removal = { steps, links, notes: notesOf(items), arrows: arrowsOf(items) };
    if (items.length + links.length > 0) {
      remove(removal);
    }
  }

  /** Move the selected things, or the thing with the focus, with the arrow keys. */
  function moveWithKeys(focused: ItemModel, dx: number, dy: number) {
    const chosen = selected();
    const items = chosen.length > 0 ? chosen : [focused];
    const moved = moveByKey(diagram, items, { x: dx, y: dy }, nodeView);
    if (moved === null) {
      return;
    }
    for (const item of items) {
      const { x, y } = moved.places[item.key] ?? { x: item.getX(), y: item.getY() };
      item.setPosition(x, y);
    }
    revealNode(engine, focused);
    engine.repaintCanvas();
    void dispatch(
      moveItems(moved.places, moved.label, `keys:${Object.keys(moved.places).join('\u0000')}`),
    );
  }

  const picture = useCanvasPicture({
    diagram,
    engine,
    store,
    sizeOf: sizeIn(nodeView),
    change,
    goTo,
    showFrame,
    returnFocus,
  });

  const {
    popup,
    pick,
    closeList,
    inBox,
    openStepList,
    openStepListInMiddle,
    openItemActions,
    openBoxActions,
    openLinkActions,
    onLinkDrop,
  } = useCanvasLists({
    box,
    diagram,
    engine,
    store,
    steps: allSteps,
    rules,
    change,
    addStep: (operationId, centre, from) => {
      void addStep(operationId, centre, from);
    },
    removeSelection,
    removeSteps: (steps) => {
      remove({ steps });
    },
    selected,
    selectedSteps: () => stepsOf(selected()),
    returnFocus,
    packSteps: (ids) => {
      void picture.packSteps(ids);
    },
    toggleBox: (id) => {
      void picture.toggleBox(id);
    },
    unpackBox: (id) => {
      void picture.unpackBox(id);
    },
    takeStepOut: (id) => {
      void picture.takeStepOut(id);
    },
    besideNode,
  });

  /** Keep the places of the moved things. */
  function onMoved() {
    const settled = settleMoves(diagram, nodeView);
    engine.repaintCanvas();
    if (settled !== null) {
      void dispatch(moveItems(settled.places, settled.label));
    }
  }

  useEffect(() => {
    store.setHandlers({ onMoved, onLinkDrop, ...picture.handlers });
  });

  // ---- mouse and keys of the whole canvas ----

  /** The thing, open box or link of the canvas model under an event. */
  function under(target: EventTarget): ItemModel | FrameModel | LinkModel | null {
    if (!(target instanceof Element)) {
      return null;
    }
    const key = target.closest<HTMLElement>('[data-item]')?.dataset.item;
    if (key !== undefined) {
      return diagram.items.get(key) ?? null;
    }
    const frame = target.closest<HTMLElement>('[data-frame]')?.dataset.frame;
    if (frame !== undefined) {
      return diagram.frames.get(frame) ?? null;
    }
    const linkId = target.closest<HTMLElement>('[data-linkid]')?.dataset.linkid;
    return (
      engine
        .getModel()
        .getLinks()
        .find((link) => link.getID() === linkId) ?? null
    );
  }

  function onContextMenu(event: MouseEvent<HTMLDivElement>) {
    // A text field keeps the menu of the browser.
    if (
      event.target instanceof Element &&
      event.target.closest('[role="dialog"], input, textarea') !== null
    ) {
      return;
    }
    // The canvas library removes a link at a right click; this stops it.
    event.preventDefault();
    event.stopPropagation();
    const at = inBox(event.clientX, event.clientY);
    const model = under(event.target);
    if (model instanceof ItemModel) {
      if (!model.isSelected()) {
        engine.getModel().clearSelection();
        model.setSelected(true);
        engine.repaintCanvas();
      }
      openItemActions(model, at);
    } else if (model instanceof FrameModel) {
      openBoxActions(model.box, at);
    } else if (model === null) {
      openStepList(at, engine.getRelativeMousePoint(event));
    } else if (model instanceof StepLinkModel) {
      openLinkActions(model, at);
    }
  }

  function onDoubleClick(event: MouseEvent<HTMLDivElement>) {
    if (
      under(event.target) === null &&
      event.target instanceof Element &&
      event.target.closest('[role="dialog"]') === null
    ) {
      openStepList(inBox(event.clientX, event.clientY), engine.getRelativeMousePoint(event));
    }
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const model = under(event.target);
    const focused = model instanceof ItemModel ? model : null;
    const arrow = ARROWS[event.key];
    if (arrow !== undefined) {
      event.preventDefault();
      if (event.altKey) {
        if (focused !== null) {
          const distance = event.shiftKey ? KEY_STEP * 4 : KEY_STEP;
          moveWithKeys(focused, arrow.dx * distance, arrow.dy * distance);
        }
        return;
      }
      const places = new Map(
        [...diagram.items].map(([key, item]) => [key, { x: item.getX(), y: item.getY() }]),
      );
      const next =
        focused === null
          ? store.getSnapshot().tabStop
          : stepInDirection(focused.key, arrow.direction, places, diagram.itemLinks());
      if (next !== null) {
        goTo(next, true, event.shiftKey);
      }
      return;
    }
    if (event.key === 'Home' || event.key === 'End') {
      event.preventDefault();
      const next = diagram.keys().at(event.key === 'Home' ? 0 : -1);
      if (next !== undefined) {
        goTo(next);
      }
    } else if (event.key === 'Delete' || event.key === 'Backspace') {
      event.preventDefault();
      if (!event.repeat) {
        removeSelection();
      }
    } else if (event.key === 'Enter' && focused === null) {
      event.preventDefault();
      openStepListInMiddle();
    }
  }

  // Undo and redo work on the whole page, but a text field keeps its own.
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent) => {
      const key = event.key.toLowerCase();
      if (!(event.ctrlKey || event.metaKey) || event.altKey || (key !== 'z' && key !== 'y')) {
        return;
      }
      if (
        event.target instanceof HTMLElement &&
        event.target.closest('input, textarea, select, [contenteditable], [role="dialog"]') !== null
      ) {
        return;
      }
      event.preventDefault();
      if (key === 'y' || event.shiftKey) {
        travel(redo, 'Done again');
      } else {
        travel(undo, 'Undone');
      }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
    };
  }, [travel]);

  function onDragOver(event: DragEvent<HTMLDivElement>) {
    if (event.dataTransfer.types.includes(STEP_DRAG_TYPE)) {
      event.preventDefault();
      event.dataTransfer.dropEffect = 'copy';
    }
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    const operationId = event.dataTransfer.getData(STEP_DRAG_TYPE);
    if (operationId !== '') {
      event.preventDefault();
      void addStep(operationId, engine.getRelativeMousePoint(event));
    }
  }

  function zoomBy(factor: number) {
    const canvas = canvasElement(engine);
    if (canvas !== null) {
      zoomAround(
        engine,
        engine.getModel().getZoomLevel() * factor,
        canvas.clientWidth / 2,
        canvas.clientHeight / 2,
      );
      showZoom(engine.getModel().getZoomLevel());
    }
  }

  function arrange() {
    void dispatch(moveItems(place(arrangeWorkflow(graph, sizeIn(nodeView), laneOf)), 'Arrange'));
  }

  /**
   * Show the steps as circles or as cards, which are larger. Steps that stand
   * as Arrange put them are arranged again. Steps that the user moved keep
   * their places to each other.
   */
  function changeView(next: NodeView) {
    if (next === nodeView) {
      return;
    }
    void dispatch(
      changeNodeView(next, (workflow) =>
        isArranged(workflow, sizeIn(nodeView), laneOf)
          ? arrangeWorkflow(workflow, sizeIn(next), laneOf)
          : resizeWorkflow(workflow, sizeIn(nodeView), sizeIn(next)),
      ),
    );
  }

  function clear() {
    remove(
      {
        steps: graph.nodes.map((step) => step.id),
        notes: readNotes(graph).map((note) => note.id),
        arrows: readArrows(graph).map((each) => each.id),
      },
      'Clear',
    );
  }

  const nameSize = Math.max(NAME_SIZE, Math.ceil((SMALLEST_NAME * 100) / zoom));
  const empty = graph.nodes.length + readNotes(graph).length + readArrows(graph).length === 0;
  return (
    <div className={styles.frame}>
      <CanvasToolbar
        view={nodeView}
        zoom={zoom}
        empty={empty}
        lastChange={lastChange}
        nextChange={nextChange}
        counts={{ steps: graph.nodes.length, ...links }}
        onAdd={openStepListInMiddle}
        onNote={() => {
          void picture.addNote();
        }}
        onArrow={() => {
          void picture.addArrow();
        }}
        onPack={() => {
          void picture.packSteps(stepsOf(selected()));
        }}
        onUndo={() => {
          travel(undo, 'Undone');
        }}
        onRedo={() => {
          travel(redo, 'Done again');
        }}
        onView={changeView}
        onArrange={arrange}
        onZoom={(direction) => {
          zoomBy(direction === 'in' ? ZOOM_FACTOR : 1 / ZOOM_FACTOR);
        }}
        onShowAll={fit}
        onClear={clear}
      />
      <div className={styles.message} role="status">
        {message}
      </div>
      <div className={styles.hidden} role="status">
        {announcement}
      </div>
      <div
        ref={box}
        className={classNames(
          styles.canvasBox,
          panning && styles.panning,
          nameSize > NAME_SIZE && styles.far,
        )}
        style={{ '--name-size': `${String(nameSize)}px` } as CSSProperties}
        data-page-focus
        role="group"
        aria-label="Steps of the workflow"
        tabIndex={empty ? 0 : -1}
        onKeyDown={onKeyDown}
        onContextMenuCapture={onContextMenu}
        onDoubleClick={onDoubleClick}
        onDragOver={onDragOver}
        onDrop={onDrop}
        onScrollCapture={(event) => {
          // Focus can scroll the canvas box; the canvas places the steps itself.
          if (
            event.target instanceof HTMLElement &&
            event.target.closest('[role="dialog"]') === null
          ) {
            event.target.scrollTop = 0;
            event.target.scrollLeft = 0;
          }
        }}
      >
        <CanvasWidget engine={engine} className={styles.canvas} />
        {empty && (
          <p className={styles.emptyNote}>
            Click a step in the palette or drag it here. A double click on the canvas opens a list
            of all steps.
          </p>
        )}
        {popup !== null && (
          <PickList
            key={popup.id}
            title={popup.title}
            items={popup.items}
            empty={popup.empty}
            searchable={popup.searchable}
            x={popup.x}
            y={popup.y}
            onPick={pick}
            onClose={closeList}
          />
        )}
      </div>
    </div>
  );
}
