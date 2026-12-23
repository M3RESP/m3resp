// Notes, arrows, closed boxes and the frames of open boxes on the canvas.

import { type DiagramEngine, PortWidget } from '@projectstorm/react-diagrams-core';
import { type MouseEvent, useSyncExternalStore } from 'react';

import { classNames } from '../components/classNames';
import type { CanvasStore } from './canvasStore';
import styles from './PictureWidgets.module.css';
import type { ArrowModel, BoxModel, FrameModel, NoteModel } from './models';
import { MODALITY_LABELS } from './palette';
import { arrowArea, BOX_SIZE, itemKey } from './picture';
import { useCanvasItem } from './useCanvasItem';

interface WidgetProps<Model> {
  node: Model;
  engine: DiagramEngine;
  store: CanvasStore;
}

const SMALLEST_NOTE = { width: 80, height: 40 };

// ---- text that the user can change ----

interface EditorProps {
  itemKey: string;
  text: string;
  label: string;
  lines?: boolean;
  store: CanvasStore;
}

/**
 * A field for the text of a note or the name of a box. A click outside keeps
 * the text, and so does Enter in a name or Ctrl + Enter in a note. Escape
 * keeps the text of before.
 */
function TextEditor({ itemKey: key, text, label, lines = false, store }: EditorProps) {
  const field = {
    className: classNames(styles.editor, lines && styles.editorLines),
    'aria-label': label,
    defaultValue: text,
    autoFocus: true,
    spellCheck: false,
    onMouseDown: (event: MouseEvent) => {
      event.stopPropagation();
    },
    onDoubleClick: (event: MouseEvent) => {
      event.stopPropagation();
    },
    onFocus: (event: React.FocusEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      event.stopPropagation();
      event.currentTarget.select();
    },
    onBlur: (event: React.FocusEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      store.finishEditing(key, event.currentTarget.value);
    },
    onKeyDown: (event: React.KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      // The keys of the canvas do not see the keys of the field.
      event.stopPropagation();
      if (event.key === 'Escape') {
        store.finishEditing(key, null, true);
      } else if (event.key === 'Enter' && (!lines || event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        store.finishEditing(key, event.currentTarget.value, true);
      }
    },
  };
  return lines ? <textarea {...field} /> : <input type="text" {...field} />;
}

function useEditing(store: CanvasStore, key: string): boolean {
  const { editing } = useSyncExternalStore(store.subscribe, store.getSnapshot);
  return editing?.key === key;
}

// ---- a handle that the user drags ----

interface HandleProps {
  className: string | undefined;
  style?: React.CSSProperties;
  title: string;
  engine: DiagramEngine;
  /** Called while the user drags, with the distance from the start in px on the canvas. */
  onDrag: (dx: number, dy: number) => void;
  onDrop: () => void;
}

function DragHandle({ className, style, title, engine, onDrag, onDrop }: HandleProps) {
  function start(event: MouseEvent) {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
    const [startX, startY] = [event.clientX, event.clientY];
    const zoom = engine.getModel().getZoomLevel() / 100;
    let moved = false;
    const move = (next: globalThis.MouseEvent) => {
      moved = true;
      onDrag((next.clientX - startX) / zoom, (next.clientY - startY) / zoom);
      engine.repaintCanvas();
    };
    const end = () => {
      window.removeEventListener('mousemove', move);
      window.removeEventListener('mouseup', end);
      if (moved) {
        onDrop();
      }
    };
    window.addEventListener('mousemove', move);
    window.addEventListener('mouseup', end);
  }
  return <div className={className} style={style} title={title} onMouseDown={start} />;
}

// ---- the things ----

export function NoteWidget({ node, engine, store }: WidgetProps<NoteModel>) {
  const { note } = node;
  const edit = () => {
    store.edit(node.key);
  };
  const item = useCanvasItem(node, engine, store, edit);
  const editing = useEditing(store, node.key);
  return (
    <div
      {...item}
      className={classNames(styles.note, node.isSelected() && styles.selected)}
      style={{ width: note.width, height: note.height }}
      aria-roledescription="note"
      aria-label={note.text === '' ? 'Empty note' : note.text}
      onDoubleClick={edit}
    >
      {editing ? (
        <TextEditor
          itemKey={node.key}
          text={note.text}
          label="Text of the note"
          lines
          store={store}
        />
      ) : (
        <div className={classNames(styles.noteText, note.text === '' && styles.placeholder)}>
          {note.text === '' ? 'Double-click to write' : note.text}
        </div>
      )}
      <NoteCorner node={node} engine={engine} store={store} />
    </div>
  );
}

function NoteCorner({ node, engine, store }: WidgetProps<NoteModel>) {
  const start = node.note;
  return (
    <DragHandle
      className={styles.corner}
      title="Drag to change the size"
      engine={engine}
      onDrag={(dx, dy) => {
        node.show({
          ...start,
          width: Math.round(Math.max(SMALLEST_NOTE.width, start.width + dx)),
          height: Math.round(Math.max(SMALLEST_NOTE.height, start.height + dy)),
        });
      }}
      onDrop={() => {
        store.getHandlers()?.onNoteResized(node.note);
      }}
    />
  );
}

/** Space around an arrow in its drawing, for the head and the line width. */
const ARROW_EDGE = 14;

export function ArrowWidget({ node, engine, store }: WidgetProps<ArrowModel>) {
  const { arrow } = node;
  const item = useCanvasItem(node, engine, store);
  const area = arrowArea(arrow);
  const [x1, y1, x2, y2] = [
    arrow.x1 - area.x,
    arrow.y1 - area.y,
    arrow.x2 - area.x,
    arrow.y2 - area.y,
  ];
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const wing = (turn: number) =>
    `${String(x2 - 12 * Math.cos(angle + turn))} ${String(y2 - 12 * Math.sin(angle + turn))}`;
  const line = `M${String(x1)} ${String(y1)} L${String(x2)} ${String(y2)}`;

  const end = (which: 'start' | 'head', x: number, y: number) => {
    const start = arrow;
    return (
      <DragHandle
        className={styles.arrowEnd}
        style={{ left: x, top: y }}
        title="Drag to move this end"
        engine={engine}
        onDrag={(dx, dy) => {
          node.show(
            which === 'start'
              ? { ...start, x1: Math.round(start.x1 + dx), y1: Math.round(start.y1 + dy) }
              : { ...start, x2: Math.round(start.x2 + dx), y2: Math.round(start.y2 + dy) },
          );
        }}
        onDrop={() => {
          store.getHandlers()?.onArrowChanged(node.arrow);
        }}
      />
    );
  };

  return (
    <div
      {...item}
      className={classNames(styles.arrow, node.isSelected() && styles.selected)}
      aria-roledescription="arrow"
      aria-label="Arrow"
    >
      <svg
        className={styles.arrowDrawing}
        style={{ left: -ARROW_EDGE, top: -ARROW_EDGE }}
        width={area.width + 2 * ARROW_EDGE}
        height={area.height + 2 * ARROW_EDGE}
        viewBox={[
          -ARROW_EDGE,
          -ARROW_EDGE,
          area.width + 2 * ARROW_EDGE,
          area.height + 2 * ARROW_EDGE,
        ].join(' ')}
        aria-hidden="true"
      >
        <path className={styles.arrowHit} d={line} />
        <path
          className={styles.arrowLine}
          d={`${line} M${wing(0.45)} L${String(x2)} ${String(y2)} L${wing(-0.45)}`}
        />
      </svg>
      {end('start', x1, y1)}
      {end('head', x2, y2)}
    </div>
  );
}

function countSteps(count: number): string {
  return `${String(count)} ${count === 1 ? 'step' : 'steps'}`;
}

/** A closed box: its name, the number of steps and the colours of their modalities. */
export function BoxWidget({ node, engine, store }: WidgetProps<BoxModel>) {
  const { box, steps, modalities } = node;
  const open = () => {
    store.getHandlers()?.onToggleBox(box.id);
  };
  const item = useCanvasItem(node, engine, store, open);
  const editing = useEditing(store, node.key);
  return (
    <div
      {...item}
      className={classNames(styles.box, node.isSelected() && styles.selected)}
      style={BOX_SIZE}
      aria-roledescription="box"
      aria-label={`${box.name}: box with ${countSteps(steps.length)}, closed`}
      title={`${box.name}: ${steps.map((step) => step.id).join(', ')}`}
      onDoubleClick={open}
    >
      <PortWidget port={node.input} engine={engine} className={styles.boxIn} />
      <PortWidget port={node.output} engine={engine} className={styles.boxOut} />
      <div className={styles.boxColors}>
        {modalities.map((modality) => (
          <span key={modality} className={styles[modality]} title={MODALITY_LABELS[modality]} />
        ))}
      </div>
      <div className={styles.boxText}>
        {editing ? (
          <TextEditor itemKey={node.key} text={box.name} label="Name of the box" store={store} />
        ) : (
          <div className={styles.boxName}>{box.name}</div>
        )}
        <div className={styles.boxCount}>{countSteps(steps.length)}</div>
      </div>
      <button
        type="button"
        className={styles.boxButton}
        tabIndex={-1}
        aria-label={`Open ${box.name}`}
        title="Open the box"
        onClick={open}
      >
        Open
      </button>
    </div>
  );
}

/** The frame of an open box behind its steps. A drag at the name moves all its steps. */
export function FrameWidget({ node, store }: WidgetProps<FrameModel>) {
  const { box, area } = node;
  const key = itemKey('box', box.id);
  const editing = useEditing(store, key);
  return (
    <div
      className={styles.frame}
      style={{ width: area.width, height: area.height }}
      role="group"
      aria-label={`${box.name}: open box`}
    >
      <div
        className={styles.frameHead}
        data-frame={box.id}
        onDoubleClick={() => {
          store.edit(key);
        }}
      >
        {editing ? (
          <TextEditor itemKey={key} text={box.name} label="Name of the box" store={store} />
        ) : (
          <span
            className={styles.frameName}
            title="Drag to move the box. Double-click to change the name."
          >
            {box.name}
          </span>
        )}
        <button
          type="button"
          className={styles.boxButton}
          tabIndex={-1}
          aria-label={`Close ${box.name}`}
          title="Close the box"
          onMouseDown={(event) => {
            event.stopPropagation();
          }}
          onClick={() => {
            store.getHandlers()?.onToggleBox(box.id);
          }}
        >
          Close
        </button>
      </div>
    </div>
  );
}
