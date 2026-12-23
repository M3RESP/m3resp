// The toolbar above the canvas: add a step, a note or an arrow, pack steps
// into a box, undo and redo, the view of the steps, Arrange, the zoom, and
// Clear.

import { Button } from '../components/Button';
import { Icon } from '../components/Icon';
import { MAX_ZOOM, MIN_ZOOM } from './canvasView';
import styles from './DesignCanvas.module.css';
import type { NodeView } from './models';

interface CanvasToolbarProps {
  view: NodeView;
  /** Zoom in percent. */
  zoom: number;
  /** True when nothing is on the canvas. */
  empty: boolean;
  /** What Undo takes back, or null when there is nothing to undo. */
  lastChange: string | null;
  /** What Redo makes again, or null when there is nothing to redo. */
  nextChange: string | null;
  counts: { steps: number; data: number; shared: number };
  onAdd: () => void;
  onNote: () => void;
  onArrow: () => void;
  onPack: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onView: (view: NodeView) => void;
  onArrange: () => void;
  onZoom: (direction: 'in' | 'out') => void;
  onShowAll: () => void;
  onClear: () => void;
}

function HistoryButton({
  word,
  change,
  keys,
  onClick,
}: {
  word: 'Undo' | 'Redo';
  change: string | null;
  keys: string;
  onClick: () => void;
}) {
  const name = change === null ? word : `${word}: ${change}`;
  return (
    <Button
      iconOnly
      aria-label={name}
      title={`${name} (${keys})`}
      aria-disabled={change === null}
      onClick={onClick}
    >
      <Icon name={word === 'Undo' ? 'undo' : 'redo'} />
    </Button>
  );
}

export function CanvasToolbar({
  view,
  zoom,
  empty,
  lastChange,
  nextChange,
  counts,
  onAdd,
  onNote,
  onArrow,
  onPack,
  onUndo,
  onRedo,
  onView,
  onArrange,
  onZoom,
  onShowAll,
  onClear,
}: CanvasToolbarProps) {
  return (
    <div className={styles.toolbar} role="toolbar" aria-label="Canvas">
      <Button onClick={onAdd}>Add a step</Button>
      <Button title="Add a note to the canvas" onClick={onNote}>
        Note
      </Button>
      <Button title="Add an arrow to the canvas" onClick={onArrow}>
        Arrow
      </Button>
      <Button title="Put the selected steps into a box" onClick={onPack}>
        Pack
      </Button>
      <HistoryButton word="Undo" change={lastChange} keys="Ctrl+Z" onClick={onUndo} />
      <HistoryButton word="Redo" change={nextChange} keys="Ctrl+Y" onClick={onRedo} />
      <div className={styles.segment} role="group" aria-label="View of the steps">
        {(['compact', 'detailed'] as const).map((option) => (
          <button
            key={option}
            type="button"
            className={styles.segmentButton}
            aria-pressed={view === option}
            onClick={() => {
              onView(option);
            }}
          >
            {option === 'compact' ? 'Compact' : 'Detailed'}
          </button>
        ))}
      </div>
      <Button onClick={onArrange}>Arrange</Button>
      <div className={styles.zoom}>
        <Button
          iconOnly
          aria-label="Zoom out"
          aria-disabled={zoom <= MIN_ZOOM}
          onClick={() => {
            onZoom('out');
          }}
        >
          <Icon name="minus" />
        </Button>
        <span className={styles.zoomValue}>{zoom}%</span>
        <Button
          iconOnly
          aria-label="Zoom in"
          aria-disabled={zoom >= MAX_ZOOM}
          onClick={() => {
            onZoom('in');
          }}
        >
          <Icon name="plus" />
        </Button>
        <Button onClick={onShowAll}>Show all</Button>
      </div>
      <Button
        kind="quiet"
        aria-disabled={empty}
        title="Remove everything from the canvas"
        onClick={() => {
          if (!empty) {
            onClear();
          }
        }}
      >
        Clear
      </Button>
      <span className={styles.stats}>
        {counts.steps} {counts.steps === 1 ? 'step' : 'steps'} · {counts.data}{' '}
        {counts.data === 1 ? 'link' : 'links'} · {counts.shared} shared
      </span>
    </div>
  );
}
