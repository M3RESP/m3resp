// The parts of a side panel, one above the other. A click on the head of a
// part closes or opens it; a closed part shows only its head. A bar between
// two open parts changes their heights: drag it with the mouse, or give it
// the keyboard focus and press the up or down arrow. A double-click on the
// bar, or Enter, gives the two parts the same height. The open parts share
// the height of the panel, so one open part alone fills it.

import { Fragment, useId, useRef, useState, type ReactNode } from 'react';

import { classNames } from './classNames';
import { Icon } from './Icon';
import styles from './PaneStack.module.css';

export interface Pane {
  id: string;
  title: string;
  /** Short text after the title, for example the number of items. */
  count?: string;
  /** True: the part starts closed. */
  closed?: boolean;
  /** True: the part takes the height of its content until the first change of a size. */
  fit?: boolean;
  /** Share of the panel height before the first change of a size; the default is 50. */
  share?: number;
  content: ReactNode;
}

/** Smallest height of an open part, in pixels, while a bar moves. */
const MIN_HEIGHT = 70;
/** Move of a bar, in pixels, for one arrow key. */
const KEY_STEP = 16;
/** Share of a part that was closed before the first change of a size, when it opens. */
const REOPEN_SHARE = 160;
/** Share of a part before the first change of a size. */
const START_SHARE = 50;

/** The two parts that a bar resizes, with their heights when the move started. */
interface BarMove {
  above: string;
  below: string;
  top: number;
  height: number;
  total: number;
}

export function PaneStack({ panes }: { panes: Pane[] }) {
  const baseId = useId();
  const [open, setOpen] = useState<Record<string, boolean>>({});
  // Each open part gets a share of the height of the panel. Null until the
  // user first changes a size: then the parts keep the heights they had.
  const [shares, setShares] = useState<Record<string, number> | null>(null);
  const elements = useRef(new Map<string, HTMLElement>());
  const move = useRef<BarMove | null>(null);

  const isOpen = (pane: Pane) => open[pane.id] ?? !pane.closed;

  function fixedShares(): Record<string, number> {
    if (shares !== null) {
      return shares;
    }
    const fixed: Record<string, number> = {};
    for (const pane of panes) {
      const height = elements.current.get(pane.id)?.offsetHeight ?? 0;
      fixed[pane.id] = isOpen(pane) && height > 0 ? height : REOPEN_SHARE;
    }
    setShares(fixed);
    return fixed;
  }

  function startMove(above: string, below: string): BarMove | null {
    const aboveElement = elements.current.get(above);
    const belowElement = elements.current.get(below);
    if (aboveElement === undefined || belowElement === undefined) {
      return null;
    }
    const current = fixedShares();
    return {
      above,
      below,
      top: aboveElement.getBoundingClientRect().top,
      height: aboveElement.offsetHeight + belowElement.offsetHeight,
      total: (current[above] ?? START_SHARE) + (current[below] ?? START_SHARE),
    };
  }

  /** Give the part above the bar this height, in pixels. */
  function resize(bar: BarMove, aboveHeight: number) {
    if (bar.height < 2 * MIN_HEIGHT) {
      return;
    }
    const height = Math.min(bar.height - MIN_HEIGHT, Math.max(MIN_HEIGHT, aboveHeight));
    setShares((current) => ({
      ...current,
      [bar.above]: (bar.total * height) / bar.height,
      [bar.below]: (bar.total * (bar.height - height)) / bar.height,
    }));
  }

  function equalize(above: string, below: string) {
    const current = fixedShares();
    const half = ((current[above] ?? START_SHARE) + (current[below] ?? START_SHARE)) / 2;
    setShares({ ...current, [above]: half, [below]: half });
  }

  function flexOf(pane: Pane): string {
    if (!isOpen(pane)) {
      return 'none';
    }
    if (shares !== null) {
      return `${String(shares[pane.id] ?? REOPEN_SHARE)} 1 0`;
    }
    return pane.fit ? 'none' : `${String(pane.share ?? START_SHARE)} 1 0`;
  }

  /** Share of the part above a bar, in percent, for screen readers. Unknown before the first change. */
  function barValue(above: string, below: string): number | undefined {
    if (shares === null) {
      return undefined;
    }
    const a = shares[above] ?? START_SHARE;
    const b = shares[below] ?? START_SHARE;
    return Math.round((100 * a) / (a + b));
  }

  return (
    <div className={styles.stack}>
      {panes.map((pane, index) => {
        const opened = isOpen(pane);
        const below = panes.slice(index + 1).find(isOpen);
        const headId = `${baseId}-${pane.id}-head`;
        const bodyId = `${baseId}-${pane.id}-body`;
        return (
          <Fragment key={pane.id}>
            <section
              ref={(element) => {
                if (element === null) {
                  elements.current.delete(pane.id);
                } else {
                  elements.current.set(pane.id, element);
                }
              }}
              className={classNames(styles.pane, !opened && styles.closed)}
              style={{ flex: flexOf(pane) }}
              aria-labelledby={headId}
            >
              <h2 className={styles.heading}>
                <button
                  type="button"
                  id={headId}
                  className={styles.head}
                  title="Open or close this part"
                  aria-expanded={opened}
                  aria-controls={bodyId}
                  onClick={() => {
                    fixedShares();
                    setOpen((current) => ({ ...current, [pane.id]: !opened }));
                  }}
                >
                  <span className={styles.chevron}>
                    <Icon name="chevronRight" />
                  </span>
                  <span className={styles.title}>{pane.title}</span>
                  {pane.count !== undefined && <span className={styles.count}>{pane.count}</span>}
                </button>
              </h2>
              <div className={styles.body} id={bodyId} hidden={!opened}>
                {pane.content}
              </div>
            </section>
            {opened && below !== undefined && (
              <div
                className={styles.bar}
                role="separator"
                aria-orientation="horizontal"
                aria-label={`Size of ${pane.title} and ${below.title}`}
                aria-valuenow={barValue(pane.id, below.id)}
                aria-valuemin={0}
                aria-valuemax={100}
                tabIndex={0}
                title="Drag to change the size of the parts; double-click to make them equal"
                onPointerDown={(event) => {
                  if (event.button !== 0) {
                    return;
                  }
                  event.preventDefault();
                  move.current = startMove(pane.id, below.id);
                  if (move.current !== null) {
                    event.currentTarget.setPointerCapture(event.pointerId);
                  }
                }}
                onPointerMove={(event) => {
                  if (move.current !== null) {
                    resize(move.current, event.clientY - move.current.top);
                  }
                }}
                onPointerUp={() => {
                  move.current = null;
                }}
                onPointerCancel={() => {
                  move.current = null;
                }}
                onDoubleClick={() => {
                  equalize(pane.id, below.id);
                }}
                onKeyDown={(event) => {
                  const step = { ArrowUp: -KEY_STEP, ArrowDown: KEY_STEP }[event.key];
                  if (event.key === 'Enter') {
                    event.preventDefault();
                    equalize(pane.id, below.id);
                  } else if (step !== undefined) {
                    event.preventDefault();
                    const bar = startMove(pane.id, below.id);
                    const aboveHeight = elements.current.get(pane.id)?.offsetHeight ?? 0;
                    if (bar !== null) {
                      resize(bar, aboveHeight + step);
                    }
                  }
                }}
              />
            )}
          </Fragment>
        );
      })}
    </div>
  );
}
