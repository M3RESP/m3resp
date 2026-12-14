// A stack of signal plots on one time axis, with the zoom controls above
// them: zoom out (−), the shown range, zoom in (+) and "show the whole
// recording". All plots of the stack show the same time window and share
// one cursor line.

import { useCallback, useEffect, useMemo, useState } from 'react';

import type { SignalInfo } from '../api/generated';
import { HelpTip } from '../components/HelpTip';
import { Icon } from '../components/Icon';
import { formatRange, formatSeconds, rangeDigits } from '../components/timeFormat';
import { SignalPlot } from './SignalPlot';
import styles from './SignalStack.module.css';
import { fitWindow, sameWindow, zoomWindow, type TimeWindow } from './timeWindow';

/** Pause, in milliseconds, after the last zoom step before the plots ask for new points. */
const REQUEST_PAUSE = 120;

/** Smallest time window, in seconds. */
const MIN_SPAN = 0.5;

interface SignalStackProps {
  title: string;
  signals: SignalInfo[];
  syncKey: string;
}

export function SignalStack({ title, signals, syncKey }: SignalStackProps) {
  const { start: fullStart, end: fullEnd } = fullWindow(signals);
  const full = useMemo(() => ({ start: fullStart, end: fullEnd }), [fullStart, fullEnd]);
  const minSpan = Math.min(MIN_SPAN, full.end - full.start);
  const [view, setView] = useState<TimeWindow>(full);
  const request = useSettled(view, REQUEST_PAUSE);

  // A new set of signals with another length: show all of it.
  const [shownFull, setShownFull] = useState(full);
  if (shownFull !== full) {
    setShownFull(full);
    setView(full);
  }

  const zoom = useCallback(
    (factor: number, anchor = 0.5) => {
      setView((current) => zoomWindow(current, factor, anchor, full, minSpan));
    },
    [full, minSpan],
  );
  const selectRange = useCallback(
    (start: number, end: number) => {
      setView(fitWindow(start, end, full, minSpan));
    },
    [full, minSpan],
  );

  const span = view.end - view.start;
  const digits = rangeDigits(span);
  const showsAll = sameWindow(view, full);
  const atMinSpan = span <= minSpan + 1e-6;
  const height = signals.length <= 1 ? 190 : 140;

  return (
    <section className={styles.stack} aria-label={title}>
      <header className={styles.head}>
        <h2 className={styles.title}>{title}</h2>
        <div className={styles.tools}>
          <div className={styles.segment} role="group" aria-label="Time range">
            <button
              type="button"
              title="Zoom out"
              aria-label="Zoom out"
              aria-disabled={showsAll}
              onClick={() => {
                if (!showsAll) {
                  zoom(2);
                }
              }}
            >
              <Icon name="minus" />
            </button>
            <span className={styles.range} aria-live="polite">
              {formatRange(view.start, view.end, digits)} ({formatSeconds(span, digits)})
            </span>
            <button
              type="button"
              title="Zoom in"
              aria-label="Zoom in"
              aria-disabled={atMinSpan}
              onClick={() => {
                if (!atMinSpan) {
                  zoom(0.5);
                }
              }}
            >
              <Icon name="plus" />
            </button>
            <button
              type="button"
              title="Show the whole recording"
              aria-label="Show the whole recording"
              aria-disabled={showsAll}
              onClick={() => {
                setView(full);
              }}
            >
              <Icon name="reset" />
            </button>
          </div>
          <HelpTip topic="zoom" align="end">
            Drag across the plots to zoom in on a range. Ctrl-scroll (Cmd-scroll on a Mac) zooms
            around the mouse pointer. The buttons zoom out, zoom in and show the whole recording.
          </HelpTip>
        </div>
      </header>
      <div className={styles.plots}>
        {signals.map((info) => (
          <SignalPlot
            key={`${info.modality}/${info.recording}/${info.signal}`}
            info={info}
            view={view}
            request={request}
            height={height}
            syncKey={syncKey}
            onSelectRange={selectRange}
            onZoom={zoom}
          />
        ))}
      </div>
    </section>
  );
}

/** The time window from the first start to the last end of the signals. */
function fullWindow(signals: SignalInfo[]): TimeWindow {
  if (signals.length === 0) {
    return { start: 0, end: 1 };
  }
  return {
    start: Math.min(...signals.map((info) => info.start)),
    end: Math.max(...signals.map((info) => info.end)),
  };
}

/** The value, after it stayed the same for `pause` milliseconds. */
function useSettled(value: TimeWindow, pause: number): TimeWindow {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => {
      setSettled(value);
    }, pause);
    return () => {
      clearTimeout(timer);
    };
  }, [value, pause]);
  return settled;
}
