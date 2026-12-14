// One signal in a plot panel, drawn with uPlot. The panel asks the service
// for at most two points per pixel column of the time window, so a
// 30-minute recording at 2 kHz draws as fast as a 10-second one.
//
// Mouse: drag across the plot to zoom in on a range; Ctrl-scroll (Cmd-scroll
// on a Mac) zooms around the pointer. The cursor line is shared by all plots
// with the same `syncKey`.

import { useEffect, useRef, useState, type RefObject } from 'react';
import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';

import { useReadSignalQuery, type SignalInfo, type SignalTrace } from '../api/generated';
import { useAppSelector } from '../app/hooks';
import { formatSeconds, rangeDigits } from '../components/timeFormat';
import { formatValue } from './format';
import styles from './SignalPlot.module.css';
import type { TimeWindow } from './timeWindow';

const MODALITY_COLOURS: Record<SignalInfo['modality'], string> = {
  eit: '--eit',
  emg: '--emg',
  ventilator: '--vent',
};

/** Smallest drag, in pixels, that zooms in. A shorter drag is a click. */
const MIN_DRAG = 4;

/**
 * The plot asks for points for a width rounded up to this many pixels, so
 * that a change of the window size sends few new requests.
 */
const WIDTH_STEP = 50;

/** Zoom factor per wheel step of 100 (one mouse-wheel notch); a trackpad sends smaller steps. */
const WHEEL_ZOOM = 0.0022;

interface SignalPlotProps {
  info: SignalInfo;
  /** The time window to show now. */
  view: TimeWindow;
  /** The time window to ask the service for; it follows `view` after a pause. */
  request: TimeWindow;
  height: number;
  syncKey: string;
  onSelectRange: (start: number, end: number) => void;
  onZoom: (factor: number, anchor: number) => void;
}

/** The newest props and points, for the uPlot hooks that are made once per plot. */
interface Latest {
  view: TimeWindow;
  data: SignalTrace | undefined;
  onSelectRange: (start: number, end: number) => void;
  onZoom: (factor: number, anchor: number) => void;
}

export function SignalPlot({
  info,
  view,
  request,
  height,
  syncKey,
  onSelectRange,
  onZoom,
}: SignalPlotProps) {
  const theme = useAppSelector((state) => state.ui.theme);
  const boxRef = useRef<HTMLDivElement>(null);
  const readoutRef = useRef<HTMLSpanElement>(null);
  const plotRef = useRef<uPlot | null>(null);
  const width = useElementWidth(boxRef);
  const ready = width > 0;

  const { data, isFetching, isError } = useReadSignalQuery(
    {
      modality: info.modality,
      recording: info.recording,
      signal: info.signal,
      width: Math.ceil(width / WIDTH_STEP) * WIDTH_STEP,
      start: request.start,
      end: request.end,
    },
    { skip: !ready },
  );

  const latest = useRef<Latest>({ view, data, onSelectRange, onZoom });
  useEffect(() => {
    latest.current = { view, data, onSelectRange, onZoom };
  });

  // Make the plot when the panel has its size, with the points it has; make
  // it again for a new colour mode, unit, modality or cursor group.
  useEffect(() => {
    const box = boxRef.current;
    if (box === null || !ready) {
      return;
    }
    const { view: shown, data: points } = latest.current;
    const plot = new uPlot(
      plotOptions(
        info.modality,
        info.unit,
        box.clientWidth,
        box.clientHeight,
        syncKey,
        latest,
        readoutRef,
      ),
      points === undefined ? [[], []] : [points.time, points.values],
      box,
    );
    plot.setScale('x', { min: shown.start, max: shown.end });
    plotRef.current = plot;

    const onWheel = (event: WheelEvent) => {
      if (!(event.ctrlKey || event.metaKey)) {
        return;
      }
      event.preventDefault();
      const rect = plot.over.getBoundingClientRect();
      const factor = Math.min(2, Math.max(0.5, Math.exp(event.deltaY * WHEEL_ZOOM)));
      latest.current.onZoom(factor, (event.clientX - rect.left) / rect.width);
    };
    plot.over.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      plot.over.removeEventListener('wheel', onWheel);
      plot.destroy();
      plotRef.current = null;
    };
  }, [theme, syncKey, info.modality, info.unit, ready]);

  // New points from the service. The cursor readout belongs to the old points.
  useEffect(() => {
    const plot = plotRef.current;
    if (plot === null || data === undefined) {
      return;
    }
    plot.setData([data.time, data.values], true);
    plot.setScale('x', { min: latest.current.view.start, max: latest.current.view.end });
    if (readoutRef.current !== null) {
      readoutRef.current.textContent = '';
    }
  }, [data]);

  // A new time window: the x axis moves at once, the points follow.
  useEffect(() => {
    plotRef.current?.setScale('x', { min: view.start, max: view.end });
  }, [view.start, view.end]);

  // A new width of the panel.
  useEffect(() => {
    if (ready) {
      plotRef.current?.setSize({ width: Math.round(width), height });
    }
  }, [ready, width, height]);

  return (
    <div
      className={styles.panel}
      style={{ borderLeftColor: `var(${MODALITY_COLOURS[info.modality]})` }}
      aria-busy={isFetching}
    >
      <div className={styles.head}>
        <span className={styles.name}>{info.label}</span>
        <span className={styles.unit}>{info.unit}</span>
        {data === undefined && (
          <span className={isError ? styles.error : styles.status}>
            {isError ? 'The points could not be loaded.' : 'Loading…'}
          </span>
        )}
        <span className={styles.readout} ref={readoutRef} />
      </div>
      <div
        className={styles.plot}
        ref={boxRef}
        style={{ height }}
        role="img"
        aria-label={`Plot of ${info.label} in ${info.unit} against time in seconds`}
      />
    </div>
  );
}

/** Width of an element in pixels, updated when it changes. */
function useElementWidth(ref: RefObject<HTMLDivElement | null>): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const element = ref.current;
    if (element === null) {
      return;
    }
    setWidth(element.clientWidth);
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry !== undefined) {
        setWidth(entry.contentRect.width);
      }
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
    };
  }, [ref]);
  return width;
}

function plotOptions(
  modality: SignalInfo['modality'],
  unit: string,
  width: number,
  height: number,
  syncKey: string,
  latest: RefObject<Latest>,
  readoutRef: RefObject<HTMLSpanElement | null>,
): uPlot.Options {
  // uPlot draws on a canvas, which needs the colour values of the open mode.
  const css = getComputedStyle(document.documentElement);
  const colour = (name: string) => css.getPropertyValue(name).trim();
  const text = colour('--text-dim');
  const grid = colour('--border');
  const font = `12px ${colour('--sans') || 'sans-serif'}`;
  const axisStyle = {
    stroke: text,
    font,
    grid: { stroke: grid, width: 1 },
    ticks: { stroke: grid, width: 1 },
  };

  return {
    width,
    height,
    legend: { show: false },
    padding: [8, 24, 0, 0],
    cursor: {
      sync: { key: syncKey },
      y: false,
      drag: { x: true, y: false, setScale: false },
      points: { show: false },
    },
    scales: {
      x: { time: false, auto: false },
      y: { auto: true },
    },
    series: [{}, { stroke: colour(MODALITY_COLOURS[modality]), width: 1, spanGaps: false }],
    axes: [
      {
        ...axisStyle,
        values: (plot, splits) => {
          const span = (plot.scales.x?.max ?? 1) - (plot.scales.x?.min ?? 0);
          return splits.map((value) => formatSeconds(value, rangeDigits(span)));
        },
      },
      { ...axisStyle, label: unit, labelFont: font, labelSize: 18, size: 56 },
    ],
    hooks: {
      setSelect: [
        (plot) => {
          if (plot.select.width >= MIN_DRAG) {
            const start = plot.posToVal(plot.select.left, 'x');
            const end = plot.posToVal(plot.select.left + plot.select.width, 'x');
            latest.current.onSelectRange(start, end);
          }
          plot.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
        },
      ],
      setCursor: [
        (plot) => {
          const readout = readoutRef.current;
          if (readout !== null) {
            readout.textContent = cursorText(plot, unit);
          }
        },
      ],
    },
  };
}

/** Time and value under the cursor, for example "12.34 s · 5.60 µV". */
function cursorText(plot: uPlot, unit: string): string {
  const index = plot.cursor.idx;
  if (index === null || index === undefined) {
    return '';
  }
  const time = plot.data[0][index];
  const value = plot.data[1]?.[index];
  if (time === undefined || value === undefined || value === null) {
    return '';
  }
  return `${formatSeconds(time, 2)} · ${formatValue(value)} ${unit}`;
}
