import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { SignalInfo, SignalTrace } from '../api/generated';
import { renderApp } from '../test/render';
import { fakeService, sessionView } from '../test/service';

// uPlot draws on a canvas, which jsdom does not have. The stand-in keeps the
// calls that matter for these tests.
const plots = vi.hoisted(() => [] as { data: unknown[]; scales: { min: number; max: number }[] }[]);
vi.mock('uplot', () => ({
  default: class {
    over = document.createElement('div');
    record = { data: [] as unknown[], scales: [] as { min: number; max: number }[] };
    constructor() {
      plots.push(this.record);
    }
    setData(data: unknown) {
      this.record.data.push(data);
    }
    setScale(_key: string, scale: { min: number; max: number }) {
      this.record.scales.push(scale);
    }
    setSize = vi.fn();
    setSelect = vi.fn();
    destroy = vi.fn();
  },
}));

const EMG: SignalInfo = {
  modality: 'emg',
  recording: 'demo',
  signal: 'EMGdi',
  label: 'EMGdi · diaphragm',
  unit: 'µV',
  sample_frequency: 2048,
  start: 0,
  end: 1800,
  samples: 1800 * 2048,
};

function trace(start: number, end: number): SignalTrace {
  return { info: EMG, start, end, time: [start, end], values: [1, 2], downsampled: true };
}

describe('signal plots on 1 · Prepare', () => {
  beforeEach(() => {
    plots.length = 0;
    // jsdom gives every element a width of 0; the plots need a width.
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(800);
  });

  it('shows the whole recording and asks for one point pair per pixel column', async () => {
    const requests: URL[] = [];
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'GET /api/signals': () => Response.json([EMG]),
      'GET /api/signals/emg/demo/EMGdi': (request) => {
        const url = new URL(request.url);
        requests.push(url);
        return Response.json(
          trace(Number(url.searchParams.get('start')), Number(url.searchParams.get('end'))),
        );
      },
    });

    renderApp();

    expect(await screen.findByText('0.0–1800.0 s (1800.0 s)')).toBeInTheDocument();
    expect(screen.getByText('EMGdi · diaphragm')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Zoom out' })).toHaveAttribute(
      'aria-disabled',
      'true',
    );
    await waitFor(() => {
      expect(requests).toHaveLength(1);
    });
    expect(requests[0]?.searchParams.get('width')).toBe('800');
    expect(requests[0]?.searchParams.get('start')).toBe('0');
    expect(requests[0]?.searchParams.get('end')).toBe('1800');
    await waitFor(() => {
      expect(plots.at(-1)?.data).toHaveLength(1);
    });
  });

  it('zooms in, asks for the new range, and goes back to the whole recording', async () => {
    const requests: URL[] = [];
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'GET /api/signals': () => Response.json([EMG]),
      'GET /api/signals/emg/demo/EMGdi': (request) => {
        const url = new URL(request.url);
        requests.push(url);
        return Response.json(trace(0, 1800));
      },
    });
    const user = userEvent.setup();
    renderApp();
    await screen.findByText('0.0–1800.0 s (1800.0 s)');

    await user.click(screen.getByRole('button', { name: 'Zoom in' }));

    expect(screen.getByText('450.0–1350.0 s (900.0 s)')).toBeInTheDocument();
    expect(plots.at(-1)?.scales.at(-1)).toEqual({ min: 450, max: 1350 });
    await waitFor(() => {
      expect(requests.some((url) => url.searchParams.get('start') === '450')).toBe(true);
    });

    const reset = screen.getByRole('button', { name: 'Show the whole recording' });
    await user.click(reset);
    expect(screen.getByText('0.0–1800.0 s (1800.0 s)')).toBeInTheDocument();
    // At the whole recording the button is inactive but keeps the keyboard focus.
    expect(reset).toHaveAttribute('aria-disabled', 'true');
    expect(reset).toHaveFocus();
  });

  it('says so when the points of a signal cannot be loaded', async () => {
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'GET /api/signals': () => Response.json([EMG]),
      'GET /api/signals/emg/demo/EMGdi': () =>
        Response.json(
          { code: 'signal_not_found', message: 'No such signal.', hint: null, details: {} },
          { status: 404 },
        ),
    });

    renderApp();

    expect(await screen.findByText('The points could not be loaded.')).toBeInTheDocument();
  });

  it('says so when the list of signals cannot be loaded', async () => {
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'GET /api/signals': () =>
        Response.json(
          { code: 'internal_error', message: 'Broken.', hint: null, details: {} },
          { status: 500 },
        ),
    });

    renderApp();

    expect(await screen.findByText('The list of signals could not be loaded.')).toBeInTheDocument();
  });

  it('says so when the session has no signals', async () => {
    fakeService({ 'GET /api/session': () => Response.json(sessionView()) });

    renderApp();

    expect(await screen.findByText('No signals in this session yet.')).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: 'Signals' })).not.toBeInTheDocument();
  });
});
