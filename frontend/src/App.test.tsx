import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { liveClosed, liveMessageReceived } from './app/liveSlice';
import { renderApp } from './test/render';
import { fakeService, sessionView } from './test/service';

describe('App shell', () => {
  it('shows the four tabs and opens 1 · Prepare', async () => {
    fakeService({ 'GET /api/session': () => Response.json(sessionView()) });

    renderApp();

    const tabs = await screen.findAllByRole('tab');
    expect(tabs.map((tab) => tab.textContent)).toEqual([
      '1 · Prepare',
      '2 · Design',
      '3 · Check',
      '4 · Results',
    ]);
    expect(screen.getByRole('tab', { name: '1 · Prepare' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
  });

  it('keeps 3 · Check and 4 · Results locked until the session opens them', async () => {
    fakeService({ 'GET /api/session': () => Response.json(sessionView()) });
    const user = userEvent.setup();
    renderApp();

    const check = await screen.findByRole('tab', { name: '3 · Check' });
    expect(check).toHaveAttribute('aria-disabled', 'true');
    await user.click(check);
    expect(check).toHaveAttribute('aria-selected', 'false');

    await user.click(screen.getByRole('tab', { name: '2 · Design' }));
    expect(screen.getByRole('tab', { name: '2 · Design' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
    expect(screen.getByLabelText('Workflow file')).toBeInTheDocument();
  });

  it('opens 3 · Check when the session says so', async () => {
    const view = sessionView();
    view.session.stages.check_open = true;
    fakeService({ 'GET /api/session': () => Response.json(view) });

    renderApp();

    await waitFor(() => {
      expect(screen.getByRole('tab', { name: '3 · Check' })).toHaveAttribute(
        'aria-disabled',
        'false',
      );
    });
  });

  it('switches between light and dark mode and keeps the choice', async () => {
    fakeService({ 'GET /api/session': () => Response.json(sessionView()) });
    const user = userEvent.setup();
    renderApp();

    await user.click(screen.getByRole('button', { name: 'Switch to dark mode' }));

    expect(document.documentElement.dataset.theme).toBe('dark');
    expect(localStorage.getItem('m3resp-theme')).toBe('dark');
    expect(screen.getByRole('button', { name: 'Switch to light mode' })).toBeInTheDocument();
  });

  it('shows a service error in the notice area', async () => {
    fakeService({
      'GET /api/session': () =>
        Response.json(
          {
            code: 'internal_error',
            message: 'M3Resp met an unexpected error.',
            hint: 'Send the log.',
            log_id: 'abc123',
          },
          { status: 500 },
        ),
    });

    renderApp();

    const alert = await screen.findByRole('alert');
    expect(within(alert).getByText('M3Resp met an unexpected error.')).toBeInTheDocument();
    expect(within(alert).getByText('Log id: abc123')).toBeInTheDocument();
  });

  it('tells the user when the service does not answer', async () => {
    fakeService({ 'GET /api/session': () => Promise.reject(new TypeError('Failed to fetch')) });

    renderApp();

    expect(await screen.findByText('The M3Resp service does not answer.')).toBeInTheDocument();
  });

  it('warns while the live connection is lost', async () => {
    fakeService({ 'GET /api/session': () => Response.json(sessionView()) });
    const store = renderApp();
    const warning = /connection to the M3Resp service is lost/;
    await screen.findAllByRole('tab');
    expect(screen.queryByText(warning)).not.toBeInTheDocument();

    act(() => {
      store.dispatch(liveClosed());
    });
    expect(screen.getByRole('status')).toHaveTextContent(warning);

    act(() => {
      store.dispatch(liveMessageReceived({ type: 'ready', seq: 0 }));
    });
    expect(screen.queryByText(warning)).not.toBeInTheDocument();
  });
});
