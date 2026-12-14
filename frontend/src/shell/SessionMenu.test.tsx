import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import { renderApp } from '../test/render';
import { fakeService, sessionView } from '../test/service';

async function openMenu() {
  const user = userEvent.setup();
  await user.click(await screen.findByRole('button', { name: 'Session menu' }));
  return user;
}

describe('Session menu', () => {
  it('shows the session id and the actions', async () => {
    fakeService({ 'GET /api/session': () => Response.json(sessionView()) });
    renderApp();

    await openMenu();

    expect(await screen.findByText('2026-12-14_153009')).toBeInTheDocument();
    expect(screen.getAllByRole('menuitem').map((item) => item.textContent)).toEqual([
      'New session',
      'Save session',
      'Save to folder…',
      'Load session…',
    ]);
  });

  it('saves the session and tells where', async () => {
    let saved = false;
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'POST /api/session/save': () => {
        saved = true;
        return Response.json(sessionView({ folder: '/home/me/M3Resp/sessions/2026-12-14_153009' }));
      },
    });
    renderApp();

    const user = await openMenu();
    await user.click(screen.getByRole('menuitem', { name: 'Save session' }));

    expect(await screen.findByText(/Session saved to \/home\/me\/M3Resp/)).toBeInTheDocument();
    expect(saved).toBe(true);
  });

  it('asks before a new session closes unsaved changes', async () => {
    let created = 0;
    fakeService({
      'GET /api/session': () => Response.json(sessionView({ unsaved_changes: true })),
      'POST /api/session/new': () => {
        created += 1;
        return Response.json(sessionView());
      },
    });
    renderApp();

    const user = await openMenu();
    await user.click(screen.getByRole('menuitem', { name: 'New session' }));
    expect(screen.getByRole('dialog', { name: 'Start a new session?' })).toBeInTheDocument();
    expect(created).toBe(0);

    await user.click(screen.getByRole('button', { name: 'Start a new session' }));
    await waitFor(() => {
      expect(created).toBe(1);
    });
  });

  it('loads a saved session from the list', async () => {
    let body: unknown = null;
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'GET /api/session/saved': () =>
        Response.json([
          {
            id: '2026-12-01_090000',
            folder: '/data/s1',
            saved: '2026-12-01T09:10:00+01:00',
            subject_id: 'subject_01',
          },
        ]),
      'POST /api/session/load': async (request) => {
        body = await request.json();
        return Response.json(sessionView());
      },
    });
    renderApp();

    const user = await openMenu();
    await user.click(screen.getByRole('menuitem', { name: 'Load session…' }));
    await user.click(await screen.findByRole('button', { name: /2026-12-01_090000 · subject_01/ }));
    await user.click(screen.getByRole('button', { name: 'Load' }));

    await waitFor(() => {
      expect(body).toEqual({ folder: '/data/s1' });
    });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('keeps the save dialog open and shows the error when the save fails', async () => {
    fakeService({
      'GET /api/session': () => Response.json(sessionView()),
      'POST /api/session/save': () =>
        Response.json(
          {
            code: 'folder_not_absolute',
            message: 'The folder rel is not a full path.',
            hint: 'Give the full path.',
          },
          { status: 400 },
        ),
    });
    renderApp();

    const user = await openMenu();
    await user.click(screen.getByRole('menuitem', { name: 'Save to folder…' }));
    await user.type(screen.getByLabelText('Folder (full path)'), 'rel');
    await user.click(screen.getByRole('button', { name: 'Save' }));

    expect(await screen.findByText('The folder rel is not a full path.')).toBeInTheDocument();
    expect(
      screen.getByRole('dialog', { name: 'Save the session to a folder' }),
    ).toBeInTheDocument();
  });
});
