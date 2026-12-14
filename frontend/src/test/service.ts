// A fake M3Resp service for the tests: answers by method and path.

import { vi } from 'vitest';

import type { SessionView } from '../api/generated';

export type Handler = (request: Request) => Response | Promise<Response>;

/** Answers that every test gets unless it gives its own: a session without signals. */
const DEFAULT_HANDLERS: Record<string, Handler> = {
  'GET /api/signals': () => Response.json([]),
};

/** Make fetch answer each "METHOD /path" with its handler; other calls get 404. */
export function fakeService(handlers: Record<string, Handler>) {
  const allHandlers = { ...DEFAULT_HANDLERS, ...handlers };
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
    const request = input instanceof Request ? input : new Request(String(input));
    const key = `${request.method} ${new URL(request.url).pathname}`;
    const handler = allHandlers[key];
    if (handler === undefined) {
      return Response.json(
        { code: 'not_found', message: `No fake answer for ${key}.` },
        { status: 404 },
      );
    }
    return handler(request);
  });
}

export function sessionView(overrides: Partial<SessionView> = {}): SessionView {
  return {
    folder: null,
    unsaved_changes: false,
    session: {
      format: 'm3resp-session',
      format_version: 1,
      id: '2026-12-14_153009',
      created: '2026-12-14T15:30:09+01:00',
      saved: null,
      details: {
        subject_id: '',
        subject_type: 'adult',
        recording_id: '',
        mode: '',
        timepoint: '',
        body_position: null,
        session_state: null,
        notes: '',
      },
      stages: { check_open: false, results_open: false },
    },
    ...overrides,
  };
}
