import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import openapi from '../../openapi.json';
import { makeStore } from '../app/store';
import { serviceApi } from './generated';
import { liveAddress, RETRY_SECONDS, startLiveConnection, type LiveMessage } from './live';

/** A WebSocket that the test drives by hand. */
class FakeSocket {
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onclose: (() => void) | null = null;
  closed = false;

  constructor(readonly address: string) {}

  receive(message: LiveMessage | string) {
    const data = typeof message === 'string' ? message : JSON.stringify(message);
    this.onmessage?.(new MessageEvent('message', { data }));
  }

  lose() {
    this.onclose?.();
  }

  close() {
    this.closed = true;
    this.onclose?.();
  }
}

function connect() {
  const store = makeStore();
  const dispatch = vi.spyOn(store, 'dispatch');
  const sockets: FakeSocket[] = [];
  const stop = startLiveConnection(store, (address) => {
    const socket = new FakeSocket(address);
    sockets.push(socket);
    return socket as unknown as WebSocket;
  });
  const lastSocket = () => sockets[sockets.length - 1] as FakeSocket;
  const readsAgain = () =>
    dispatch.mock.calls.filter(([action]) => serviceApi.util.invalidateTags.match(action)).length;
  return { store, sockets, lastSocket, readsAgain, stop };
}

function job(seq: number, status: 'running' | 'done' = 'running'): LiveMessage {
  return { type: 'job', seq, job_id: 'load-1', status, fraction: null, message: '', error: null };
}

describe('liveAddress', () => {
  it('builds the WebSocket address of the service with the access key', () => {
    expect(liveAddress(new URL('http://127.0.0.1:43121/') as unknown as Location, 'a b')).toBe(
      'ws://127.0.0.1:43121/api/ws?token=a%20b',
    );
  });
});

describe('startLiveConnection', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    sessionStorage.setItem('m3resp-token', 'secret');
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('opens with the access key and keeps the newest event of each job', () => {
    const { store, lastSocket } = connect();
    expect(lastSocket().address).toMatch(/\/api\/ws\?token=secret$/);
    expect(store.getState().live.connection).toBe('connecting');

    lastSocket().receive({ type: 'ready', seq: 4 });
    lastSocket().receive(job(5));
    lastSocket().receive(job(6, 'done'));

    const live = store.getState().live;
    expect(live.connection).toBe('open');
    expect(live.lastSeq).toBe(6);
    expect(live.jobs['load-1']?.status).toBe('done');
  });

  it('connects again after a lost connection and then reads the data again', () => {
    const { store, sockets, lastSocket, readsAgain } = connect();
    lastSocket().receive({ type: 'ready', seq: 0 });

    lastSocket().lose();
    expect(store.getState().live.connection).toBe('lost');
    vi.advanceTimersByTime((RETRY_SECONDS[0] ?? 0) * 1000 - 1);
    expect(sockets).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(sockets).toHaveLength(2);

    lastSocket().receive({ type: 'ready', seq: 3 });

    expect(store.getState().live.connection).toBe('open');
    expect(readsAgain()).toBe(1);
  });

  it('waits longer after each failed try', () => {
    const { sockets, lastSocket } = connect();
    for (const seconds of RETRY_SECONDS) {
      const count = sockets.length;
      lastSocket().lose();
      vi.advanceTimersByTime(seconds * 1000 - 1);
      expect(sockets).toHaveLength(count);
      vi.advanceTimersByTime(1);
      expect(sockets).toHaveLength(count + 1);
    }
  });

  it('waits 1 s again after a connection that opened', () => {
    const { sockets, lastSocket } = connect();
    lastSocket().lose();
    vi.advanceTimersByTime((RETRY_SECONDS[0] ?? 0) * 1000);
    lastSocket().lose();
    vi.advanceTimersByTime((RETRY_SECONDS[1] ?? 0) * 1000);
    lastSocket().receive({ type: 'ready', seq: 0 });

    lastSocket().lose();
    vi.advanceTimersByTime((RETRY_SECONDS[0] ?? 0) * 1000);

    expect(sockets).toHaveLength(4);
  });

  it('reads the data again after a message that is not JSON', () => {
    const { lastSocket, readsAgain } = connect();
    lastSocket().receive({ type: 'ready', seq: 0 });

    lastSocket().receive('<html>');

    expect(readsAgain()).toBe(1);
  });

  it('reads the data again when an event number is missing', () => {
    const { lastSocket, readsAgain } = connect();
    lastSocket().receive({ type: 'ready', seq: 0 });
    lastSocket().receive(job(1));
    expect(readsAgain()).toBe(0);

    lastSocket().receive(job(3));

    expect(readsAgain()).toBe(1);
  });

  it('shows an error message of the service as a notice', () => {
    const { store, lastSocket } = connect();
    lastSocket().receive({
      type: 'error',
      error: {
        code: 'invalid_message',
        message: 'The service cannot read this message.',
        severity: 'error',
        recoverable: true,
        step_id: null,
        hint: null,
        log_id: null,
      },
    });

    expect(store.getState().notices.items.map((notice) => notice.message)).toEqual([
      'The service cannot read this message.',
    ]);
  });

  it('stops without a new try', () => {
    const { store, sockets, lastSocket, stop } = connect();
    lastSocket().receive({ type: 'ready', seq: 0 });

    stop();
    vi.advanceTimersByTime(60_000);

    expect(lastSocket().closed).toBe(true);
    expect(sockets).toHaveLength(1);
    expect(store.getState().live.connection).toBe('open');
  });

  it('stops a planned new try', () => {
    const { sockets, lastSocket, stop } = connect();
    lastSocket().lose();

    stop();
    vi.advanceTimersByTime(60_000);

    expect(sockets).toHaveLength(1);
  });
});

interface FieldSchema {
  type?: string;
  const?: unknown;
  enum?: string[];
  $ref?: string;
  anyOf?: FieldSchema[];
}

/** The JSON types that a field of openapi.json allows; a class counts as 'object'. */
function jsonTypes(field: FieldSchema): string[] {
  if (field.anyOf) return field.anyOf.flatMap(jsonTypes);
  if (field.$ref) return ['object'];
  return [field.type === 'integer' ? 'number' : (field.type ?? 'unknown')];
}

function jsonType(value: unknown): string {
  return value === null ? 'null' : typeof value;
}

describe('live message types', () => {
  const serviceError = {
    code: 'x',
    message: '',
    severity: 'error' as const,
    recoverable: true,
    step_id: null,
    hint: null,
    log_id: null,
  };
  // One message of each type, written with the TypeScript types. TypeScript
  // refuses a missing or an extra field, so the keys are the fields of the types.
  const samples: { [Type in LiveMessage['type']]: Extract<LiveMessage, { type: Type }> } = {
    ready: { type: 'ready', seq: 0 },
    job: {
      type: 'job',
      seq: 1,
      job_id: 'load-1',
      status: 'failed',
      fraction: 0.5,
      message: '',
      error: serviceError,
    },
    pong: { type: 'pong' },
    error: { type: 'error', error: serviceError },
  };
  const classes = openapi.components.schemas as Record<
    string,
    { properties?: Record<string, FieldSchema>; required?: string[] }
  >;
  const mapping = openapi.components.schemas.LiveMessage.discriminator.mapping;

  it('has the same message types as LiveMessage in openapi.json', () => {
    expect(Object.keys(samples).sort()).toEqual(Object.keys(mapping).sort());
  });

  it.each(Object.entries(mapping))('has the fields of %s in openapi.json', (type, reference) => {
    const schema = classes[reference.split('/').pop() ?? ''];
    const sample = samples[type as LiveMessage['type']];
    expect(Object.keys(sample).sort()).toEqual(Object.keys(schema?.properties ?? {}).sort());
    expect(Object.keys(sample).sort()).toEqual([...(schema?.required ?? [])].sort());
    for (const [name, value] of Object.entries(sample)) {
      expect(jsonTypes(schema?.properties?.[name] ?? {}), name).toContain(jsonType(value));
    }
    expect(schema?.properties?.type?.const).toBe(type);
  });

  it('has the job states of openapi.json', () => {
    const states: readonly Extract<LiveMessage, { type: 'job' }>['status'][] = [
      'running',
      'done',
      'failed',
    ];
    expect(classes.JobEvent?.properties?.status?.enum).toEqual(states);
  });
});
