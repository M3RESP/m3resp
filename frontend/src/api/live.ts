// Live connection to the M3Resp service (WebSocket /api/ws).
//
// The service sends events on this connection, for example the progress of a
// long job. The tab connects once at start. When the connection is lost, it
// connects again after a short wait, and then reads all data of the service
// again, because it may have missed events. The service numbers its events
// (`seq`); a gap in the numbers also makes the tab read the data again.

import type { AppStore } from '../app/store';
import { liveClosed, liveMessageReceived } from '../app/liveSlice';
import { errorNotice, noticeAdded } from '../app/noticesSlice';
import { addTagTypes, serviceApi, type ErrorResponse } from './generated';
import { getToken } from './token';

// The message types copy LiveMessage of openapi.json, because the API
// generator writes types only for the classes of the normal calls.
// live.test.ts checks that both have the same fields.

/** First message of each connection: `seq` is the number of the last event. */
export interface LiveReady {
  type: 'ready';
  seq: number;
}

/** Progress of a long job; `fraction` goes from 0 to 1, or is null when unknown. */
export interface JobEvent {
  type: 'job';
  seq: number;
  job_id: string;
  status: 'running' | 'done' | 'failed';
  fraction: number | null;
  message: string;
  error: ErrorResponse | null;
}

/** Answer of the service to a ping. */
export interface LivePong {
  type: 'pong';
}

/** Answer of the service to a message that it cannot read. */
export interface LiveError {
  type: 'error';
  error: ErrorResponse;
}

export type LiveMessage = LiveReady | JobEvent | LivePong | LiveError;

/** Seconds to wait before each new try to connect; the last value repeats. */
export const RETRY_SECONDS = [1, 2, 5, 10];

/** Address of the live connection, with the access key of this tab. */
export function liveAddress(location: Location, token: string | null): string {
  const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const query = token === null ? '' : `?token=${encodeURIComponent(token)}`;
  return `${protocol}//${location.host}/api/ws${query}`;
}

type OpenSocket = (address: string) => WebSocket;

/**
 * Open the live connection and keep it open. Returns a function that closes it.
 *
 * `openSocket` makes the WebSocket; the tests give a fake one.
 */
export function startLiveConnection(
  store: AppStore,
  openSocket: OpenSocket = (address) => new WebSocket(address),
): () => void {
  let socket: WebSocket | null = null;
  let failedTries = 0;
  let retryTimer: number | undefined;
  let stopped = false;

  const readServiceDataAgain = () => {
    store.dispatch(serviceApi.util.invalidateTags([...addTagTypes]));
  };

  const handleMessage = (message: LiveMessage) => {
    const live = store.getState().live;
    if (message.type === 'ready') {
      failedTries = 0;
      if (live.connection === 'lost') readServiceDataAgain();
    } else if (message.type === 'job') {
      if (live.lastSeq !== null && message.seq !== live.lastSeq + 1) readServiceDataAgain();
    } else if (message.type === 'error') {
      store.dispatch(noticeAdded(errorNotice(message.error)));
    }
    store.dispatch(liveMessageReceived(message));
  };

  const connect = () => {
    const current = openSocket(liveAddress(window.location, getToken()));
    socket = current;
    current.onmessage = (event: MessageEvent<string>) => {
      let message: LiveMessage;
      try {
        message = JSON.parse(event.data) as LiveMessage;
      } catch {
        // A message that is not JSON may have held an event: read the data again.
        readServiceDataAgain();
        return;
      }
      handleMessage(message);
    };
    current.onclose = () => {
      if (stopped) return;
      store.dispatch(liveClosed());
      const wait = RETRY_SECONDS[Math.min(failedTries, RETRY_SECONDS.length - 1)] ?? 10;
      failedTries += 1;
      retryTimer = window.setTimeout(connect, wait * 1000);
    };
  };

  connect();
  return () => {
    stopped = true;
    window.clearTimeout(retryTimer);
    socket?.close();
  };
}
