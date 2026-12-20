// State of the live connection to the service, and the newest event of each
// long job. src/api/live.ts opens the connection and feeds this state.

import { createSlice, type PayloadAction } from '@reduxjs/toolkit';

import type { JobEvent, LiveMessage } from '../api/live';

/** 'connecting' only before the first connection; 'lost' until the next one opens. */
export type LiveConnection = 'connecting' | 'open' | 'lost';

interface LiveState {
  connection: LiveConnection;
  /** Number of the last event of the service; null before the first connection. */
  lastSeq: number | null;
  /** The newest event of each job, by job id. */
  jobs: Record<string, JobEvent>;
}

const initialState: LiveState = { connection: 'connecting', lastSeq: null, jobs: {} };

export const liveSlice = createSlice({
  name: 'live',
  initialState,
  reducers: {
    liveMessageReceived(state, action: PayloadAction<LiveMessage>) {
      const message = action.payload;
      if (message.type === 'ready') {
        state.connection = 'open';
        state.lastSeq = message.seq;
      } else if (message.type === 'job') {
        state.lastSeq = message.seq;
        state.jobs[message.job_id] = message;
      }
    },
    liveClosed(state) {
      state.connection = 'lost';
    },
  },
});

export const { liveMessageReceived, liveClosed } = liveSlice.actions;
