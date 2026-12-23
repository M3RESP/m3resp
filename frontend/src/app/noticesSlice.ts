// Messages for the user: errors of the service, warnings and short notes.
// The notice area at the bottom right shows them.

import {
  createSlice,
  isRejectedWithValue,
  type Middleware,
  type PayloadAction,
} from '@reduxjs/toolkit';

import type { ErrorResponse } from '../api/errors';
import { toErrorResponse } from '../api/errors';

export interface Notice {
  id: number;
  kind: 'error' | 'warning' | 'info';
  message: string;
  hint?: string | null;
  logId?: string | null;
  /** Id of a change of the workflow. The note has an "Undo" button while it is the last change. */
  undoOf?: number;
}

interface NoticesState {
  items: Notice[];
  nextId: number;
}

const initialState: NoticesState = { items: [], nextId: 1 };

export const noticesSlice = createSlice({
  name: 'notices',
  initialState,
  reducers: {
    noticeAdded(state, action: PayloadAction<Omit<Notice, 'id'>>) {
      state.items.push({ ...action.payload, id: state.nextId });
      state.nextId += 1;
    },
    noticeClosed(state, action: PayloadAction<number>) {
      state.items = state.items.filter((notice) => notice.id !== action.payload);
    },
  },
});

export const { noticeAdded, noticeClosed } = noticesSlice.actions;

export function errorNotice(error: ErrorResponse): Omit<Notice, 'id'> {
  return { kind: 'error', message: error.message, hint: error.hint, logId: error.log_id };
}

/** Show every failed call to the service as an error notice. */
export const serviceErrorNotices: Middleware = (api) => (next) => (action) => {
  if (isRejectedWithValue(action)) {
    api.dispatch(noticeAdded(errorNotice(toErrorResponse(action.payload))));
  }
  return next(action);
};
