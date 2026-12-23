// The Redux store of the interface: the view state, the notices, the state of
// the live connection, the open workflow of 2 · Design, and the cache of the
// calls to the service.

import { configureStore } from '@reduxjs/toolkit';

import { serviceApi } from '../api/generated';
import { designSlice } from './designSlice';
import { liveSlice } from './liveSlice';
import { noticesSlice, serviceErrorNotices } from './noticesSlice';
import { uiSlice } from './uiSlice';

export function makeStore() {
  return configureStore({
    reducer: {
      [serviceApi.reducerPath]: serviceApi.reducer,
      ui: uiSlice.reducer,
      notices: noticesSlice.reducer,
      live: liveSlice.reducer,
      design: designSlice.reducer,
    },
    middleware: (getDefaultMiddleware) =>
      getDefaultMiddleware({
        // The checks of the development mode read the whole store at each
        // action. The history holds up to 200 workflows that never change.
        immutableCheck: { ignoredPaths: ['design.past', 'design.future'] },
        serializableCheck: { ignoredPaths: ['design.past', 'design.future'] },
      }).concat(serviceApi.middleware, serviceErrorNotices),
  });
}

export type AppStore = ReturnType<typeof makeStore>;
export type RootState = ReturnType<AppStore['getState']>;
export type AppDispatch = AppStore['dispatch'];
