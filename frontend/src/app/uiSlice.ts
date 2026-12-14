// View state of the interface: the open tab and the colour mode. This state
// stays in the browser; the session itself is on the service.

import { createSlice, type PayloadAction } from '@reduxjs/toolkit';

import { initialTheme, type Theme } from './theme';

export const TABS = ['prepare', 'design', 'check', 'results'] as const;
export type TabName = (typeof TABS)[number];

export const TAB_LABELS: Record<TabName, string> = {
  prepare: '1 · Prepare',
  design: '2 · Design',
  check: '3 · Check',
  results: '4 · Results',
};

interface UiState {
  tab: TabName;
  theme: Theme;
}

const initialState: UiState = {
  tab: 'prepare',
  theme: initialTheme(),
};

export const uiSlice = createSlice({
  name: 'ui',
  initialState,
  reducers: {
    tabOpened(state, action: PayloadAction<TabName>) {
      state.tab = action.payload;
    },
    themeChosen(state, action: PayloadAction<Theme>) {
      state.theme = action.payload;
    },
  },
});

export const { tabOpened, themeChosen } = uiSlice.actions;
