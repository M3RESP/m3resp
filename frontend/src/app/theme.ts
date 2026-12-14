// Light and dark mode. The interface starts in the mode that the user chose
// last time (saved in this browser), or else in the mode of the system.

export type Theme = 'light' | 'dark';

const THEME_KEY = 'm3resp-theme';

export function savedTheme(): Theme | null {
  const value = localStorage.getItem(THEME_KEY);
  return value === 'light' || value === 'dark' ? value : null;
}

export function systemTheme(): Theme {
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function initialTheme(): Theme {
  return savedTheme() ?? systemTheme();
}

export function saveTheme(theme: Theme): void {
  localStorage.setItem(THEME_KEY, theme);
}

/** Set the colour mode on <html>: tokens.css reads data-theme. */
export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme;
}
