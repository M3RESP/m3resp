// Access key of the M3Resp service.
//
// `m3resp gui` opens the interface at an address with `?token=...`. The key
// is kept in sessionStorage for the life of the tab and removed from the
// address bar. Every call to the service sends it in the X-M3Resp-Token header.

const STORAGE_KEY = 'm3resp-token';
export const TOKEN_HEADER = 'X-M3Resp-Token';

/** Move the key from the address into sessionStorage. Call once at start. */
export function captureToken(location: Location = window.location): void {
  const url = new URL(location.href);
  const token = url.searchParams.get('token');
  if (token === null) {
    return;
  }
  sessionStorage.setItem(STORAGE_KEY, token);
  url.searchParams.delete('token');
  window.history.replaceState(window.history.state, '', url.toString());
}

/** The key of this tab, or null when the tab was opened without one. */
export function getToken(): string | null {
  return sessionStorage.getItem(STORAGE_KEY);
}
