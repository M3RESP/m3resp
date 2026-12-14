import { describe, expect, it } from 'vitest';

import { captureToken, getToken } from './token';

describe('captureToken', () => {
  it('keeps the key from the address and removes it from the address bar', () => {
    window.history.replaceState(null, '', '/?token=secret&view=design');

    captureToken();

    expect(getToken()).toBe('secret');
    expect(window.location.search).toBe('?view=design');
  });

  it('keeps an earlier key when the address has none', () => {
    sessionStorage.setItem('m3resp-token', 'earlier');
    window.history.replaceState(null, '', '/');

    captureToken();

    expect(getToken()).toBe('earlier');
  });
});
