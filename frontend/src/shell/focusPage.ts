/**
 * Give the keyboard focus to the main part of the open tab: the element with
 * `data-page-focus`, for example the canvas, or else the tab itself.
 */
export function focusPage(): void {
  const page = document.querySelector<HTMLElement>('main:not([hidden])');
  const target = page?.querySelector<HTMLElement>('[data-page-focus]') ?? page;
  target?.focus({ preventScroll: true });
}
