import { describe, expect, it } from 'vitest';

import { formatRange, formatSeconds, rangeDigits } from '../components/timeFormat';
import { formatValue } from './format';
import { fitWindow, sameWindow, zoomWindow } from './timeWindow';

const FULL = { start: 0, end: 1800 };

describe('fitWindow', () => {
  it('moves a window that sticks out back inside and keeps its span', () => {
    expect(fitWindow(1790, 1810, FULL, 1)).toEqual({ start: 1780, end: 1800 });
    expect(fitWindow(-5, 15, FULL, 1)).toEqual({ start: 0, end: 20 });
  });

  it('keeps the smallest span', () => {
    expect(fitWindow(10, 10.2, FULL, 1)).toEqual({ start: 10, end: 11 });
  });

  it('never makes the window larger than the full range', () => {
    expect(fitWindow(-100, 5000, FULL, 1)).toEqual(FULL);
  });
});

describe('zoomWindow', () => {
  it('zooms in around the anchor point', () => {
    expect(zoomWindow({ start: 0, end: 100 }, 0.5, 0.5, FULL, 1)).toEqual({ start: 25, end: 75 });
    expect(zoomWindow({ start: 0, end: 100 }, 0.5, 0, FULL, 1)).toEqual({ start: 0, end: 50 });
  });

  it('zooms out to the full range and no further', () => {
    expect(zoomWindow({ start: 900, end: 1000 }, 100, 0.5, FULL, 1)).toEqual(FULL);
  });

  it('stops at the smallest span', () => {
    const window = zoomWindow({ start: 10, end: 11 }, 0.5, 0.5, FULL, 1);
    expect(sameWindow(window, { start: 10, end: 11 })).toBe(true);
  });
});

describe('time format', () => {
  it('writes times and ranges in seconds', () => {
    expect(formatSeconds(4)).toBe('4.0 s');
    expect(formatSeconds(0.125, 2)).toBe('0.13 s');
    expect(formatRange(4, 22)).toBe('4.0–22.0 s');
  });

  it('uses 2 decimals below a 2 s span', () => {
    expect(rangeDigits(1.5)).toBe(2);
    expect(rangeDigits(2)).toBe(1);
  });
});

describe('formatValue', () => {
  it('gives 3 or 4 significant digits', () => {
    expect(formatValue(123.456)).toBe('123.5');
    expect(formatValue(-5.6)).toBe('-5.60');
    expect(formatValue(0.012345)).toBe('0.0123');
  });
});
