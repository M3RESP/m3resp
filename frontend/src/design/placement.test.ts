import { describe, expect, it } from 'vitest';

import { freePlace, resizeSteps, stepInDirection } from './placement';

const SIZE = { width: 132, height: 96 };

describe('freePlace', () => {
  it('takes the wanted place when it is free', () => {
    expect(freePlace({ x: 10, y: 20, ...SIZE }, [{ x: 400, y: 20, ...SIZE }])).toEqual({
      x: 10,
      y: 20,
    });
  });

  it('takes the nearest place that covers no other step', () => {
    const taken = [
      { x: 0, y: 0, ...SIZE },
      { x: 160, y: 0, ...SIZE },
    ];

    const place = freePlace({ x: 10, y: 10, ...SIZE }, taken);

    for (const box of taken) {
      const apart =
        place.x >= box.x + box.width ||
        place.x + SIZE.width <= box.x ||
        place.y >= box.y + box.height ||
        place.y + SIZE.height <= box.y;
      expect(apart).toBe(true);
    }
    expect(Math.hypot(place.x - 10, place.y - 10)).toBeLessThan(200);
  });
});

describe('resizeSteps', () => {
  it('moves the steps apart when they get larger, and keeps their order', () => {
    const large = { width: 208, height: 170 };
    const steps = [
      { id: 'left', before: { x: 0, y: 0, ...SIZE }, after: large },
      { id: 'right', before: { x: 150, y: 10, ...SIZE }, after: large },
      { id: 'below', before: { x: 0, y: 112, ...SIZE }, after: large },
    ];

    const places = resizeSteps(steps);

    const [left, right, below] = ['left', 'right', 'below'].map((id) => places.get(id));
    expect(right?.x).toBeGreaterThanOrEqual((left?.x ?? 0) + large.width);
    expect(below?.y).toBeGreaterThanOrEqual((left?.y ?? 0) + large.height);
  });
});

describe('stepInDirection', () => {
  const steps = new Map([
    ['load', { x: 0, y: 0 }],
    ['filter', { x: 200, y: 0 }],
    ['rates', { x: 200, y: 150 }],
    ['breaths', { x: 400, y: 150 }],
  ]);
  const links = [
    { source: 'load', target: 'breaths' },
    { source: 'filter', target: 'rates' },
  ];

  it('follows the links to the right and to the left', () => {
    expect(stepInDirection('load', 'right', steps, links)).toBe('breaths');
    expect(stepInDirection('breaths', 'left', steps, links)).toBe('load');
  });

  it('goes to the nearest step when there is no link in that direction', () => {
    expect(stepInDirection('rates', 'right', steps, links)).toBe('breaths');
    expect(stepInDirection('filter', 'down', steps, links)).toBe('rates');
    expect(stepInDirection('rates', 'up', steps, links)).toBe('filter');
    expect(stepInDirection('load', 'up', steps, links)).toBeNull();
    expect(stepInDirection('nothing', 'up', steps, links)).toBeNull();
  });
});
