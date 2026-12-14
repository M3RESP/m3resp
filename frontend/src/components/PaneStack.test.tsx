import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { PaneStack, type Pane } from './PaneStack';

const PANES: Pane[] = [
  { id: 'a', title: 'First', content: <p>first content</p> },
  { id: 'b', title: 'Second', count: '2', content: <p>second content</p> },
  { id: 'c', title: 'Third', closed: true, content: <p>third content</p> },
];

describe('PaneStack', () => {
  beforeEach(() => {
    // jsdom has no layout; every part is 200 px high here.
    vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(200);
  });

  it('opens and closes a part from its head', async () => {
    render(<PaneStack panes={PANES} />);
    const user = userEvent.setup();

    const third = screen.getByRole('button', { name: 'Third' });
    expect(third).toHaveAttribute('aria-expanded', 'false');
    expect(screen.getByText('third content')).not.toBeVisible();

    await user.click(third);
    expect(third).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('third content')).toBeVisible();

    await user.click(screen.getByRole('button', { name: 'First' }));
    expect(screen.getByText('first content')).not.toBeVisible();
  });

  it('puts a bar only between two open parts', async () => {
    render(<PaneStack panes={PANES} />);
    const user = userEvent.setup();

    expect(screen.getAllByRole('separator')).toHaveLength(1);
    await user.click(screen.getByRole('button', { name: 'Third' }));
    expect(screen.getAllByRole('separator')).toHaveLength(2);
    await user.click(screen.getByRole('button', { name: /Second/ }));
    expect(screen.getAllByRole('separator')).toHaveLength(1);
    expect(screen.getByRole('separator')).toHaveAccessibleName('Size of First and Third');
  });

  it('makes two parts the same height with a double-click on the bar', async () => {
    render(<PaneStack panes={PANES} />);
    const user = userEvent.setup();
    const bar = screen.getByRole('separator', { name: 'Size of First and Second' });
    // The share is unknown before the first change of a size.
    expect(bar).not.toHaveAttribute('aria-valuenow');

    await user.dblClick(bar);
    expect(bar).toHaveAttribute('aria-valuenow', '50');
  });

  it('changes the sizes with the arrow keys and makes them equal with Enter', async () => {
    render(<PaneStack panes={PANES} />);
    const user = userEvent.setup();
    const bar = screen.getByRole('separator', { name: 'Size of First and Second' });

    bar.focus();
    await user.keyboard('{ArrowDown}');
    // 200 px + 16 px of the 400 px of both parts
    expect(bar).toHaveAttribute('aria-valuenow', '54');

    await user.keyboard('{Enter}');
    expect(bar).toHaveAttribute('aria-valuenow', '50');
  });
});
